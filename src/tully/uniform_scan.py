# Open-boundary Tully scattering
#
# Replay one configured incident momentum or the full scan. Maintain a ledger of probability
# removed by absorber half steps and add it to the live adiabatic-channel projection.

"""Uniform p scan with original exact and PP400 kernels and open-boundary accounting.

The Poisson block kernel is unchanged. Scalar CAP half steps surround each
block; conditional normalization is paired with a separately retained live
probability, so absorbed probability is never renormalized away.
"""
from pathlib import Path
from copy import deepcopy
import sys,os,time,json,csv,math,argparse,contextlib,hashlib
from scan_protocol import MODEL_MOMENTA,production_poisson_options
OUT = Path(os.environ.get("TULLY_SCAN_OUTPUT", "work/tully_scattering")).resolve()
ROOT = OUT
import numpy as np
from scipy import fft
import tully_poisson_fixed as core
import uniform_kernels as kernels
import uniform_interp as interp
ORIGINAL_BLOCK=core.propagate_block_v1
PARAMS=core.DEFAULT_TULLY_PARAMS

# Use a lower-adiabatic launch for the scattering scan.
# The time-domain figures use separate diabatic-state inputs.
# Build the Tully grid, local eigensystems, absorber, and lower-adiabatic incident wavepacket.
# model — Tully model identifier, one of tully1, tully2, or tully3.
# p — Incident mean momentum in atomic units for a selected scan point.
# nx — Number of nuclear grid nodes along the first coordinate.
# extent — Minimum and maximum nuclear coordinates for the scan grid.
# eta — Strength of the absorbing potential.
# cap_on — Left and right absorber onset coordinates in bohr.
# input_config — Optional archived input dictionary replacing the built-in scan settings.
def setup(model,p,nx=1536,extent=(-32.,48.),eta=.04,cap_on=(-20.,24.),input_config=None):
    cfg=dict(model=dict(kind=model,parameters=PARAMS[model]),
        grid=dict(xmin=extent[0],xmax=extent[1],nx=nx,mass=2000.),
        initial_state=dict(basis='adiabatic',state_index=0,x0={'tully1':-3.8,'tully2':-10.,'tully3':-13.}[model],p0=float(p),sigma=1.),
        channels=dict(basis='adiabatic',x_divider=0.),
        algorithm=dict(mu_target=.3,dt_min=.5,dt_max=8.,scale=6.,floor=0.,clip_min=1e-5,clip_max=.2,
            sampling_rate_policy='operator_bound',rate_bound_safety=1.,
            gap_refine=True,eta_threshold=.2,refine_factor=.5,ntraj_hi=400,
            ess_threshold=.6,resampling_enabled=True,base_edges=[],normalize_block_output=True))
    if input_config is not None:
        for field in ("model","grid","initial_state","channels"):
            cfg[field]=deepcopy(input_config[field])
    # Build the diabatic potential matrix on the same grid used for propagation.
    grid=core.build_grid(cfg['grid']);pots=core.build_model_potentials(grid,cfg)
    ev,uv=np.linalg.eigh(pots.full_matrix)
    # Set the initial electronic channel and normalized nuclear packet from the specified
    # launch.
    phi=core.initial_wavepacket(grid,cfg['initial_state'],2,pots)
    lc,rc=cap_on
    cap=eta*(np.maximum(lc-grid.x,0)/(lc-grid.x.min()))**4
    cap+=eta*(np.maximum(grid.x-rc,0)/(grid.x.max()-rc))**4
    return cfg,grid,pots,ev,uv,phi,cap

# Project the diabatic amplitudes onto the local adiabatic states and form their densities.
# phi — Current diabatic electronic–nuclear wavefunction on the scan grid.
# uv — Local adiabatic eigenvectors used to project channel populations.
def ad_density(phi,uv):return abs(np.einsum('xij,ix->jx',uv.conj(),phi))**2

# Record removed probability in the outgoing side and local adiabatic channel.
# The live packet and accumulated losses are carried separately.
# Apply one absorber half step while attributing the removed probability to the spatial and
# adiabatic channels.
# phi — Current diabatic electronic–nuclear wavefunction on the scan grid.
# live — Probability mass retained in the live packet before absorption.
# accum — Accumulated absorbed probability by spatial side and adiabatic state.
# dt — Duration of this propagation interval in atomic units.
# cap — Optional scalar absorbing-potential profile on the nuclear grid.
# uv — Local adiabatic eigenvectors used to project channel populations.
# g — Nuclear grid used for integration or Fourier propagation.
def absorb_half(phi,live,accum,dt,cap,uv,g):
    # half-step amplitude exp(-W*dt/2), hence loss fraction 1-exp(-W*dt)
    mask=np.exp(-cap*dt/2)
    loss=-np.expm1(-cap*dt)
    rho=ad_density(phi,uv)
    accum[0]+=live*(rho[:,g.x<0]*loss[g.x<0]).sum(axis=1)*g.dx
    accum[1]+=live*(rho[:,g.x>=0]*loss[g.x>=0]).sum(axis=1)*g.dx
    phi=phi*mask
    fraction=float((abs(phi)**2).sum()*g.dx)
    live*=fraction
    if fraction>1e-300:phi/=math.sqrt(fraction)
    return phi,live

# Combine the live wavepacket projection and accumulated absorption for the current run summary.
# phi — Current diabatic electronic–nuclear wavefunction on the scan grid.
# live — Probability mass retained in the live packet before absorption.
# accum — Accumulated absorbed probability by spatial side and adiabatic state.
# uv — Local adiabatic eigenvectors used to project channel populations.
# g — Nuclear grid used for integration or Fourier propagation.
# t — Propagation time or interval in atomic units for this evaluation.
def measured(phi,live,accum,uv,g,t):
    rho=ad_density(phi,uv)
    channels=accum.copy()
    channels[0]+=live*rho[:,g.x<0].sum(axis=1)*g.dx
    channels[1]+=live*rho[:,g.x>=0].sum(axis=1)*g.dx
    return dict(time=t,R1=float(channels[0,0]),R2=float(channels[0,1]),T1=float(channels[1,0]),T2=float(channels[1,1]),
        live_probability=float(live),absorbed_probability=float(accum.sum()),norm_accounted=float(channels.sum()),
        interaction_mass=float(live*rho[:,abs(g.x)<12].sum()*g.dx),
        boundary_mass=float(live*rho[:,(g.x<g.x.min()+2)|(g.x>g.x.max()-2)].sum()*g.dx))

# Resolve the physical input and the numerical controls before stepping.
# The checkpoint includes the random generator state for a continuous replay.
# Execute the requested diagnostic trajectory or scattering case and collect its outputs.
# case — Resolved grid, dynamics method, controls, seed, and limits for an incident momentum.
def run_case(case):
    model=case['model'];p=case['p'];method=case['method'];seed=case.get('seed',41000+100*int(model[-1])+int(p))
    policy=case.get('rate_policy','operator_bound')
    prefix='bounded_' if method=='poisson' and policy=='operator_bound' else ''
    name=case.get('name',f'{prefix}{model}_p{p:02d}_{method}')
    folder=OUT/'runs';folder.mkdir(parents=True,exist_ok=True)
    final_path=folder/(name+'.json')
    if final_path.exists() and not case.get('force',False):
        previous=json.loads(final_path.read_text())
        if previous['status']=='separated' or previous['time']>=case.get('tmax',200000.):return previous
    core._set_fft_workers(1);core._generate_hi_sample_batch_serial=kernels.fast_batch
    core._print_runtime_status=lambda *args,**kwargs:None
    core.propagate_block_v1=interp.propagate_block if case.get('accelerate',True) else ORIGINAL_BLOCK
    interp.STATS.update(groups=0,fallback=0,max_weighted_check_error=0.)
    cfg,g,pots,ev,uv,phi,cap=setup(model,p,case.get('nx',1536),case.get('extent',(-32.,48.)),case.get('eta',.04),case.get('cap_on',(-20.,24.)),case.get('input_config'))
    cfg['algorithm']['sampling_rate_policy']=policy
    cfg['algorithm'].update(case.get('algorithm_overrides',{}))
    if 'accuracy_profile' in case:cfg['accuracy_profile']=case['accuracy_profile']
    # Separate the deterministic reference potential from the sampled coupling terms.
    be,bv,edges=core.build_base_and_residual(pots,cfg)
    bounds=core.residual_operator_bounds(edges)
    cfg['sampling_rate_rule']=dict(policy=policy,edge_operator_bounds=bounds.tolist(),
        safety=cfg['algorithm']['rate_bound_safety'],upper_clip_is_soft=True,
        effective_total_floor=float(bounds.sum())*cfg['algorithm']['rate_bound_safety'])
    cfg['simulation']=dict(seed=seed,method=method,tmax=case.get('tmax',200000.),
        exact_dt=case.get('dt',.5) if method=='exact' else None,
        separation_tolerance=case.get('interaction_tolerance',case.get('tolerance',1e-3)),
        tail_tolerance=case.get('tail_tolerance',case.get('tolerance',1e-3)),record_interval=100.,tail_window=1000.)
    cfg['absorber']=dict(kind='quartic',cap_on=case.get('cap_on',[-20.,24.]),eta=case.get('eta',.04),accounting='conditional_live_plus_channel_absorbed')
    (folder/(name+'_config.json')).write_text(json.dumps(cfg,indent=2))
    # Initialize the reproducible random stream from the case or worker seed.
    rng=np.random.default_rng(seed);live=1.;accum=np.zeros((2,2));t=0.;blocks=0;start=time.time()
    rows=[measured(phi,live,accum,uv,g,t)];next_record=100.;next_log=2000.
    monitor=dict(since_time=0.,min_ESS=400.,min_ESS_fraction=1.,min_raw_norm=1.,max_raw_norm=1.,
        max_raw_norm_deviation=0.,raw_norm_spike_blocks=0,lambda_min=1e308,lambda_max=0.,
        max_mu=0.,max_event_amplification=0.,blocks_observed=0)
    checkpoint_dir=ROOT/'checkpoints';checkpoint_dir.mkdir(exist_ok=True)
    checkpoint=checkpoint_dir/(name+'.npz')
    hash_cfg={k:v for k,v in cfg.items() if k!='absorber'}
    hash_cfg['simulation']=dict(seed=seed,method=method)
    identity=hashlib.sha256(json.dumps(dict(cfg=hash_cfg,eta=case.get('eta',.04),cap_on=case.get('cap_on',[-20.,24.])),sort_keys=True).encode()).hexdigest()
    elapsed_prior=0.;checks_since_time=0.
    if checkpoint.exists() and case.get('resume',True):
        with np.load(checkpoint,allow_pickle=False) as saved:
            assert str(saved['identity'])==identity,'Checkpoint configuration mismatch'
            phi=saved['phi'];accum=saved['accum'];live=float(saved['live']);t=float(saved['t']);blocks=int(saved['blocks'])
            rows=json.loads(str(saved['rows']));rng.bit_generator.state=json.loads(str(saved['rng']))
            elapsed_prior=float(saved['elapsed'])
            if 'checks' in saved:interp.STATS.update(json.loads(str(saved['checks'])))
            else:checks_since_time=t
            if 'monitor' in saved:monitor.update(json.loads(str(saved['monitor'])))
            else:monitor['since_time']=t
            next_record=float(saved['next_record']) if 'next_record' in saved else t+100.
            next_log=float(saved['next_log']) if 'next_log' in saved else t+2000.
    tmin=max(2000.,2000*(abs(cfg['initial_state']['x0'])+8)/p)
    tmax=case.get('tmax',200000.)
    tol=case.get('interaction_tolerance',case.get('tolerance',1e-3))
    tail_tol=case.get('tail_tolerance',case.get('tolerance',1e-3))
    fixed_dt=case.get('dt',.5 if method=='exact' else None)
    cached={}
    # Track whether the packet reaches the stopping tolerances before the configured time limit.
    status='maximum_time';max_edge=max(r['boundary_mass'] for r in rows)
    # Write the current wavefunction, random state, and channel ledger to an atomic checkpoint.
    def save_checkpoint():
        temporary=checkpoint.with_suffix('.tmp.npz')
        np.savez(temporary,identity=identity,phi=phi,accum=accum,live=live,t=t,blocks=blocks,
                 rows=json.dumps(rows),rng=json.dumps(rng.bit_generator.state),elapsed=elapsed_prior+time.time()-start,
                 checks=json.dumps(interp.STATS),monitor=json.dumps(monitor),next_record=next_record,next_log=next_log)
        temporary.replace(checkpoint)
    while t<tmax-1e-10:
        if method=='poisson':
            # Choose the block duration and hold the edge rates fixed for its sampled histories.
            dt,lam,lam_raw,coup,gap,lam_edges=core.choose_block_dt(phi,pots,edges,g,cfg['algorithm'],t,tmax)
        else:dt=min(float(fixed_dt),tmax-t)
        # Apply an absorber half step and add the lost mass to the side-resolved probability
        # ledger.
        phi,live=absorb_half(phi,live,accum,dt,cap,uv,g)
        if method=='poisson':
            # Advance one block with the fixed rates and the selected high-order sampling
            # budget.
            phi,ess,whi,var,pvar=core.propagate_block_v1(phi,g,be,bv,edges,dt,lam,lam_edges,cfg['algorithm'],rng,cfg,None,0,[],[])
            raw=float(var['block_norm_raw'])
            ratio=float(np.max(np.divide(bounds,lam_edges,out=np.zeros_like(bounds),where=lam_edges>0),initial=0.))
            if not math.isfinite(raw) or raw<=0 or not math.isfinite(ess):
                raise FloatingPointError('Non-finite Poisson block diagnostics: '+name)
            if policy=='operator_bound' and (ratio>1.+1e-12 or lam*dt>cfg['algorithm']['mu_target']+1e-12):
                raise RuntimeError('Sampling-rate invariant violated: '+name)
            monitor['blocks_observed']+=1
            monitor['min_ESS']=min(monitor['min_ESS'],float(ess))
            monitor['min_ESS_fraction']=min(monitor['min_ESS_fraction'],float(ess)/400.)
            monitor['min_raw_norm']=min(monitor['min_raw_norm'],raw);monitor['max_raw_norm']=max(monitor['max_raw_norm'],raw)
            monitor['max_raw_norm_deviation']=max(monitor['max_raw_norm_deviation'],abs(raw-1.))
            monitor['raw_norm_spike_blocks']+=int(abs(raw-1.)>.01)
            monitor['lambda_min']=min(monitor['lambda_min'],lam);monitor['lambda_max']=max(monitor['lambda_max'],lam)
            monitor['max_mu']=max(monitor['max_mu'],lam*dt)
            monitor['max_event_amplification']=max(monitor['max_event_amplification'],ratio)
        else:
            if dt not in cached:
                cached[dt]=(np.exp(-1j*g.kx**2*dt/(4*g.mx)),np.einsum('xij,xj,xkj->xik',uv,np.exp(-1j*ev*dt),uv.conj()))
            kin,vprop=cached[dt]
            phi=fft.ifft(fft.fft(phi,axis=-1)*kin,axis=-1)
            phi=np.einsum('xij,jx->ix',vprop,phi)
            phi=fft.ifft(fft.fft(phi,axis=-1)*kin,axis=-1)
            # Retain tiny floating-point norm drift in the live probability.
            q=float((abs(phi)**2).sum()*g.dx);live*=q;phi/=math.sqrt(q)
        # Apply an absorber half step and add the lost mass to the side-resolved probability
        # ledger.
        phi,live=absorb_half(phi,live,accum,dt,cap,uv,g)
        t+=dt;blocks+=1
        if t>=next_record or t>=tmax:
            row=measured(phi,live,accum,uv,g,t);rows.append(row);next_record=t+100
            max_edge=max(max_edge,row['boundary_mass'])
            window=[r for r in rows if r['time']>=t-1000.]
            drift=max(np.ptp([r[k] for r in window]) for k in ['R1','R2','T1','T2'])
            if (t>=tmin and row['interaction_mass']<tol and drift<tail_tol) or live<tol*.2:
                status='separated';break
        if t>=next_log:
            next_log=t+2000.
            # Persist the live state and random stream so an interrupted momentum point can be
            # resumed.
            save_checkpoint()
            print('PROGRESS',name,round(t,1),round(elapsed_prior+time.time()-start,1),flush=True)
    # Persist the live state and random stream so an interrupted momentum point can be resumed.
    save_checkpoint()
    final=dict(case=name,model=model,p0=float(p),method=method,nhi=400 if method=='poisson' else 0,seed=seed,
        initial_basis='adiabatic',sigma=1.,x0=cfg['initial_state']['x0'],nx=g.x.size,dt=fixed_dt,
        **rows[-1],tail_channel_change=float(drift),status=status,tolerance=tol,tail_tolerance=tail_tol,blocks=blocks,elapsed_sec=elapsed_prior+time.time()-start,
        cap_on=case.get('cap_on',[-20.,24.]),eta=case.get('eta',.04),max_boundary_mass=max_edge,
        path_acceleration='checked_time_interpolation' if case.get('accelerate',True) else 'direct',
        sampling_acceleration=('stream_identical_buffered_PCG64' if case.get('accelerate',True) and interp.USE_BUFFERED_SAMPLING
                               else 'original_order_uniform_draws') if method=='poisson' else 'not_applicable_exact',
        acceleration_checks=dict(interp.STATS),checks_since_time=checks_since_time)
    final['sampling_rate_policy']=policy if method=='poisson' else 'not_applicable_exact'
    final['algorithm_parameters']={k:cfg['algorithm'][k] for k in ['dt_min','dt_max','mu_target','ntraj_hi']}
    final['accuracy_profile']=case.get('accuracy_profile','original_bounded_timing') if method=='poisson' else 'deterministic_reference'
    final['edge_operator_bounds']=bounds.tolist()
    final['numerical_diagnostics']=monitor if method=='poisson' else None
    final_path.write_text(json.dumps(final,indent=2))
    with (folder/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('DONE',json.dumps(final),flush=True)
    return final

# Run one scattering point with standard output redirected to its own log.
# case — Scattering options of the point to evaluate.
def quiet_case(case):
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'logs').mkdir(exist_ok=True)
    default_name=('bounded_' if case['method']=='poisson' and case.get('rate_policy','operator_bound')=='operator_bound' else '')+f"{case['model']}_p{case['p']:02d}_{case['method']}"
    log=OUT/'logs'/(case.get('name',default_name)+'.log')
    with log.open('w',buffering=1) as f,contextlib.redirect_stdout(f):return run_case(case)

# Run the documented command-line workflow when this file is executed directly.
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['exact','poisson','smoke']);ap.add_argument('--workers',type=int,default=6)
    ap.add_argument('--p-list',type=str,default=None);ap.add_argument('--models',nargs='+',default=['tully1','tully2','tully3'])
    ap.add_argument('--tmax',type=float,default=800000.);ap.add_argument('--force',action='store_true')
    ap.add_argument('--interaction-tolerance',type=float,default=1e-3);ap.add_argument('--tail-tolerance',type=float,default=1e-3)
    ap.add_argument('--direct-paths',action='store_true',help='Disable event-time interpolation; evaluate every sampled path directly.')
    ap.add_argument('--rate-policy',choices=['operator_bound','legacy_density'],default='operator_bound')
    ap.add_argument('--schedule',choices=['longest','input'],default='longest');a=ap.parse_args()
    if a.mode=='smoke':
        cases=[dict(model=m,p=20,method=method,name=f'pilot_{m}_{method}') for m in ['tully1','tully2','tully3'] for method in ['exact','poisson']]
    else:
        cases=[dict(model=m,p=int(p),method=a.mode,tmax=a.tmax,force=a.force,resume=not a.force,
                    interaction_tolerance=a.interaction_tolerance,tail_tolerance=a.tail_tolerance,
                    accelerate=not a.direct_paths,rate_policy=a.rate_policy,
                    **(production_poisson_options(m,int(p)) if a.mode=='poisson' and a.rate_policy=='operator_bound' else {}))
               for m in a.models for p in (map(int,a.p_list.split(',')) if a.p_list else reversed(MODEL_MOMENTA[m]))]
    if a.schedule=='longest' and a.mode=='poisson':
        # Estimate the unfinished cost of a scan point to prioritize long jobs.
        # c — Configuration dictionary of one queued scattering point.
        def remaining_cost(c):
            name=f"{c['model']}_p{c['p']:02d}"
            prefix='bounded_' if c['rate_policy']=='operator_bound' else ''
            actual_name=c.get('name',prefix+name+'_poisson')
            final=OUT/'runs'/(actual_name+'.json')
            if final.exists() and json.loads(final.read_text())['status']=='separated' and not c.get('force',False):return -1.
            exact=OUT/'runs'/('long_'+name+'_exact.json')
            if not exact.exists():exact=OUT/'runs'/(name+'_exact.json')
            expected=json.loads(exact.read_text())['time'] if exact.exists() else 20000.
            ck=ROOT/'checkpoints'/(actual_name+'.npz');elapsed=0.
            if ck.exists() and c.get('resume',True):
                with np.load(ck,allow_pickle=False) as saved:elapsed=float(saved['t'])
            step=c.get('algorithm_overrides',{}).get('dt_max',.75 if c['model']=='tully3' else 4.)
            factor=1. if c['model']=='tully3' else 1.5
            return factor*max(1000.,expected-elapsed)/step
        cases.sort(key=remaining_cost,reverse=True)
    from concurrent.futures import ProcessPoolExecutor,as_completed
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures={pool.submit(quiet_case,c):c for c in cases}
        for i,future in enumerate(as_completed(futures),1):
            result=future.result();print('FINISHED',i,'/',len(cases),result['case'],round(result['elapsed_sec'],1),flush=True)
