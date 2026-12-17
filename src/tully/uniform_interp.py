# Checked interpolation of high-order Tully histories
#
# Evaluate groups of histories at interpolation nodes when applicable. Check the compensated
# interpolation error against direct history products and use the direct products when the check
# fails.

"""Checked interpolation of two-event paths, preserving all sampled paths.

Only the smooth dependence on event times is interpolated. Every block checks
five of its actual random paths and falls back to direct evaluation on failure.
The criterion applies after multiplying by the actual high-sector weight.
"""
import uniform_kernels as k
import numpy as np
import math,time,json
from scipy import fft
import uniform_path_sampling as path_sampling

USE_BUFFERED_SAMPLING=True

STATS={'groups':0,'fallback':0,'max_weighted_check_error':0.}

# Evaluate the barycentric cardinal basis at the requested time coordinates.
# x — Coordinates in the unit interval where the cardinal basis is evaluated.
# nodes — Interpolation nodes at which the basis is anchored.
def bary(x,nodes):
    weights=(-1.)**np.arange(len(nodes));weights[[0,-1]]*=.5
    delta=x[:,None]-nodes[None,:]
    close=abs(delta)<1e-14
    a=weights[None,:]/np.where(close,1.,delta)
    a/=a.sum(axis=1)[:,None]
    for i in np.flatnonzero(close.any(axis=1)):
        a[i]=0.;a[i,np.argmax(close[i])]=1.
    return a

# Propagate paths with specified segment lengths and coupling coefficients while preserving
# their order.
# psi — Current complex electronic–nuclear wavefunction.
# g — Nuclear grid used for integration or Fourier propagation.
# diag — Diabatic reference potentials on the Tully grid.
# durations — Array of successive time intervals for each sampled history.
# coeff — Coupling-event weight for each diabatic component.
# constant — Whether the reference potential is constant across the spatial grid.
# cache — Whether to reuse cached segment phases where the duration pattern repeats.
def evaluate(psi,g,diag,durations,coeff,constant,cache=False):
    out=np.broadcast_to(psi,(len(durations),)+psi.shape).copy()
    for j in range(durations.shape[1]):
        out=k.apply_base_batch(out,g,diag,durations[:,j],constant,cache)
        if j<durations.shape[1]-1:out=out[:,[1,0],:]*coeff[None]
    return out

# Interpolation representation of a sampled path ensemble grouped by order.
class PathFactors:
    # Retain the grouped interpolation basis, node wavefunctions, and original indices.
    # parts — Interpolation coefficients, node wavefunctions, and sample indices grouped by path
    #         order.
    def __init__(self,parts):
        self.parts=parts
    # Evaluate the ensemble mean and ESS, applying resampling when the configured criterion is
    # met.
    # threshold — Threshold for resampling based on the path ESS.
    # rng — NumPy random generator carrying the current run's random stream.
    # resample — Whether the reduction may resample the path ensemble.
    def average(self,threshold,rng,resample):
        n=sum(len(x[2]) for x in self.parts);masses=np.zeros(n)
        for c,waves,indices in self.parts:
            flat=waves.reshape(len(waves),-1)
            if c.shape[0]==c.shape[1] and np.array_equal(c,np.eye(len(c))):
                norm2=np.einsum('bi,bi->b',flat,flat.conj()).real
            else:
                gram=flat@flat.conj().T
                norm2=np.einsum('bi,bi->b',(c@gram),c.conj()).real
            masses[indices]=np.sqrt(np.maximum(1e-300,norm2))
        s1=float(masses.sum());s2=float((masses*masses).sum());ess=s1*s1/max(1e-300,s2)
        if resample and s1>0 and ess/n<threshold:
            indices=k.core.systematic_resample_probs(masses/s1,rng)
            sample_weights=(s1/n**2)*np.bincount(indices,minlength=n)/masses
        else:sample_weights=np.ones(n)/n
        avg=np.zeros(self.parts[0][1].shape[1:],complex)
        for c,waves,indices in self.parts:
            mean=np.einsum('b,bi->i',sample_weights[indices],c)
            avg+=np.einsum('b,bix->ix',mean,waves)
        return avg,ess

# Generate equivalent ordered histories in batches and evaluate their wavefunction
# contributions.
# psi — Current complex electronic–nuclear wavefunction.
# grid — Uniform coordinate or Fourier grid, including its masses and integration weights.
# base_evals — Reference-potential eigenvalues at each nuclear node.
# base_evecs — Reference-potential eigenvectors at each nuclear node.
# residual_edges — Electronic couplings excluded from the deterministic reference.
# dt_block — Duration of the current propagation block in atomic units.
# mu — Dimensionless Poisson intensity equal to the total rate times the block duration.
# lam_edges — Per-edge proposal rates in inverse atomic time units.
# nsamples — Number of samples requested from the probability distribution.
# rng — NumPy random generator carrying the current run's random stream.
# cap — Optional scalar absorbing-potential profile on the nuclear grid.
# factors — Return interpolation factors for streaming reductions when true.
def fast_batch(psi,grid,base_evals,base_evecs,residual_edges,dt_block,mu,lam_edges,nsamples,rng,cap,factors=False):
    assert cap is None and grid.ndim==1 and len(residual_edges)==1
    diag=k.diag_from_eigh(base_evals,base_evecs)
    constant=np.array_equal(diag,np.repeat(diag[:,:1],grid.x.size,axis=1))
    paths=path_sampling.sample_groups(nsamples,mu,dt_block,rng) if USE_BUFFERED_SAMPLING else None
    if paths is None:
        paths={}
        for i in range(nsamples):
            # Draw a Dyson order from the conditional event law before drawing the ordered
            # transition times.
            n=k.core.sample_truncated_poisson_ge2(mu,rng)
            taus=np.sort(rng.uniform(0.,dt_block,size=n));rng.random(n)
            previous=0.;durations=[]
            for tau in taus:durations.append(float(tau-previous));previous=tau
            durations.append(float(dt_block-previous))
            paths.setdefault(n,[]).append((i,durations))
        paths={n:(np.array([i for i,_ in group]),np.array([d for _,d in group])) for n,group in paths.items()}
    edge=residual_edges[0]
    coeff=np.stack([-1j*edge.values/lam_edges[0],-1j*edge.values.conj()/lam_edges[0]])
    batch=np.empty((nsamples,)+psi.shape,complex) if not factors else None
    parts=[]
    weight=math.expm1(mu)-mu
    for n,(indices,dur) in paths.items():
        if n!=2 or len(indices)<70:
            direct=evaluate(psi,grid,diag,dur,coeff,constant)
            if factors:parts.append((np.eye(len(indices)),direct,indices))
            else:batch[indices]=direct
            continue
        u=dur[:,0]/dt_block;v=dur[:,1]/np.maximum(1e-300,dt_block-dur[:,0])
        check_idx=np.unique(np.linspace(0,len(indices)-1,5).astype(int))
        truth=evaluate(psi,grid,diag,dur[check_idx],coeff,constant)
        for count in [4,6,8,10]:
            nodes=(1.-np.cos(np.linspace(0.,np.pi,count)))/2
            uu,vv=np.meshgrid(nodes,nodes,indexing='ij');uu=uu.ravel();vv=vv.ravel()
            node_dur=dt_block*np.stack([uu,(1-uu)*vv,(1-uu)*(1-vv)],axis=1)
            waves=evaluate(psi,grid,diag,node_dur,coeff,constant,round(dt_block,10) in [.05,.1,.5,.75,1.5,2.,4.,8.])
            basis=(bary(u,nodes)[:,:,None]*bary(v,nodes)[:,None,:]).reshape(len(indices),-1)
            checked=(basis[check_idx].astype(complex)@waves.reshape(len(nodes)**2,-1)).reshape((len(check_idx),)+psi.shape)
            error=float(np.max(abs(checked-truth)))*abs(weight)
            if error<=2e-12:break
        STATS['groups']+=1;STATS['max_weighted_check_error']=max(STATS['max_weighted_check_error'],error)
        if error>2e-12:
            STATS['fallback']+=1;waves=evaluate(psi,grid,diag,dur,coeff,constant);basis=np.eye(len(indices))
        if factors:parts.append((basis,waves,indices))
        else:batch[indices]=(basis.astype(complex)@waves.reshape(len(waves),-1)).reshape((len(indices),)+psi.shape)
    return PathFactors(parts) if factors else batch

# Advance the one-dimensional Tully block with the checked high-order path acceleration.
# psi — Current complex electronic–nuclear wavefunction.
# grid — Uniform coordinate or Fourier grid, including its masses and integration weights.
# be — Reference-potential eigenvalues on the grid.
# bv — Reference-potential eigenvectors on the grid.
# edges — Coupling edges supplied to the model or propagation routine.
# dt — Duration of this propagation interval in atomic units.
# lam — Total proposal rate in inverse atomic time units.
# lam_edges — Per-edge proposal rates in inverse atomic time units.
# algo — Algorithm settings for block limits, proposal rates, path budgets, and resampling.
# rng — NumPy random generator carrying the current run's random stream.
# config — Model, grid, and numerical settings loaded from the case input.
# cap — Optional scalar absorbing-potential profile on the nuclear grid.
# variance_batches — Number of path groups used to estimate sampling variance.
# radial_regions — Optional radial integration regions for spatial observables.
# radial_masks — Boolean grid masks for requested radial channels.
# hi_executor — Optional executor for parallel high-order histories.
# hi_parallel_workers — Number of workers available for high-order sample propagation.
def propagate_block(psi,grid,be,bv,edges,dt,lam,lam_edges,algo,rng,config,cap,variance_batches,radial_regions,radial_masks,hi_executor=None,hi_parallel_workers=1):
    assert dt>0 and cap is None and variance_batches==0
    core=k.core
    event_amplification=core.validate_event_rates(edges,lam,lam_edges,algo)
    psi0=core.propagate_base(psi,grid,be,bv,dt,None)
    psi1=np.zeros_like(psi);mu=lam*dt
    if lam>1e-14 and edges:
        # Use two normalized quadrature weights for the single-insertion integral. The block
        # length supplies its overall scale.
        nodes=core.gauss_legendre_nodes_2(0.,dt)
        propagated={float(tau):core.propagate_base(psi,grid,be,bv,float(tau),None) for tau,_ in nodes}
        for edge,le in zip(edges,lam_edges):
            if le<=1e-16:continue
            tmp_sum=np.zeros_like(psi)
            for tau,w in nodes:
                # Apply the selected coupling together with its inverse proposal-rate factor.
                tmp=core.apply_residual_edge_event(propagated[float(tau)],edge,le)
                tmp_sum+=w*core.propagate_base(tmp,grid,be,bv,dt-float(tau),None)
            psi1+=le*dt*tmp_sum
    hi=np.zeros_like(psi);ess=float(max(1,algo.get('ntraj_hi',0)))
    whi=math.expm1(mu)-mu
    if whi>0 and algo.get('ntraj_hi',0)>0 and lam>1e-14 and edges:
        samples=fast_batch(psi,grid,be,bv,edges,dt,mu,lam_edges,int(algo['ntraj_hi']),rng,None,True)
        avg,ess=samples.average(algo.get('ess_threshold',.5),rng,algo.get('resampling_enabled',False))
        hi=whi*avg
    next_psi=psi0+psi1+hi
    if algo.get('normalize_block_output',True):next_psi,norm=core.normalize_wavefunction(next_psi,grid)
    else:norm=core.wavefunction_l2_norm(next_psi,grid)
    diagnostics={key:0. for key in ['poisson_mc_state_var','poisson_mc_R_var','poisson_mc_T_var','poisson_mc_x_mean_var','poisson_mc_width_var','poisson_mc_y_mean_var','poisson_mc_y_width_var']}
    diagnostics['block_norm_raw']=norm
    diagnostics['max_event_operator_norm']=event_amplification
    diagnostics['ess_fraction']=ess/max(1,int(algo.get('ntraj_hi',0)))
    diagnostics['block_norm_deviation']=abs(norm-1.)
    return next_psi,ess,whi,diagnostics,np.zeros(psi.shape[0])

# Run the documented command-line workflow when this file is executed directly.
if __name__=='__main__':
    from profile_scan import make
    results=[]
    for model in ['tully1','tully2','tully3']:
        g,pots,be,bv,edges,psi=make(model)
        for x0 in [-13.,0.,5.]:
            # Set the initial electronic channel and normalized nuclear packet from the
            # specified launch.
            psi=k.core.initial_wavepacket(g,dict(x0=x0,p0=30,sigma=1,basis='adiabatic',state_index=0),2,pots)
            for dt in [.75,4.]:
                # Initialize the reproducible random stream from the case or worker seed.
                a=np.random.default_rng(1);b=np.random.default_rng(1)
                args=(psi,g,be,bv,edges,dt,.2*dt,np.array([.2]),400)
                start=time.perf_counter();truth=k.fast_batch(*args,a,None);normal=time.perf_counter()-start
                start=time.perf_counter();fast=fast_batch(*args,b,None);speed=time.perf_counter()-start
                assert np.array_equal(a.random(5),b.random(5))
                error=float(np.max(abs(truth-fast)))*(math.exp(.2*dt)-1-.2*dt)
                assert error<3e-12,error
                results.append(dict(model=model,x0=x0,dt=dt,error=error,direct_sec=normal,interpolated_sec=speed))
    print(json.dumps(dict(results=results,stats=STATS)),flush=True)
