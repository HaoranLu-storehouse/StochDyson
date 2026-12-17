# Checkpointed production driver for Figure S2
#
# Read the dense YAML, advance both states through one requested segment, and save the
# wavefunctions, random state, and observables for continuation.

from __future__ import annotations
import argparse, csv, json, math, time
from pathlib import Path
import numpy as np, yaml
from activeL_edge_sampling import DenseCoupling
from dense_poisson_si import DenseSISettings, DensePoissonSimulator, StructuredDenseHamiltonian, StructuredChebyshevPropagator, _norm, phase_aligned_error
from newns_anderson_linear import FS_TO_AU, model_from_config, state_observables


# Convert the random-generator state to values that can be written as JSON.
# state — Dictionary representing a NumPy bit generator's state.
def _jsonable_state(state):
    # NumPy PCG64 state is JSON-serializable after converting numpy integers.
    # Recursively convert values in the random-generator state into JSON-compatible values.
    # x — Value from the bit-generator state to convert recursively.
    def cv(x):
        if isinstance(x, dict): return {k:cv(v) for k,v in x.items()}
        if isinstance(x, (list,tuple)): return [cv(v) for v in x]
        if isinstance(x, np.integer): return int(x)
        if isinstance(x, np.floating): return float(x)
        return x
    return cv(state)


# Parse the command-line options and dispatch the requested calculation or output operation.
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--config',type=Path,required=True)
    ap.add_argument('--outdir',type=Path,required=True)
    ap.add_argument('--segment-fs',type=float,default=10.0)
    args=ap.parse_args()
    # Read the input settings as data before creating the model or launching the run.
    cfg=yaml.safe_load(args.config.read_text(encoding='utf-8'))
    # Construct the Hamiltonian from the case input before starting the numerical loop.
    model=model_from_config(cfg); ds=DenseSISettings(**cfg.get('dense_si',{}))
    dc=cfg.get('dense_coupling',{}); dense=DenseCoupling(gamma_au=float(dc.get('gamma_au',0.002)),sigma_ev=float(dc.get('sigma_ev',0.5)))
    sim=DensePoissonSimulator(model,dense,ds)
    op=StructuredDenseHamiltonian(model,dense); refprop=StructuredChebyshevPropagator(op,tol=ds.exact_tol)
    out=args.outdir; out.mkdir(parents=True,exist_ok=True)
    npzp=out/'checkpoint.npz'; metap=out/'checkpoint.json'; csvp=out/'dense_si_timeseries.csv'
    dt=ds.block_fs*FS_TO_AU; output_every=max(1,int(round(ds.output_fs/ds.block_fs)))
    # Convert the requested segment and total simulated time to an integer number of fixed-size
    # blocks.
    total_blocks=int(round(ds.tmax_fs/ds.block_fs)); seg_blocks=max(1,int(round(args.segment_fs/ds.block_fs)))
    if npzp.exists() and metap.exists():
        d=np.load(npzp); psi=d['psi']; ref=d['ref']
        meta=json.loads(metap.read_text())
        b0=int(meta['block']); sq=float(meta['sq']); nerr=int(meta['nerr']); stoch=float(meta['stoch_cpu']); refcpu=float(meta['ref_cpu']);
        # Restore the random stream along with the checkpointed wavefunctions and error
        # accumulator.
        sim.rng.bit_generator.state=meta['rng_state']; refprop.max_order_seen=int(meta.get('exact_cheb_max_order',0))
        rows=[]
    else:
        psi=model.psi0.copy(); ref=model.psi0.copy(); b0=0; sq=0.0; nerr=0; stoch=0.0; refcpu=0.0
        rows=[]
        pop=state_observables(psi,model)['population_d_exact']; pref=state_observables(ref,model)['population_d_exact']
        rows.append({'time_fs':0.0,'population_d':pop,'population_exact':pref,'lambda_au_inv':0.0,'mu':0.0,'ess_normalized':1.0,'residual_strength_au':sim.res.residual_strength(psi),'mean_poisson_order':0.0,'max_poisson_order':0,'phase_aligned_error':0.0,'cumulative_rms_wavefunction_error':0.0,'norm':_norm(psi)**2,'cpu_elapsed_s':0.0})
    bend=min(total_blocks,b0+seg_blocks)
    last=None; ref_acc=0.0
    for b in range(b0+1,bend+1):
        t=time.perf_counter(); psi,last=sim.block(psi,dt); stoch+=time.perf_counter()-t
        ref_acc += ds.block_fs
        if b%output_every==0 or b==total_blocks:
            tr=time.perf_counter(); ref=refprop.apply(ref,ref_acc*FS_TO_AU); refcpu+=time.perf_counter()-tr; ref_acc=0.0
            pop=state_observables(psi,model)['population_d_exact']; pref=state_observables(ref,model)['population_d_exact']
            err=phase_aligned_error(psi,ref); sq+=err*err; nerr+=1; cr=math.sqrt(sq/nerr)
            rows.append({'time_fs':b*ds.block_fs,'population_d':pop,'population_exact':pref,'lambda_au_inv':last['lambda_au_inv'],'mu':last['mu'],'ess_normalized':last['ess_normalized'],'residual_strength_au':last['residual_strength_au'],'mean_poisson_order':last['mean_poisson_order'],'max_poisson_order':last['max_poisson_order'],'phase_aligned_error':err,'cumulative_rms_wavefunction_error':cr,'norm':_norm(psi)**2,'cpu_elapsed_s':stoch})
    if rows:
        exists=csvp.exists()
        with csvp.open('a',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0].keys()))
            if not exists: w.writeheader()
            w.writerows(rows)
    np.savez_compressed(npzp,psi=psi,ref=ref)
    meta={'block':bend,'sq':sq,'nerr':nerr,'stoch_cpu':stoch,'ref_cpu':refcpu,'rng_state':_jsonable_state(sim.rng.bit_generator.state),'exact_cheb_max_order':refprop.max_order_seen}
    metap.write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print(json.dumps({'block':bend,'total_blocks':total_blocks,'time_fs':bend*ds.block_fs,'stoch_cpu_s':stoch,'population':state_observables(psi,model)['population_d_exact'],'norm':_norm(psi)**2},indent=2),flush=True)
    if bend==total_blocks:
        import pandas as pd
        df=pd.read_csv(csvp)
        summary={
            'N':model.nmetal,'K':model.nbasis,'L':ds.active_L,'dense_gamma_au':dense.gamma_au,'dense_sigma_ev':dense.sigma_ev,
            'formal_dense_edges':model.nmetal*(model.nmetal-1)//2,'N_low_star':sim.first_order_counts()[0],'N_low_dense':sim.first_order_counts()[1],'N_hi':ds.n_hi,'replicas_per_block':ds.replicas_per_block,'high_order_event_star_samples':sim.high_event_counts()[0],'high_order_event_dense_samples':sim.high_event_counts()[1],'time_strata':ds.time_strata,'block_fs':ds.block_fs,'tmax_fs':ds.tmax_fs,
            'lambda_mean_au_inv':float(df.lambda_au_inv.iloc[1:].mean()),'lambda_min_au_inv':float(df.lambda_au_inv.iloc[1:].min()),'lambda_max_au_inv':float(df.lambda_au_inv.iloc[1:].max()),
            'mu_mean':float(df.mu.iloc[1:].mean()),'mu_min_actual':float(df.mu.iloc[1:].min()),'mu_max_actual':float(df.mu.iloc[1:].max()),
            'ess_mean':float(df.ess_normalized.iloc[1:].mean()),'ess_min':float(df.ess_normalized.iloc[1:].min()),'fraction_ess_gt_075':float((df.ess_normalized.iloc[1:]>=.75).mean()),
            'population_rms':float(np.sqrt(np.mean((df.population_d-df.population_exact)**2))),'population_max_abs':float(np.max(np.abs(df.population_d-df.population_exact))),
            'final_cumulative_rms_wavefunction_error':float(df.cumulative_rms_wavefunction_error.iloc[-1]),'max_cumulative_rms_wavefunction_error':float(df.cumulative_rms_wavefunction_error.max()),
            'max_abs_norm_error':float(np.max(np.abs(df['norm']-1.0))),'stochastic_cpu_s':stoch,'reference_cpu_s_excluded':refcpu,'exact_cheb_max_order':refprop.max_order_seen,'csv':str(csvp)}
        (out/'dense_si_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        print(json.dumps(summary,indent=2),flush=True)

# Run the documented command-line workflow when this file is executed directly.
if __name__=='__main__': main()
