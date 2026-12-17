# One timing point for the dense model
#
# Override the metal-grid size from the command line, choose sample counts proportional to it,
# and record elapsed propagation time.

from __future__ import annotations
import argparse, json, math, time
from pathlib import Path
import yaml
from activeL_edge_sampling import DenseCoupling
from dense_poisson_si import DenseSISettings, DensePoissonSimulator
from newns_anderson_linear import FS_TO_AU, model_from_config

ap=argparse.ArgumentParser(); ap.add_argument('--config',type=Path,required=True); ap.add_argument('--N',type=int,required=True); ap.add_argument('--tmax-fs',type=float,default=2.0); ap.add_argument('--rep',type=int,default=0); ap.add_argument('--out',type=Path,required=True)
# Read the input settings as data before creating the model or launching the run.
a=ap.parse_args(); cfg=yaml.safe_load(a.config.read_text(encoding='utf-8')); cfg['model']['nmetal']=a.N
# O(N) budgets for both star and dense residual edge classes.
ds_cfg=cfg['dense_si']; ds_cfg['tmax_fs']=a.tmax_fs; ds_cfg['output_fs']=a.tmax_fs; ds_cfg['seed']=int(ds_cfg.get('seed',20260815))+10007*a.rep+a.N
# Choose budgets proportional to the number of metal states for the timing comparisons.
ds_cfg['star_first_order_samples']=0; ds_cfg['dense_first_order_samples']=0; ds_cfg['star_first_order_samples_per_state']=1.0; ds_cfg['dense_first_order_samples_per_state']=1.0
ds_cfg['star_high_event_samples']=0; ds_cfg['dense_high_event_samples']=0; ds_cfg['star_high_event_samples_per_state']=1.0; ds_cfg['dense_high_event_samples_per_state']=1.0
# Construct the Hamiltonian from the case input before starting the numerical loop.
model=model_from_config(cfg); ds=DenseSISettings(**ds_cfg); dc=cfg['dense_coupling']; dense=DenseCoupling(gamma_au=float(dc['gamma_au']),sigma_ev=float(dc['sigma_ev'])); sim=DensePoissonSimulator(model,dense,ds)
psi=model.psi0.copy(); dt=ds.block_fs*FS_TO_AU; nb=int(round(a.tmax_fs/ds.block_fs)); t0=time.perf_counter()
# Time only the block propagation after the model and sampler have been built.
for _ in range(nb): psi,_=sim.block(psi,dt)
el=time.perf_counter()-t0
r={'N':a.N,'L':ds.active_L,'K':model.nbasis,'formal_dense_edges':a.N*(a.N-1)//2,'N_low_star':sim.first_order_counts()[0],'N_low_dense':sim.first_order_counts()[1],'N_hi':ds.n_hi,'high_event_star_samples':sim.high_event_counts()[0],'high_event_dense_samples':sim.high_event_counts()[1],'tmax_fs':a.tmax_fs,'blocks':nb,'runtime_s':el,'rep':a.rep}
a.out.parent.mkdir(parents=True,exist_ok=True); a.out.write_text(json.dumps(r,indent=2),encoding='utf-8'); print(json.dumps(r,indent=2))
