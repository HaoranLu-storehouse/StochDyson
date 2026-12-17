# Dense electronic potential slice for Figure S2a
#
# At the configured displacement, assemble electronic diagonal energies, molecule–metal
# couplings, and the dense metal–metal kernel before exporting the matrix.

from pathlib import Path
import argparse, csv, yaml, numpy as np
from newns_anderson_linear import model_from_config
from activeL_edge_sampling import DenseCoupling
parser=argparse.ArgumentParser(description="Export the electronic Hamiltonian slice used in Figure S2a.")
parser.add_argument("--config",type=Path,required=True)
parser.add_argument("--out",type=Path,required=True)
args=parser.parse_args()
# Read the input settings as data before creating the model or launching the run.
cfg=yaml.safe_load(args.config.read_text(encoding="utf-8"))

# Construct the Hamiltonian from the case input before starting the numerical loop.
m=model_from_config(cfg); d=DenseCoupling(gamma_au=float(cfg['dense_coupling']['gamma_au']),sigma_ev=float(cfg['dense_coupling']['sigma_ev']))
N=m.nmetal; q=m.params.x0; vn=0.5*m.params.mass*m.params.omega**2*q*q
# Assemble the electronic potential matrix at the fixed nuclear displacement.
H=np.zeros((N+1,N+1),float); H[0,0]=m.params.epsilon0; H[1:,1:]=np.diag(m.energies+vn)
V=np.real(m.couplings); H[0,1:]=V; H[1:,0]=V
de=m.metal_energy_spacing(); pref=d.gamma_au*de/(2*d.sigma_au); idx=np.arange(N); D=np.abs(idx[:,None]-idx[None,:]); W=pref*np.exp(-D*de/d.sigma_au); np.fill_diagonal(W,0.0); H[1:,1:]+=W
# Label the molecular level first, followed by the metal levels in energy order.
labels=['d']+[f'k{i+1}' for i in range(N)]
out=args.out
with out.open('w',newline='',encoding='utf-8') as f:
    w=csv.writer(f); w.writerow(['state']+labels)
    for i,row in enumerate(H): w.writerow([labels[i]]+[f'{float(x):.15g}' for x in row])
print(out)
