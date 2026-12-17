# Dense Hamiltonian visualization
#
# Evaluate the electronic potential at the configured displacement and plot the log magnitude of
# its matrix elements.

from pathlib import Path
import argparse, yaml, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from newns_anderson_linear import model_from_config
from activeL_edge_sampling import DenseCoupling

parser = argparse.ArgumentParser(description="Plot the electronic Hamiltonian used in Figure S2a.")
parser.add_argument("--config",type=Path,required=True)
parser.add_argument("--out",type=Path,required=True)
args = parser.parse_args()
# Read the input settings as data before creating the model or launching the run.
cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
# Construct the Hamiltonian from the case input before starting the numerical loop.
m = model_from_config(cfg)
d = DenseCoupling(gamma_au=float(cfg['dense_coupling']['gamma_au']), sigma_ev=float(cfg['dense_coupling']['sigma_ev']))
N=m.nmetal; q=m.params.x0
vn=0.5*m.params.mass*m.params.omega**2*q*q
H=np.zeros((N+1,N+1),float)
H[0,0]=m.params.epsilon0
H[1:,1:]=np.diag(m.energies+vn)
V=np.real(m.couplings); H[0,1:]=V; H[1:,0]=V
de=m.metal_energy_spacing(); sigma=d.sigma_au; pref=d.gamma_au*de/(2*sigma)
i=np.arange(N); dist=np.abs(i[:,None]-i[None,:])
W=pref*np.exp(-dist*de/sigma); np.fill_diagonal(W,0.0); H[1:,1:]+=W
P=np.log10(np.abs(H)+1e-12)
fig,ax=plt.subplots(figsize=(5.2,4.6))
im=ax.imshow(P, origin='lower', aspect='auto')
ax.set_xlabel('Electronic-state index')
ax.set_ylabel('Electronic-state index')
ax.set_title('Representative dense Newns–Anderson Hamiltonian')
fig.colorbar(im, ax=ax, label=r'$\log_{10}(|H_{ij}|+10^{-12})$ (Hartree)')
fig.tight_layout()
args.out.parent.mkdir(parents=True, exist_ok=True)
# Export the completed figure panel to the selected output directory.
fig.savefig(args.out,dpi=300)
plt.close(fig)
