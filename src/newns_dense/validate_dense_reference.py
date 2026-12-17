# Independent small-system reference validation
#
# Compare the structured Chebyshev action with the sparse matrix exponential for a reduced dense
# Hamiltonian.

from __future__ import annotations
import argparse, json, math
from pathlib import Path
import numpy as np, yaml
from scipy import sparse
from scipy.sparse.linalg import expm_multiply

from activeL_edge_sampling import DenseCoupling
from dense_poisson_si import (
    StructuredDenseHamiltonian,
    StructuredChebyshevPropagator,
    _norm,
    phase_aligned_error,
)
from newns_anderson_linear import FS_TO_AU, model_from_config


# Parse the command-line options and execute the calculation or data operation described in the
# module header.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--N", type=int, default=24)
    ap.add_argument("--K", type=int, default=64)
    ap.add_argument("--time-fs", type=float, default=5.0)
    args = ap.parse_args()

    # Read the input settings as data before creating the model or launching the run.
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    cfg["model"]["nmetal"] = args.N
    cfg["model"]["nbasis"] = args.K
    # Construct the Hamiltonian from the case input before starting the numerical loop.
    model = model_from_config(cfg)
    dc = cfg["dense_coupling"]
    dense = DenseCoupling(gamma_au=float(dc["gamma_au"]), sigma_ev=float(dc["sigma_ev"]))

    N, K = model.nmetal, model.nbasis
    de = model.metal_energy_spacing()
    sig = dense.sigma_au
    pref = dense.gamma_au * de / (2.0 * sig)

    H = model.build_full_hamiltonian().tolil(copy=True)
    I = sparse.identity(K, dtype=np.complex128, format="csr")
    for a in range(N):
        for b in range(a + 1, N):
            h = pref * math.exp(-abs(a - b) * de / sig)
            if h != 0.0:
                ra = slice((a + 1) * K, (a + 2) * K)
                rb = slice((b + 1) * K, (b + 2) * K)
                H[ra, rb] = h * I
                H[rb, ra] = h * I
    H = H.tocsr()

    t = args.time_fs * FS_TO_AU
    ref_exp = expm_multiply((-1j * t) * H, model.psi0.reshape(-1)).reshape(model.psi0.shape)
    op = StructuredDenseHamiltonian(model, dense)
    prop = StructuredChebyshevPropagator(op, tol=2e-12)
    ref_cheb = prop.apply(model.psi0, t)

    res = {
        "N": N,
        "K": K,
        "time_fs": args.time_fs,
        "phase_aligned_wavefunction_error": phase_aligned_error(ref_cheb, ref_exp),
        "absolute_l2_error": _norm(ref_cheb - ref_exp),
        "norm_expm": _norm(ref_exp) ** 2,
        "norm_structured_cheb": _norm(ref_cheb) ** 2,
        "cheb_max_order": prop.max_order_seen,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


# Run the documented command-line workflow when this file is executed directly.
if __name__ == "__main__":
    main()
