# Fourier-grid checks for Figure 2
#
# Recompute the spin reference at selected grid sizes, box widths, and time steps and compare
# with the analytical solution.

"""Grid, time-step, and Fourier-box checks for the revised Figure 2 reference."""
from copy import deepcopy
import json

import numpy as np
from simulate import OUT, TIMES, analytic_final, solver, spin

CASES = ((800, 10., .0125), (1600, 10., .0125), (3200, 10., .0125),
         (1600, 10., .00625), (2400, 15., .0125))


# Run the spin reference on a selected Fourier box and time step and compare with the analytical
# solution.
# nx — Number of sampled Fourier nodes in the reference grid.
# L — Positive box half-width in bohr. The domain is the interval from minus L to L.
# dt — Duration of this propagation interval in atomic units.
def check_case(nx, L, dt):
    cfg = deepcopy(spin.config)
    cfg["grid"].update(nx=nx, xmin=-L, xmax=L)
    grid = solver.build_grid(cfg["grid"])
    common = spin.curvature * grid.x**2 / 2
    diagonal = np.stack([common-spin.gap/2, common+spin.gap/2])
    edge = solver.EdgeCoupling(0, 1, np.full(grid.x.shape, spin.coupling), "spin flip")
    full = solver._dense_from_diag_and_edges(diagonal, [edge])
    evals, evecs = solver._precompute_eigh(full)
    # Set the initial electronic channel and normalized nuclear packet from the specified
    # launch.
    psi = solver.initial_wavepacket(grid, cfg["initial_state"], 2)
    width = np.empty(len(TIMES))
    width[0] = solver.compute_observables(psi, grid, cfg)["x_width"]
    for j in range(1, len(TIMES)):
        for _ in range(round(.05/dt)):
            psi = solver.propagate_exact_split(psi, grid, evals, evecs, dt, None)
        width[j] = solver.compute_observables(psi, grid, cfg)["x_width"]
    # Compare states after removing the global phase difference.
    wave_error, _ = solver._wavefunction_distance_and_fidelity(psi, analytic_final(grid.x))
    return dict(nx=nx, domain=[-L, L], dx=grid.dx, dt=dt,
                final_width=float(width[-1]),
                max_width_difference_from_analytic=float(np.max(abs(width-spin.analytic_width(TIMES)))),
                final_aligned_wavefunction_error=wave_error)


# Run the documented command-line workflow when this file is executed directly.
if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    results = [check_case(*case) for case in CASES]
    selected = results[1]
    assert selected["final_aligned_wavefunction_error"] < 2e-7
    assert max(result["max_width_difference_from_analytic"] for result in results) < 1e-7
    for test in results[2:]:
        assert abs(selected["final_width"]-test["final_width"]) < 2e-8
        assert test["final_aligned_wavefunction_error"] < 2e-7
    (OUT/"Fig2_reference_checks.json").write_text(json.dumps(results, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(results, indent=2))

