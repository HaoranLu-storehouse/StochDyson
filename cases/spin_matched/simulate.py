# Matched two-state estimator comparison for Figure S3 simulation
#
# Load the versioned input under inputs, compute the case observables, and write numerical
# results under work.

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

CASE = Path(__file__).resolve().parent
# Load the production parameters, time grid, and budgets from the case input.
INPUT = json.loads((CASE / "inputs/production.json").read_text(encoding="utf-8"))
omega, kappa, rate = (INPUT[k] for k in ("spin_half_gap", "spin_flip_coupling", "poisson_rate"))
h, tmax, replicates = (INPUT[k] for k in ("block_duration", "final_time", "replicas"))
blocks = round(tmax / h)
mu = rate * h
Omega = math.hypot(omega, kappa)
H = np.array([[-omega, kappa], [kappa, omega]], dtype=float)
identity = np.eye(2, dtype=complex)
g = np.array([1, 0], dtype=complex)

# Return the closed-form propagator of the full two-state spin Hamiltonian.
# t — Propagation time or interval in atomic units for this evaluation.
def unitary(t):
    return math.cos(Omega * t) * identity - 1j * math.sin(Omega * t) / Omega * H

# Return the diagonal reference phase factors over the requested interval.
# t — Propagation time or interval in atomic units for this evaluation.
def reference(t):
    return np.diag([np.exp(1j * omega * t), np.exp(-1j * omega * t)])

# Compute the exact high-order residual after subtracting the reference and one-event terms.
# t — Propagation time or interval in atomic units for this evaluation.
def remainder(t):
    first = -1j * kappa * math.sin(omega * t) / omega
    return unitary(t) - reference(t) - np.array([[0, first], [first, 0]])

# Build the stabilized conditional event-count distribution for the matched spin experiment.
# mu — Dimensionless Poisson intensity equal to the total rate times the block duration.
def event_count_cdf(mu):
    terms = [1.0]
    for j in range(3, 40):
        terms.append(terms[-1] * mu / j)
        if terms[-1] < 1e-18:
            break
    cdf = np.cumsum(terms) / sum(terms)
    cdf[-1] = 1.0
    return cdf

# Calculate the two nonzero amplitudes for an ordered spin-flip history using its analytic
# phase.
# j — Dyson order, equal to the number of spin flips.
# times — Ordered positions of the selected interaction times within the block.
def path_amplitudes(j, times):
    signs = np.where(np.arange(j) % 2 == 0, 1, -1)
    phase = omega * ((-1)**j * h + 2 * (times @ signs))
    return (-1j * kappa / rate)**j * np.exp(1j * phase), (-1j * kappa / rate)**j * np.exp(-1j * phase)

# Check the compact spin path formula against explicit products of propagators and couplings.
def verify_phase_formula():
    for j in range(2, 7):
        times = np.linspace(h / 9, 7 * h / 9, j)
        jump = -1j * kappa / rate * np.array([[0, 1], [1, 0]])
        path = identity.copy()
        previous = 0
        for t in times:
            path = jump @ reference(t - previous) @ path
            previous = t
        path = reference(h - previous) @ path
        a0, a1 = path_amplitudes(j, times)
        indices = (j % 2, 1 - j % 2)
        assert np.allclose(path[indices, (0, 1)], [a0, a1], atol=1e-14)

# Run independent matched-spin replicas and estimate the terminal mean-square error.
# nhi — Number of higher-order histories drawn per block in each replica.
# normalize — Whether to normalize each block output before continuing the trajectory.
def run_hybrid(nhi, normalize):
    # Initialize the reproducible random stream from the case or worker seed.
    rng = np.random.default_rng(INPUT["seed_offset"] + nhi)
    state = np.broadcast_to(g, (replicates, 2)).copy()
    cdf = event_count_cdf(mu)
    # Two-node Gauss–Legendre quadrature, as in the grid propagator.
    offdiag = -1j * kappa * h * math.cos(omega * h / math.sqrt(3))
    block_deterministic = reference(h) + np.array([[0, offdiag], [offdiag, 0]])
    weight = math.expm1(mu) - mu
    for _ in range(blocks):
        orders = np.searchsorted(cdf, rng.random((replicates, nhi)), side="left") + 2
        hi = np.zeros((replicates, 2, 2), dtype=complex)
        for order in np.unique(orders):
            reps, _ = np.nonzero(orders == order)
            times = np.sort(rng.uniform(0, h, size=(reps.size, order)), axis=1)
            a0, a1 = path_amplitudes(order, times)
            parity = order % 2
            for initial_index, amp in enumerate((a0, a1)):
                amp_sum = (np.bincount(reps, weights=amp.real, minlength=replicates)
                           + 1j * np.bincount(reps, weights=amp.imag, minlength=replicates))
                hi[:, (initial_index + parity) % 2, initial_index] += amp_sum
        u = block_deterministic[None, :, :] + (weight / nhi) * hi
        state = np.einsum("bij,bj->bi", u, state)
        if normalize:
            state /= np.linalg.norm(state, axis=1)[:, None]
    err2 = np.sum(np.abs(state - (unitary(tmax) @ g))**2, axis=1)
    mse = float(err2.mean())
    # Initialize the reproducible random stream from the case or worker seed.
    rng = np.random.default_rng(10 + nhi)
    boots = rng.choice(err2, size=(10000, len(err2)), replace=True).mean(axis=1)
    return dict(nhi=nhi, total=blocks*nhi, mse=mse, rms=math.sqrt(mse),
                ci95=np.quantile(boots, [.025,.975]).tolist(),
                norm_opt=normalize)

# Compare the deterministic RK4 spin solution with the analytical and archived grid results.
# csv_path — Path to the archived deterministic population series.
# subdiv — Number of RK4 substeps per interval in the archived time grid.
def rk4_match(csv_path, subdiv):
    with open(csv_path, newline="") as stream:
        rows = list(csv.DictReader(stream))
    times = np.array([float(row["time"]) for row in rows])
    archived = np.array([float(row["pop2"]) for row in rows])
    target = np.array([unitary(t) @ g for t in times])
    rk = g.copy()
    result = []
    previous = 0
    for t in times:
        z = -1j * H * ((t - previous) / subdiv)
        p = identity + z + z @ z / 2 + z @ z @ z / 6 + z @ z @ z @ z / 24
        for _ in range(subdiv):
            rk = p @ rk
        result.append(rk.copy())
        previous = t
    result = np.array(result)
    return dict(tmax=times[-1], hmax=float(np.diff(times, prepend=0).max() / subdiv),
                max_spin_rk=float(np.linalg.norm(result - target, axis=1).max()),
                max_pop_ref=float(np.max(abs(abs(target[:,1])**2 - archived))),
                max_pop_rk=float(np.max(abs(abs(result[:,1])**2 - archived))))

# Extract the cited baseline data from the specified rendered source figure.
# png — Raster of the cited literature figure with the expected page size.
def digitize_optimal(png):
    im = np.asarray(Image.open(png).convert("RGB"), dtype=int)
    height, width = im.shape[:2]
    x_centers = [441,560,678,796,914]
    baseline_y = 1100.5
    px_decade = (1359 - 1036) / 5
    assert (width, height) == (1998, 2585), (width, height)
    results = []
    for j,x in enumerate(x_centers, start=2):
        expected_y = round(baseline_y - px_decade * math.log10(math.expm1(5) / 10**j))
        y0, x0 = expected_y - 24, x - 8
        crop = im[y0:expected_y+24, x0:x+9]
        r,g,b = np.moveaxis(crop, -1, 0)
        yy,xx = np.nonzero((g-r > 65) & (g-b > 15) & (g > 95) & (b > 50))
        assert len(yy)>18, (j,len(yy))
        y = float(np.mean(yy) + y0)
        results.append(dict(n=10**j, digitized_mse=10**((baseline_y-y)/px_decade),
                            eqs35_mse=math.expm1(5)/10**j, pixel_y=y))
    return results


# Parse the command-line options and execute the calculation or data operation described in the
# module header.
def main():
    parser=argparse.ArgumentParser(description="Matched spin benchmark against the JPCL all-order estimator.")
    parser.add_argument("--source-figure", type=Path, help="Optional locally rendered JPCL SI page at 235 dpi")
    parser.add_argument("--smoke", action="store_true")
    args=parser.parse_args()
    if args.smoke:
        verify_phase_formula()
        result=run_hybrid(1,True)
        assert np.isfinite(result["mse"])
        print("Matched spin sample and event-phase identity passed")
        return
    archive=CASE.parent/"spin/inputs/archived_exact_observables.csv"
    digitized=(
        digitize_optimal(args.source_figure)
        if args.source_figure else json.loads(
            (CASE/"inputs/jpcl_fig_s1_digitized.json").read_text(encoding="utf-8")
        )
    )
    out=CASE/"work/spin_check.json"
    out.parent.mkdir(exist_ok=True)
    verify_phase_formula()
    baseline_coeff = math.expm1(2*kappa*tmax)
    records = [run_hybrid(n, True) for n in INPUT['paths_per_block']]
    unscaled = run_hybrid(400, False)
    for a in records + [unscaled]:
        a["all_n_equivalent"] = baseline_coeff/a["mse"]
        a["ratio"] = a["all_n_equivalent"]/a["total"]
    ratios = []
    for lam in (kappa, rate):
        mu_check, nu = lam*h, kappa*kappa*h/lam
        hi_m2 = (math.expm1(mu_check) - mu_check) * (math.expm1(nu) - nu)
        r2 = np.linalg.norm(remainder(h) @ g)**2
        hi_variance = hi_m2-r2
        all_variance = math.expm1(mu_check + nu)
        ratios.append(dict(lam=lam, conditional_variance=hi_variance, all_variance=all_variance,
                           ratio=all_variance/hi_variance))
    check = {
        "figure_s1": digitized,
        "jpcl_coefficient": baseline_coeff,
        "dt": h, "t": tmax, "lambda": rate, "mu": mu, "replicates": replicates, "blocks": blocks,
        "hybrid": records, "hybrid_without_normalization": unscaled,
        "four_order_threshold_mse_at_400": baseline_coeff/(10000*blocks*400),
        "single_block": ratios, "rk4": [rk4_match(archive, s) for s in (1,10)]
    }
    print(json.dumps(check, indent=2))
    out.write_text(json.dumps(check, indent=2), encoding="utf-8")
    


# Run the documented command-line workflow when this file is executed directly.
if __name__=="__main__":
    main()
