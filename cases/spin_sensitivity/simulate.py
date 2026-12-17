# Two-state proposal-rate and block-length sensitivity for Figure S4 simulation
#
# Load the versioned input under inputs, compute the case observables, and write numerical
# results under work.

"""Run two-level sensitivity experiments using the production grid block controller."""
import argparse
import ast
import csv
from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import numpy as np

CASE = Path(__file__).resolve().parent
OUT = CASE / "work"
# Load the production parameters, time grid, and budgets from the case input.
INPUT = json.loads((CASE / "inputs/production.json").read_text(encoding="utf-8"))
CORE = CASE.parents[1] / "src/grid/tully_poisson_v1.py"
SPIN = CASE.parent / "spin/inputs"
PES = SPIN / "spin_two_level_reaction_coordinate.csv"
ARCHIVE = SPIN / "archived_exact_observables.csv"
T = INPUT["final_time"]
REPS = INPUT["replicas"]
SEED = INPUT["random_seed"]
BUDGETS = tuple(INPUT["total_paths"])

controller_functions = [
    "clip", "edge_expectations", "gap_expectation", "residual_operator_bounds",
    "allocate_sampling_rates", "choose_block_dt", "gauss_legendre_nodes_2",
    "truncated_poisson_ge2_cdf",
]
tree = ast.parse(CORE.read_text(encoding="utf-8"))
selected = [n for n in tree.body if isinstance(n, ast.FunctionDef)
            and n.name in controller_functions]
assert len(selected) == len(controller_functions)
future = ast.parse("from __future__ import annotations").body[0]
core = {"math": math, "np": np, "lru_cache": lru_cache}
exec(compile(ast.Module(body=[future, *selected], type_ignores=[]), str(CORE), "exec"), core)

v = np.genfromtxt(PES, delimiter=",", names=True, encoding="utf-8")
OMEGA = float(v["V22"][0] - v["V11"][0]) / 2
G = float(v["V12"][0])
assert np.allclose(v["V22"] - v["V11"], 2 * OMEGA, rtol=0, atol=5e-14)
assert np.all(v["V12"] == G)
H = np.array([[-OMEGA, G], [G, OMEGA]])
FREQUENCY = math.hypot(OMEGA, G)
IDENTITY = np.eye(2, dtype=complex)
FLIP = np.array([[0, 1], [1, 0]])
INITIAL = np.array([1, 0], dtype=complex)

# Resolved block and rate controls, including the derived history statistics for one sensitivity
# setting.
@dataclass(frozen=True)
class Setting:
    # Output label for this edge or integration region.
    name: str
    # Multiplier in the proposal-rate rule.
    scale: float
    # Target dimensionless block intensity.
    target: float
    # Proposed total rate before bound enforcement.
    raw_rate: float
    # Realized total Poisson rate in inverse atomic time units.
    rate: float
    # Realized duration of each block in atomic units.
    h: float
    # Realized dimensionless intensity, equal to rate times block duration.
    mu: float
    # Number of steps up to the comparison time.
    blocks: int
    # Choice of proposal-rate controller.
    policy: str
    # Upper bound requested for the total proposal rate.
    rate_cap: float
    # Upper bound on the time-block length.
    h_max: float
    # Conditional mean event count over retained histories.
    mean_events_per_path: float

# Resolve the block, rate, and conditional event statistics for one sensitivity setting.
# name — Label or configuration parameter identifier.
# scale — Multiplier applied to the coupling strength by the proposal-rate controller.
# target — Target block intensity for the sensitivity setting.
# policy — Proposal-rate controller selected for the parameter sweep.
# rate_cap — Upper limit of the requested proposal rate in the sensitivity setting.
# h_max — Maximum block duration allowed in the sensitivity setting.
def setting(name, scale, target, *, policy="operator_bound", rate_cap=0.4, h_max=0.05):
    # The spin coupling and gap are constant throughout the original spatial grid.
    # Consequently the density-weighted coupling and gap are identical for any input state.
    toy_state = INITIAL[:, None]
    edge = SimpleNamespace(values=np.array([G]))
    grid = SimpleNamespace(measure=1.0)
    pots = SimpleNamespace(min_gap=np.array([2 * FREQUENCY]))
    options = dict(scale=scale, mu_target=target, clip_min=1e-6, clip_max=rate_cap,
                   floor=0.0, dt_min=0.01, dt_max=h_max, gap_refine=False,
                   sampling_rate_policy=policy, rate_bound_safety=1.0)
    h, rate, raw, _, _, _ = core["choose_block_dt"](toy_state, pots, [edge], grid,
                                                   options, 0.0, T)
    blocks = round(T / h)
    assert math.isclose(blocks * h, T, abs_tol=1e-11, rel_tol=0)
    mu = rate * h
    mean_events = mu * math.expm1(mu) / (math.expm1(mu) - mu)
    return Setting(name, scale, target, raw, rate, h, mu, blocks,
                   policy, rate_cap, h_max, mean_events)

# Evaluate the analytical exponential of the full two-state Hamiltonian.
# t — Propagation time or interval in atomic units for this evaluation.
def exact(t):
    return np.cos(FREQUENCY * t) * IDENTITY - 1j * np.sin(FREQUENCY * t) * H / FREQUENCY

# Evaluate the diagonal reference evolution for the two-state model.
# t — Propagation time or interval in atomic units for this evaluation.
def base(t):
    return np.diag(np.exp(1j * np.array([OMEGA, -OMEGA]) * t))

# Apply two-node Gauss–Legendre quadrature to the single-coupling insertion.
# h — Block duration in atomic units, except where explicitly used for an edge matrix element.
def first_order(h):
    nodes = core["gauss_legendre_nodes_2"](0.0, h)
    return -1j * G * h * sum(w * (base(h - tau) @ FLIP @ base(tau)) for tau, w in nodes)

# Evaluate the compact complex entry of a spin history from its order and time on the opposite
# state.
# j — Dyson order, equal to the number of spin flips in this path.
# opposite_duration — Time spent in the opposite spin state along the history.
# h — Block duration in atomic units, except where explicitly used for an edge matrix element.
# rate — Poisson proposal rate in inverse atomic time units.
def path_entry(j, opposite_duration, h, rate):
    # Column 0. Column 1 is its conjugate for even j and its negative
    # conjugate for odd j, due to the common factor (-i)^j.
    return (-1j * G / rate) ** j * np.exp(1j * OMEGA * (h - 2 * opposite_duration))

# Find the stationary point of the projected high-order variance for the specified rate
# interval.
# h — Block duration in atomic units, except where explicitly used for an edge matrix element.
# rate_min — Lower rate bound for the optimum search.
# rate_max — Upper rate bound for the optimum search.
def predict_optimal_rate(h, rate_min, rate_max):
    """Minimize the leading terminal phase-aligned variance at fixed h and N_hi."""
    blocks = round(T / h)
    states = np.array([exact(i*h) @ INITIAL for i in range(blocks+1)])
    orthogonal = np.stack((-states[1:,1].conj(), states[1:,0].conj()), axis=-1)
    nodes, weights = np.polynomial.legendre.leggauss(40)
    fraction, weights = (nodes + 1)/2, weights/2
    phase = np.exp(1j * OMEGA * h * (1 - 2*fraction))
    even = np.zeros((len(fraction), 2, 2), dtype=complex)
    even[:,0,0], even[:,1,1] = phase, phase.conj()
    odd = FLIP @ even
    order = np.arange(2, 21)
    projected_order = []
    for j_np in order:
        j = int(j_np)
        a, b = (j+1)//2, j//2+1
        density = (math.factorial(j) / (math.factorial(a-1)*math.factorial(b-1))
                   * fraction**(a-1) * (1-fraction)**(b-1))
        overlap = np.einsum('bi,qij,bj->bq', orthogonal.conj(), odd if j%2 else even, states[:-1])
        projected_order.append(float(np.mean(abs(overlap)**2, axis=0) @ (weights*density)))
    coeff = np.array([w / math.factorial(int(j)) for j,w in zip(order, projected_order)])

    # Evaluate the logarithmic slope condition for the variance optimum at one Poisson
    # intensity.
    # mu — Dimensionless Poisson intensity equal to the total rate times the block duration.
    def stationary_equation(mu):
        terms = coeff * ((G*h)**2/mu)**order
        mean_poisson_order = mu * math.expm1(mu)/(math.expm1(mu)-mu)
        return mean_poisson_order - float(np.dot(order, terms)/terms.sum())

    lower, upper = rate_min*h, rate_max*h
    assert stationary_equation(lower) < 0 < stationary_equation(upper)
    for _ in range(55):
        mid = (lower+upper)/2
        if stationary_equation(mid) > 0:
            upper = mid
        else:
            lower = mid
    mu = (lower+upper)/2
    return dict(rate=mu/h, mu=mu, h=h, orders=order.tolist(), projection_weights=projected_order,
                stationarity_residual=stationary_equation(mu))

# Check the compact event formulas and the sensitivity settings against explicit and analytical
# results.
# settings — Validated physical or numerical options for this case.
def validate(settings):
    # Initialize the reproducible random stream from the case or worker seed.
    rng = np.random.default_rng(98)
    max_path_difference = 0.0
    max_scaled_path_difference = 0.0
    for cfg in settings:
        jump = -1j * G / cfg.rate * FLIP
        for j in range(2, 9):
            times = np.sort(rng.uniform(0, cfg.h, size=j))
            durations = np.diff(np.r_[0.0, times, cfg.h])
            matrix = IDENTITY.copy()
            for dt in durations[:-1]:
                matrix = jump @ base(dt) @ matrix
            matrix = base(durations[-1]) @ matrix
            a0 = path_entry(j, durations[1::2].sum(), cfg.h, cfg.rate)
            a1 = (-1)**j * a0.conjugate()
            fast = np.diag([a0, a1]) if not j % 2 else np.array([[0, a1], [a0, 0]])
            error = float(np.max(abs(matrix - fast)))
            max_path_difference = max(max_path_difference, error)
            max_scaled_path_difference = max(max_scaled_path_difference,
                                             error / max(1, (G / cfg.rate)**j))
    assert max_scaled_path_difference < 2e-15

    # Sum the conditional high-order expectation by quadrature over exact
    # beta densities of the time spent on the other surface.
    nodes, weights = np.polynomial.legendre.leggauss(24)
    x, w = (nodes + 1) / 2, weights / 2
    validations = {}
    for cfg in settings:
        probabilities = np.diff(np.r_[0.0, core["truncated_poisson_ge2_cdf"](cfg.mu)])
        hi = np.zeros((2, 2), dtype=complex)
        for j, prob in enumerate(probabilities, 2):
            if prob == 0:
                continue
            a, b = (j + 1) // 2, j // 2 + 1
            density = math.factorial(j) / (math.factorial(a - 1) * math.factorial(b - 1))
            density = density * x**(a - 1) * (1 - x)**(b - 1)
            value = prob * np.dot(w * density, path_entry(j, cfg.h * x, cfg.h, cfg.rate))
            if j % 2:
                hi[1, 0] += value
                hi[0, 1] -= value.conjugate()
            else:
                hi[0, 0] += value
                hi[1, 1] += value.conjugate()
        hi *= math.expm1(cfg.mu) - cfg.mu
        exact_first = -1j * G * math.sin(OMEGA * cfg.h) / OMEGA * FLIP
        residual_error = float(np.max(abs(hi - (exact(cfg.h) - base(cfg.h) - exact_first))))
        assert residual_error < 1e-14
        expected_block = base(cfg.h) + first_order(cfg.h) + hi
        limit = np.linalg.matrix_power(expected_block, cfg.blocks) @ INITIAL
        limit /= np.linalg.norm(limit)
        reference = exact(T) @ INITIAL
        overlap = np.vdot(reference, limit)
        limit_error = float(np.linalg.norm(limit - (overlap / abs(overlap)) * reference))
        validations[cfg.name] = {
            "max_abs_residual_mean_error": residual_error,
            "max_abs_hybrid_expected_block_error": float(np.max(abs(expected_block - exact(cfg.h)))),
            "terminal_phase_aligned_error_at_exact_residual_mean": limit_error,
        }

    archived = np.genfromtxt(ARCHIVE, delimiter=",", names=True, encoding="utf-8")
    target_population = (G / FREQUENCY * np.sin(FREQUENCY * archived["time"])) ** 2
    max_population_error = float(np.max(abs(archived["pop2"] - target_population)))
    assert max_population_error < 1e-11
    return {"max_path_difference_vs_explicit_products": max_path_difference,
            "max_scaled_path_difference_vs_explicit_products": max_scaled_path_difference,
            "max_population_difference_vs_archived_grid_Exact": max_population_error,
            "conditional_mean_checks": validations}

# Accumulate terminal spin errors across replicas, block histories, and nested sampling budgets.
# cfg — Parsed configuration for the model and numerical run.
# seed — Integer seed for the random stream.
# reps — Number of independent replicas for the sensitivity calculation.
# nsteps — Number of propagation blocks to evaluate or reserve in storage.
# budgets — Cumulative numbers of higher-order histories to include in the error study.
def run(cfg, seed, reps=REPS, nsteps=None, budgets=BUDGETS):
    # Initialize the reproducible random stream from the case or worker seed.
    rng = np.random.default_rng(seed)
    count = np.asarray(budgets) // cfg.blocks
    assert all(count * cfg.blocks == budgets)
    assert count[0] > 0
    splits = np.r_[0, count[:-1]]
    steps = cfg.blocks if nsteps is None else nsteps
    u_low = base(cfg.h) + first_order(cfg.h)
    phase0 = u_low[0, 0]
    flip0 = u_low[1, 0]
    coefficient = (math.expm1(cfg.mu) - cfg.mu) / count[None, :]
    cdf = core["truncated_poisson_ge2_cdf"](cfg.mu)
    state0 = np.ones((reps, len(count)), dtype=complex)
    state1 = np.zeros_like(state0)
    dims = (reps, int(count[-1]))
    for _ in range(steps):
        uniform = rng.random(dims)
        rare = uniform > cdf[0]
        # Conditional on j, the j+1 normalized ordered-event gaps follow
        # Dirichlet(1,...,1). Their sum on the opposite surface follows
        # Beta(ceil(j/2), floor(j/2)+1). For j=2, invert Beta(1,2) directly.
        u = rng.random(dims)
        opposite = -np.expm1(0.5 * np.log1p(-u))
        even = path_entry(2, cfg.h * opposite, cfg.h, cfg.rate)
        odd = np.zeros(dims, dtype=complex)
        if rare.any():
            orders = np.searchsorted(cdf, uniform[rare], side="left") + 2
            rare_idx = np.flatnonzero(rare)
            even.flat[rare_idx] = 0
            for j_np in np.unique(orders):
                j = int(j_np)
                idx = rare_idx[orders == j]
                frac = rng.beta((j + 1) // 2, j // 2 + 1, size=idx.size)
                amplitude = path_entry(j, cfg.h * frac, cfg.h, cfg.rate)
                (odd if j % 2 else even).flat[idx] = amplitude
        a = phase0 + coefficient * np.add.reduceat(even, splits, axis=1).cumsum(axis=1)
        b = flip0 + coefficient * np.add.reduceat(odd, splits, axis=1).cumsum(axis=1)
        # Same blockwise normalization as the grid implementation.
        state0, state1 = a * state0 - b.conj() * state1, b * state0 + a.conj() * state1
        norm = np.sqrt(abs(state0) ** 2 + abs(state1) ** 2)
        state0, state1 = state0 / norm, state1 / norm
    ref = exact(steps * cfg.h) @ INITIAL
    overlap = ref[0].conj() * state0 + ref[1].conj() * state1
    phase = overlap / abs(overlap)
    error2 = abs(state0 - phase * ref[0])**2 + abs(state1 - phase * ref[1])**2
    return error2, abs(abs(state1)**2 - abs(ref[1])**2)

# Serialize a list of records as a CSV with columns taken from the record keys.
# path — Filesystem path used by this input or output operation.
# rows — Data records used for writing, fitting, or building the legend.
def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

# Parse the command-line options and execute the calculation or data operation described in the
# module header.
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    if parser.parse_args().smoke:
        cfg=setting("smoke",6.0,.3)
        checks=validate([cfg])
        run(cfg,SEED,reps=2,nsteps=4,budgets=(4000,))
        print("Sensitivity controller and a short sampling run passed", checks)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    baseline = setting("baseline", 6.0, 0.3)
    reviewer = setting("reviewer", 7.0, 0.2)
    # Rates below the constant coupling require temporarily disabling the
    # per-edge operator-bound floor. Compensated sampling permits any positive
    # rate here. The archived controller is retained for the matched pair.
    rate_values = (0.10, 0.15, 0.20, 0.25, 0.40, 0.60, 0.80, 1.00,
                   2.00, 4.00, 8.00, 12.00, 19.00, 40.00, 80.00, 100.00)
    rate_cases = [setting(f"rate_{round(rate * 100):03d}", rate / G, 0.05 * max(rate_values),
                          policy="legacy_density", rate_cap=max(rate_values))
                  for rate in rate_values]
    optimum = predict_optimal_rate(0.05, min(rate_values), max(rate_values))
    optimal_case = setting("rate_opt", optimum["rate"]/G, 0.05*max(rate_values),
                           policy="legacy_density", rate_cap=max(rate_values))
    assert math.isclose(optimal_case.rate, optimum["rate"], rel_tol=1e-14)
    print(f"Predicted rate optimum: λ = {optimum['rate']:.8f}, λ Δt = {optimum['mu']:.8f}", flush=True)
    block_values = (0.0125, 0.02, 0.025, 0.04, 0.05, 0.0625, 0.10, 0.20)
    block_cases = [setting(f"block_{round(h * 10000):04d}", 6.0, 0.4 * h,
                           h_max=0.20) for h in block_values]
    # All three inputs with the same realized 0.40 / 0.05 pair define the
    # same spin run. Use its original seed and data in both sweeps.
    match_rate, match_block = rate_cases[4], block_cases[4]
    assert (reviewer.rate, reviewer.h, reviewer.mu) == (baseline.rate, baseline.h, baseline.mu)
    for cfg in (match_rate, match_block):
        assert np.allclose((cfg.rate, cfg.h, cfg.mu), (baseline.rate, baseline.h, baseline.mu),
                           rtol=1e-14, atol=0)
    cases = [baseline, *rate_cases[:4], *rate_cases[5:8], *block_cases[:4], *block_cases[5:],
             *rate_cases[8:], optimal_case]
    assert all(math.isclose(cfg.rate, rate, rel_tol=1e-14) and cfg.h == 0.05
               for cfg, rate in zip(rate_cases, rate_values))
    assert all(math.isclose(cfg.h, h, rel_tol=1e-14) and cfg.rate == 0.4
               for cfg, h in zip(block_cases, block_values))
    checks = validate(cases)
    alternate = run(reviewer, SEED + 2)
    raw, summaries = [], []
    for idx, cfg in enumerate(cases):
        start = perf_counter()
        seed = SEED + 2 if cfg == baseline else SEED + 1000 + idx
        error2, population = run(cfg, seed)
        if cfg == baseline:
            identical = np.array_equal(error2, alternate[0]) and np.array_equal(population, alternate[1])
            checks["reviewer_pair_same_seed_identical_terminal_errors"] = identical
            assert identical
        # Initialize the reproducible random stream from the case or worker seed.
        boot_rng = np.random.default_rng(SEED + 100 + idx)
        boot = boot_rng.integers(0, REPS, size=(INPUT["bootstrap_replicates"], REPS))
        for j, total in enumerate(BUDGETS):
            n_per_block = total // cfg.blocks
            error = error2[:, j]
            estimate = np.sqrt(error.mean())
            lo, hi = np.percentile(np.sqrt(error[boot].mean(axis=1)), (2.5, 97.5))
            for replica in range(REPS):
                raw.append(dict(case=cfg.name, paths_total=total, paths_per_block=n_per_block,
                                replica=replica + 1, squared_phase_aligned_error=error[replica],
                                abs_population_error=population[replica, j]))
            summaries.append(dict(case=cfg.name, rate_au_inv=cfg.rate, h_au=cfg.h,
                                  mu=cfg.mu, blocks=cfg.blocks, paths_total=total,
                                  paths_per_block=n_per_block, n_replicas=REPS,
                                  mean_events_per_path=cfg.mean_events_per_path,
                                  phase_aligned_rms=estimate, ci95_low=lo, ci95_high=hi,
                                  mean_abs_population_error=population[:, j].mean()))
        print(f"{cfg.name}: h={cfg.h:.5g} rate={cfg.rate:.3g} "
              f"RMS={summaries[-1]['phase_aligned_rms']:.3g} ({perf_counter()-start:.1f}s)", flush=True)
    for alias in (match_rate, match_block):
        summaries.extend([dict(row, case=alias.name) for row in summaries
                          if row["case"] == baseline.name])
    write_rows(OUT / "settings.csv", [asdict(c) for c in [baseline, reviewer, *rate_cases, optimal_case, *block_cases]])
    write_rows(OUT / "replicates.csv", raw)
    write_rows(OUT / "summary.csv", summaries)
    metadata = dict(t_end_au=T, coupling_au=G, half_splitting_au=OMEGA, reps=REPS,
                    initial_state=INITIAL.real.tolist(), seed=SEED, matched_path_budgets=BUDGETS,
                    equivalent_to_baseline=[reviewer.name, match_rate.name, match_block.name],
                    rate_optimum=optimum,
                    rate_sweep=[cfg.name for cfg in sorted([*rate_cases, optimal_case], key=lambda c: c.rate)],
                    rate_plot=[cfg.name for cfg in sorted([*rate_cases, optimal_case], key=lambda c: c.rate)
                               if cfg == optimal_case or cfg.rate in (0.10, 0.40, 1.00, 8.00, 19.00, 80.00, 100.00)],
                    block_sweep=[cfg.name for cfg in block_cases],
                    code_relative_to_run_dir=str(Path("..").joinpath("..", "..", "..", "code and data", "2D_Quantum", CORE.name)),
                    core_sha256=hashlib.sha256(CORE.read_bytes()).hexdigest(),
                    spin_pes_sha256=hashlib.sha256(PES.read_bytes()).hexdigest(),
                    checks=checks)
    (OUT / "validation.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

# Run the documented command-line workflow when this file is executed directly.
if __name__ == "__main__":
    main()

