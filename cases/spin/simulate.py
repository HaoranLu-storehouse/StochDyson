# Spin two-state benchmark for Figure 2 simulation
#
# Load the versioned input under inputs, compute the case observables, and write numerical
# results under work.

"""Recompute all Figure 2 traces using the audited archived spin solver."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import argparse
import json
import os
from pathlib import Path
import sys

CASE = Path(__file__).resolve().parent
OUT = CASE / "work"
# Load the production parameters, time grid, and budgets from the case input.
INPUT = json.loads((CASE / "inputs/production.json").read_text(encoding="utf-8"))
sys.dont_write_bytecode = True
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
sys.path.insert(0, str(CASE.parents[1] / "src/grid"))
import spin_parameters as spin
import numpy as np

BLOCK_DT = INPUT["time_end"] / INPUT["blocks"]
TIMES = np.arange(INPUT["blocks"] + 1) * BLOCK_DT
BUDGETS = tuple(INPUT["algorithm"]["ntraj_hi"])
REFERENCE_STEP = INPUT["reference_dt"]
solver = spin.solver
solver._print_runtime_status = lambda *args, **kwargs: None


# Initialize the spin grid, analytic potential, starting wavefunction, and selected PP budget.
# path_count — Number of higher-order histories per block in the spin run.
def build(path_count):
    cfg = deepcopy(spin.config)
    cfg["grid"].update(INPUT["grid"])
    cfg["simulation"]["seed"] = INPUT["seed"]
    # Apply the benchmark's numerical controls and the selected path count.
    cfg["algorithm"].update(INPUT["algorithm"], ntraj_hi=path_count)
    grid = solver.build_grid(cfg["grid"])
    # Evaluate the harmonic model fitted to the archived table directly on the grid.
    common = .5 * spin.curvature * grid.x**2
    diagonal = np.stack((common - spin.gap/2, common + spin.gap/2))
    edge = solver.EdgeCoupling(0, 1, np.full(grid.x.shape, spin.coupling), "spin flip")
    full = solver._dense_from_diag_and_edges(diagonal, [edge])
    pots = solver.MultiStatePotentials(2, diagonal, [edge], full,
                                       np.full(grid.x.shape, 2*spin.electronic))
    # Set the initial electronic channel and normalized nuclear packet from the specified
    # launch.
    start = solver.initial_wavepacket(grid, cfg["initial_state"], pots.nstates)
    return cfg, grid, pots, start


# Run the full-Hamiltonian split step and store the deterministic state at each requested block
# boundary.
# steps — Number of blocks to evaluate, or None for the full schedule.
def exact_run(steps=None):
    cfg, grid, pots, psi = build(0)
    evals, evecs = solver._precompute_eigh(pots.full_matrix)
    states = [psi]
    for _ in TIMES[1:None if steps is None else steps + 1]:
        for _ in range(round(BLOCK_DT / REFERENCE_STEP)):
            psi = solver.propagate_exact_split(psi, grid, evals, evecs, REFERENCE_STEP, None)
        states.append(psi)
    return np.asarray(states)


# Construct the analytical final electronic–nuclear state in the same order as the grid solver.
# x — Fourier-grid nuclear coordinates in bohr.
def analytic_final(x):
    alpha = 1 / spin.width_input**2
    t = TIMES[-1]
    c, s = np.cos(spin.omega * t), np.sin(spin.omega * t)
    z = c + 1j * alpha / (spin.m * spin.omega) * s
    alpha_t = (alpha*c + 1j*spin.m*spin.omega*s) / z
    nuclear = (alpha / np.pi)**.25 * np.exp(-.5 * alpha_t * x**2) / np.sqrt(z)
    matrix = np.array([[-spin.gap/2, spin.coupling], [spin.coupling, spin.gap/2]])
    state = np.cos(spin.electronic*t)*np.array([1., 0.]) - (
        1j*np.sin(spin.electronic*t)/spin.electronic*matrix[:, 0])
    return state[:, None] * nuclear[None, :]


# Calculate the reported spin-down population, position moments, and norm.
# psi — Current complex electronic–nuclear wavefunction.
# grid — Uniform coordinate or Fourier grid, including its masses and integration weights.
# cfg — Parsed configuration for the model and numerical run.
def observables(psi, grid, cfg):
    o = solver.compute_observables(psi, grid, cfg)
    return [o["pops"][1] / o["norm"], o["x_mean"], o["x_width"], o["norm"]]


# Propagate one PP budget and track phase-aligned errors against the deterministic reference.
# path_count — Number of higher-order histories per block in the spin run.
# steps — Number of blocks to evaluate, or None for the full schedule.
def run_method(path_count, steps=None):
    cfg, grid, pots, psi = build(path_count)
    exact = exact_run(steps)
    # Initialize the reproducible random stream from the case or worker seed.
    rng = np.random.default_rng(cfg["simulation"]["seed"])
    # Separate the deterministic reference potential from the sampled coupling terms.
    eb, vb, edges = solver.build_base_and_residual(pots, cfg)
    records = [observables(psi, grid, cfg) + [0., np.nan, np.nan, np.nan, 0.]]
    t = 0.
    for k, expected_time in enumerate(TIMES[1:None if steps is None else steps + 1], start=1):
        # Choose the block duration and hold the edge rates fixed for its sampled histories.
        dt, rate, _, _, _, edge_rates = solver.choose_block_dt(
            psi, pots, edges, grid, cfg["algorithm"], t, TIMES[-1])
        assert abs(dt - .05) < 1e-10 and abs(rate - .4) < 1e-14
        # Advance one block with the fixed rates and the selected high-order sampling budget.
        psi, ess, _, diag, _ = solver.propagate_block_v1(
            psi, grid, eb, vb, edges, dt, rate, edge_rates,
            cfg["algorithm"], rng, cfg, None, 0, [], [])
        t += dt
        assert abs(expected_time-t) < 1e-10
        # Compare states after removing the global phase difference.
        distance, _ = solver._wavefunction_distance_and_fidelity(psi, exact[k])
        records.append(observables(psi, grid, cfg) +
                       [distance, ess/path_count if path_count else np.nan,
                        diag["block_norm_raw"], rate, dt])
        if k % 250 == 0:
            print("PP{} block {}/1000".format(path_count, k), flush=True)
    return path_count, np.asarray(records), psi


# Parse the command-line options and execute the calculation or data operation described in the
# module header.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        _, rows, _ = run_method(10, steps=8)
        archived = np.genfromtxt(CASE/"reference/Fig2_timeseries.csv", names=True, delimiter=",")
        difference = np.max(np.abs(rows[:, 0] - archived["pp10_pop_down"][:len(rows)]))
        assert difference < 1e-10, difference
        print(f"Figure 2 PP10 prefix passes; maximum population difference {difference:.3g}")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    prefix = ["pop_down", "x_mean", "x_width", "norm"]
    suffix = ["phase_aligned_error", "ess_fraction", "raw_block_norm", "rate", "dt"]
    cfg, grid, _, _ = build(0)
    exact = exact_run()
    exact_observables = np.asarray([observables(state, grid, cfg) for state in exact])
    w = spin.analytic_width(TIMES)
    p = spin.analytic_pop2(TIMES)
    # Compare states after removing the global phase difference.
    exact_wave_error = solver._wavefunction_distance_and_fidelity(exact[-1], analytic_final(grid.x))[0]
    stats = dict(
        model_parameters={"initial_sigma": spin.width_input, "curvature": spin.curvature,
                          "mass": spin.m, "spin_gap": spin.gap, "spin_coupling": spin.coupling,
                          "nuclear_frequency": spin.omega},
        grid=cfg["grid"], blocks=len(TIMES)-1, time_end=TIMES[-1],
        reference_dt=REFERENCE_STEP, potential_evaluation="analytic quadratic at the FFT nodes", algorithm=cfg["algorithm"] | {"ntraj_hi": list(BUDGETS)},
        seed=cfg["simulation"]["seed"],
        source={"solver": str(spin.SOURCE / "tully_poisson_v1.py"),
                "pes": str(spin.PES),
                "solver_sha256": sha256((spin.SOURCE / "tully_poisson_v1.py").read_bytes()).hexdigest(),
                "pes_sha256": sha256(spin.PES.read_bytes()).hexdigest()},
        exact={"initial_width": float(exact_observables[0, 2]),
               "final_width": float(exact_observables[-1, 2]),
               "max_width_error_analytic": float(np.max(abs(w-exact_observables[:, 2]))),
               "max_abs_x_mean": float(np.max(abs(exact_observables[:, 1]))),
               "max_pop_error_analytic": float(np.max(abs(p-exact_observables[:, 0]))),
               "final_wave_error_analytic": exact_wave_error},
        pp={})
    assert stats["exact"]["max_width_error_analytic"] < 6e-9
    assert exact_wave_error < 2e-7, exact_wave_error
    waves = [grid.x]
    wave_labels = ["x"]
    trace = [TIMES, *exact_observables.T, w, p]
    trace_labels = ["time", *["exact_"+col for col in prefix], "analytic_x_width", "analytic_pop_down"]

    # Append the terminal real and imaginary amplitudes of both spin components to the output
    # columns.
    # method — Solver or output-series label used for the selected case.
    # state — Final electronic–nuclear wavefunction on the grid.
    def store_wave(method, state):
        waves.extend((state[0].real, state[0].imag, state[1].real, state[1].imag))
        wave_labels.extend(method+"_"+ending for ending in ("up_re", "up_im", "down_re", "down_im"))

    store_wave("exact", exact[-1])
    store_wave("analytic", analytic_final(grid.x))
    with ProcessPoolExecutor(max_workers=4) as pool:
        for count, rows, final in pool.map(run_method, BUDGETS):
            method = "pp"+str(count)
            cum_rms = np.r_[np.nan, np.sqrt(np.cumsum(rows[1:, 4]**2) / np.arange(1, len(TIMES)))]
            stats["pp"][str(count)] = dict(
                final_width=float(rows[-1, 2]), max_width_error_analytic=float(np.max(abs(rows[:, 2]-w))),
                max_pop_error_exact=float(np.max(abs(rows[:, 0]-exact_observables[:, 0]))),
                terminal_rms=float(cum_rms[-1]), phase_aligned_error_final=float(rows[-1, 4]),
                ess_min=float(np.nanmin(rows[1:, 5])) if count else None,
                ess_median=float(np.nanmedian(rows[1:, 5])) if count else None,
                max_output_norm_deviation=float(np.max(abs(rows[:, 3]-1))),
                max_raw_block_norm_deviation=float(np.max(abs(rows[1:, 6]-1))),
                global_phase_alignment=float(np.angle(np.vdot(exact[-1], final))))
            trace.extend((*rows.T, cum_rms))
            trace_labels.extend(method+"_"+col for col in prefix+suffix+["cumulative_rms"])
            store_wave(method+"_unaligned", final)
            if count == 400:
                phase = np.vdot(exact[-1], final)
                store_wave(method+"_aligned", final*phase.conjugate()/abs(phase))
    assert stats["pp"]["400"]["max_pop_error_exact"] < 2e-5
    assert stats["pp"]["400"]["max_width_error_analytic"] < 1e-7
    assert stats["pp"]["400"]["terminal_rms"] < stats["pp"]["0"]["terminal_rms"]
    assert all(case["max_output_norm_deviation"] < 5e-13 for case in stats["pp"].values())
    # Export numerical values with the stated column order for downstream comparison or
    # plotting.
    np.savetxt(OUT/"Fig2_timeseries.csv", np.column_stack(trace), delimiter=",",
               header=",".join(trace_labels), comments="")
    # Export numerical values with the stated column order for downstream comparison or
    # plotting.
    np.savetxt(OUT/"Fig2_wavefunctions_t50.csv", np.column_stack(waves), delimiter=",",
               header=",".join(wave_labels), comments="")
    (OUT/"Fig2_validation.json").write_text(json.dumps(stats, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(stats, indent=2), flush=True)


# Run the documented command-line workflow when this file is executed directly.
if __name__ == "__main__":
    main()




