# Portable driver for the Tully results
#
# Load the production inputs for the time trajectories or momentum scans. The time trace begins
# in a diabatic state, while the scattering scan uses a lower-adiabatic launch.

"""Replay the Tully time trajectories and open-boundary momentum scans."""
import argparse
from copy import deepcopy
import csv
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src/tully"))
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "1")
import numpy as np
from scipy import fft
import uniform_interp as interp
import uniform_scan as scan
core = scan.core

EXACT_FIELDS = "time,pop1,pop2,x_mean,x_width_std,norm"
PP_FIELDS = EXACT_FIELDS + ",exact_pop1,exact_pop2,rate,ess_norm,wf_error,wf_rms,raw_block_norm,dt"

# Read the JSON input for the requested Tully trajectory or scan.
# path — Filesystem path used by this input or output operation.
def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

# Extract the population, nuclear position moments, and norm for one Tully wavefunction.
# psi — Current complex electronic–nuclear wavefunction.
# grid — Uniform coordinate or Fourier grid, including its masses and integration weights.
# config — Model, grid, and numerical settings loaded from the case input.
def observe(psi, grid, config):
    record = core.compute_observables(psi, grid, config)
    return [*record["pops"], record["x_mean"], record["x_width"], record["norm"]]

# Run a deterministic or sampled Tully time trace using the requested block protocol.
# case — Directory containing the selected Tully time-trajectory input.
# budget — Higher-order histories per block. None selects the deterministic run.
# protocol — Selection of adaptive, common paired, or fixed short time-block schedules.
# smoke — Run a short verification against the represented archive case.
def time_case(case, budget, protocol, smoke):
    settings = read(case/"inputs/time_dynamics.json")
    config = deepcopy(settings["config"])
    exact_step = settings["reference_dt"]
    output_interval = settings["output_interval"]
    grid = core.build_grid(config["grid"])
    # Build the diabatic potential matrix on the same grid used for propagation.
    pots = core.build_model_potentials(grid, config)
    # Set the initial electronic channel and normalized nuclear packet from the specified
    # launch.
    psi = core.initial_wavepacket(grid, config["initial_state"], pots.nstates, pots)
    ev, uv = core._precompute_eigh(pots.full_matrix)
    end = settings["end_time"]
    if budget is None:
        step_count = round((4.0 if smoke else end) / exact_step)
        sample_every = round(output_interval / exact_step)
        # Precompute the full local electronic exponential for the fixed reference step.
        kinetic = np.exp(-1j * grid.kx**2 * exact_step / (4 * grid.mx))
        electronic = np.einsum("xij,xj,xkj->xik", uv, np.exp(-1j * ev * exact_step), uv.conj())
        rows = [[0.0, *observe(psi, grid, config)]]
        for i in range(1, step_count+1):
            psi = fft.ifft(fft.fft(psi, axis=-1) * kinetic, axis=-1)
            psi = np.einsum("xij,jx->ix", electronic, psi)
            psi = fft.ifft(fft.fft(psi, axis=-1) * kinetic, axis=-1)
            if i % sample_every == 0:
                rows.append([i * exact_step, *observe(psi, grid, config)])
        stem, fields = f"{case.name}_exact_time", EXACT_FIELDS
    else:
        algo = config["algorithm"]
        algo["ntraj_hi"] = budget
        # Separate the deterministic reference potential from the sampled coupling terms.
        be, bv, edges = core.build_base_and_residual(pots, config)
        # Initialize the reproducible random stream from the case or worker seed.
        rng = np.random.default_rng(settings["seed"])
        ref = psi.copy()
        schedule = None
        if protocol == "paired":
            archive = np.genfromtxt(case/"inputs/archive_pp0_schedule.csv", names=True, delimiter=",")
            schedule = list(archive["block_dt"])
            # Complete the common time grid with the final interval needed to reach the
            # production endpoint.
            schedule.append(end - math.fsum(schedule))
            assert len(schedule) == 2067 and min(schedule) > 0
        rows = []
        t, squared_error = 0.0, 0.0
        while t < end - 1e-10 and (not smoke or len(rows) < 5):
            if protocol == "adaptive":
                # Choose the block duration and hold the edge rates fixed for its sampled
                # histories.
                step, rate, _, _, _, edge_rates = core.choose_block_dt(
                    psi, pots, edges, grid, algo, t, end
                )
            else:
                step = schedule[len(rows)] if schedule is not None else min(settings["short_block_dt"], end - t)
                rate = settings["fixed_rate"]
                edge_rates = np.array([rate])
            # Use the same conditional paths and propagation order as the archived time-domain
            # result.
            psi, ess, _, diag, _ = interp.propagate_block(
                psi, grid, be, bv, edges, step, rate, edge_rates, algo, rng, config, None, 0, [], []
            )
            # Synchronize the deterministic companion with the end of the sampled block.
            ref, _ = core._propagate_exact_to_time(ref, t, t+step, exact_step, grid, ev, uv, None)
            t += step
            # Compare states after removing the global phase difference.
            error, _ = core._wavefunction_distance_and_fidelity(psi, ref)
            squared_error += error * error
            rows.append([t, *observe(psi, grid, config), *observe(ref, grid, config)[:2],
                         rate, ess/budget if budget else math.nan, error,
                         math.sqrt(squared_error/(len(rows)+1)), diag["block_norm_raw"], step])
        suffix = "_short" if protocol == "short" else ""
        stem, fields = f"{case.name}_pp{budget}{suffix}_time", PP_FIELDS
    data = np.asarray(rows)
    if smoke:
        expected = np.loadtxt(case/"reference"/(stem+".csv"), skiprows=1, delimiter=",", ndmin=2)[:len(data)]
        delta = np.max(np.abs(expected[:, 0:6]-data[:, 0:6]))
        assert delta < 2e-8, (stem, delta)
        print(f"{stem}: maximum prefix deviation {delta:.3g}")
        return
    out = case/"work"
    out.mkdir(exist_ok=True)
    # Export numerical values with the stated column order for downstream comparison or
    # plotting.
    np.savetxt(out/(stem+".csv"), data, delimiter=",", header=fields, comments="")
    print(out/(stem+".csv"))

# Replay selected Tully momenta and compare the terminal channel probabilities with archived
# values.
# case — Directory of the Tully momentum-scan case.
# method — Selection of deterministic Exact or stochastic PP400.
# momenta — Optional set of incident momenta for a partial scan.
# smoke — Run a short verification against the represented archive case.
def scatter(case, method, momenta, smoke):
    entries = read(case/"inputs/scattering_cases.json")
    channels = ("R1","R2","T1","T2")
    if smoke:
        momenta, method = {9}, "exact"
        scan.OUT = scan.ROOT = case/"work"/"scattering_smoke"
    else:
        scan.OUT = scan.ROOT = case/"work"/"scattering"
    results = []
    for row in entries:
        p = row["momentum"]
        if momenta and p not in momenta:
            continue
        entry = row[method]
        cfg = entry["config"]
        timing = cfg["simulation"]
        grid, cap = cfg["grid"], cfg["absorber"]
        run = {
            "model":case.name, "p":p, "method":method, "name":entry["name"],
            "seed":timing["seed"], "tmax":timing["tmax"], "nx":grid["nx"],
            "extent":(grid["xmin"],grid["xmax"]), "eta":cap["eta"], "cap_on":cap["cap_on"],
            "interaction_tolerance":timing["separation_tolerance"], "tail_tolerance":timing.get("tail_tolerance", timing["separation_tolerance"]),
            "algorithm_overrides":cfg["algorithm"], "input_config":cfg,
        }
        if "accuracy_profile" in cfg:
            run["accuracy_profile"] = cfg["accuracy_profile"]
        if method == "exact":
            run["dt"] = timing["exact_dt"]
        # Pass the archived controls to the scan kernel and record its terminal probabilities.
        result = scan.run_case(run)
        # Compare all four final adiabatic reflection and transmission channels separately.
        delta = max(abs(result[key]-entry["archived_channels"][key]) for key in channels)
        results.append({"model":case.name,"p":p,"method":method,**{ch:result[ch] for ch in channels},
                        "archive_max_abs_difference":delta})
        print(f"{case.name} p={p} {method}: maximum channel difference {delta:.4g}")
        if smoke:
            assert result["status"] == "separated" and delta < 1e-8, result
    if not results:
        raise SystemExit("No selected momentum is present in the archived input grid")
    with (scan.OUT/f"{method}_channels.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

# Parse the command-line options and execute the calculation or data operation described in the
# module header.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("tully1","tully2","tully3"))
    parser.add_argument("mode", choices=("time","scattering"))
    parser.add_argument("--method", choices=("exact","poisson"), default="exact")
    parser.add_argument("--budget", type=int)
    parser.add_argument("--protocol", choices=("adaptive","paired","short"))
    parser.add_argument("--p", type=int, nargs="+")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    case = ROOT/"cases"/args.model
    if args.mode == "scattering":
        scatter(case,args.method,set(args.p or ()),args.smoke)
        return
    budgets = read(case/"inputs/time_dynamics.json")["budgets"]
    if args.budget is not None and args.budget not in budgets:
        parser.error("budget must be one of the values in inputs/time_dynamics.json")
    protocol = args.protocol or ("paired" if args.model=="tully3" else "adaptive")
    if protocol != "adaptive" and args.model!="tully3":
        parser.error("paired and short protocols belong to Tully III")
    if protocol == "short" and args.budget != 400:
        parser.error("the short-block trace uses --budget 400")
    core._set_fft_workers(1)
    core._print_runtime_status = lambda *a, **kw: None
    time_case(case,args.budget,protocol,args.smoke)

# Run the documented command-line workflow when this file is executed directly.
if __name__ == "__main__":
    main()

