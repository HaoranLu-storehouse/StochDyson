# Numerical plots for dense Newns–Anderson
#
# Read the time series and measured timings, group the timing replicas by case, then render the
# Dynamics, ESS, RMS, and timing panels.

from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Parse the command-line options and execute the calculation or data operation described in the
# module header.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--production-dir", type=Path, required=True)
    ap.add_argument("--scaling-dir", type=Path, required=True)
    ap.add_argument("--outdir", type=Path, required=True)
    args = ap.parse_args()

    out = args.outdir
    figdir = out / "figures"
    resdir = out / "results"
    figdir.mkdir(parents=True, exist_ok=True)
    resdir.mkdir(parents=True, exist_ok=True)

    ts = pd.read_csv(args.production_dir / "dense_si_timeseries.csv")
    summary = json.loads((args.production_dir / "dense_si_summary.json").read_text(encoding="utf-8"))

    rows = [
        json.loads(fp.read_text(encoding="utf-8"))
        for fp in sorted(args.scaling_dir.glob("N*_r*.json"))
    ]
    archive_csv = args.scaling_dir / "dense_cpu_scaling_raw.csv"
    raw = pd.DataFrame(rows) if rows else pd.read_csv(archive_csv)
    raw = raw.sort_values(["N", "rep"]).reset_index(drop=True)
    group_cols = [
        "N", "L", "K", "formal_dense_edges", "N_low_star", "N_low_dense",
        "N_hi", "high_event_star_samples", "high_event_dense_samples", "tmax_fs"
    ]
    agg = (
        raw.groupby(group_cols, as_index=False)
           .agg(runtime_median_s=("runtime_s", "median"),
                runtime_mean_s=("runtime_s", "mean"),
                runtime_std_s=("runtime_s", "std"))
    )
    agg["runtime_std_s"] = agg["runtime_std_s"].fillna(0.0)
    raw.to_csv(resdir / "dense_cpu_scaling_raw.csv", index=False)
    agg.to_csv(resdir / "dense_cpu_scaling.csv", index=False)

    x = agg["N"].to_numpy(float)
    y = agg["runtime_median_s"].to_numpy(float)
    # Fit the stated scaling model to the measured numerical series.
    coef = np.polyfit(x, y, 1)
    yfit = np.polyval(coef, x)
    r2 = 1.0 - np.sum((y-yfit)**2) / np.sum((y-y.mean())**2)
    # Fit the stated scaling model to the measured numerical series.
    exponent = float(np.polyfit(np.log(x), np.log(y), 1)[0])
    fit = {
        "linear_slope_s_per_state": float(coef[0]),
        "linear_intercept_s": float(coef[1]),
        "linear_R2": float(r2),
        "loglog_exponent": exponent,
        "timing_window_fs": float(agg["tmax_fs"].iloc[0]),
    }
    (resdir / "dense_cpu_scaling_fit.json").write_text(json.dumps(fit, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.plot(ts["time_fs"], ts["population_exact"], label="Deterministic reference")
    ax.plot(ts["time_fs"], ts["population_d"], "--", label="Dense Poissonized")
    ax.set_xlabel("Time (fs)")
    ax.set_ylabel("Molecular-state population")
    ax.legend(frameon=False)
    fig.tight_layout()
    # Export the completed figure panel to the selected output directory.
    fig.savefig(figdir / "SI_dense_population_200fs.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.plot(ts["time_fs"].iloc[1:], ts["ess_normalized"].iloc[1:], label="Normalized ESS")
    ax.set_xlabel("Time (fs)")
    ax.set_ylabel("Normalized ESS")
    ax.set_ylim(0.75, 1.01)
    ax2 = ax.twinx()
    ax2.plot(ts["time_fs"].iloc[1:], ts["lambda_au_inv"].iloc[1:], "--", label=r"$\lambda_b$")
    ax2.set_ylabel(r"$\lambda_b$ (a.u.$^{-1}$)")
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [ln.get_label() for ln in lines], frameon=False)
    fig.tight_layout()
    # Export the completed figure panel to the selected output directory.
    fig.savefig(figdir / "SI_dense_lambda_ESS_200fs.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.plot(ts["time_fs"], ts["cumulative_rms_wavefunction_error"])
    ax.set_xlabel("Time (fs)")
    ax.set_ylabel("Cumulative RMS wavefunction error")
    fig.tight_layout()
    # Export the completed figure panel to the selected output directory.
    fig.savefig(figdir / "SI_dense_cumulative_RMS_200fs.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.errorbar(
        agg["N"], agg["runtime_median_s"], yerr=agg["runtime_std_s"],
        marker="o", linestyle="-", capsize=3, label="Measured"
    )
    xx = np.linspace(x.min(), x.max(), 200)
    ax.plot(xx, np.polyval(coef, xx), "--", label=f"Linear fit ($R^2$={r2:.3f})")
    ax.set_xlabel("Number of metallic states, N")
    ax.set_ylabel(f"CPU time for {agg['tmax_fs'].iloc[0]:g} fs propagation (s)")
    ax.legend(frameon=False)
    fig.tight_layout()
    # Export the completed figure panel to the selected output directory.
    fig.savefig(figdir / "SI_dense_CPU_vs_N.png", dpi=300)
    plt.close(fig)

    print(json.dumps({
        "population_rms": summary.get("population_rms"),
        "population_max_abs": summary.get("population_max_abs"),
        "ess_mean": summary.get("ess_mean"),
        "ess_min": summary.get("ess_min"),
        "final_cumulative_rms": summary.get("final_cumulative_rms_wavefunction_error"),
        "linear_R2": r2,
        "loglog_exponent": exponent,
    }, indent=2))


# Run the documented command-line workflow when this file is executed directly.
if __name__ == "__main__":
    main()
