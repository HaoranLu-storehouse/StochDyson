# Star-coupled Newns–Anderson and Figure 5

`inputs/N800_slow_group1.yaml` specifies the 200-fs run. `inputs/N_slow_scaling5.yaml` specifies the 5-fs timing study. The production budgets are one first-order sample per residual metal state and four high-order histories per block.

    python -B tools/run_newns_star.py smoke
    python -B tools/run_newns_star.py dynamics
    python -B tools/run_newns_star.py timing

Use `--active 64` for one active-space size. The Exact Chebyshev wavefunction archive is generated on demand under `work/production/exact` and occupies about 0.5 GB. The short check compares the first 5 fs for L = 64 with archive data.

Panels b–d use `reference/figure5_200fs/L*/timeseries.csv`. The plotted columns include `population_d`, `population_exact`, `lambda_au_inv`, `ess_normalized`, and `cumulative_rms_wavefunction_error`. Panel e uses `wall_s` in `reference/scaling/cpu_scaling_L_vs_N.csv`. Panel a is schematic.

    python -B src/newns_star/make_slow_final_figures.py --results cases/newns_star/reference --outdir cases/newns_star/work/plots

## Metal-grid convergence of the deterministic reference

    python -B tools/check_newns_convergence.py

The two input files for 800 and 1200 metal levels keep the other settings fixed. The check writes the population and nuclear-observable differences to work/convergence.json.
