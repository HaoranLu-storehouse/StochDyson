# Spin parameter sensitivity and Figure S2

The terminal-time analysis factors out the common nuclear propagation. `inputs/production.json` specifies the final time, replica count, seed, and cumulative sample counts. `inputs/sweep_settings.csv` records both the controls and the realized settings. The simulation uses the grid solver's block and rate-selection logic.

    python -B cases/spin_sensitivity/simulate.py --smoke
    python -B cases/spin_sensitivity/simulate.py
    python -B cases/spin_sensitivity/plot.py --source cases/spin_sensitivity/work

`summary.csv` gives terminal RMS values and bootstrap intervals. `replicates.csv` supplies per-replica errors. `validation.json` records the controller checks and rate-optimum calculation. Use `python -B cases/spin_sensitivity/plot.py` to draw the archived results. The plotted cumulative sample count sums higher-order histories over the successive blocks in one replica.
