# Spin two-state benchmark and Figure 2

`inputs/production.json` records the refined Fourier grid, reference step, block schedule, and PP budgets. The archived potential table supplies the quadratic fit and the spin gap and coupling. The refined run evaluates the fitted potential directly on the grid.

    python -B cases/spin/simulate.py --smoke
    python -B cases/spin/simulate.py
    python -B cases/spin/check_reference_grid.py
    python -B cases/spin/plot.py --source cases/spin/work

Use `python -B cases/spin/plot.py` to draw the archived outputs. `Fig2_timeseries.csv` supplies panels b, c, e, and f. `Fig2_wavefunctions_t50.csv` supplies the real and imaginary parts in panel d, including the jointly phase-aligned PP400 result. Panel a uses the model potential. `Fig2_validation.json` records the spin and harmonic-oscillator checks.
