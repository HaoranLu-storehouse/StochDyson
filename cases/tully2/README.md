# Tully II and Figure S3c

`inputs/time_dynamics.json` specifies the refined grid and the diabatic launch for the time traces. `inputs/scattering_cases.json` gives the configuration, seed, and archived terminal channel probabilities for Exact and PP400 at each of the 49 momenta from 2 to 50 a.u.

    python -B tools/run_tully.py tully2 time --smoke
    python -B tools/run_tully.py tully2 time --budget 400 --smoke
    python -B tools/run_tully.py tully2 time
    python -B tools/run_tully.py tully2 time --budget 400

The upper panel uses the archived diabatic potential columns in `reference/`. The time traces report the two diabatic populations, mean position, and standard deviation. The plotted SI width uses 1.414 times the standard deviation.

## Momentum scan

    python -B tools/run_tully.py tully2 scattering --method exact
    python -B tools/run_tully.py tully2 scattering --method poisson

Use `--p 9` for a single momentum. Each scattering trajectory starts in the lower adiabatic state. Scalar absorber half steps bracket each propagation step or stochastic block. Projection of the surviving packet and accumulated absorber loss jointly give each channel probability. R1 and T1 refer to the lower adiabatic channel. R2 and T2 refer to the upper channel. `reference/tully2_uniform_p.csv` contains the plotted values. Runs stop as the packet separates or at the configured time limit.
