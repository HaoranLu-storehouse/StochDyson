# Tully III and Figure 3

`inputs/time_dynamics.json` specifies the refined grid and the diabatic launch for the time traces. `inputs/scattering_cases.json` gives the configuration, seed, and archived terminal channel probabilities for Exact and PP400 at each of the 49 momenta from 2 to 50 a.u.

    python -B tools/run_tully.py tully3 time --smoke
    python -B tools/run_tully.py tully3 time --budget 400 --smoke
    python -B tools/run_tully.py tully3 time
    python -B tools/run_tully.py tully3 time --budget 400

For panels b, d, and e, rerun using `--budget` with 0, 10, 100, 200, and 400, once per value. The paired protocol takes its durations from the supplied PP0 block schedule and ends at 2000 a.u. Panel c uses the separate short-block run.

    python -B tools/run_tully.py tully3 time --budget 400 --protocol short

`reference/Figure_3.png` is the approved composite. Panel a uses the diabatic potentials from the model input. `wf_rms` gives the cumulative phase-aligned error and `ess_norm` gives the normalized ESS. The short-block run reports the position standard deviation directly.

## Momentum scan

    python -B tools/run_tully.py tully3 scattering --method exact
    python -B tools/run_tully.py tully3 scattering --method poisson

Use `--p 9` for a single momentum. Each scattering trajectory starts in the lower adiabatic state. Scalar absorber half steps bracket each propagation step or stochastic block. Projection of the surviving packet and accumulated absorber loss jointly give each channel probability. R1 and T1 refer to the lower adiabatic channel. R2 and T2 refer to the upper channel. `reference/tully3_uniform_p.csv` contains the plotted values. Runs stop as the packet separates or at the configured time limit.

`python -B tools/run_tully.py tully3 scattering --smoke` checks the complete Exact run at p = 9 a.u. The PP400 scan at p > 4 a.u. uses fixed 0.10-a.u. blocks. The time traces follow the separate protocols above.
