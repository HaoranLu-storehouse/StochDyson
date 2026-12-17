# Data provenance and replay checks

- Figure 2 uses the revised spin histories and complex wavefunctions. `ess_fraction` divides each block's effective sample size by the number of high-order histories.
- The Tully case manifests contain the 294 archived Exact and PP400 terminal runs for the 147 plotted momenta. The release data checker compares each channel with the final figure CSV.
- The Cr(CO)5 archive contains the original numerical grid, potential, and 1000-fs trajectories.
- Figure 5 uses five archived active-space dynamics traces. The timing plot uses 30 measured `wall_s` values from the 5-fs timing archive.
- Figure S4 uses the L = 0 archive. The dynamic traces and six timing records are checked against the Origin-exported data. The complete electronic matrix is compressed without loss.
- Figure S3a uses the Rabi model profile and the archived Exact and PP400 time traces for the potential, population, and nuclear-observable panels.
- Figure S1 reports terminal state-vector MSE for a matched two-state experiment. Figure S2 reports phase-aligned terminal RMS across independent replicas.

Execute `python -B tools/verify_reference_data.py` to check the source-data mappings. Use the smoke commands in the individual case guides for short numerical tests. The production inputs preserve the archived model settings and random seeds. Hardware and numerical-library versions can affect timing and stochastic reductions.
