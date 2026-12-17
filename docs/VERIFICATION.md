# Verification in the release environment

The archived figure-data checks passed for all 147 Tully momentum pairs, the Rabi representative trajectory, the Cr(CO)5 nuclear moments, and the Newns–Anderson dynamics and timing columns. The numerical traces retain the archived initial condition, grid or oscillator basis, and random seed.

The following calculations were rerun through the packaged drivers. The numerical figure-data comparisons are recorded in reference_checks.json.

- For Figure 2, the first eight PP10 blocks reproduced the archived spin-down population.
- For Tully I and II, the first five PP400 blocks reproduced the archived populations and nuclear moments. Tully III was checked on both the paired and the short-block protocols. The complete Exact scattering point at incident momentum 9 a.u. reproduced all four archived channel probabilities.
- For Rabi and Cr(CO)5, the Exact population prefixes matched the archive. Reduced-budget Poisson runs exercised both entry points.
- For Figure 5, the first 5 fs of the L = 64 trajectory reproduced the archived population and rate. The complete 200-fs metal-grid convergence calculation reproduced the population RMS difference of 2.1204e-9. For Figure S4, the first 5 fs of the L = 0 trajectory reproduced the archived population and rate. The independent dense reference check agreed with the direct matrix exponential to a phase-aligned error of about 1.04e-15. The recreated 801-by-801 matrix agreed with the archive to about 9.31e-25 Hartree.
- For Figure S1, the complete independent calculation reproduced the four archived terminal MSE values. For Figure S2, a short run exercised the controller, the conditional estimator, and the reference checks.
