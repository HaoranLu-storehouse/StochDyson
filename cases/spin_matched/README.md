# Matched two-state convergence and Figure S1

The independent 10-a.u. check uses the matched spin parameters in `inputs/production.json`. The package includes the extracted numeric values from [Yan, Lan, and Shao's Figure S1](https://doi.org/10.1021/acs.jpclett.6c02643). The comparison distinguishes the digitized points, the analytic all-order estimator scaling, and the simulated hybrid MSE.

    python -B cases/spin_matched/simulate.py --smoke
    python -B cases/spin_matched/simulate.py
    python -B cases/spin_matched/plot.py cases/spin_matched/work/spin_check.json cases/spin_matched/work/Figure_S3.pdf

`reference/spin_check.json` contains the archived comparison. Users with the published Supporting Information may pass `--source-figure` with a 235-dpi PNG of its PDF page 8 to repeat the digitization.
