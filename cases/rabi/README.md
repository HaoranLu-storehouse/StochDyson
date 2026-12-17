# Rabi benchmark and Figure S3a

`inputs/production.yaml` and the supplied diabatic potential table give the representative trajectories. The archived launch center is +6 bohr. The figure uses the reflected mean coordinate and 1.414 times the position standard deviation. `reference/origin_Rabi.csv` includes the figure columns. The potential table retains the archived constant diabatic offsets.

    python -B tools/run_archived_grid.py rabi --smoke
    python -B tools/run_archived_grid.py rabi

The model profile supplies the top panel and the Exact and PP400 histories supply the middle panels. `reference/Figure_S1.png` contains the assembled figure.
