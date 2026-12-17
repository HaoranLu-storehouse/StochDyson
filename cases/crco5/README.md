# Cr(CO)5 Jahn–Teller relaxation and Figure 4

The production YAML and NPZ define the original 1000-fs two-dimensional, three-state calculation. The potential grid is in Hartree. `generate_potential.py` documents its construction. The Exact benchmark uses the same grid and initial state.

    python -B tools/run_archived_grid.py crco5 --smoke
    python -B tools/run_archived_grid.py crco5 --mode both

Use `--mode exact` for the reference alone. The short check compares the Exact population prefix with the archive and exercises sampled propagation with four paths. The model cuts supply panel b. Exact and PP400 traces provide populations and nuclear moments for panels c–e. Positions `x` and `y` correspond to the relaxation and branching coordinates, respectively. Panel f uses the normalized ESS and cumulative wavefunction error.
