# Dense Newns–Anderson and Figure S4

The L = 0 configuration and the `dense_poisson_si.py` solver are from the archived production rerun. Exact uses structured Chebyshev propagation of the full Hamiltonian. First-order star and metal–metal terms use separate channel samples. Four conditional Poisson histories per block sample the higher orders, with separate star and metal–metal counts within each event operator.

    python -B tools/run_newns_dense.py smoke
    python -B tools/run_newns_dense.py validate
    python -B tools/run_newns_dense.py dynamics
    python -B tools/run_newns_dense.py timing
    python -B tools/run_newns_dense.py matrix

The short run compares the first 5 fs with the archived trajectory. Independent validation compares a small structured Chebyshev run with a sparse-matrix exponential. The matrix command generates the electronic potential slice for panel a. The complete matrix is archived in `reference/Hamiltonian_matrix_L0_Hartree.csv.gz`. Panels b–d use `dense_si_timeseries.csv`. Panels e and f use `dense_cpu_scaling.csv`.

    python -B src/newns_dense/make_dense_si_figures.py --production-dir cases/newns_dense/reference --scaling-dir cases/newns_dense/reference --outdir cases/newns_dense/work/plots

The L = 0 archive has population RMS error 0.00312028, largest population deviation 0.00464162, and terminal cumulative wavefunction RMS error 0.136509.
