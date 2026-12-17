# StochDyson numerical reproducibility package

This package accompanies the revision of *Low-Order-Exact Poissonized Dyson Dynamics for Scalable Nonadiabatic Quantum Propagation*. It contains solver sources, production inputs, figure data, and replay commands. The numerical cases use paths relative to this package.

## Installation

Use Python 3.10 or later. Activate a virtual environment and run the following commands from this directory.

    python -m pip install -r requirements.txt
    python -B cases/spin/simulate.py --smoke
    python -B tools/verify_reference_data.py

Install `requirements-plot.txt` for the plotting scripts. Origin is unnecessary for the numerical runs.

## Find a calculation

| Figure or calculation | Inputs and commands | Numerical output |
| --- | --- | --- |
| Figure 1 | Workflow schematic | No simulation data |
| Figure 2 | [Spin two-state](cases/spin/README.md) | Time traces, terminal complex amplitudes, reference refinement |
| Figure 3 | [Tully III](cases/tully3/README.md) | Matched-block dynamics, separate short-block width, scattering |
| Figure 4 | [Cr(CO)5](cases/crco5/README.md) | Populations, nuclear moments, ESS, wavefunction error |
| Figure 5 | [Star-coupled Newns–Anderson](cases/newns_star/README.md) | Full and sampled dynamics, active-space sweep, timing |
| Figure S1 | [Matched two-state convergence check](cases/spin_matched/README.md) | Terminal MSE and all-order baseline comparison |
| Figure S2 | [Two-state parameter sensitivity](cases/spin_sensitivity/README.md) | Rate and block-intensity sweeps with per-replica errors |
| Figure S3(a) | [Rabi](cases/rabi/README.md) | Archived time traces and model potentials |
| Figure S3(b) | [Tully I](cases/tully1/README.md) | Time traces and scattering |
| Figure S3(c) | [Tully II](cases/tully2/README.md) | Time traces and scattering |
| Figure S4 | [Dense Newns–Anderson](cases/newns_dense/README.md) | L = 0 dynamics, matrix, timing and sample counts |

## Source and output layout

- `src/grid` contains the current split-operator grid solver and conditional Poisson sampler.
- `src/grid_archived` retains the solver for the Cr(CO)5 and representative Rabi trajectories.
- `src/tully` contains the open-boundary scan and its numerical kernels.
- `src/newns_star` and `src/newns_dense` contain the respective Newns–Anderson solvers. Run their entry points separately because some module names overlap.
- `cases/*/inputs` contains the case inputs, potential tables, or block schedules. `cases/*/reference` contains the numerical figure data.
- `cases/*/work` is created by the replay commands. Tully scattering and the Newns trajectories retain checkpoints. Move a prior work directory aside before restarting with changed parameters.

See the [source guide](docs/SOURCE_GUIDE.md), [data provenance](docs/PROVENANCE.md), and [verification results](docs/VERIFICATION.md). Complete runs can be expensive. Short checks exercise the solver, while the production commands use the original modeled interval and sampling settings. Timing values depend on hardware and threading.
