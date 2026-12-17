# Source guide

Module headers outline the calculation performed by each file. Function comments describe the inputs and the operation performed, and comments at the main call sites explain the order of the numerical steps. The YAML inputs define the units and meanings of their settings next to the supplied values.

## Coordinate-grid solver

Start with run_poisson_v1.py and the production input in the desired case. In tully_poisson_v1.py, the grid and potential builders construct the diabatic Hamiltonian, apply_kinetic_half performs the Fourier kinetic update, and propagate_exact_split provides the deterministic reference. build_base_and_residual separates the reference potential from the sampled couplings. choose_block_dt sets the block duration and rates. propagate_block_v1 combines deterministic zero- and one-event sectors with the compensated mean of the conditional high-order histories. Each history alternates propagate_base and apply_residual_edge_event.

The archived solver version is retained for the Rabi and Cr(CO)5 inputs. Separate Tully scan code wraps the propagation with absorbing half steps, carries survival and absorber losses separately, and reports adiabatic-state channel probabilities. The prescribed long- and short-block time traces are executed by the case driver.

## Newns–Anderson solvers

The star-coupled solver's ActiveSpace class builds the coupled active block. ChebyshevPropagator applies its exponential to wavefunction vectors. The diagnostics and segmented drivers record the applied sampling budgets, rate, ESS, and wavefunction errors. The dense variant uses a structured full Hamiltonian action for the deterministically propagated reference and separate star and metal–metal residual proposals. The dense dynamics driver calls dense_poisson_si.py. The activeL_edge_sampling.py module supplies the dense coupling definition.
