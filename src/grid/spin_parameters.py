# Shared spin-model inputs and analytic checks
#
# Read the archived potential table to recover the spin splitting, spin coupling, and common
# oscillator curvature.

"""Audit the archived spin model with the unchanged StochDyson grid solver."""
import importlib.util
import math
import os
from pathlib import Path
import sys

import numpy as np

SOURCE = Path(__file__).resolve().parent
SPIN = SOURCE.parents[1] / "cases" / "spin" / "inputs"
PES = SPIN / "spin_two_level_reaction_coordinate.csv"
ARCHIVE = SPIN / "archived_exact_observables.csv"
sys.dont_write_bytecode = True
os.environ["POISSON_V1_HI_WORKERS"] = "1"
os.environ["POISSON_V1_REPLICA_WORKERS"] = "1"
os.environ["POISSON_V1_FFT_WORKERS"] = "1"
spec = importlib.util.spec_from_file_location("stochdyson_audit_grid_solver", SOURCE / "tully_poisson_v1.py")
solver = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = solver
spec.loader.exec_module(solver)

config = dict(
    grid=dict(xmin=-10., xmax=10., nx=200, mass=2000.),
    initial_state=dict(state_index=0, x0=0., p0=0., sigma=.71),
    simulation=dict(tmax=50., seed=12345, exact_dt=.05),
    model=dict(kind="external_1d_two_state", path=str(PES), format="csv",
               interpolation="linear", columns=dict(x="x", diagonal=["V11", "V22"], couplings=[[0,1,"V12"]])),
    algorithm=dict(mu_target=.3, dt_min=.01, dt_max=.05, scale=6., floor=0.,
                   clip_min=1e-6, clip_max=.4, ntraj_hi=0, gap_refine=False,
                   eta_threshold=.20, refine_factor=.5, ess_threshold=.60,
                   resampling_enabled=False),
)
potential = np.genfromtxt(PES, delimiter=",", names=True)
m = config["grid"]["mass"]
width_input = config["initial_state"]["sigma"]
# Fit the mean of the two diabatic potentials to recover the nuclear curvature.
curvature = 2 * np.polyfit(potential["x"], (potential["V11"]+potential["V22"])/2, 2)[0]
coupling = float(potential["V12"][0])
gap = float(potential["V22"][0] - potential["V11"][0])
omega = math.sqrt(curvature/m)
electronic = math.hypot(coupling, gap/2)
assert np.allclose(potential["V22"]-potential["V11"], gap, atol=1e-14, rtol=0)
assert np.all(potential["V12"] == coupling)

# Evaluate the exact position standard deviation of the initial Gaussian under harmonic
# propagation.
# t — Propagation time or interval in atomic units for this evaluation.
def analytic_width(t):
    return np.sqrt(width_input**2/2*np.cos(omega*t)**2
                   + np.sin(omega*t)**2/(2*m*m*omega*omega*width_input**2))

# Evaluate the analytical population of the second state in the fixed spin Hamiltonian.
# t — Propagation time or interval in atomic units for this evaluation.
def analytic_pop2(t):
    return (coupling/electronic)**2 * np.sin(electronic*t)**2
