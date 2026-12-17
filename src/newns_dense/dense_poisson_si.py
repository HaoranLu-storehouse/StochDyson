# Conditional Dyson–Poisson propagation for dense Newns–Anderson
#
# Split the molecule–metal star couplings from the metal–metal kernel for importance sampling.
# Evaluate the active reference with Chebyshev propagation and the full reference with the
# structured Hamiltonian action.

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml
from scipy.special import jv

from newns_anderson_linear import (
    AU_TO_FS,
    EV_TO_HARTREE,
    FS_TO_AU,
    ActiveSpace,
    ChebyshevPropagator,
    HybridSettings,
    NewnsAndersonModel,
    _poisson_tail_ge2,
    model_from_config,
    sample_poisson_conditioned_ge2,
    state_observables,
    systematic_sample,
)
from activeL_edge_sampling import DenseCoupling, GeneralActiveSpace


# Return the Euclidean norm of a wavefunction in the oscillator basis.
# psi — Current complex electronic–nuclear wavefunction.
def _norm(psi: np.ndarray) -> float:
    return float(np.sqrt(np.vdot(psi.ravel(), psi.ravel()).real))


# Align the two complex states by one global phase and measure their relative distance.
# psi — Current complex electronic–nuclear wavefunction.
# ref — Deterministic reference state to use for comparison.
def phase_aligned_error(psi: np.ndarray, ref: np.ndarray) -> float:
    n1, n2 = _norm(psi), _norm(ref)
    if n1 <= 1e-15 or n2 <= 1e-15:
        return float('nan')
    a = psi / n1
    b = ref / n2
    ov = np.vdot(b.ravel(), a.ravel())
    phase = ov / abs(ov) if abs(ov) > 1e-15 else 1.0 + 0.0j
    return _norm(a - phase * b)


# Model-independent solver and sampling controls for the dense Newns–Anderson case.
@dataclass
class DenseSISettings:
    # Final time in femtoseconds.
    tmax_fs: float = 200.0
    # Length of a propagation block in femtoseconds.
    block_fs: float = 0.1
    # Interval between recorded time points in femtoseconds.
    output_fs: float = 1.0
    # Number of metal levels selected into the active space.
    active_L: int = 16
    # Fixed aggregate first-order sample budget for the dense solver.
    n_low: int = 800
    # Alternative aggregate first-order budget per metal level.
    n_low_per_state: float = 0.0
    # Fixed sample count for the first-order star term.
    star_first_order_samples: int = 800
    # Fixed sample count for the first-order dense term.
    dense_first_order_samples: int = 800
    # Alternative first-order star sample count per metal level.
    star_first_order_samples_per_state: float = 0.0
    # Alternative first-order dense sample count per metal level.
    dense_first_order_samples_per_state: float = 0.0
    # Fraction assigned to star terms when splitting the aggregate first-order budget.
    star_fraction: float = 0.5
    # Number of equal time strata for first-order event times.
    time_strata: int = 2
    # Conditional high-order histories per block replica.
    n_hi: int = 4
    # Number of independent samples of the block correction.
    replicas_per_block: int = 1
    # Fixed aggregate number of samples within one high-order event.
    high_order_event_samples: int = 800
    # Alternate aggregate event budget per metal level.
    high_order_event_samples_per_state: float = 0.0
    # Fixed star-channel samples within one high-order event.
    star_high_event_samples: int = 800
    # Fixed dense-pair samples within one high-order event.
    dense_high_event_samples: int = 800
    # Alternate star event sample budget per metal level.
    star_high_event_samples_per_state: float = 0.0
    # Alternate dense event sample budget per metal level.
    dense_high_event_samples_per_state: float = 0.0
    # Converts residual interaction strength into a proposed event rate.
    lambda_scale: float = 8.0
    # Lower bound of the realized dimensionless intensity.
    mu_min: float = 0.01
    # Upper bound of the realized dimensionless intensity.
    mu_max: float = 0.8
    # Fraction of the proposal probability reserved for the uniform component.
    probability_uniform_mix: float = 0.05
    # Energy width of the detuning envelope in eV.
    probability_broadening_ev: float = 0.15
    # Initialization seed for NumPy random streams.
    seed: int = 20260815
    # Truncation tolerance for the reference or active-space Chebyshev expansion.
    cheb_tol: float = 1e-10
    # Chebyshev tolerance for the full deterministic reference.
    exact_tol: float = 2e-12
    # Normalize the complete updated wavefunction at each block boundary.
    normalize_block: bool = True


# Apply the dense energy-local kernel using its matrix structure and the oscillator basis.
# Matrix-free full dense Hamiltonian including the oscillator operators.
class StructuredDenseHamiltonian:
    """Full Newns-Anderson Hamiltonian with formally dense metal-metal coupling.

    The metal-metal block is never stored.  For the exponential energy-local kernel
    W_ab = pref*r^{|a-b|}, its action is evaluated by two recurrences in O(NK).
    This structured exact action is used only to generate the deterministic reference.
    The stochastic production algorithm samples individual metal-metal edges instead.
    """

    # Prepare the full dense Hamiltonian action from the oscillator basis and the exponential
    # metal–metal kernel.
    # model — Model name or constructed Hamiltonian object used by this function.
    # dense — Exponential metal–metal coupling specification.
    def __init__(self, model: NewnsAndersonModel, dense: DenseCoupling):
        self.model = model
        self.dense = dense
        self.N = model.nmetal
        self.K = model.nbasis
        self.de = model.metal_energy_spacing()
        self.sigma = dense.sigma_au
        self.pref = dense.gamma_au * self.de / (2.0 * self.sigma)
        self.r = math.exp(-self.de / self.sigma)
        self.v = model.couplings.astype(np.complex128)

        # Safe spectral interval.  Diagonal block extrema are enlarged by the
        # operator norms of the star coupling and the dense metal-metal block.
        hc_eval = np.linalg.eigvalsh(model.hc.toarray())
        diag_min = min(float(hc_eval[0]), float(np.min(model.hn_diag) + np.min(model.energies)))
        diag_max = max(float(hc_eval[-1]), float(np.max(model.hn_diag) + np.max(model.energies)))
        star_norm = float(np.linalg.norm(self.v))
        # max absolute row sum of W (exact upper bound on ||W||_2 for Hermitian W)
        idx = np.arange(self.N)
        left = self.pref * self.r * (1.0 - self.r ** idx) / max(1e-300, 1.0 - self.r)
        right_count = self.N - 1 - idx
        right = self.pref * self.r * (1.0 - self.r ** right_count) / max(1e-300, 1.0 - self.r)
        dense_norm_bound = float(np.max(left + right)) if self.N > 1 else 0.0
        off_bound = star_norm + dense_norm_bound
        pad = 1e-8
        self.emin = diag_min - off_bound - pad
        self.emax = diag_max + off_bound + pad
        self.center = 0.5 * (self.emax + self.emin)
        self.radius = 0.5 * (self.emax - self.emin)

    # Apply the energy-local dense kernel to the metal-channel amplitudes using recurrences.
    # x — Oscillator amplitudes on the metallic states, with shape metal levels by basis
    #     functions.
    def dense_metal_action(self, x: np.ndarray) -> np.ndarray:
        """Return W@x for x shape (N,K) in O(NK)."""
        if self.N <= 1 or self.pref == 0.0:
            return np.zeros_like(x)
        left = np.zeros_like(x)
        right = np.zeros_like(x)
        for i in range(1, self.N):
            left[i] = self.r * (x[i - 1] + left[i - 1])
        for i in range(self.N - 2, -1, -1):
            right[i] = self.r * (x[i + 1] + right[i + 1])
        return self.pref * (left + right)

    # Apply the full vibronic Hamiltonian, including the dense kernel, to a wavefunction array.
    # psi — Current complex electronic–nuclear wavefunction.
    def apply(self, psi: np.ndarray) -> np.ndarray:
        p = np.asarray(psi, dtype=np.complex128)
        squeeze = p.ndim == 2
        if squeeze:
            p = p[None, ...]
        if p.ndim != 3:
            raise ValueError('psi must be (E,K) or (B,E,K)')
        out = np.zeros_like(p)
        for b in range(p.shape[0]):
            d = p[b, 0]
            m = p[b, 1:]
            out[b, 0] = self.model.hc @ d + np.sum(np.conjugate(self.v)[:, None] * m, axis=0)
            out[b, 1:] = (
                (self.model.hn_diag[None, :] + self.model.energies[:, None]) * m
                + self.v[:, None] * d[None, :]
                + self.dense_metal_action(m)
            )
        return out[0] if squeeze else out


# Advance the deterministic reference through a Chebyshev recurrence of matrix-vector products.
# Chebyshev exponential action using the structured dense Hamiltonian.
class StructuredChebyshevPropagator:
    # Bind a matrix-free Hamiltonian and compute the spectral rescaling for Chebyshev
    # propagation.
    # op — Structured matrix-vector operator used by the Chebyshev recurrence.
    # tol — Numerical tolerance for the specified recurrence or check.
    def __init__(self, op: StructuredDenseHamiltonian, tol: float = 2e-12):
        self.op = op
        self.tol = float(tol)
        self.center = op.center
        self.radius = max(op.radius, 1e-14)
        self.max_order_seen = 0

    # Apply the rescaled Hamiltonian in the Chebyshev recurrence.
    # x — State vector to which the scaled Hamiltonian is applied.
    def scaled_apply(self, x: np.ndarray) -> np.ndarray:
        return (self.op.apply(x) - self.center * x) / self.radius

    # Select the expansion length by monitoring the Bessel coefficients of the exponential.
    # z — Dimensionless Chebyshev expansion argument, equal to the spectral half-width times the
    #     propagation interval.
    def _order(self, z: float) -> int:
        az = abs(z)
        if az < 1e-14:
            return 0
        mmax = int(max(24, math.ceil(az + 12.0 * az ** (1.0 / 3.0) + 24.0)))
        consecutive = 0
        for m in range(mmax + 1):
            if m > az and abs(jv(m, z)) < self.tol * 0.05:
                consecutive += 1
                if consecutive >= 6:
                    return m
            else:
                consecutive = 0
        return mmax

    # Apply the structured Hamiltonian exponential by recurrence for one time interval.
    # psi — Current complex electronic–nuclear wavefunction.
    # dt — Duration of this propagation interval in atomic units.
    def apply(self, psi: np.ndarray, dt: float) -> np.ndarray:
        if abs(dt) < 1e-16:
            return np.asarray(psi, dtype=np.complex128).copy()
        z = self.radius * dt
        order = self._order(z)
        self.max_order_seen = max(self.max_order_seen, order)
        t0 = np.asarray(psi, dtype=np.complex128)
        if order == 0:
            return np.exp(-1j * self.center * dt) * t0
        t1 = self.scaled_apply(t0)
        result = jv(0, z) * t0 + 2.0 * (-1j) * jv(1, z) * t1
        for m in range(2, order + 1):
            t2 = 2.0 * self.scaled_apply(t1) - t0
            result = result + 2.0 * ((-1j) ** m) * jv(m, z) * t2
            t0, t1 = t1, t2
        return np.exp(-1j * self.center * dt) * result


# Residual coupling actions and proposal distributions after active couplings are removed.
class DenseResidualSampling:
    """Residual edge bookkeeping without enumerating O(N^2) metal-metal pairs."""

    # Prepare the star and dense residual distributions after the active couplings have been
    # removed.
    # model — Model name or constructed Hamiltonian object used by this function.
    # space — Active-space reference propagator used by the residual sampler.
    # dense — Exponential metal–metal coupling specification.
    # uniform_mix — Probability weight assigned to a uniform component of the proposal.
    # broadening_ev — Energy broadening of the detuning weights in eV.
    def __init__(self, model: NewnsAndersonModel, space: GeneralActiveSpace, dense: DenseCoupling,
                 uniform_mix: float = 0.05, broadening_ev: float = 0.15):
        self.model = model
        self.space = space
        self.dense = dense
        self.N = model.nmetal
        self.active = set(int(x) for x in space.active_metal)
        self.residual = space.residual_metal
        self.uniform_mix = float(uniform_mix)
        self.broadening = float(broadening_ev) * EV_TO_HARTREE
        self.de = model.metal_energy_spacing()
        self.sigma = dense.sigma_au
        self.pref = dense.gamma_au * self.de / (2.0 * self.sigma)
        self.r = math.exp(-self.de / self.sigma)
        self.h_by_d, self.pd_all, self.z_all = dense.distance_distribution(model)
        # Remove active-active dense edges because they are already in H0^(L).
        zaa = 0.0
        act = list(sorted(self.active))
        for ii in range(len(act)):
            for jj in range(ii + 1, len(act)):
                zaa += abs(self.coupling_pair(act[ii], act[jj]))
        self.z_dense = max(0.0, float(self.z_all - zaa))
        # Exact allowed-pair distance distribution after removing active-active edges.
        aa_by_d = np.zeros(max(0, self.N - 1), dtype=float)
        for ii in range(len(act)):
            for jj in range(ii + 1, len(act)):
                aa_by_d[abs(act[ii] - act[jj]) - 1] += 1.0
        allowed_mult = np.arange(self.N - 1, 0, -1, dtype=float) - aa_by_d
        allowed_weights = allowed_mult * np.abs(self.h_by_d)
        self.pd_allowed = allowed_weights / np.sum(allowed_weights) if np.sum(allowed_weights) > 0 else np.zeros_like(allowed_weights)
        self.allowed_mult_by_d = allowed_mult
        self.z_star = float(np.sum(np.abs(model.couplings[self.residual])))
        self.z_total = self.z_star + self.z_dense
        self.active_full_to_local = {0: 0}
        for pos, m in enumerate(space.active_metal, start=1):
            self.active_full_to_local[int(m) + 1] = pos
        self.row_z = self._build_row_z()

    # Evaluate the coupling between two metal indices from their separation.
    # a — Zero-based metal index of the first pair endpoint.
    # b — Zero-based metal index of the second pair endpoint.
    def coupling_pair(self, a: int, b: int) -> float:
        if a == b:
            return 0.0
        return float(self.pref * math.exp(-abs(a - b) * self.de / self.sigma))

    # Apply the energy-local dense kernel to the metal-channel amplitudes using recurrences.
    # metal — Metal-channel oscillator amplitudes to which the dense kernel is applied.
    def dense_metal_action(self, metal: np.ndarray) -> np.ndarray:
        if self.N <= 1:
            return np.zeros_like(metal)
        left = np.zeros_like(metal)
        right = np.zeros_like(metal)
        for i in range(1, self.N):
            left[i] = self.r * (metal[i - 1] + left[i - 1])
        for i in range(self.N - 2, -1, -1):
            right[i] = self.r * (metal[i + 1] + right[i + 1])
        y = self.pref * (left + right)
        # Active-active edges belong to H0 and must be removed from H_R.
        act = list(sorted(self.active))
        for ii in range(len(act)):
            a = act[ii]
            for jj in range(ii + 1, len(act)):
                b = act[jj]
                h = self.coupling_pair(a, b)
                y[a] -= h * metal[b]
                y[b] -= h * metal[a]
        return y

    # Apply the residual Hamiltonian explicitly through the structured star and dense actions.
    # psi — Current complex electronic–nuclear wavefunction.
    def residual_action(self, psi: np.ndarray) -> np.ndarray:
        out = np.zeros_like(psi)
        if self.residual.size:
            v = self.model.couplings[self.residual]
            out[0] = np.sum(np.conjugate(v)[:, None] * psi[self.residual + 1], axis=0)
            out[self.residual + 1] += v[:, None] * psi[0][None, :]
        out[1:] += self.dense_metal_action(psi[1:])
        return out

    # Evaluate the residual-action norm divided by the state norm to set the Poisson rate.
    # psi — Current complex electronic–nuclear wavefunction.
    def residual_strength(self, psi: np.ndarray) -> float:
        den = _norm(psi)
        if den <= 1e-15:
            return 0.0
        return _norm(self.residual_action(psi)) / den

    # Build categorical probabilities for the molecular–metal couplings in the residual set.
    # psi — Current complex electronic–nuclear wavefunction.
    # dt — Duration of this propagation interval in atomic units.
    def star_probabilities(self, psi: np.ndarray, dt: float) -> np.ndarray:
        if self.residual.size == 0:
            return np.zeros(0)
        det = np.abs(self.model.vertical_detunings()[self.residual])
        eff = np.sqrt(det * det + self.broadening * self.broadening)
        envelope = np.minimum(abs(dt), 2.0 / np.maximum(eff, 1e-14))
        dnorm = _norm(psi[0])
        jnorm = np.sqrt(np.sum(np.abs(psi[self.residual + 1]) ** 2, axis=1).real)
        score = np.abs(self.model.couplings[self.residual]) * envelope * (dnorm + jnorm + 1e-14)
        if not np.any(score > 0):
            score = np.ones_like(score)
        p = score / np.sum(score)
        mix = float(np.clip(self.uniform_mix, 0.0, 1.0))
        p = (1.0 - mix) * p + mix / p.size
        return p / np.sum(p)

    # Draw unordered metal–metal pairs and evaluate the corresponding marginal proposal
    # probabilities.
    # m — Number of metal–metal pairs requested in this sample.
    # rng — NumPy random generator carrying the current run's random stream.
    def sample_dense_pairs(self, m: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if m <= 0 or self.z_dense <= 0.0:
            return (np.zeros(0, int), np.zeros(0, int), np.zeros(0), np.zeros(0))
        aa: List[int] = []
        bb: List[int] = []
        hh: List[float] = []
        pp: List[float] = []
        # Systematic sampling over the *allowed* energy-separation distribution.
        # For a selected distance d, the start index is uniform over allowed pairs,
        # so the exact marginal pair probability is |W_ab|/Z_dense.
        ddraw = list((systematic_sample(self.pd_allowed, m, rng) + 1).astype(int))
        for d0 in ddraw:
            d = int(d0)
            while True:
                a = int(rng.integers(0, self.N - d))
                b = a + d
                if not (a in self.active and b in self.active):
                    break
            h = self.coupling_pair(a, b)
            aa.append(a); bb.append(b); hh.append(h); pp.append(abs(h) / self.z_dense)
        return np.asarray(aa), np.asarray(bb), np.asarray(hh), np.asarray(pp)

    # Sum the magnitudes of couplings incident on a metal index in the full dense kernel.
    # j — Zero-based index of the metal state whose full row is summed.
    def _full_dense_row_sum(self, j: int) -> float:
        if self.N <= 1:
            return 0.0
        left = self.pref * self.r * (1.0 - self.r ** j) / max(1e-300, 1.0 - self.r)
        nr = self.N - 1 - j
        right = self.pref * self.r * (1.0 - self.r ** nr) / max(1e-300, 1.0 - self.r)
        return float(left + right)

    # Build the normalizers for the directed residual proposals of each electronic state.
    def _build_row_z(self) -> np.ndarray:
        # Full electronic indices: 0=molecule; 1..N=metal.
        z = np.zeros(self.N + 1, dtype=float)
        z[0] = self.z_star
        for j in range(self.N):
            dense_z = self._full_dense_row_sum(j)
            if j in self.active:
                for a in self.active:
                    if a != j:
                        dense_z -= abs(self.coupling_pair(j, a))
                star = 0.0
            else:
                star = abs(self.model.couplings[j])
            z[j + 1] = max(0.0, dense_z) + star
        return z

    # Draw an allowed energy-index separation from the truncated geometric law.
    # maxd — Largest allowed separation in the sampled geometric distribution.
    # rng — NumPy random generator carrying the current run's random stream.
    def _sample_truncated_geometric_distance(self, maxd: int, rng: np.random.Generator) -> int:
        if maxd <= 1:
            return 1
        r = self.r
        u = rng.random()
        # P(D<=d)=(1-r^d)/(1-r^maxd), d=1..maxd
        val = 1.0 - u * (1.0 - r ** maxd)
        d = int(math.ceil(math.log(max(val, 1e-300)) / math.log(r)))
        return min(max(1, d), maxd)

    # Draw a directed residual coupling and its proposal probability from the current source
    # state.
    # jfull — Electronic index of the source channel in the full basis.
    # rng — NumPy random generator carrying the current run's random stream.
    def sample_outgoing(self, jfull: int, rng: np.random.Generator) -> Tuple[int, complex, float]:
        """Sample one directed residual matrix element H_{i,j} from column j.

        Returns (ifull, hij, q(i|j)).  q is proportional to |H_ij| over the
        residual couplings leaving j, so |hij|/q equals the row/column 1-norm.
        """
        zj = float(self.row_z[jfull])
        if zj <= 0.0:
            raise RuntimeError('No residual outgoing edge from selected state')
        if jfull == 0:
            w = np.abs(self.model.couplings[self.residual])
            p = w / np.sum(w)
            loc = int(rng.choice(self.residual.size, p=p))
            m = int(self.residual[loc])
            h = complex(self.model.couplings[m])  # H_{m,d}
            return m + 1, h, float(abs(h) / zj)

        j = jfull - 1
        star_w = 0.0 if j in self.active else abs(self.model.couplings[j])
        dense_w = max(0.0, zj - star_w)
        if star_w > 0.0 and rng.random() < star_w / zj:
            h = complex(np.conjugate(self.model.couplings[j]))  # H_{d,j}
            return 0, h, float(abs(h) / zj)

        # Dense neighbor sampled from the full exponential row and, only for an
        # active input state, rejected if the neighbor is also active. This gives
        # the exact conditional distribution over residual dense edges.
        while True:
            left_full = self.pref * self.r * (1.0 - self.r ** j) / max(1e-300, 1.0 - self.r)
            nr = self.N - 1 - j
            right_full = self.pref * self.r * (1.0 - self.r ** nr) / max(1e-300, 1.0 - self.r)
            total_full = left_full + right_full
            if total_full <= 0.0:
                if star_w > 0.0:
                    h = complex(np.conjugate(self.model.couplings[j]))
                    return 0, h, float(abs(h) / zj)
                raise RuntimeError('No dense residual neighbor')
            go_left = rng.random() < left_full / total_full
            maxd = j if go_left else nr
            d = self._sample_truncated_geometric_distance(maxd, rng)
            i = j - d if go_left else j + d
            if j in self.active and i in self.active:
                continue
            h = complex(self.coupling_pair(i, j))
            return i + 1, h, float(abs(h) / zj)


# Path representation with a coupled active block and one residual component.
@dataclass
class CompactPathState:
    # Oscillator amplitudes on the coupled active electronic components.
    active: np.ndarray  # (L+1,K)
    # Electronic index of a retained residual component when present.
    far_index: Optional[int] = None  # metal index 0..N-1, residual only
    # Oscillator amplitudes of the retained residual component.
    far_amp: Optional[np.ndarray] = None


# Keep star and metal–metal residual proposals separate.
# This implementation evaluates the low-order contributions and the conditional high-order sector.
# Dense conditional Dyson–Poisson block propagation and path diagnostics.
class DensePoissonSimulator:
    # Initialize the reference propagator, independent random generator, and residual sampler
    # for Figure S2.
    # model — Model name or constructed Hamiltonian object used by this function.
    # dense — Exponential metal–metal coupling specification.
    # settings — Validated physical or numerical options for this case.
    def __init__(self, model: NewnsAndersonModel, dense: DenseCoupling, settings: DenseSISettings):
        self.model = model
        self.dense = dense
        self.settings = settings
        active = model.choose_active_metal_states(settings.active_L)
        self.space = GeneralActiveSpace(model, active, dense=dense, cheb_tol=settings.cheb_tol)
        self.res = DenseResidualSampling(model, self.space, dense,
                                         uniform_mix=settings.probability_uniform_mix,
                                         broadening_ev=settings.probability_broadening_ev)
        # Initialize the reproducible random stream from the case or worker seed.
        self.rng = np.random.default_rng(settings.seed)
        self.path_masses: List[float] = []
        self.path_orders: List[int] = []
        self.profile: Dict[str, float] = {'first_order_s':0.0,'high_order_s':0.0,'zero_order_s':0.0}

    # Resolve the legacy aggregate first-order budget from fixed and per-state settings.
    def n_low(self) -> int:
        return max(int(self.settings.n_low), int(math.ceil(self.settings.n_low_per_state * self.model.nmetal)))

    # Resolve the separate first-order sample counts for star and dense residual terms.
    def first_order_counts(self) -> Tuple[int,int]:
        ms=max(int(self.settings.star_first_order_samples), int(math.ceil(self.settings.star_first_order_samples_per_state*self.model.nmetal)))
        md=max(int(self.settings.dense_first_order_samples), int(math.ceil(self.settings.dense_first_order_samples_per_state*self.model.nmetal)))
        if ms<=0 and md<=0:
            M=self.n_low(); fs=min(max(self.settings.star_fraction,0.0),1.0); ms=int(round(M*fs)); md=M-ms
        return max(0,ms),max(0,md)

    # Resolve the separate star and dense samples inside each high-order event.
    def high_event_counts(self) -> Tuple[int,int]:
        ms=max(int(self.settings.star_high_event_samples), int(math.ceil(self.settings.star_high_event_samples_per_state*self.model.nmetal)))
        md=max(int(self.settings.dense_high_event_samples), int(math.ceil(self.settings.dense_high_event_samples_per_state*self.model.nmetal)))
        if ms<=0 and md<=0:
            M=self.high_event_sample_count(); fs=min(max(self.settings.star_fraction,0.0),1.0); ms=int(round(M*fs)); md=M-ms
        return max(0,ms),max(0,md)

    # Accumulate time-stratified estimates of the single-insertion term for both classes of
    # residual coupling.
    # source — Input wavefunction or source data against which results are checked.
    # dt — Duration of this propagation interval in atomic units.
    # rng — NumPy random generator carrying the current run's random stream.
    def _first_order(self, source: np.ndarray, dt: float, rng: np.random.Generator) -> np.ndarray:
        t0 = time.perf_counter()
        Ms, Md = self.first_order_counts()
        if not self.res.residual.size: Ms=0
        if self.res.z_dense<=0: Md=0
        if Ms+Md <= 0:
            return np.zeros_like(source)

        pstar = self.res.star_probabilities(source, dt) if Ms else np.zeros(0)
        sdraw = systematic_sample(pstar, Ms, rng) if Ms else np.zeros(0, int)
        # Draw dense pairs separately from the star channels, retaining each pair's proposal
        # probability.
        da, db, dh, dp = self.res.sample_dense_pairs(Md, rng) if Md else (np.zeros(0,int),)*2 + (np.zeros(0),)*2

        nstrata = max(1, int(self.settings.time_strata))
        taus = (np.arange(nstrata) + rng.random(nstrata)) * (dt / nstrata)
        # Independently assign every sample to one random stratum, preserving a
        # uniform marginal event time over [0,dt].
        sstr = rng.integers(0, nstrata, size=Ms) if Ms else np.zeros(0, int)
        dstr = rng.integers(0, nstrata, size=Md) if Md else np.zeros(0, int)
        out = np.zeros_like(source)
        for q, tau in enumerate(taus):
            src_tau = self.space.propagate_full(source, float(tau))
            kick = np.zeros_like(source)
            if Ms:
                pos = np.nonzero(sstr == q)[0]
                for z in pos:
                    loc = int(sdraw[z]); m = int(self.res.residual[loc]); h = complex(self.model.couplings[m])
                    w = dt / (Ms * float(pstar[loc]))
                    kick[0] += (-1j * w * np.conjugate(h)) * src_tau[m + 1]
                    kick[m + 1] += (-1j * w * h) * src_tau[0]
            if Md:
                pos = np.nonzero(dstr == q)[0]
                for z in pos:
                    a = int(da[z]); b = int(db[z]); h = complex(dh[z]); p = float(dp[z])
                    w = dt / (Md * p)
                    kick[a + 1] += (-1j * w * h) * src_tau[b + 1]
                    kick[b + 1] += (-1j * w * np.conjugate(h)) * src_tau[a + 1]
            out += self.space.propagate_full(kick, dt - float(tau))
        self.profile['first_order_s'] += time.perf_counter() - t0
        return out

    # Propagate only the active slice of a block input up to the specified interaction time.
    # source — Input wavefunction or source data against which results are checked.
    # dt — Duration of this propagation interval in atomic units.
    def _active_component_at_time(self, source: np.ndarray, dt: float) -> np.ndarray:
        return self.space.propagate_active(source[self.space.active_electronic][None, ...], dt)[0]

    # Sample a nonzero source channel after accounting for its reference propagation.
    # source — Input wavefunction or source data against which results are checked.
    # tau — Sampled interaction time inside the current block, in atomic units.
    # rng — NumPy random generator carrying the current run's random stream.
    def _select_input_from_source_at_time(self, source: np.ndarray, tau: float, rng: np.random.Generator):
        # H0 preserves norms of residual metal components; only active components
        # need an actual active-space propagation before the event.
        act = self._active_component_at_time(source, tau)
        weights: List[float] = []
        labels: List[int] = []
        amps: List[np.ndarray] = []
        for loc, efull in enumerate(self.space.active_electronic):
            z = self.res.row_z[int(efull)]
            if z > 0:
                amp = act[loc]
                w = _norm(amp) * z
                if w > 0:
                    labels.append(int(efull)); amps.append(amp); weights.append(w)
        for m in self.res.residual:
            efull = int(m) + 1
            z = self.res.row_z[efull]
            if z <= 0:
                continue
            amp0 = source[efull]
            phase = np.exp(-1j * (self.model.hn_diag + self.model.energies[int(m)]) * tau)
            amp = amp0 * phase
            w = _norm(amp) * z
            if w > 0:
                labels.append(efull); amps.append(amp); weights.append(w)
        w = np.asarray(weights, dtype=float)
        if w.size == 0 or np.sum(w) <= 0:
            return None
        p = w / np.sum(w)
        k = int(rng.choice(w.size, p=p))
        return labels[k], amps[k], float(p[k])

    # Advance the coupled active components and the retained far-channel component of a compact
    # path state.
    # st — Compact wavefunction state with active amplitudes and a retained residual channel.
    # dt — Duration of this propagation interval in atomic units.
    def _propagate_compact(self, st: CompactPathState, dt: float) -> CompactPathState:
        active = self.space.propagate_active(st.active[None, ...], dt)[0]
        far_amp = st.far_amp
        if st.far_index is not None and far_amp is not None:
            m = int(st.far_index)
            far_amp = far_amp * np.exp(-1j * (self.model.hn_diag + self.model.energies[m]) * dt)
        return CompactPathState(active, st.far_index, far_amp)

    # Build the electronic labels, amplitudes, and selection weights available in a compact
    # state.
    # st — Compact wavefunction state with active amplitudes and a retained residual channel.
    def _compact_input_choices(self, st: CompactPathState):
        labels: List[int] = []
        amps: List[np.ndarray] = []
        weights: List[float] = []
        for loc, efull in enumerate(self.space.active_electronic):
            z = self.res.row_z[int(efull)]
            if z > 0:
                amp = st.active[loc]
                w = _norm(amp) * z
                if w > 0:
                    labels.append(int(efull)); amps.append(amp); weights.append(w)
        if st.far_index is not None and st.far_amp is not None:
            efull = int(st.far_index) + 1
            z = self.res.row_z[efull]
            if z > 0:
                w = _norm(st.far_amp) * z
                if w > 0:
                    labels.append(efull); amps.append(st.far_amp); weights.append(w)
        return labels, amps, np.asarray(weights, dtype=float)

    # Store one event output in the active or far slot according to its destination index.
    # ifull — Destination index in the full electronic basis.
    # amp_out — Oscillator amplitude placed on the destination electronic state.
    def _event_output_state(self, ifull: int, amp_out: np.ndarray) -> CompactPathState:
        active = np.zeros((self.space.L + 1, self.model.nbasis), dtype=np.complex128)
        if ifull in self.res.active_full_to_local:
            active[self.res.active_full_to_local[ifull]] = amp_out
            return CompactPathState(active)
        m = ifull - 1
        return CompactPathState(active, m, amp_out)

    # Resolve the legacy aggregate sample budget for a high-order residual action.
    def high_event_sample_count(self) -> int:
        return max(int(self.settings.high_order_event_samples),
                   int(math.ceil(self.settings.high_order_event_samples_per_state * self.model.nmetal)))

    # Apply a compensated estimate of the residual operator to the current wavefunction at one
    # event.
    # psi — Current complex electronic–nuclear wavefunction.
    # rng — NumPy random generator carrying the current run's random stream.
    def _sampled_residual_action(self, psi: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Unbiased O(N)-budget estimate of H_R psi for one Poisson event.

        Star and dense metal-metal residual edges are sampled independently and
        compensated exactly.  Using O(N) edge samples per event prevents the
        O(N^2) dense edge set from being enumerated while keeping event-level
        variance controlled.
        """
        Ms, Md = self.high_event_counts()
        if not self.res.residual.size: Ms=0
        if self.res.z_dense<=0: Md=0
        if Ms+Md <= 0:
            return np.zeros_like(psi)
        out=np.zeros_like(psi)
        if Ms:
            # Instantaneous action importance: coupling strength times amplitudes
            # on the two endpoints, with a uniform floor for full support.
            dnorm=_norm(psi[0])
            jnorm=np.sqrt(np.sum(np.abs(psi[self.res.residual+1])**2,axis=1).real)
            score=np.abs(self.model.couplings[self.res.residual])*(dnorm+jnorm+1e-14)
            if not np.any(score>0): score=np.ones_like(score)
            p=score/np.sum(score)
            mix=float(np.clip(self.settings.probability_uniform_mix,0.0,1.0))
            p=(1-mix)*p+mix/p.size; p/=np.sum(p)
            draw=systematic_sample(p,Ms,rng)
            counts=np.bincount(draw,minlength=self.res.residual.size).astype(float)
            nz=np.nonzero(counts)[0]
            for loc in nz:
                m=int(self.res.residual[loc]); h=complex(self.model.couplings[m])
                w=counts[loc]/(Ms*float(p[loc]))
                out[0]+=w*np.conjugate(h)*psi[m+1]
                out[m+1]+=w*h*psi[0]
        if Md:
            # Draw dense pairs separately from the star channels, retaining each pair's proposal
            # probability.
            a,b,h,p=self.res.sample_dense_pairs(Md,rng)
            # Aggregate repeated pair draws before applying the edge action.
            # M is only O(N), so a Python loop remains linear in the state count.
            for z in range(Md):
                aa=int(a[z]); bb=int(b[z]); hh=complex(h[z]); ww=1.0/(Md*float(p[z]))
                out[aa+1]+=ww*hh*psi[bb+1]
                out[bb+1]+=ww*np.conjugate(hh)*psi[aa+1]
        return out

    # Draw the conditional event count and ordered times, then apply the residual insertions
    # with intervening reference propagation.
    # source — Input wavefunction or source data against which results are checked.
    # dt — Duration of this propagation interval in atomic units.
    # lam — Total proposal rate in inverse atomic time units.
    # mu — Dimensionless Poisson intensity equal to the total rate times the block duration.
    # rng — NumPy random generator carrying the current run's random stream.
    def _one_high_order_path(self, source: np.ndarray, dt: float, lam: float, mu: float, rng: np.random.Generator) -> np.ndarray:
        # Draw the number of residual insertions conditioned on two or more events.
        n = sample_poisson_conditioned_ge2(mu, rng)
        self.path_orders.append(int(n))
        times = np.sort(rng.uniform(0.0, dt, size=n))
        state = self.space.propagate_full(source, float(times[0]))
        # Apply the sampled residual insertion and compensate using the block proposal rate.
        state = (-1j / lam) * self._sampled_residual_action(state, rng)
        prev = float(times[0])
        for ee in range(1, n):
            tau = float(times[ee])
            state = self.space.propagate_full(state, tau - prev)
            # Apply the sampled residual insertion and compensate using the block proposal rate.
            state = (-1j / lam) * self._sampled_residual_action(state, rng)
            prev = tau
        state = self.space.propagate_full(state, dt - prev)
        return state

    # Compute the compensated high-order mean and collect the path norms and event counts.
    # source — Input wavefunction or source data against which results are checked.
    # dt — Duration of this propagation interval in atomic units.
    # lam — Total proposal rate in inverse atomic time units.
    # mu — Dimensionless Poisson intensity equal to the total rate times the block duration.
    # rng — NumPy random generator carrying the current run's random stream.
    def _high_order(self, source: np.ndarray, dt: float, lam: float, mu: float, rng: np.random.Generator) -> np.ndarray:
        t0 = time.perf_counter()
        M = int(self.settings.n_hi)
        self.path_masses = []
        self.path_orders = []
        if M <= 0 or mu <= 0 or lam <= 0:
            return np.zeros_like(source)
        # Combine the conditional Poisson prefactor and the normalization of the M sampled
        # histories.
        weight = _poisson_tail_ge2(mu) / M
        acc = np.zeros_like(source)
        for _ in range(M):
            path = self._one_high_order_path(source, dt, lam, mu, rng)
            acc += path
            self.path_masses.append(abs(weight) * _norm(path))
        self.profile['high_order_s'] += time.perf_counter() - t0
        return weight * acc

    # Report the normalized effective sample size for the paths recorded in the last block.
    def block_ess(self) -> float:
        m = np.asarray(self.path_masses, dtype=float)
        if m.size == 0:
            return 1.0
        den = m.size * float(np.sum(m * m))
        return float(np.sum(m) ** 2 / den) if den > 0 else 1.0

    # Combine the reference term, first-order estimate, and conditional high-order estimate for
    # the current block.
    # psi — Current complex electronic–nuclear wavefunction.
    # dt — Duration of this propagation interval in atomic units.
    def block(self, psi: np.ndarray, dt: float) -> Tuple[np.ndarray, Dict[str,float]]:
        strength = self.res.residual_strength(psi)
        lam_raw = self.settings.lambda_scale * strength
        mu_raw = lam_raw * abs(dt)
        if strength <= 0:
            mu = lam = 0.0
        else:
            mu = min(self.settings.mu_max, max(self.settings.mu_min, mu_raw))
            lam = mu / abs(dt)
        t0 = time.perf_counter()
        psi0 = self.space.propagate_full(psi, dt)
        self.profile['zero_order_s'] += time.perf_counter() - t0
        reps = max(1, int(self.settings.replicas_per_block))
        corr = np.zeros_like(psi)
        all_masses: List[float] = []
        all_orders: List[int] = []
        for _ in range(reps):
            # Estimate the one-event term using the current block input and the residual
            # sampling budgets.
            psi1 = self._first_order(psi, dt, self.rng)
            # Evaluate the independent conditional histories with the selected block intensity.
            psih = self._high_order(psi, dt, lam, mu, self.rng)
            corr += psi1 + psih
            all_masses.extend(self.path_masses)
            all_orders.extend(self.path_orders)
        # Average the independently estimated corrections before adding the deterministic
        # reference.
        out = psi0 + corr / reps
        if self.settings.normalize_block:
            no = _norm(out)
            if no > 1e-15:
                out = out / no
        self.path_masses = all_masses
        self.path_orders = all_orders
        return out, {
            'residual_strength_au': strength,
            'lambda_au_inv': lam,
            'mu': mu,
            'ess_normalized': self.block_ess(),
            'mean_poisson_order': float(np.mean(self.path_orders)) if self.path_orders else 0.0,
            'max_poisson_order': int(max(self.path_orders)) if self.path_orders else 0,
        }


# Run the dense dynamics and optionally propagate its deterministic companion for error
# diagnostics.
# cfg — Parsed configuration for the model and numerical run.
# outdir — Output directory for numerical, plot, or checkpoint files.
# with_reference — Also propagate the deterministic full-Hamiltonian reference when true.
def run_production(cfg: dict, outdir: Path, with_reference: bool = True) -> dict:
    # Construct the Hamiltonian from the case input before starting the numerical loop.
    model = model_from_config(cfg)
    ds = DenseSISettings(**cfg.get('dense_si', {}))
    dense_cfg = cfg.get('dense_coupling', {})
    dense = DenseCoupling(gamma_au=float(dense_cfg.get('gamma_au', 0.004)), sigma_ev=float(dense_cfg.get('sigma_ev', 0.5)))
    sim = DensePoissonSimulator(model, dense, ds)

    dt = ds.block_fs * FS_TO_AU
    nblocks = int(round(ds.tmax_fs / ds.block_fs))
    out_every = max(1, int(round(ds.output_fs / ds.block_fs)))
    psi = model.psi0.copy()

    if with_reference:
        exact_op = StructuredDenseHamiltonian(model, dense)
        exact_prop = StructuredChebyshevPropagator(exact_op, tol=ds.exact_tol)
        ref = model.psi0.copy()
    else:
        exact_prop = None; ref = None

    rows: List[Dict[str,float]] = []
    sq = 0.0; nerr = 0
    stoch_cpu = 0.0; ref_cpu = 0.0
    last_diag = {'lambda_au_inv':0.0,'mu':0.0,'ess_normalized':1.0,'residual_strength_au':sim.res.residual_strength(psi),'mean_poisson_order':0.0,'max_poisson_order':0}

    # Record observables, sampling statistics, and the accumulated reference error at one output
    # time.
    # tfs — Current output time in femtoseconds.
    def record(tfs: float):
        nonlocal sq, nerr
        pop = state_observables(psi, model)['population_d_exact']
        nrm = _norm(psi) ** 2
        if ref is not None:
            pref = state_observables(ref, model)['population_d_exact']
            err = phase_aligned_error(psi, ref)
            if tfs > 0:
                sq += err * err; nerr += 1
            cr = math.sqrt(sq / nerr) if nerr else 0.0
        else:
            pref = float('nan'); err = float('nan'); cr = float('nan')
        rows.append({
            'time_fs':tfs,
            'population_d':pop,
            'population_exact':pref,
            'lambda_au_inv':last_diag['lambda_au_inv'],
            'mu':last_diag['mu'],
            'ess_normalized':last_diag['ess_normalized'],
            'residual_strength_au':last_diag['residual_strength_au'],
            'mean_poisson_order':last_diag['mean_poisson_order'],
            'max_poisson_order':last_diag['max_poisson_order'],
            'phase_aligned_error':err,
            'cumulative_rms_wavefunction_error':cr,
            'norm':nrm,
            'cpu_elapsed_s':stoch_cpu,
        })

    record(0.0)
    ref_since_output = 0.0
    for b in range(1, nblocks + 1):
        t0 = time.perf_counter()
        psi, last_diag = sim.block(psi, dt)
        stoch_cpu += time.perf_counter() - t0
        ref_since_output += ds.block_fs
        if b % out_every == 0 or b == nblocks:
            if ref is not None:
                tr = time.perf_counter()
                ref = exact_prop.apply(ref, ref_since_output * FS_TO_AU)
                ref_cpu += time.perf_counter() - tr
                ref_since_output = 0.0
            record(b * ds.block_fs)
        if b % 200 == 0:
            print(f'[dense SI] block {b}/{nblocks}, t={b*ds.block_fs:.1f} fs, cpu={stoch_cpu:.1f}s, pop={rows[-1]["population_d"]:.6f}', flush=True)

    outdir.mkdir(parents=True, exist_ok=True)
    csvp = outdir / 'dense_si_timeseries.csv'
    with csvp.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    pop = np.asarray([r['population_d'] for r in rows])
    pref = np.asarray([r['population_exact'] for r in rows])
    ess = np.asarray([r['ess_normalized'] for r in rows[1:]])
    lam = np.asarray([r['lambda_au_inv'] for r in rows[1:]])
    mu = np.asarray([r['mu'] for r in rows[1:]])
    cr = np.asarray([r['cumulative_rms_wavefunction_error'] for r in rows])
    norm = np.asarray([r['norm'] for r in rows])
    summary = {
        'N':model.nmetal, 'K':model.nbasis, 'L':ds.active_L,
        'dense_gamma_au':dense.gamma_au, 'dense_sigma_ev':dense.sigma_ev,
        'formal_dense_edges':model.nmetal*(model.nmetal-1)//2,
        'residual_dense_weight_sum':sim.res.z_dense,
        'N_low_star':sim.first_order_counts()[0], 'N_low_dense':sim.first_order_counts()[1], 'star_fraction':ds.star_fraction,
        'N_hi':ds.n_hi, 'replicas_per_block':ds.replicas_per_block, 'high_order_event_star_samples':sim.high_event_counts()[0], 'high_order_event_dense_samples':sim.high_event_counts()[1], 'time_strata':ds.time_strata,
        'block_fs':ds.block_fs, 'tmax_fs':ds.tmax_fs,
        'lambda_scale':ds.lambda_scale, 'mu_min':ds.mu_min, 'mu_max':ds.mu_max,
        'lambda_mean_au_inv':float(np.mean(lam)), 'lambda_min_au_inv':float(np.min(lam)), 'lambda_max_au_inv':float(np.max(lam)),
        'mu_mean':float(np.mean(mu)), 'mu_min_actual':float(np.min(mu)), 'mu_max_actual':float(np.max(mu)),
        'ess_mean':float(np.mean(ess)), 'ess_min':float(np.min(ess)), 'fraction_ess_gt_075':float(np.mean(ess>=0.75)),
        'population_rms':float(np.sqrt(np.mean((pop-pref)**2))) if with_reference else None,
        'population_max_abs':float(np.max(np.abs(pop-pref))) if with_reference else None,
        'final_cumulative_rms_wavefunction_error':float(cr[-1]) if with_reference else None,
        'max_cumulative_rms_wavefunction_error':float(np.nanmax(cr)) if with_reference else None,
        'max_abs_norm_error':float(np.max(np.abs(norm-1.0))),
        'stochastic_cpu_s':stoch_cpu, 'reference_cpu_s_excluded':ref_cpu,
        'exact_cheb_max_order':exact_prop.max_order_seen if exact_prop is not None else None,
        'first_order_cpu_s':sim.profile['first_order_s'], 'high_order_cpu_s':sim.profile['high_order_s'], 'zero_order_cpu_s':sim.profile['zero_order_s'],
        'csv':str(csvp),
    }
    (outdir/'dense_si_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return summary


# Benchmark the dense simulator across metal-state counts and estimate the runtime scaling.
# cfg — Parsed configuration for the model and numerical run.
# outdir — Output directory for numerical, plot, or checkpoint files.
# n_values — Metal-state counts included in the timing sweep.
# repeats — Number of independent timing runs at each metal-state count.
def run_scaling(cfg: dict, outdir: Path, n_values: Sequence[int], repeats: int = 2) -> dict:
    rows=[]
    base = json.loads(json.dumps(cfg))
    ds0 = base.get('dense_si', {})
    tmax = float(base.get('scaling', {}).get('tmax_fs', 5.0))
    for N in n_values:
        times=[]
        for rep in range(repeats):
            c = json.loads(json.dumps(base))
            c['model']['nmetal'] = int(N)
            c['dense_si']['tmax_fs'] = tmax
            c['dense_si']['output_fs'] = tmax
            # Scale the sampled work, not the formal dense edge count.  Both
            # star and metal-metal residual classes receive O(N) samples per block,
            # and each high-order Poisson event uses the same O(N) sampled action.
            density = float(base.get('scaling', {}).get('n_low_per_state', 1.0))
            c['dense_si']['n_low'] = 0
            c['dense_si']['n_low_per_state'] = 0.0
            c['dense_si']['star_first_order_samples'] = 0
            c['dense_si']['dense_first_order_samples'] = 0
            c['dense_si']['star_first_order_samples_per_state'] = density
            c['dense_si']['dense_first_order_samples_per_state'] = density
            c['dense_si']['star_high_event_samples'] = 0
            c['dense_si']['dense_high_event_samples'] = 0
            c['dense_si']['star_high_event_samples_per_state'] = density
            c['dense_si']['dense_high_event_samples_per_state'] = density
            c['dense_si']['seed'] = int(ds0.get('seed',20260815)) + 1009*rep + N
            tmp = outdir / f'_tmp_N{N}_r{rep}'
            s = run_production(c, tmp, with_reference=False)
            times.append(float(s['stochastic_cpu_s']))
        rows.append({
            'N':int(N), 'L':int(ds0.get('active_L',16)), 'K':int(base['model']['nbasis']),
            'formal_dense_edges':int(N*(N-1)//2),
            'N_low':int(math.ceil(float(base.get('scaling',{}).get('n_low_per_state',1.0))*N)),
            'N_hi':int(ds0.get('n_hi',4)),
            'tmax_fs':tmax,
            'runtime_median_s':float(np.median(times)),
            'runtime_mean_s':float(np.mean(times)),
            'runtime_std_s':float(np.std(times, ddof=1)) if len(times)>1 else 0.0,
        })
        print('[scaling]', rows[-1], flush=True)
    outdir.mkdir(parents=True, exist_ok=True)
    csvp=outdir/'dense_cpu_scaling.csv'
    with csvp.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    x=np.asarray([r['N'] for r in rows],float); y=np.asarray([r['runtime_median_s'] for r in rows],float)
    # Report conventional log-log exponent and a more robust offset-power fit.
    logx=np.log(x); logy=np.log(y)
    # Fit the stated scaling model to the measured numerical series.
    xlog=float(np.polyfit(logx,logy,1)[0])
    try:
        from scipy.optimize import least_squares
        # Return the least-squares residual for the dense timing model.
        # p — Trial intercept, prefactor, and exponent of the timing model.
        def res(p):
            t0,a,powx=p
            return (t0 + a*x**powx - y) / np.maximum(y,1e-12)
        p0=[max(0.0,y[0]*0.2), max(1e-8,(y[-1]-y[0])/max(1.0,x[-1]-x[0])), 1.0]
        # Estimate the timing coefficients from the measured runs.
        fit=least_squares(res,p0,bounds=([0,0,0.3],[np.inf,np.inf,1.7]))
        t0,a,powx=[float(v) for v in fit.x]
    except Exception:
        t0,a,powx=0.0,float(np.exp(np.mean(logy-logx))),xlog
    fitj={'loglog_exponent':xlog,'offset_power_exponent':powx,'offset_s':t0,'prefactor':a,'N_values':[int(v) for v in x]}
    (outdir/'dense_cpu_scaling_fit.json').write_text(json.dumps(fitj,indent=2),encoding='utf-8')
    return fitj


# Parse the command-line options and dispatch the requested calculation or output operation.
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--config',type=Path,required=True)
    ap.add_argument('--mode',choices=['production','scaling','all'],default='all')
    ap.add_argument('--outdir',type=Path,required=True)
    ap.add_argument('--n-values',type=int,nargs='*',default=[200,400,800,1200,1600,2000])
    ap.add_argument('--repeats',type=int,default=2)
    args=ap.parse_args()
    # Read the input settings as data before creating the model or launching the run.
    cfg=yaml.safe_load(args.config.read_text(encoding='utf-8'))
    if args.mode in {'production','all'}:
        print(json.dumps(run_production(cfg,args.outdir/'production',with_reference=True),indent=2),flush=True)
    if args.mode in {'scaling','all'}:
        print(json.dumps(run_scaling(cfg,args.outdir/'scaling',args.n_values,args.repeats),indent=2),flush=True)

# Run the documented command-line workflow when this file is executed directly.
if __name__=='__main__':
    main()

# NOTE: segmented execution helper is implemented in dense_segment.py so long
# 200 fs SI runs can be resumed on systems with short per-process wall-time limits.
