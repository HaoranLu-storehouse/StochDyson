# Vectorized Tully history propagation
#
# Multiply kinetic, potential, and event factors along the sample axis for the one-dimensional
# two-state reference.

"""Vectorized original random paths; all propagation remains complex128."""
from pathlib import Path
import sys,time
from collections import OrderedDict
ROOT=Path(__file__).resolve().parent
import numpy as np
from scipy import fft
import tully_poisson_fixed as core
try:
    import numexpr as ne
    ne.set_num_threads(1)
except ImportError:ne=None
FFT_WORKERS=1
PHASE_CACHE=OrderedDict()

# Compute the phase exponential for broadcastable energy and duration factors.
# a — Kinetic or potential energy factor in Hartree.
# b — Time factor in atomic units, broadcast against the energy array.
def phase_product(a,b):
    if ne is not None:return ne.evaluate('exp(-1j*a*b)')
    return np.exp(-1j*a*b)

# Recover the diagonal potential values from the pointwise eigensystems.
# evals — Eigenvalues of the local potential matrices.
# evecs — Eigenvectors of the local potential matrices.
def diag_from_eigh(evals,evecs):
    return np.einsum('xij,xj,xij->ix',evecs,evals,evecs.conj()).real

# Propagate different path segments in parallel along the sample dimension.
# psi — Current complex electronic–nuclear wavefunction.
# g — Nuclear grid used for integration or Fourier propagation.
# diag — Diabatic reference potentials on the Tully grid.
# dts — Segment durations in atomic units, one per sample.
# constant — Whether the reference potential is constant across the spatial grid.
# cache — Whether to reuse cached segment phases where the duration pattern repeats.
def apply_base_batch(psi,g,diag,dts,constant=False,cache=False):
    key=(g.kx.size,float(g.kx[1]),g.mx,diag.tobytes(),dts.tobytes(),constant) if cache else None
    saved=PHASE_CACHE.get(key) if cache else None
    if saved is not None:PHASE_CACHE.move_to_end(key)
    if constant:
        if saved is None:
            kphase=phase_product(dts[:,None],g.kx[None,:]**2/(2*g.mx))
            vphase=phase_product(dts[:,None],diag[:,0][None,:])
        else:kphase,vphase=saved
        if cache and saved is None:
            PHASE_CACHE[key]=(kphase,vphase)
            while len(PHASE_CACHE)>32:PHASE_CACHE.popitem(last=False)
        out=fft.fft(psi,axis=-1,workers=FFT_WORKERS,overwrite_x=True)
        out*=kphase[:,None,:]
        out=fft.ifft(out,axis=-1,workers=FFT_WORKERS,overwrite_x=True)
        out*=vphase[:,:,None]
        return out
    opposite=np.array_equal(diag[1],-diag[0]);zero=not np.any(diag[0])
    if saved is None:
        kphase=phase_product(dts[:,None],g.kx[None,:]**2/(4*g.mx))
        vphase=phase_product(dts[:,None],diag[0 if opposite else 1][None,:]) if opposite or zero else phase_product(dts[:,None,None],diag[None,:,:])
    else:kphase,vphase=saved
    if cache and saved is None:
        PHASE_CACHE[key]=(kphase,vphase)
        while len(PHASE_CACHE)>32:PHASE_CACHE.popitem(last=False)
    out=fft.fft(psi,axis=-1,workers=FFT_WORKERS,overwrite_x=True)
    out*=kphase[:,None,:]
    out=fft.ifft(out,axis=-1,workers=FFT_WORKERS,overwrite_x=True)
    if opposite:
        out[:,0]*=vphase;out[:,1]*=vphase.conj()
    elif zero:out[:,1]*=vphase
    else:out*=vphase
    out=fft.fft(out,axis=-1,workers=FFT_WORKERS,overwrite_x=True)
    out*=kphase[:,None,:]
    return fft.ifft(out,axis=-1,workers=FFT_WORKERS,overwrite_x=True)

# Generate equivalent ordered histories in batches and evaluate their wavefunction
# contributions.
# psi — Current complex electronic–nuclear wavefunction.
# grid — Uniform coordinate or Fourier grid, including its masses and integration weights.
# base_evals — Reference-potential eigenvalues at each nuclear node.
# base_evecs — Reference-potential eigenvectors at each nuclear node.
# residual_edges — Electronic couplings excluded from the deterministic reference.
# dt_block — Duration of the current propagation block in atomic units.
# mu — Dimensionless Poisson intensity equal to the total rate times the block duration.
# lam_edges — Per-edge proposal rates in inverse atomic time units.
# nsamples — Number of samples requested from the probability distribution.
# rng — NumPy random generator carrying the current run's random stream.
# cap — Optional scalar absorbing-potential profile on the nuclear grid.
def fast_batch(psi,grid,base_evals,base_evecs,residual_edges,dt_block,mu,lam_edges,nsamples,rng,cap):
    assert cap is None and grid.ndim==1 and len(residual_edges)==1
    diag=diag_from_eigh(base_evals,base_evecs)
    constant=np.array_equal(diag, np.repeat(diag[:,:1],grid.x.size,axis=1))
    paths={}
    for i in range(nsamples):
        # Draw a Dyson order from the conditional event law before drawing the ordered
        # transition times.
        n=core.sample_truncated_poisson_ge2(mu,rng)
        taus=np.sort(rng.uniform(0.,dt_block,size=n))
        rng.random(n)
        paths.setdefault(n,[]).append((i,np.r_[0.,taus,dt_block]))
    edge=residual_edges[0]
    coeff=np.stack([-1j*edge.values/lam_edges[0],-1j*edge.values.conj()/lam_edges[0]])
    batch=np.empty((nsamples,)+psi.shape,complex)
    for n,group in paths.items():
        indices=[item[0] for item in group]
        times=np.stack([item[1] for item in group])
        tmp=np.broadcast_to(psi,(len(group),)+psi.shape).copy()
        for j in range(n+1):
            tmp=apply_base_batch(tmp,grid,diag,times[:,j+1]-times[:,j],constant)
            if j<n:tmp=tmp[:,[1,0],:]*coeff[None]
        batch[indices]=tmp
    return batch

# Compare the vectorized and direct high-order kernels in the archived diagnostic.
def verify():
    from profile_scan import make
    core._set_fft_workers(1)
    results=[]
    for model in ['tully1','tully2','tully3']:
        g,pots,be,bv,edges,psi=make(model)
        errors=[]
        for dt in [.1,.75,4.]:
            # Initialize the reproducible random stream from the case or worker seed.
            a=np.random.default_rng(99);b=np.random.default_rng(99)
            args=(psi,g,be,bv,edges,dt,.2*dt,np.array([.2]),20)
            original=core._generate_hi_sample_batch_serial(*args,a,None)
            fast=fast_batch(*args,b,None)
            assert np.array_equal(a.random(5),b.random(5))
            errors.append(float(np.max(abs(original-fast))))
        assert max(errors)<1e-11,errors
        t=time.perf_counter()
        # Initialize the reproducible random stream from the case or worker seed.
        for i in range(3):fast_batch(psi,g,be,bv,edges,.75,.15,np.array([.2]),400,np.random.default_rng(i),None)
        results.append(dict(model=model,max_absolute_difference=max(errors),batch400_seconds=(time.perf_counter()-t)/3,numexpr=ne is not None))
    return results

# Run the documented command-line workflow when this file is executed directly.
if __name__=='__main__':
    import json
    print(json.dumps(verify()),flush=True)
