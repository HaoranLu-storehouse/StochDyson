# Random inputs for vectorized Tully histories
#
# Draw conditional counts and ordered event times while tracking how the generator consumes
# proposals in the serial path definition.

"""Batch uniform draws while preserving the original PCG64 stream exactly."""
import copy,math
import numpy as np
from uniform_kernels import core

# Group the sampled histories by their event count while preserving the random stream.
# nsamples — Number of samples requested from the probability distribution.
# mu — Dimensionless Poisson intensity equal to the total rate times the block duration.
# dt — Duration of this propagation interval in atomic units.
# rng — NumPy random generator carrying the current run's random stream.
def sample_groups(nsamples,mu,dt,rng):
    if not isinstance(rng.bit_generator,(np.random.PCG64,np.random.PCG64DXSM)):
        return None
    if mu<=0 or rng.bit_generator.state.get('has_uint32',0):return None
    state=copy.deepcopy(rng.bit_generator.state)
    cdf=core.truncated_poisson_ge2_cdf(mu)
    values=rng.random(max(4096,nsamples*12));used=0;groups={}
    for i in range(nsamples):
        if used+1>len(values):values=np.r_[values,rng.random(4096)]
        u=values[used];n=2
        while n-2<len(cdf) and u>cdf[n-2]:n+=1
        end=used+1+2*n
        if end>len(values):values=np.r_[values,rng.random(max(4096,end-len(values)))]
        groups.setdefault(n,[]).append((i,used+1));used=end
    # Every draw consumed by the original algorithm advances the same stream.
    # Buffered values beyond that point remain available to the next operation.
    rng.bit_generator.state=state;rng.bit_generator.advance(used)
    result={}
    for n,items in groups.items():
        indices=np.array([i for i,_ in items],dtype=int)
        starts=np.array([j for _,j in items],dtype=int)
        taus=np.sort(values[starts[:,None]+np.arange(n)[None,:]]*dt,axis=1)
        durations=np.diff(np.c_[np.zeros(len(items)),taus,np.full(len(items),dt)],axis=1)
        result[n]=(indices,durations)
    return result

# Run the documented command-line workflow when this file is executed directly.
if __name__=='__main__':
    import time,json
    from uniform_kernels import core
    # Generate the same grouped history representation using serial conditional sampling.
    # count — Number of high-order histories to generate.
    # mu — Dimensionless Poisson intensity equal to the total rate times the block duration.
    # dt — Duration of this propagation interval in atomic units.
    # rng — NumPy random generator carrying the current run's random stream.
    def original(count,mu,dt,rng):
        groups={}
        for i in range(count):
            # Draw a Dyson order from the conditional event law before drawing the ordered
            # transition times.
            n=core.sample_truncated_poisson_ge2(mu,rng)
            taus=np.sort(rng.uniform(0.,dt,size=n));rng.random(n)
            previous=0.;dur=[]
            for tau in taus:dur.append(float(tau-previous));previous=tau
            dur.append(float(dt-previous))
            groups.setdefault(n,[]).append((i,dur))
        return {n:(np.array([i for i,_ in items]),np.array([d for _,d in items])) for n,items in groups.items()}
    checks=[]
    for mu in [0.00001,.01,.15,.3,.8,1.6]:
        # Initialize the reproducible random stream from the case or worker seed.
        a=np.random.default_rng(898);b=np.random.default_rng(898)
        for block in range(10):
            expected=original(400,mu,1.7392819485,a);actual=sample_groups(400,mu,1.7392819485,b)
            assert list(expected)==list(actual)
            for n in expected:
                assert np.array_equal(expected[n][0],actual[n][0])
                assert np.array_equal(expected[n][1],actual[n][1]),(mu,n)
            assert a.bit_generator.state==b.bit_generator.state
            assert np.array_equal(a.random(17),b.random(17))
        checks.append(dict(mu=mu,blocks=10,equal=True))
    timing={}
    for name,func in [('original',original),('buffered',sample_groups)]:
        # Initialize the reproducible random stream from the case or worker seed.
        rng=np.random.default_rng(9);start=time.perf_counter()
        for _ in range(100):func(400,.15,2.,rng)
        timing[name]=(time.perf_counter()-start)/100
    print(json.dumps(dict(checks=checks,seconds=timing),indent=2))
