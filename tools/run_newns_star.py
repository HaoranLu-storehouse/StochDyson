# Portable driver for the star-coupled Newns–Anderson case
#
# Build the deterministic state archive on demand, select the active spaces to propagate, or
# launch the timing sweep.

"""Run the archived Figure 5 star-coupled Newns–Anderson protocols."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/"cases/newns_star"
CODE=ROOT/"src/newns_star"

# Run a packaged solver command with the current Python interpreter and propagate failures.
# file — Solver source filename resolved relative to the packaged source directory.
# args — Additional command-line arguments passed to the child solver.
def call(file, *args):
    subprocess.run([sys.executable,"-B",str(CODE/file),*map(str,args)],check=True)

# Parse the command-line options and execute the calculation or data operation described in the
# module header.
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("dynamics","timing","smoke"))
    parser.add_argument("--active",type=int,nargs="+",choices=(0,16,32,48,64))
    args=parser.parse_args()
    if args.mode=="timing":
        call("run_activeL_scaling_sweep.py","--config",HERE/"inputs/N_slow_scaling5.yaml",
             "--outdir",HERE/"work/timing","--L",*(args.active or [0,16,32,48,64]),
             "--N",200,400,800,1200,1600,2000,"--tmax-fs",5)
        return
    smoke=args.mode=="smoke"
    work=HERE/"work"/("smoke" if smoke else "production")
    config=HERE/"inputs"/("smoke.yaml" if smoke else "N800_slow_group1.yaml")
    exact=work/"exact"
    states=exact/"exact_states.npy"
    # Generate the deterministic state archive once for reuse across the requested active
    # spaces.
    if not (exact/"exact_archive_meta.json").is_file():
        call("build_exact_state_archive.py","--config",config,"--outdir",exact,"--output-fs",1.0)
    for L in (args.active or ([64] if smoke else [0,16,32,48,64])):
        # Run one active-space trajectory against the common deterministic archive.
        call("run_activeL_poisson_segment_mmap.py","--config",config,"--L",L,
             "--workdir",work/"dynamics","--segment-fs",5.0 if smoke else 200.0,
             "--reference-states",states)
        if smoke:
            import numpy as np
            actual=np.genfromtxt(work/f"dynamics/L{L:02d}/timeseries.csv", names=True, delimiter=",")
            baseline=np.genfromtxt(HERE/f"reference/figure5_200fs/L{L:02d}/timeseries.csv", names=True, delimiter=",")[:len(actual)]
            for name in ("time_fs","population_d","population_exact","lambda_au_inv"):
                delta=np.max(np.abs(actual[name]-baseline[name]))
                assert delta<1e-9,(name,delta)
            print(f"Figure 5 L={L} population and rate prefixes agree.")

# Run the documented command-line workflow when this file is executed directly.
if __name__=="__main__":
    main()
