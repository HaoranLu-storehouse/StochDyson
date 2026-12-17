# Portable driver for the dense Newns–Anderson case
#
# Launch the packaged trajectory, timing, reference validation, or matrix-export script using
# the selected inputs.

"""Resume the Figure S2 production trajectory or run its scaling and reference checks."""
import argparse
import csv
import json
from pathlib import Path
import statistics as stats
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/"cases/newns_dense"
CODE=ROOT/"src/newns_dense"
CONFIG=HERE/"inputs/dense_si_L0.yaml"

# Run a packaged solver command with the current Python interpreter and propagate failures.
# file — Solver source filename resolved relative to the packaged source directory.
# args — Additional command-line arguments passed to the child solver.
def call(file, *args):
    subprocess.run([sys.executable,"-B",str(CODE/file),*map(str,args)],check=True)

# Parse the command-line options and execute the calculation or data operation described in the
# module header.
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("dynamics","timing","validate","smoke","matrix"))
    args=parser.parse_args()
    work=HERE/"work"
    work.mkdir(exist_ok=True)
    if args.mode=="validate":
        call("validate_dense_reference.py","--config",CONFIG,"--out",work/"reference_validation.json")
    elif args.mode=="timing":
        out=work/"timing"
        out.mkdir(exist_ok=True)
        rows=[]
        for n in (200,400,800,1200,1600,2000):
            group=[]
            for rep in range(2):
                path=out/f"N{n}_rep{rep}.json"
                # Time one fixed-window calculation per grid size and independent replicate.
                call("dense_timing_case.py","--config",CONFIG,"--N",n,"--tmax-fs",2,"--rep",rep,"--out",path)
                group.append(json.loads(path.read_text(encoding="utf-8")))
            durations=[row["runtime_s"] for row in group]
            row={k:v for k,v in group[0].items() if k not in ("runtime_s","rep")}
            rows.append({**row,"runtime_median_s":stats.median(durations),
                         "runtime_mean_s":stats.mean(durations),"runtime_std_s":stats.stdev(durations)})
        with (out/"dense_cpu_scaling.csv").open("w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    elif args.mode=="matrix":
        call("export_hamiltonian_matrix_csv.py","--config",CONFIG,"--out",work/"Hamiltonian_matrix_L0_Hartree.csv")
    else:
        smoke=args.mode=="smoke"
        out=work/("smoke" if smoke else "production")
        config=CONFIG if not smoke else HERE/"inputs/smoke.yaml"
        # Use the same dense propagation kernel for the short check and the full production
        # trajectory.
        call("dense_segment.py","--config",config,"--outdir",out,"--segment-fs",5 if smoke else 200)
        if smoke:
            import numpy as np
            ref=np.genfromtxt(HERE/"reference/dense_si_timeseries.csv",names=True,delimiter=",")
            got=np.genfromtxt(out/"dense_si_timeseries.csv",names=True,delimiter=",")
            for name in ("time_fs","population_d","population_exact","lambda_au_inv"):
                delta=np.max(np.abs(got[name]-ref[name][:len(got)]))
                assert delta<1e-9,(name,delta)
            print("Figure S2 L=0 population and rate prefixes agree.")

# Run the documented command-line workflow when this file is executed directly.
if __name__=="__main__":
    main()
