# Portable driver for Figure 4 and the Rabi time traces
#
# Load the input of the selected case and run its archived grid solver, with a short
# configuration for verification.

"""Replay the archived grid-based Rabi or Cr(CO)5 benchmark."""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src/grid_archived"))
import numpy as np
from run_poisson_v1 import load_yaml
from tully_poisson_v1 import run_exact_benchmark, run_v1_simulation, save_results

# Parse the command-line options and execute the calculation or data operation described in the
# module header.
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case",choices=("rabi","crco5"))
    parser.add_argument("--mode",choices=("both","exact","poisson"),default="both")
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    case=ROOT/"cases"/args.case
    config=load_yaml(str(case/"inputs/production.yaml"))
    out=case/"work"/("smoke" if args.smoke else "production")
    config["output"]["directory"]=str(out)
    if args.smoke:
        os.environ["POISSON_V1_HI_WORKERS"]="1"
        os.environ["POISSON_V1_REPLICA_WORKERS"]="1"
        os.environ["POISSON_V1_FFT_WORKERS"]="1"
        config["simulation"]["tmax"] = 20.0 if args.case=="crco5" else .05
        # Use a short verification budget while retaining the original numerical grid.
        config["algorithm"]["ntraj_hi"] = 4
    out.mkdir(parents=True,exist_ok=True)
    prefix=config["output"]["prefix"]
    for label,driver in (("exact",run_exact_benchmark),("poisson",run_v1_simulation)):
        if args.mode not in ("both",label):
            continue
        suffix = "exact" if label=="exact" else "poisson_v1"
        # Write this run's observables under its case and method name.
        path=Path(save_results(str(out),prefix+"_"+suffix,driver(config)))
        print(path)
        if args.smoke and label=="exact":
            got=np.genfromtxt(path,names=True,delimiter=",",ndmin=1)
            ref=np.genfromtxt(case/"reference"/path.name,names=True,delimiter=",",ndmin=1)
            for key in ("time","pop1","pop2"):
                wanted=ref[key][:len(got)]
                assert np.max(np.abs(wanted-got[key]))<5e-9, (key,wanted,got[key])
            print("Archived Exact prefix agrees.")

# Run the documented command-line workflow when this file is executed directly.
if __name__=="__main__":
    main()
