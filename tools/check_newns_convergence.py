# Metal-grid refinement of the Figure 5 reference
#
# Run the same deterministic model on two metal grids and compare molecular population and
# nuclear moments over the reported interval.

"""Check the continuum discretization of the Figure 5 deterministic reference."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT/"cases/newns_star"
sys.path.insert(0, str(ROOT/"src/newns_star"))
import numpy as np
import yaml
from newns_anderson_linear import model_from_config,run_exact_reference

# Parse the command-line options and execute the calculation or data operation described in the
# module header.
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    args=parser.parse_args()
    series=[]
    for n in (800,1200):
        # Read the input settings as data before creating the model or launching the run.
        config=yaml.safe_load((CASE/f"inputs/N{n}_slow_group1.yaml").read_text(encoding="utf-8"))
        timing=config["hybrid"]
        # Calculate the full-Hamiltonian reference on the stated output times.
        series.append(run_exact_reference(model_from_config(config),timing["tmax_fs"],timing["output_fs"]))
    a,b=series
    # Subtract the same observable between the two deterministic metallic grids.
    # key — Name of the matched observable in the output dictionaries.
    def difference(key):
        return a[key]-b[key]
    output={
        "population_rms_N800_N1200":float(np.sqrt(np.mean(difference("population_d_exact")**2))),
        "population_max":float(np.max(np.abs(difference("population_d_exact")))),
        "q_rms":float(np.sqrt(np.mean(difference("q_mean_bohr_exact")**2))),
        "width_rms":float(np.sqrt(np.mean(difference("q_width_bohr_exact")**2))),
        "P200_N800":float(a["population_d_exact"][-1]),
        "P200_N1200":float(b["population_d_exact"][-1]),
    }
    expected=json.loads((CASE/"reference/exact_validation/N800_N1200_convergence.json").read_text())
    for key in output:
        assert abs(output[key]-expected[key])<5e-10,(key,output[key],expected[key])
    destination=CASE/"work/convergence.json"
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(output,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(output,indent=2))

# Run the documented command-line workflow when this file is executed directly.
if __name__=="__main__":
    main()
