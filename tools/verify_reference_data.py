# Checks of figure-data provenance
#
# Compare archived numerical results against the packaged figure tables. Optional checks compare
# new local replays with the supplied references.

"""Compare archived run outputs with the numerical series in the figure workbooks."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
CASES=ROOT/"cases"

# Read a numerical CSV as records keyed by the column headings.
# path — Filesystem path used by this input or output operation.
def rows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

# Load the requested positional columns from an exported figure worksheet.
# path — Filesystem path used by this input or output operation.
# columns — Zero-based positions of the numerical columns to read.
def numeric(path, columns):
    with path.open(encoding="utf-8-sig",newline="") as f:
        reader=csv.reader(f)
        next(reader)
        values=[]
        for row in reader:
            try:
                values.append([float(row[c]) for c in columns])
            except (ValueError,IndexError):
                continue
    return np.asarray(values,dtype=float)

# Verify two numerical arrays against the allowed absolute difference and report the measured
# discrepancy.
# label — Human-readable label for a plot element or verification result.
# archive — Numerical values read from the archived run.
# source — The figure data selected for comparison.
# bound — Maximum allowed absolute numerical difference.
def check(label, archive, source, bound=1e-10):
    assert archive.shape==source.shape,(label,archive.shape,source.shape)
    error=float(np.max(np.abs(archive-source)))
    assert error<=bound,(label,error,bound)
    return {"rows":len(archive),"max_abs_difference":error}

# Parse the command-line options and execute the calculation or data operation described in the
# module header.
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-replays",action="store_true",help="Check local Figure S3 and dense-matrix outputs after replay.")
    args=parser.parse_args()
    report={}
    channels=("R1","R2","T1","T2")
    for m in ("tully1","tully2","tully3"):
        case=CASES/m
        archive=json.loads((case/"inputs/scattering_cases.json").read_text())
        plotted=rows(case/"reference"/(m+"_uniform_p.csv"))
        assert len(archive)==len(plotted)==49
        source, ref = [], []
        # Check each momentum and method before comparing the four plotted channel
        # probabilities.
        for a,b in zip(archive,plotted):
            assert a["momentum"]==int(float(b["p0"]))
            for mode,label in (("exact","Exact"),("poisson","PP400")):
                item=a[mode]
                assert item["status"]=="separated"
                probs=item["archived_channels"]
                assert abs(sum(probs.values())-1.0)<1e-8
                source.append([probs[key] for key in channels])
                ref.append([float(b[f"{key}_{label}"]) for key in channels])
        report[m]=check(m,np.array(source),np.array(ref),5e-13)

    rabi=CASES/"rabi/reference"
    for method, cols in (("exact",(8,9,10,11,12)),("poisson_v1",(15,16,17,19,20))):
        archive=rows(rabi/f"poisson_paper_rabi_model_{method}.csv")
        raw=np.array([[float(row[x]) for x in ("time","pop1","pop2","x_mean","x_width")] for row in archive])
        raw[:,3]*=-1.0
        raw[:,4]*=1.414
        report["rabi_"+method]=check(method,raw,numeric(rabi/"origin_Rabi.csv",cols))

    cr=CASES/"crco5/reference"
    archive=rows(cr/"crco5_lvcm_poisson_v1.csv")
    table={round(np.float64(row["time"]),7):[float(row[k]) for k in ("x_mean","x_width","y_mean","y_width")] for row in archive}
    data=numeric(cr/"origin_Cr.csv",(13,19,20,21,22))
    shared=[row for row in data if round(row[0],7) in table]
    assert len(shared)==12999
    report["crco5"]=check("Cr nuclear moments",np.array([table[round(row[0],7)] for row in shared]),np.array(shared)[:,1:])

    star=CASES/"newns_star/reference"
    for idx,L in enumerate((0,16,32,48,64)):
        archive=rows(star/f"figure5_200fs/L{L:02d}/timeseries.csv")
        keys=("time_fs","lambda_au_inv","ess_normalized","population_d","population_exact","cumulative_rms_wavefunction_error")
        prod=np.array([[float(row[x]) for x in keys] for row in archive])[1:]
        workbook=numeric(star/"origin_Figure_5_Maintext_pop.csv",[16*idx+j for j in (0,1,5,8,9,13)])[1:]
        report[f"figure5_L{L}"]=check(f"Figure 5 L{L}",prod,workbook,1e-9)
    timing=rows(star/"scaling/cpu_scaling_L_vs_N.csv")
    wb=numeric(star/"origin_Figure_5_Maintext_CPU_time.csv",(0,2,3,4,5,6))
    lookup={int(row[0]):row[1:] for row in wb}
    actual=np.array([float(row["wall_s"]) for row in timing])
    target=np.array([lookup[int(row["N"])][int(row["L"])//16] for row in timing])
    report["figure5_timing"]=check("Figure 5 timed points",actual,target)

    dense=CASES/"newns_dense/reference"
    fields=("time_fs","population_d","population_exact","lambda_au_inv","ess_normalized","cumulative_rms_wavefunction_error")
    dyn=rows(dense/"dense_si_timeseries.csv")
    prod=np.array([[float(row[key]) for key in fields] for row in dyn])
    wb=numeric(dense/"origin_Figure_S2_SI_pop.csv",(0,1,2,3,5,10))
    report["figure_s2_L0"]=check("Dense dynamics",prod[1:],wb[1:])
    dense_timing=numeric(dense/"dense_cpu_scaling.csv",(0,10,11,12))
    wb_timing=numeric(dense/"origin_Figure_S2_SI_CPU_time.csv",(0,2,3,4))
    report["figure_s2_timing"]=check("Dense timing",dense_timing,wb_timing)
    err=prod[:,1]-prod[:,2]
    report["figure_s2_L0"].update(production_rows=len(prod),population_rms=float(np.sqrt(np.mean(err**2))),
        population_max_abs=float(np.max(np.abs(err))),terminal_cumulative_wavefunction_rms=float(prod[-1,-1]))

    if args.compare_replays:
        reproduced=CASES/"spin_matched/work/spin_check.json"
        ref=CASES/"spin_matched/reference/spin_check.json"
        # Compare the rerun and archived matched-spin estimates at the same budgets.
        first,second=[json.loads(x.read_text(encoding="utf-8")) for x in (reproduced,ref)]
        report["figure_s3_mse"]=check("Matched spin MSE",np.array([a["mse"] for a in first["hybrid"]]),
             np.array([a["mse"] for a in second["hybrid"]]),1e-16)
        with gzip.open(dense/"Hamiltonian_matrix_L0_Hartree.csv.gz","rb") as f:
            expected=np.loadtxt(f,delimiter=",",skiprows=1,usecols=range(1,802))
        actual=np.loadtxt(dense.parent/"work/Hamiltonian_matrix_L0_Hartree.csv",delimiter=",",skiprows=1,usecols=range(1,802))
        report["figure_s2_matrix"]=check("Dense electronic matrix",actual,expected,1e-13)
    print(json.dumps(report,indent=2))

# Run the documented command-line workflow when this file is executed directly.
if __name__=="__main__":
    main()


