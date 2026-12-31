"""PTB-XL (v1.0.3) -> data/{superclass,subclass,form,rhythm}/{split}_{data,labels}.npy at 100 Hz.
Official folds 1-8 / 9 / 10. Uses the code/ directory of https://github.com/helme/ecg_ptbxl_benchmarking
(needs wfdb and that repository's dependencies)."""
import argparse
import os
import shutil
import sys

NAMES = {"superdiagnostic": "superclass", "subdiagnostic": "subclass", "form": "form", "rhythm": "rhythm"}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw_dir", required=True, help="PTB-XL root (ptbxl_database.csv)")
    p.add_argument("--benchmark_code", required=True, help="path to ecg_ptbxl_benchmarking/code")
    p.add_argument("--out_root", default="data")
    args = p.parse_args()
    sys.path.insert(0, os.path.abspath(args.benchmark_code))
    from experiments.scp_experiment import SCP_Experiment

    stage = os.path.join(args.out_root, "_ptbxl_stage") + "/"
    os.makedirs(stage, exist_ok=True)
    for task, name in NAMES.items():
        SCP_Experiment(experiment_name=task, task=task, datafolder=os.path.join(args.raw_dir, ""),
                       outputfolder=stage, models=[]).prepare()
        out = os.path.join(args.out_root, name)
        os.makedirs(out, exist_ok=True)
        src = os.path.join(stage, task, "data")
        for f in os.listdir(src):
            if f.endswith(".npy"):
                shutil.copy2(os.path.join(src, f), os.path.join(out, f))
        print(f"-> {out}")


if __name__ == "__main__":
    main()
