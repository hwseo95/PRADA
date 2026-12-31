"""CPSC2018 (PhysioNet/CinC Challenge 2021 WFDB files) -> data/cpsc.
First 5 s + zero padding to 10 s, per-record min-max to [-3, 3], 500->100 Hz. Split lists:
icbeb_{train,val,test}.csv from the MERL data split (not bundled; see README)."""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy import signal
from scipy.io import loadmat
from tqdm import tqdm

CSV_DIR = RAW_ROOT = None
CROP_LEN = 2500
PAD_LEN = 5000


def build_filename_index():
    index = {}
    for path in glob.glob(os.path.join(RAW_ROOT, "g*", "*.mat")):
        name = os.path.splitext(os.path.basename(path))[0]
        index[name] = path
    return index


def resample_signals(signals, original_fs, target_fs):
    batch_size, num_leads, _ = signals.shape
    num_target_samples = int(signals.shape[2] * (target_fs / original_fs))
    resampled = np.zeros((batch_size, num_leads, num_target_samples), dtype=np.float32)
    for b in range(batch_size):
        for i in range(num_leads):
            resampled[b, i, :] = signal.resample(signals[b, i, :], num_target_samples)
    return resampled


def normalize_data(data, new_min=-3, new_max=3):
    min_val = np.min(data)
    max_val = np.max(data)
    return (new_max - new_min) * (data - min_val) / (max_val - min_val) + new_min


def main():
    global CSV_DIR, RAW_ROOT
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw_dir", required=True)
    p.add_argument("--csv_dir", required=True, help="directory with the split csv files")
    p.add_argument("--out_dir", default="data/cpsc")
    args = p.parse_args()
    CSV_DIR, RAW_ROOT, OUT_DIR = args.csv_dir, args.raw_dir, args.out_dir
    stages = ["train", "val", "test"]
    os.makedirs(OUT_DIR, exist_ok=True)
    file_index = build_filename_index()
    print(f"raw index: {len(file_index)} files")

    all_stages = [("train", "icbeb_train.csv"), ("val", "icbeb_val.csv"), ("test", "icbeb_test.csv")]
    for stage, csv_name in [(s, c) for s, c in all_stages if s in stages]:
        df = pd.read_csv(os.path.join(CSV_DIR, csv_name))
        label_cols = df.columns[7:]

        stacked_ecg, stacked_label, missing = [], [], 0
        for _, row in tqdm(df.iterrows(), total=len(df), desc=f"CPSC {stage}"):
            path = file_index.get(row["filename"])
            if path is None:
                missing += 1
                continue
            ecg_data = loadmat(path)["val"].astype(np.float32)
            # first 5 s, then zero padding to 10 s
            cropped = ecg_data[:, :CROP_LEN]
            if cropped.shape[1] < CROP_LEN:
                cropped = np.pad(cropped, ((0, 0), (0, CROP_LEN - cropped.shape[1])), "constant")
            padded = np.pad(cropped, ((0, 0), (0, PAD_LEN - CROP_LEN)), "constant")

            norm_ecg = normalize_data(padded, new_min=-3, new_max=3)
            stacked_ecg.append(norm_ecg)
            stacked_label.append(row[label_cols].values.astype(np.float32))

        stacked_ecg = np.array(stacked_ecg, dtype=np.float32)
        stacked_label = np.array(stacked_label, dtype=np.float32)

        resampled = resample_signals(stacked_ecg, 500, 100)

        out_data = np.transpose(resampled, (0, 2, 1)).astype(np.float32)

        np.save(os.path.join(OUT_DIR, f"{stage}_data.npy"), out_data)
        np.save(os.path.join(OUT_DIR, f"{stage}_labels.npy"), stacked_label)
        print(f"[{stage}] data={out_data.shape} labels={stacked_label.shape} missing={missing}/{len(df)}")


if __name__ == "__main__":
    main()
