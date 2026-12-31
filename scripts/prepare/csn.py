"""Chapman-Shaoxing-Ningbo ("ecg-arrhythmia" 1.0.0 on PhysioNet) -> data/csn.
Per-record min-max to [-3, 3], 500->100 Hz, 0.67-40 Hz band-pass. Split lists: chapman_{train,val,test}.csv
from the MERL data split (not bundled; see README)."""
import argparse
import os

import numpy as np
import pandas as pd
from scipy import signal
from scipy.io import loadmat
from scipy.signal import butter, filtfilt
from tqdm import tqdm

CSV_DIR = RAW_ROOT = None


def bandpass_filter(data, lowcut, highcut, fs, order=5):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype="band")
    filtered_data = np.zeros_like(data)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            filtered_data[i, j, :] = filtfilt(b, a, data[i, j, :])
    return filtered_data


def resample_signals(signals, original_fs, target_fs):
    batch_size, num_leads, _ = signals.shape
    num_original_samples = signals.shape[2]
    num_target_samples = int(num_original_samples * (target_fs / original_fs))
    resampled_signals = np.zeros((batch_size, num_leads, num_target_samples))
    for b in range(batch_size):
        for i in range(num_leads):
            resampled_signals[b, i, :] = signal.resample(signals[b, i, :], num_target_samples)
    return resampled_signals


def normalize_data(data, new_min=-3, new_max=3):
    min_val = np.min(data)
    max_val = np.max(data)
    return (new_max - new_min) * (data - min_val) / (max_val - min_val) + new_min


def resolve_path(ecg_path):
    ecg_path = ecg_path.replace("/chapman", "")
    return RAW_ROOT + ecg_path


def main():
    global CSV_DIR, RAW_ROOT
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw_dir", required=True)
    p.add_argument("--csv_dir", required=True, help="directory with the split csv files")
    p.add_argument("--out_dir", default="data/csn")
    args = p.parse_args()
    CSV_DIR, RAW_ROOT, OUT_DIR = args.csv_dir, args.raw_dir, args.out_dir
    stages = ["train", "val", "test"]
    os.makedirs(OUT_DIR, exist_ok=True)
    all_stages = [("train", "chapman_train.csv"), ("val", "chapman_val.csv"), ("test", "chapman_test.csv")]
    for stage, csv_name in [(s, c) for s, c in all_stages if s in stages]:
        df = pd.read_csv(os.path.join(CSV_DIR, csv_name))
        label_cols = df.columns[3:]

        stacked_ecg, stacked_label, missing = [], [], 0
        for _, row in tqdm(df.iterrows(), total=len(df), desc=f"CSN {stage}"):
            data_path = resolve_path(row["ecg_path"])
            if not os.path.exists(data_path):
                missing += 1
                continue
            ecg_data = loadmat(data_path)["val"].astype(np.float32)
            norm_ecg = normalize_data(ecg_data, new_min=-3, new_max=3)
            stacked_ecg.append(norm_ecg)
            stacked_label.append(row[label_cols].values.astype(np.float32))

        stacked_ecg = np.array(stacked_ecg, dtype=np.float32)
        stacked_label = np.array(stacked_label, dtype=np.float32)

        resampled = resample_signals(stacked_ecg, 500, 100)
        filtered = bandpass_filter(resampled, 0.67, 40, 100)

        out_data = np.transpose(filtered, (0, 2, 1)).astype(np.float32)

        np.save(os.path.join(OUT_DIR, f"{stage}_data.npy"), out_data)
        np.save(os.path.join(OUT_DIR, f"{stage}_labels.npy"), stacked_label)
        print(f"[{stage}] data={out_data.shape} labels={stacked_label.shape} missing={missing}/{len(df)}")


if __name__ == "__main__":
    main()
