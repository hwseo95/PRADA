"""PhysioNet/CinC 2017 (single lead) -> data/physionet2017.
First 10 s of each record (shorter records dropped), resample to 250 Hz, 0.67-40 Hz band-pass, per-record
z-score, then 250->100 Hz. Stratified 70/10/20 split (seed 0)."""
import argparse
import os

import numpy as np
import pandas as pd
import wfdb
from scipy.signal import butter, resample, sosfiltfilt
from sklearn.model_selection import train_test_split
from tqdm import tqdm

LABEL_MAP = {"N": 0, "A": 1, "O": 2, "~": 3}
CLASS_NAMES = ["Normal", "AF", "Other", "Noisy"]
TARGET_FS = 250
WINDOW_SEC = 10.0
HIGHPASS_HZ = 0.67
LOWPASS_HZ = 40.0
FILTER_ORDER = 5


def bandpass_zscore(sig_1d, fs):
    x = sig_1d.astype(np.float64)
    sos_hp = butter(FILTER_ORDER, HIGHPASS_HZ, btype="highpass", fs=fs, output="sos")
    x = sosfiltfilt(sos_hp, x)
    sos_lp = butter(FILTER_ORDER, LOWPASS_HZ, btype="lowpass", fs=fs, output="sos")
    x = sosfiltfilt(sos_lp, x)
    std = x.std()
    x = (x - x.mean()) / std if std > 0 else np.zeros_like(x)
    return x.astype(np.float32)


def load_and_process_record(raw_dir, record_name):
    record_path = os.path.join(raw_dir, record_name)
    signal, fields = wfdb.rdsamp(record_path)
    fs = fields["fs"]
    sig = signal[:, 0]
    win_len_native = int(round(WINDOW_SEC * fs))
    if len(sig) < win_len_native:
        return None
    window = sig[:win_len_native]
    target_len = int(round(WINDOW_SEC * TARGET_FS))
    window = resample(window, target_len)
    window = bandpass_zscore(window, TARGET_FS)
    return window.reshape(-1, 1)


def build_dataset(raw_dir, reference_csv):
    ref = pd.read_csv(reference_csv, header=None, names=["record", "label"])
    records, labels, dropped = [], [], 0
    for record_name, label_str in tqdm(list(zip(ref["record"], ref["label"])), desc="processing records"):
        if label_str not in LABEL_MAP:
            continue
        window = load_and_process_record(raw_dir, record_name)
        if window is None:
            dropped += 1
            continue
        records.append(window)
        labels.append(LABEL_MAP[label_str])
    print(f"processed {len(records)} records, dropped {dropped} (<{WINDOW_SEC}s)")
    data = np.stack(records).astype(np.float32)
    labels = np.array(labels, dtype=np.int64)
    return data, labels


def stratified_70_10_20(labels, seed):
    idx = np.arange(len(labels))
    train_idx, rest_idx = train_test_split(
        idx, test_size=0.30, stratify=labels, random_state=seed
    )
    val_idx, test_idx = train_test_split(
        rest_idx, test_size=2 / 3, stratify=labels[rest_idx], random_state=seed
    )
    return train_idx, val_idx, test_idx


def one_hot(labels, n_classes=4):
    out = np.zeros((len(labels), n_classes), dtype=np.float32)
    out[np.arange(len(labels)), labels] = 1.0
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", required=True, help="extracted training2017/ (REFERENCE.csv, *.hea, *.mat)")
    parser.add_argument("--out_dir", default="data/physionet2017")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    reference_csv = os.path.join(args.raw_dir, "REFERENCE.csv")
    data, labels = build_dataset(args.raw_dir, reference_csv)

    print("class distribution:", {CLASS_NAMES[c]: int((labels == c).sum()) for c in range(4)})

    train_idx, val_idx, test_idx = stratified_70_10_20(labels, args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    for stage, idx in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
        # the models use 100 Hz: FFT resampling of the 250 Hz filtered, normalized window
        np.save(os.path.join(args.out_dir, f"{stage}_data.npy"), resample(data[idx], 1000, axis=1).astype(np.float32))
        np.save(os.path.join(args.out_dir, f"{stage}_labels.npy"), one_hot(labels[idx]))
        dist = {CLASS_NAMES[c]: int((labels[idx] == c).sum()) for c in range(4)}
        print(f"[{stage}] N={len(idx)} dist={dist}")

    print(f"saved to {args.out_dir}/ (100 Hz, (N, 1000, 1); labels one-hot {CLASS_NAMES})")


if __name__ == "__main__":
    main()
