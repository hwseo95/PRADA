"""R-peak based preprocessing.

Reads   {data_root}/{task}/{split}_data.npy         (N, T, C)
Writes  {data_root}/{task}/{split}_beats.npy        (N, win_len * n_beats, C)  beat-aligned signal
        {data_root}/{task}/{split}_rr_features.npy  (N, 2) = [CV(RR), mean heart rate]

R-peaks are detected on the RMS of all channels. Each beat is cut to [-200 ms, +400 ms) around the peak and
12 beats are concatenated (tiled cyclically if fewer are found).

Run in the preprocessing environment (requirements/preprocess.txt):
    python -m prada.data.preprocess --task form --data_root data --fs 100
"""
import argparse
import os

import neurokit2 as nk
import numpy as np


def detect_rpeaks(record, fs, peak_channel="rms"):
    if peak_channel == "rms":
        sig = np.sqrt(np.mean(record.astype(np.float64) ** 2, axis=1))
    else:
        sig = record[:, peak_channel].astype(np.float64)
    try:
        _, info = nk.ecg_peaks(sig, sampling_rate=fs, method="neurokit")
        peaks = np.asarray(info["ECG_R_Peaks"], dtype=int)
        return peaks[(peaks >= 0) & (peaks < record.shape[0])]
    except Exception:
        return np.array([], dtype=int)


def rr_features_one(record, fs, peaks=None, peak_channel="rms"):
    peaks = detect_rpeaks(record, fs, peak_channel=peak_channel) if peaks is None else peaks
    if len(peaks) < 2:
        return np.array([np.nan, np.nan])
    rr = np.diff(peaks).astype(np.float64)
    mean_rr = rr.mean()
    if mean_rr <= 0:
        return np.array([np.nan, np.nan])
    cv = rr.std() / mean_rr
    hr = 60.0 * fs / mean_rr
    return np.array([cv, hr])


def align_beats_one(record, fs, peaks=None, win_before_ms=200.0, win_after_ms=400.0, n_beats=12,
                     peak_channel="rms", insufficient_mode="tile"):
    T, C = record.shape
    win_before = int(round(win_before_ms * fs / 1000.0))
    win_after = int(round(win_after_ms * fs / 1000.0))
    win_len = win_before + win_after
    out_len = win_len * n_beats

    peaks = detect_rpeaks(record, fs, peak_channel=peak_channel) if peaks is None else peaks
    if len(peaks) < 2:
        out = np.zeros((out_len, C), dtype=record.dtype)
        n = min(T, out_len)
        out[:n] = record[:n]
        return out, False

    windows = []
    for r in peaks:
        start, end = r - win_before, r + win_after
        w = np.zeros((win_len, C), dtype=record.dtype)
        src_start, src_end = max(start, 0), min(end, T)
        dst_start = src_start - start
        dst_end = dst_start + (src_end - src_start)
        if src_end > src_start:
            w[dst_start:dst_end] = record[src_start:src_end]
        windows.append(w)

    k = len(windows)
    if k >= n_beats:
        windows = windows[:n_beats]
    elif insufficient_mode == "zero_pad":
        pad = [np.zeros((win_len, C), dtype=record.dtype)] * (n_beats - k)
        windows = windows + pad
    elif insufficient_mode == "repeat_last":
        pad = [windows[-1]] * (n_beats - k)
        windows = windows + pad
    else:  # "tile"
        reps = -(-n_beats // k)
        windows = (windows * reps)[:n_beats]

    return np.concatenate(windows, axis=0), True


def preprocess_split(data, fs, win_before_ms=200.0, win_after_ms=400.0, n_beats=12,
                      peak_channel="rms", insufficient_mode="tile"):
    beataligned, rr_feats, n_fallback = [], [], 0
    for i in range(len(data)):
        peaks = detect_rpeaks(data[i], fs, peak_channel=peak_channel)
        ba, ok = align_beats_one(data[i], fs, peaks=peaks, win_before_ms=win_before_ms,
                                  win_after_ms=win_after_ms, n_beats=n_beats,
                                  peak_channel=peak_channel, insufficient_mode=insufficient_mode)
        if not ok:
            n_fallback += 1
        beataligned.append(ba)
        rr_feats.append(rr_features_one(data[i], fs, peaks=peaks, peak_channel=peak_channel))
    return np.stack(beataligned), np.array(rr_feats), n_fallback


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", required=True)
    parser.add_argument("--data_root", default="data")
    parser.add_argument("--fs", type=float, required=True, help="sampling rate of {split}_data.npy (Hz)")
    parser.add_argument("--win_before_ms", type=float, default=200.0)
    parser.add_argument("--win_after_ms", type=float, default=400.0)
    parser.add_argument("--n_beats", type=int, default=12)
    args = parser.parse_args()

    task_dir = os.path.join(args.data_root, args.task)
    rr = {}
    for split in ["train", "val", "test"]:
        data = np.load(os.path.join(task_dir, f"{split}_data.npy")).astype(np.float32)
        beats, rr[split], n_fallback = preprocess_split(
            data, args.fs, win_before_ms=args.win_before_ms, win_after_ms=args.win_after_ms, n_beats=args.n_beats)
        np.save(os.path.join(task_dir, f"{split}_beats.npy"), beats.astype(np.float32))
        print(f"[{args.task}/{split}] N={len(data)} beats={beats.shape} R-peak failures={n_fallback}", flush=True)

    train_median = np.nanmedian(rr["train"], axis=0)  # missing RR features -> train median
    for split, feats in rr.items():
        feats[np.isnan(feats).any(axis=1)] = train_median
        np.save(os.path.join(task_dir, f"{split}_rr_features.npy"), feats.astype(np.float32))


if __name__ == "__main__":
    main()
