import os
import random

import numpy as np
import torch
from torch.utils.data import Dataset


def default_data_root():
    return os.environ.get("PRADA_DATA_ROOT", "data")


class ECGDataset(Dataset):
    """Loads {data_root}/{task}/{split}_*.npy.

    dual=True  -> (x_raw, x_beats, condition, label)  for PRADA
    dual=False -> (x_raw, label)                      for linear probing
    label_ratio < 1 subsamples the *train* split only (fixed seed 0, independent of the training seed)."""

    def __init__(self, task, split, data_root=None, label_ratio=1.0, dual=True, seq_len=None):
        d = os.path.join(data_root or default_data_root(), task)
        self.dual, self.seq_len = dual, seq_len
        self.x = np.load(f"{d}/{split}_data.npy")
        self.labels = np.load(f"{d}/{split}_labels.npy").astype(np.float32)
        arrays = ["x", "labels"]
        if dual:
            self.beats = np.load(f"{d}/{split}_beats.npy")
            self.rr = np.load(f"{d}/{split}_rr_features.npy").astype(np.float32)
            arrays += ["beats", "rr"]
        assert len({len(getattr(self, a)) for a in arrays}) == 1, "arrays differ in number of records"
        if split == "train" and label_ratio < 1.0:
            idx = random.Random(0).sample(range(len(self.x)), int(len(self.x) * label_ratio))
            for a in arrays:
                setattr(self, a, getattr(self, a)[idx])

    def __len__(self):
        return len(self.labels)

    @staticmethod
    def _channels_first(a):
        return torch.from_numpy(np.ascontiguousarray(a)).float().transpose(0, 1)

    def __getitem__(self, i):
        y = torch.from_numpy(self.labels[i])
        if not self.dual:
            return self._channels_first(self.x[i][: self.seq_len]), y
        return self._channels_first(self.x[i]), self._channels_first(self.beats[i]), torch.from_numpy(self.rr[i]), y

    @property
    def n_classes(self):
        return self.labels.shape[1]

    @property
    def n_channels(self):
        return self.x.shape[-1]
