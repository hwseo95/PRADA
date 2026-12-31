"""Mantis (paris-noah/MantisPlus). Univariate model: each lead is encoded independently and the features
are concatenated. Inputs are resampled to the pretraining length of 512. Needs its own environment."""
import torch.nn as nn
import torch.nn.functional as F


class MantisBackbone(nn.Module):

    def __init__(self, network, mantis_seq_len=512):
        super().__init__()
        self.network = network
        self.mantis_seq_len = mantis_seq_len
        self.hidden_dim = network.hidden_dim
        self.head = nn.Module()
        self.encoder = network.transf_unit

    def extract_features(self, x):
        b, n_channels, _ = x.shape
        x = F.interpolate(x, size=self.mantis_seq_len, mode="linear", align_corners=False)
        x = x.reshape(b * n_channels, 1, self.mantis_seq_len)
        feat = self.network(x)
        feat = feat.reshape(b, n_channels, self.hidden_dim)
        return feat.reshape(b, n_channels * self.hidden_dim)

    def forward(self, x):
        return self.extract_features(x)


def load_mantis(checkpoint="paris-noah/MantisPlus", device="cuda", mantis_seq_len=512):
    from mantis.architecture import MantisV1

    network = MantisV1(device=device)
    network = network.from_pretrained(checkpoint)
    return MantisBackbone(network, mantis_seq_len=mantis_seq_len)
