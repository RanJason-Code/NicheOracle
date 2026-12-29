"""Nonnegative log-expression decoder with sequential keys compatible with paper checkpoints."""

from torch import nn


class LogDecoder(nn.Sequential):
    def __init__(self, latent_dim=64, n_genes=5000):
        super().__init__(
            nn.Linear(latent_dim, 256),
            nn.GELU(),
            nn.Linear(256, 256),
            nn.GELU(),
            nn.Linear(256, n_genes),
            nn.Softplus(),
        )
