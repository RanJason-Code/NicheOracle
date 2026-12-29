"""Perturbation encoders supporting Gene Ontology (GO) priors and seen-target residuals.

Uses the unified zero-padding-free convention (SubQ GOCondition template, manuscript Eq. 4):
  - ``features``: ``(P, d_GO)`` L2-normalized GO functional prior buffer
  - ``seen``: ``(P, 1)`` binary training-target indicator buffer
  - ``residual``: zero-initialized learnable ``nn.Embedding(P, 32)``
  - Direct 0-based target indexing ``p in {0, ..., P-1}`` (no legacy ``+3`` neighbor-status offset)
"""

import torch
from torch import nn


def _register_features(module, features, seen, pure=False):
    values = torch.as_tensor(features, dtype=torch.float32)
    module.register_buffer("features", values)
    mask = values.new_zeros((len(values), 1))
    entries = seen.tolist() if hasattr(seen, "tolist") else [item.item() if hasattr(item, "item") else item for item in seen]
    indices = torch.as_tensor(entries, device=values.device)
    if indices.dtype == torch.bool:
        if len(indices) != len(values):
            raise ValueError("seen mask must have one entry per perturbation")
        indices = indices.nonzero().flatten()
    if len(indices):
        mask[indices.long(), 0] = 1.0
    if pure:
        mask[:, 0] *= (values.norm(dim=1) == 0).to(mask.dtype)
    module.register_buffer("seen", mask)


class GOGuide(nn.Module):
    """256-d GO functional prior MLP (256 -> 64 -> 32) plus zero-initialized seen-target ID residual."""

    def __init__(self, features, seen=(), pure=False):
        super().__init__()
        _register_features(self, features, seen, pure)
        self.project = nn.Sequential(nn.Linear(self.features.shape[1], 64), nn.GELU(), nn.Linear(64, 32))
        self.residual = nn.Embedding(len(self.features), 32)
        nn.init.zeros_(self.residual.weight)

    def forward(self, indices):
        return self.project(self.features[indices]) + self.residual(indices) * self.seen[indices]


class ExternalGuide(nn.Module):
    """Linear projection for external gene priors (e.g. Perturb-Map 234-d UniProt GO) + zero-initialized seen residual."""

    def __init__(self, features, seen=()):
        super().__init__()
        _register_features(self, features, seen)
        self.project = nn.Linear(self.features.shape[1], 32)
        self.residual = nn.Embedding(len(self.features), 32)
        nn.init.zeros_(self.residual.weight)

    def forward(self, indices):
        return self.project(self.features[indices]) + self.residual(indices) * self.seen[indices]


class ESMGuide(nn.Module):
    """1280-d protein sequence prior encoder with non-protein token fallback."""

    def __init__(self, features):
        super().__init__()
        self.register_buffer("features", torch.as_tensor(features, dtype=torch.float32))
        self.register_buffer("nonprotein", self.features.norm(dim=1) == 0)
        self.project = nn.Sequential(nn.Linear(1280, 128), nn.GELU(), nn.Linear(128, 32))
        self.nonprotein_token = nn.Embedding(1, 32) if self.nonprotein.any() else None

    def forward(self, indices):
        real = self.project(self.features[indices])
        if self.nonprotein_token is not None:
            real = torch.where(self.nonprotein[indices][..., None], self.nonprotein_token.weight[0], real)
        return real
