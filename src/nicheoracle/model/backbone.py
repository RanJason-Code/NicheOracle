"""Center-guide-conditioned spatial exposure encoder and conditional rectified flow."""

import math

import torch
from torch import nn


class NeighborhoodEncoder(nn.Module):
    def __init__(self, cell_types, dim=128, neighbors=16):
        super().__init__()
        self.type_embedding = nn.Embedding(cell_types, dim)
        self.ring_embedding = nn.Embedding(3, dim)
        self.spatial_exposure = nn.Sequential(nn.Linear(11, dim), nn.GELU(), nn.Linear(dim, dim))
        self.guide_modulation = nn.Sequential(nn.Linear(32, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim * 2))
        self.token_norm = nn.LayerNorm(dim)
        self.center = nn.Parameter(torch.empty(1, 1, dim))
        layer = nn.TransformerEncoderLayer(
            dim, 4, dim * 4, dropout=0.05, activation="gelu", batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)
        self.output_norm = nn.LayerNorm(dim)
        self.register_buffer("rings", torch.tensor([1] * (neighbors // 2) + [2] * (neighbors - neighbors // 2)))
        self.register_buffer("rbf_centers", torch.linspace(0.0, 4.0, 8))
        self.register_buffer("rbf_width", torch.tensor(0.65))
        nn.init.normal_(self.center, std=0.02)

    def radial_basis(self, distance):
        return torch.exp(-0.5 * ((distance - self.rbf_centers) / self.rbf_width) ** 2)

    def exposure(self, relative, rbf, guide):
        scale, shift = self.guide_modulation(guide).chunk(2, dim=-1)
        spatial = self.spatial_exposure(torch.cat([relative, rbf], dim=-1))
        return spatial * (1.0 + scale.tanh()[:, None]) + shift[:, None]

    def forward(self, types, relative, valid, center_guide, return_tokens=False):
        rbf = self.radial_basis(relative[..., 2:3].clamp_min(0))
        neighbors = self.token_norm(
            self.type_embedding(types)
            + self.ring_embedding(self.rings)[None]
            + self.exposure(relative, rbf, center_guide)
        )
        center = self.center.expand(len(types), -1, -1) + self.ring_embedding.weight[0][None, None]
        tokens = torch.cat([center, neighbors], dim=1)
        padding = torch.cat([valid.new_zeros((len(types), 1)), ~valid], dim=1)
        encoded = self.transformer(tokens, src_key_padding_mask=padding)
        context = self.output_norm(encoded[:, 0])
        return (context, neighbors) if return_tokens else context


class SpatialFlow(nn.Module):
    def __init__(self, genes=64, labels=1, cell_types=1):
        super().__init__()
        self.spatial = NeighborhoodEncoder(cell_types)
        self.guide_embedding = nn.Embedding(labels, 32)
        self.state = nn.Sequential(nn.Linear(genes, 384), nn.GELU(), nn.Linear(384, 256), nn.GELU())
        self.condition = nn.Sequential(nn.Linear(176, 192), nn.GELU(), nn.Linear(192, 128), nn.GELU())
        self.velocity = nn.Sequential(
            nn.Linear(384, 512),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(512, 512),
            nn.GELU(),
            nn.Linear(512, genes),
        )

    @staticmethod
    def time_embedding(t):
        angle = t[:, None] * (2.0 ** torch.arange(8, device=t.device) * math.pi)[None]
        return torch.cat([angle.sin(), angle.cos()], dim=1)

    def forward(self, state, t, label, spatial):
        condition = self.condition(
            torch.cat([spatial, self.guide_embedding(label), self.time_embedding(t)], dim=1)
        )
        return self.velocity(torch.cat([self.state(state), condition], dim=1))

    def spatial_context(self, types, relative, valid, center_label, return_tokens=False):
        return self.spatial(types, relative, valid, self.guide_embedding(center_label), return_tokens)


def heun_integrate(model, initial, label, spatial, steps=20):
    """Second-order Heun ODE integration of the learned conditional velocity field."""
    if steps < 1:
        raise ValueError("steps must be positive")
    state = initial
    dt = 1.0 / steps
    for step in range(steps):
        time = state.new_full((len(state),), step * dt)
        first = model(state, time, label, spatial)
        second = model(state + dt * first, time + dt, label, spatial)
        state = state + dt * (first + second) / 2.0
    return state


integrate = heun_integrate
