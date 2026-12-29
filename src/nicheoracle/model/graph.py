"""Geometric graph attention layer and merged group-0 center token utilities."""

import torch
from torch import nn
from torch.nn import functional as F

from .backbone import SpatialFlow


def graph_geometry(relative, valid, local_edges=True):
    """Build sparse (N+1)x(N+1) adjacency and 11-d pairwise geometric edge features."""
    batch, neighbors, _ = relative.shape
    xy = torch.cat([relative.new_zeros(batch, 1, 2), relative[..., :2]], dim=1)
    delta = xy[:, None, :, :] - xy[:, :, None, :]
    distance = delta.square().sum(-1).sqrt()
    diagonal = torch.eye(neighbors + 1, dtype=torch.bool, device=valid.device)[None]
    adjacency = diagonal.expand(batch, -1, -1).clone()
    adjacency[:, 0, 1:] = valid
    adjacency[:, 1:, 0] = valid
    if local_edges:
        legal = valid[:, :, None] & valid[:, None, :] & ~diagonal[:, 1:, 1:]
        distances = distance[:, 1:, 1:].masked_fill(~legal, torch.inf)
        indices = distances.argsort(dim=-1, stable=True)[..., :4]
        edges = torch.zeros_like(legal).scatter(-1, indices, True) & legal
        adjacency[:, 1:, 1:] |= edges | edges.transpose(1, 2)
    centers = torch.linspace(0.0, 4.0, 8, device=valid.device, dtype=relative.dtype)
    rbf = torch.exp(-0.5 * ((distance[..., None] - centers) / 0.65) ** 2)
    return adjacency, torch.cat([delta, distance[..., None], rbf], dim=-1)


class GraphLayer(nn.Module):
    """Pre-Norm 4-head geometric graph attention with 11-d pairwise edge bias."""

    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(128)
        self.qkv = nn.Linear(128, 384)
        self.edge = nn.Sequential(nn.Linear(11, 32), nn.GELU(), nn.Linear(32, 4))
        self.out = nn.Linear(128, 128)
        self.norm2 = nn.LayerNorm(128)
        self.ff = nn.Sequential(nn.Linear(128, 512), nn.GELU(), nn.Linear(512, 128))
        self.drop = nn.Dropout(0.05)

    def forward(self, tokens, adjacency, edge):
        batch, nodes, _ = tokens.shape
        query, key, value = (
            self.qkv(self.norm(tokens))
            .reshape(batch, nodes, 3, 4, 32)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        bias = self.edge(edge).permute(0, 3, 1, 2).masked_fill(~adjacency[:, None], -torch.inf)
        attended = F.scaled_dot_product_attention(
            query, key, value, attn_mask=bias, dropout_p=0.05 if self.training else 0.0
        )
        tokens = tokens + self.drop(self.out(attended.transpose(1, 2).reshape(batch, nodes, 128)))
        return tokens + self.drop(self.ff(self.norm2(tokens)))


class GraphFlow(SpatialFlow):
    def __init__(self, genes=64, labels=1, types=1, center_types=1, arm="G11"):
        super().__init__(genes, labels, types)
        self.arm = arm
        with torch.random.fork_rng(devices=[]):
            self.center_type = nn.Embedding(center_types, 128)
            nn.init.zeros_(self.center_type.weight)
            self.status = nn.Embedding(3, 128, padding_idx=0)
            self.layers = nn.ModuleList([GraphLayer()])
            self.pool = nn.Sequential(nn.Linear(256, 128), nn.GELU(), nn.LayerNorm(128))
        del self.spatial.transformer

    def context(self, data, rows, status=None):
        spatial = self.spatial
        relative, valid = data["relative"][rows], data["valid"][rows]
        rbf = spatial.radial_basis(relative[..., 2:3].clamp_min(0))
        guide = self.guide_embedding(data["labels"][rows])
        neighbors = (
            spatial.type_embedding(data["types"][rows])
            + spatial.ring_embedding(spatial.rings)[None]
            + spatial.exposure(relative, rbf, guide)
        )
        if self.arm in ("G10", "G11") and status is not None:
            neighbors = neighbors + self.status(status)
        center = group0(spatial)[None, None] + self.center_type(data["center_cell_type"][rows])[:, None]
        tokens = torch.cat([center, spatial.token_norm(neighbors)], dim=1)
        adjacency, edge = graph_geometry(relative, valid, self.arm in ("G01", "G11"))
        for layer in self.layers:
            tokens = layer(tokens, adjacency, edge)
        pooled = (tokens[:, 1:] * valid[:, :, None]).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
        return self.pool(torch.cat([tokens[:, 0], pooled], dim=-1))


def group0(spatial):
    ring = spatial.ring_embedding.weight[0]
    return ring if spatial.center.numel() == 1 else spatial.center.reshape_as(ring) + ring


def _save_center(module, state, prefix, metadata):
    if module.center.numel() == 1:
        metadata["merged_group0"] = True
        state[prefix + "center"] = module.center.expand(1, 1, module.ring_embedding.embedding_dim)


@torch.no_grad()
def _load_center(module, state, prefix, metadata, strict, missing, unexpected, errors):
    key = prefix + "center"
    saved = state.get(key)
    if saved is None or saved.shape != (1, 1, module.ring_embedding.embedding_dim):
        return
    merged = metadata.get("merged_group0", False)
    if merged:
        if torch.count_nonzero(saved).item():
            errors.append(f"{key} must be zero in a merged group-0 checkpoint")
            return
        state[key] = saved.new_zeros(1, 1, 1)
    module.center.set_(module.center.new_empty(state[key].shape))
    module.center.requires_grad_(not merged)
    module.center.grad = None


@torch.no_grad()
def merge_group0(spatial):
    if spatial.center.numel() == 1:
        return
    spatial.ring_embedding.weight[0].copy_(group0(spatial))
    spatial.center.set_(spatial.center.new_zeros(1, 1, 1))
    spatial.center.requires_grad_(False)
    spatial.center.grad = None
    if not getattr(spatial, "_group0_hooks", False):
        spatial.register_state_dict_post_hook(_save_center)
        spatial.register_load_state_dict_pre_hook(_load_center)
        spatial._group0_hooks = True
