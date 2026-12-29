"""Queried Spatial Graph-Field (QSGF) conditional latent flow model.

Implements Modules M2, M3, M4, and M5 of NicheOracle (code variant ``CleanM_Raw``):
  - M2: Single shared 65-node geometric graph attention layer (1 center + 64 stratified
    neighbors) with 8-kernel Gaussian RBF distance expansion, perturbation FiLM modulation,
    symmetric 4-NN neighbor edges, 11-d pairwise edge bias, and Horvitz-Thompson weight
    embedding ``W_w * log(w_ik)``. Redundant independent local branch is removed (~1.13M
    total parameters per flow).
  - M3: State x perturbation shared query ``Q_ij = LN(GELU(Linear([z_tilde_j || e_pi || E_center(c_i)])))``
    driving 4-head cross-attention with RBF distance bias, center-neighbor type-pair bias,
    and Horvitz-Thompson log prior ``+ log(w_ik)`` across three nested cumulative windows
    (<= R_1 [0:16], <= R_2 [0:32], <= R_3 [0:64]), combined by empty-window-safe scale gate
    ``beta_ij`` and ``LayerNorm``.
  - M4: Uncapped continuous 3T + 3 exponential-decay exposure field encoder ``h_i^field``.
  - M5: Center-identity-anchored zero-initialized residual MLP modulated by a scalar
    sigmoid gate (bias initialized to -2.0):
      h_ij = E_center(c_i) + gamma_ij * F_fus([Q_ij || h_ij^scale || h_i^field]).
"""

import torch
from torch import nn

from .graph import GraphFlow, GraphLayer, graph_geometry, group0, merge_group0

QSGF_VARIANTS = {
    "qsgf": dict(
        use_ht=True,
        use_pooled_ln=True,
        empty_mask=True,
        readout="cumulative",
        zero_hm=False,
        zero_graph=False,
        zero_field=False,
        use_gate=True,
        static_niche=False,
        no_state_query=False,
    ),
    "no_spatial": dict(
        use_ht=False,
        use_pooled_ln=False,
        empty_mask=True,
        readout="cumulative",
        zero_hm=True,
        zero_graph=True,
        zero_field=True,
        use_gate=True,
        static_niche=False,
        no_state_query=False,
    ),
    "no_graph": dict(
        use_ht=True,
        use_pooled_ln=True,
        empty_mask=True,
        readout="cumulative",
        zero_hm=False,
        zero_graph=True,
        zero_field=False,
        use_gate=True,
        static_niche=False,
        no_state_query=False,
    ),
    "no_field": dict(
        use_ht=True,
        use_pooled_ln=True,
        empty_mask=True,
        readout="cumulative",
        zero_hm=False,
        zero_graph=False,
        zero_field=True,
        use_gate=True,
        static_niche=False,
        no_state_query=False,
    ),
    "single_scale": dict(
        use_ht=True,
        use_pooled_ln=True,
        empty_mask=True,
        readout="single",
        zero_hm=False,
        zero_graph=False,
        zero_field=False,
        use_gate=True,
        static_niche=False,
        no_state_query=False,
    ),
    "disjoint_rings": dict(
        use_ht=True,
        use_pooled_ln=True,
        empty_mask=True,
        readout="disjoint",
        zero_hm=False,
        zero_graph=False,
        zero_field=False,
        use_gate=True,
        static_niche=False,
        no_state_query=False,
    ),
    "no_gate": dict(
        use_ht=True,
        use_pooled_ln=True,
        empty_mask=True,
        readout="cumulative",
        zero_hm=False,
        zero_graph=False,
        zero_field=False,
        use_gate=False,
        concat_fusion=True,
        static_niche=False,
        no_state_query=False,
    ),
    "static_niche": dict(
        use_ht=True,
        use_pooled_ln=True,
        empty_mask=True,
        readout="cumulative",
        zero_hm=False,
        zero_graph=False,
        zero_field=False,
        use_gate=True,
        static_niche=True,
        no_state_query=False,
    ),
    "no_state_query": dict(
        use_ht=True,
        use_pooled_ln=True,
        empty_mask=True,
        readout="cumulative",
        zero_hm=False,
        zero_graph=False,
        zero_field=False,
        use_gate=True,
        static_niche=False,
        no_state_query=True,
    ),
}


class QSGFFlow(GraphFlow):
    """NicheOracle Queried Spatial Graph-Field (QSGF) conditional latent flow network."""

    def __init__(
        self,
        latent_dim=64,
        labels=1,
        types=1,
        center_types=1,
        *,
        comp_dim=None,
        variant="qsgf",
        arm="G11",
        composition_mean=None,
        composition_std=None,
        zmean=None,
        zstd=None,
    ):
        super().__init__(latent_dim, labels, types, center_types, arm)
        if variant not in QSGF_VARIANTS:
            raise ValueError(f"unknown QSGF variant {variant!r}; expected one of {list(QSGF_VARIANTS)}")
        self.variant = variant
        self.spec = dict(QSGF_VARIANTS[variant])
        comp_dim = (3 * types + 3) if comp_dim is None else int(comp_dim)
        self.comp_dim = comp_dim

        merge_group0(self.spatial)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(23031)
            self.multilayer = GraphLayer()
            self.multiring = nn.Embedding(3, 128)
            self.query = nn.Sequential(nn.Linear(latent_dim + 32 + 128, 128), nn.GELU(), nn.LayerNorm(128))
            self.composition = nn.Sequential(nn.Linear(comp_dim, 128), nn.GELU(), nn.LayerNorm(128))
            self.key = nn.Linear(128, 128)
            self.value = nn.Linear(128, 128)
            self.knorm = nn.LayerNorm(128)
            self.distance_bias = nn.Linear(8, 4)
            self.relation = nn.Embedding(self.center_type.num_embeddings * types, 4)
            self.ntypes = int(types)
            if self.spec["use_ht"]:
                self.weight_embed = nn.Linear(1, 128)
            if self.spec["use_pooled_ln"]:
                self.pooled_norm = nn.LayerNorm(128)
            if self.spec["readout"] != "single":
                self.scale_gate = nn.Linear(128, 3)
            if self.spec.get("concat_fusion", False):
                self.spatial_proj = nn.Sequential(nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 64))
                nn.init.zeros_(self.spatial_proj[-1].weight)
                nn.init.zeros_(self.spatial_proj[-1].bias)
                self.flow_center_proj = nn.Linear(128, 64)
            else:
                self.fusion = nn.Sequential(nn.Linear(384, 128), nn.GELU(), nn.Linear(128, 128))
                nn.init.zeros_(self.fusion[-1].weight)
                nn.init.zeros_(self.fusion[-1].bias)
                if self.spec["use_gate"]:
                    self.fusion_gate = nn.Linear(384, 1)
                    nn.init.constant_(self.fusion_gate.bias, -2.0)

        self.register_buffer(
            "composition_mean",
            torch.zeros(comp_dim) if composition_mean is None else torch.as_tensor(composition_mean, dtype=torch.float32).clone(),
        )
        self.register_buffer(
            "composition_std",
            torch.ones(comp_dim) if composition_std is None else torch.as_tensor(composition_std, dtype=torch.float32).clone(),
        )
        self.register_buffer(
            "zmean",
            torch.zeros(latent_dim) if zmean is None else torch.as_tensor(zmean, dtype=torch.float32).clone(),
        )
        self.register_buffer(
            "zstd",
            torch.ones(latent_dim) if zstd is None else torch.as_tensor(zstd, dtype=torch.float32).clone(),
        )
        self.register_buffer("ring_ids", torch.tensor([0] * 16 + [1] * 16 + [2] * 32, dtype=torch.long))

        # Remove legacy independent Local branch modules (single shared QSGF graph)
        del self.layers, self.status, self.pool

    def prepare_multiscale(self, data, rows, neighbor_status=None):
        """Location-shared forward pass (computed once per focal tissue position)."""
        guide = self.guide_embedding(data["labels"][rows])
        center_ids = data["center_cell_type"][rows]
        center = self.center_type(center_ids)
        if self.spec["zero_hm"]:
            return dict(guide=guide, center=center)

        rel = data["multi_relative"][rows]
        valid = data["multi_valid"][rows]
        ty = data["multi_types"][rows]
        dist = rel[..., 2]
        sp = self.spatial
        rbf = sp.radial_basis(dist[..., None].clamp_min(0.0))

        if self.spec["static_niche"]:
            exposure = sp.spatial_exposure(torch.cat([rel, rbf], dim=-1))
        else:
            exposure = sp.exposure(rel, rbf, guide)

        ring_ids = self.ring_ids[: rel.shape[1]]
        node = sp.type_embedding(ty) + self.multiring(ring_ids)[None] + exposure
        if self.spec["use_ht"] and "multi_log_w" in data:
            log_w = data["multi_log_w"][rows].masked_fill(~valid, 0.0)
            node = node + self.weight_embed(log_w[..., None])
        else:
            log_w = None

        if neighbor_status is not None and hasattr(self, "multi_status"):
            node = node + self.multi_status(neighbor_status.masked_fill(~valid, 0))

        node = sp.token_norm(node)
        center_token = group0(sp)[None, None] + center[:, None]
        x = torch.cat([center_token, node], dim=1)
        adj, edge = graph_geometry(rel, valid, local_edges=True)
        encoded = self.knorm(self.multilayer(x, adj, edge)[:, 1:])

        batch, n_slots, _ = encoded.shape
        keys = self.key(encoded).reshape(batch, n_slots, 4, 32).permute(0, 2, 1, 3)
        values = self.value(encoded).reshape(batch, n_slots, 4, 32).permute(0, 2, 1, 3)
        bias = (self.distance_bias(rbf) + self.relation(center_ids[:, None] * self.ntypes + ty)).permute(0, 2, 1)
        if log_w is not None:
            # Horvitz-Thompson exact unbiased importance sampling log-prior in attention logits
            bias = bias + log_w[:, None, :]

        comp = self.composition((data["multi_composition"][rows] - self.composition_mean) / self.composition_std)
        return dict(keys=keys, values=values, bias=bias, valid=valid, guide=guide, center=center, composition=comp)

    def _window_masks(self, valid):
        readout = self.spec["readout"]
        if readout == "single":
            return [valid]
        slices = ((0, 16), (0, 32), (0, 64)) if readout == "cumulative" else ((0, 16), (16, 32), (32, 64))
        n_slots = valid.shape[1]
        masks = []
        for lo, hi in slices:
            mask = torch.zeros_like(valid)
            hi_clamped = min(hi, n_slots)
            if lo < hi_clamped:
                mask[:, lo:hi_clamped] = valid[:, lo:hi_clamped]
            masks.append(mask)
        return masks

    def fuse_context(self, legacy, features, z0, return_attention=False):
        """Per-matched-control dynamic query readout and identity-anchored gated residual fusion."""
        z_in = (z0 - self.zmean) / self.zstd
        g_in = torch.zeros_like(features["guide"]) if self.spec["static_niche"] else features["guide"]
        if self.spec["no_state_query"]:
            z_in = torch.zeros_like(z_in)
        q = self.query(torch.cat([z_in, g_in, features["center"]], dim=-1))

        if self.spec["zero_hm"]:
            zeros = torch.zeros_like(q)
            combined = torch.cat([q, zeros, zeros], dim=-1)
            gate = torch.sigmoid(self.fusion_gate(combined)) if self.spec["use_gate"] else q.new_ones((len(q), 1))
            ctx = legacy + gate * self.fusion(combined)
            if return_attention:
                n_slots = 64
                return ctx, dict(
                    attention_weights=q.new_zeros((len(q), 3, 4, n_slots)),
                    effective_attention=q.new_zeros((len(q), n_slots)),
                    scale_weights=q.new_zeros((len(q), 3)),
                    fusion_gate=gate,
                )
            return ctx

        query_heads = q.reshape(len(q), 4, 1, 32)
        score = (query_heads * features["keys"]).sum(-1) / (32.0 ** 0.5) + features["bias"]
        masks = self._window_masks(features["valid"])

        hs, has_valid, attn_windows, attn_head_mean = [], [], [], []
        for mask in masks:
            any_v = mask.any(1)
            has_valid.append(any_v)
            safe = mask.clone()
            safe[:, 0] |= ~any_v
            weight = torch.softmax(score.masked_fill(~safe[:, None], -1e4), dim=-1) * mask[:, None]
            weight = weight / weight.sum(-1, keepdim=True).clamp_min(1e-8)
            hs.append((weight[..., None] * features["values"]).sum(2).reshape(len(q), 128))
            if return_attention:
                attn_windows.append(weight)
                attn_head_mean.append(weight.mean(1))

        if self.spec["readout"] == "single":
            h_scale = hs[0]
            scale_w = q.new_ones((len(q), 1))
        else:
            logits = self.scale_gate(q)
            if self.spec["empty_mask"]:
                win_ok = torch.stack(has_valid, dim=1)
                all_empty = ~win_ok.any(dim=1, keepdim=True)
                logits = logits.masked_fill(~(win_ok | all_empty), -1e4)
                scale_w = torch.softmax(logits, dim=-1) * win_ok.to(logits.dtype)
                scale_w = scale_w / scale_w.sum(-1, keepdim=True).clamp_min(1e-8)
            else:
                scale_w = torch.softmax(logits, dim=-1)
            h_scale = (torch.stack(hs, dim=1) * scale_w[..., None]).sum(dim=1)

        if self.spec["use_pooled_ln"]:
            h_scale = self.pooled_norm(h_scale)
        if self.spec["zero_graph"]:
            h_scale = torch.zeros_like(h_scale)
        h_field = torch.zeros_like(features["composition"]) if self.spec["zero_field"] else features["composition"]

        if self.spec.get("concat_fusion", False):
            spatial_64 = self.spatial_proj(torch.cat([h_scale, h_field], dim=-1))
            center_64 = self.flow_center_proj(legacy)
            ctx = torch.cat([center_64, spatial_64], dim=-1)
            gate = spatial_64.norm(dim=-1, keepdim=True)
        else:
            combined = torch.cat([q, h_scale, h_field], dim=-1)
            gate = torch.sigmoid(self.fusion_gate(combined)) if self.spec["use_gate"] else q.new_ones((len(q), 1))
            ctx = legacy + gate * self.fusion(combined)

        if return_attention:
            eff_attn = (torch.stack(attn_head_mean, dim=1) * scale_w[..., None]).sum(dim=1)
            return ctx, dict(
                attention_weights=torch.stack(attn_windows, dim=1),
                effective_attention=eff_attn,
                scale_weights=scale_w,
                fusion_gate=gate,
            )
        return ctx
