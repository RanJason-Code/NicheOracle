"""NicheOracle Queried Spatial Graph-Field (QSGF) conditional latent flow model (Modules M2-M5)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def graph_geometry(relative: torch.Tensor, valid: torch.Tensor, local_edges: bool = True):
    """Build focal-neighbor + symmetrized 4-NN spatial graph and 11-d pairwise geometric edge features."""
    b, n, _ = relative.shape
    xy = torch.cat([relative.new_zeros(b, 1, 2), relative[..., :2]], dim=1)
    delta = xy[:, None, :, :] - xy[:, :, None, :]
    distance = delta.square().sum(-1).sqrt()
    alive = torch.cat([torch.ones(b, 1, dtype=torch.bool, device=valid.device), valid], dim=1)
    adjacency = torch.eye(n + 1, dtype=torch.bool, device=valid.device)[None].expand(b, -1, -1).clone()
    adjacency[:, 0, 1:] = valid
    adjacency[:, 1:, 0] = valid
    if local_edges:
        dist = distance[:, 1:, 1:].clone()
        legal = valid[:, :, None] & valid[:, None, :] & ~torch.eye(n, dtype=torch.bool, device=valid.device)[None]
        dist.masked_fill_(~legal, float("inf"))
        idx = dist.argsort(dim=-1, stable=True)[..., : min(4, n)]
        edges = torch.zeros_like(legal).scatter(-1, idx, True) & legal
        adjacency[:, 1:, 1:] |= edges | edges.transpose(1, 2)
    adjacency &= alive[:, :, None] & alive[:, None, :]
    adjacency |= torch.eye(n + 1, dtype=torch.bool, device=valid.device)[None]
    centers = torch.linspace(0.0, 4.0, 8, device=valid.device, dtype=relative.dtype)
    rbf = torch.exp(-0.5 * ((distance[..., None] - centers) / 0.65) ** 2)
    return adjacency, torch.cat([delta, distance[..., None], rbf], dim=-1)


class GraphLayer(nn.Module):
    """Pre-Norm 4-head edge-biased geometric graph attention layer."""

    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(128)
        self.qkv = nn.Linear(128, 384)
        self.edge = nn.Sequential(nn.Linear(11, 32), nn.GELU(), nn.Linear(32, 4))
        self.out = nn.Linear(128, 128)
        self.norm2 = nn.LayerNorm(128)
        self.ff = nn.Sequential(nn.Linear(128, 512), nn.GELU(), nn.Linear(512, 128))
        self.drop = nn.Dropout(0.05)

    def forward(self, x: torch.Tensor, adj: torch.Tensor, edge: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, n, 3, 4, 32).permute(2, 0, 3, 1, 4).unbind(0)
        bias = self.edge(edge).permute(0, 3, 1, 2).masked_fill(~adj[:, None], float("-inf"))
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=0.05 if self.training else 0.0)
        x = x + self.drop(self.out(y.transpose(1, 2).reshape(b, n, 128)))
        return x + self.drop(self.ff(self.norm2(x)))


class GOGuide(nn.Module):
    """256-d Gene Ontology prior MLP (256 -> 64 -> 32) + seen-gated perturbation ID residual (SubQ GOCondition)."""

    def __init__(self, features: np.ndarray, seen: set[int] | np.ndarray):
        super().__init__()
        feat_t = torch.as_tensor(np.asarray(features, dtype=np.float32), dtype=torch.float32)
        self.register_buffer("features", feat_t)
        seen_set = set(seen) if isinstance(seen, set) else set(np.asarray(seen, dtype=np.int64).tolist())
        seen_vec = torch.tensor([i in seen_set for i in range(len(feat_t))], dtype=torch.float32)[:, None]
        self.register_buffer("seen", seen_vec)
        self.project = nn.Sequential(nn.Linear(feat_t.shape[1], 64), nn.GELU(), nn.Linear(64, 32))
        self.residual = nn.Embedding(len(feat_t), 32)
        nn.init.zeros_(self.residual.weight)

    def forward(self, shifted_labels: torch.Tensor) -> torch.Tensor:
        idx = shifted_labels - 3
        return self.project(self.features[idx]) + self.residual(idx) * self.seen[idx]


class NeighborhoodEncoder(nn.Module):
    """Center-guide-modulated spatial exposure encoder (part of QSGF M2)."""

    def __init__(self, cell_types: int = 15, dim: int = 128, neighbors: int = 16, rbf_width: float = 0.65):
        super().__init__()
        self.type_embedding = nn.Embedding(cell_types, dim)
        self.ring_embedding = nn.Embedding(3, dim)
        self.spatial_exposure = nn.Sequential(nn.Linear(11, dim), nn.GELU(), nn.Linear(dim, dim))
        self.guide_modulation = nn.Sequential(nn.Linear(32, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim * 2))
        self.token_norm = nn.LayerNorm(dim)
        self.center = nn.Parameter(torch.empty(1, 1, dim))
        self.output_norm = nn.LayerNorm(dim)
        self.register_buffer("rings", torch.tensor([1] * (neighbors // 2) + [2] * (neighbors - neighbors // 2)))
        self.register_buffer("rbf_centers", torch.linspace(0.0, 4.0, 8))
        self.register_buffer("rbf_width", torch.tensor(float(rbf_width)))
        nn.init.normal_(self.center, std=0.02)


def group0(spatial: NeighborhoodEncoder) -> torch.Tensor:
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
def merge_group0(spatial: NeighborhoodEncoder) -> None:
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


class NicheOracleDecoder(nn.Module):
    """Shared LogDecoder mapping 64-d latent -> 5,000 log1p genes (exact key match: net.{0,2,4})."""

    def __init__(self, latent_dim: int = 64, n_genes: int = 5000):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.GELU(),
            nn.Linear(256, 256),
            nn.GELU(),
            nn.Linear(256, n_genes),
            nn.Softplus(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


def heun_integrate(model: nn.Module, initial: torch.Tensor, label: torch.Tensor, ctx: torch.Tensor, steps: int = 20) -> torch.Tensor:
    """20-step second-order Heun ODE integrator from t=0 to t=1."""
    state = initial
    dt = 1.0 / steps
    for step in range(steps):
        t = torch.full((len(state),), step * dt, device=state.device, dtype=state.dtype)
        first = model(state, t, label, ctx)
        second = model(state + dt * first, t + dt, label, ctx)
        state = state + dt * (first + second) * 0.5
    return state


class NicheOracleQSGFFlow(nn.Module):
    """NicheOracle QSGF conditional latent flow network (exact SubQ Basic architecture, zero status keys)."""

    def __init__(
        self,
        *,
        latent_dim: int = 64,
        go_features: np.ndarray,
        seen_labels: set[int] | np.ndarray,
        n_types: int = 15,
        n_center_types: int = 6,
        comp_dim: int = 48,
        comp_mean: torch.Tensor,
        comp_std: torch.Tensor,
        zmean: torch.Tensor,
        zstd: torch.Tensor,
        rbf_width: float = 0.65,
    ):
        super().__init__()
        self.spatial = NeighborhoodEncoder(cell_types=n_types, dim=128, neighbors=16, rbf_width=rbf_width)
        self.guide_embedding = GOGuide(go_features, seen_labels)
        self.state = nn.Sequential(nn.Linear(latent_dim, 384), nn.GELU(), nn.Linear(384, 256), nn.GELU())
        self.condition = nn.Sequential(nn.Linear(176, 192), nn.GELU(), nn.Linear(192, 128), nn.GELU())
        self.velocity = nn.Sequential(
            nn.Linear(384, 512),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(512, 512),
            nn.GELU(),
            nn.Linear(512, latent_dim),
        )
        self.center_type = nn.Embedding(n_center_types, 128)
        nn.init.zeros_(self.center_type.weight)

        merge_group0(self.spatial)

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(23031)
            self.multilayer = GraphLayer()
            self.multiring = nn.Embedding(3, 128)
            self.query = nn.Sequential(nn.Linear(latent_dim + 32 + 128, 128), nn.GELU(), nn.LayerNorm(128))
            self.composition = nn.Sequential(nn.Linear(comp_dim, 128), nn.GELU(), nn.LayerNorm(128))
            self.key = nn.Linear(128, 128)
            self.value = nn.Linear(128, 128)
            self.knorm = nn.LayerNorm(128)
            self.distance_bias = nn.Linear(8, 4)
            self.relation = nn.Embedding(n_center_types * n_types, 4)
            self.ntypes = int(n_types)
            self.weight_embed = nn.Linear(1, 128)
            self.pooled_norm = nn.LayerNorm(128)
            self.scale_gate = nn.Linear(128, 3)
            self.fusion = nn.Sequential(nn.Linear(384, 128), nn.GELU(), nn.Linear(128, 128))
            nn.init.zeros_(self.fusion[-1].weight)
            nn.init.zeros_(self.fusion[-1].bias)
            self.fusion_gate = nn.Linear(384, 1)
            nn.init.constant_(self.fusion_gate.bias, -2.0)

        self.register_buffer("composition_mean", comp_mean.detach().cpu().clone())
        self.register_buffer("composition_std", comp_std.detach().cpu().clone())
        self.register_buffer("zmean", zmean.detach().cpu().clone())
        self.register_buffer("zstd", zstd.detach().cpu().clone())
        self.register_buffer("ring_ids", torch.tensor([0] * 16 + [1] * 16 + [2] * 32, dtype=torch.long))

    @staticmethod
    def time_embedding(t: torch.Tensor) -> torch.Tensor:
        angle = t[:, None] * (2.0 ** torch.arange(8, device=t.device, dtype=t.dtype) * math.pi)[None]
        return torch.cat([angle.sin(), angle.cos()], dim=1)

    def forward(self, state: torch.Tensor, t: torch.Tensor, label: torch.Tensor, spatial_ctx: torch.Tensor) -> torch.Tensor:
        cond = self.condition(torch.cat([spatial_ctx, self.guide_embedding(label + 3), self.time_embedding(t)], dim=1))
        return self.velocity(torch.cat([self.state(state), cond], dim=1))

    def prepare_multiscale(self, data: dict[str, torch.Tensor], rows: torch.Tensor) -> dict[str, torch.Tensor]:
        """Module M2 & M4: location-shared geometric graph encoding & exposure field projection."""
        rel = data["multi_relative"][rows]
        valid = data["multi_valid"][rows]
        ty = data["multi_types"][rows]
        dist = rel[..., 2]
        sp = self.spatial
        rbf = torch.exp(-0.5 * ((dist[..., None] - sp.rbf_centers) / sp.rbf_width) ** 2)
        guide = self.guide_embedding(data["labels"][rows] + 3)
        scale, shift = sp.guide_modulation(guide).chunk(2, dim=-1)
        exposure = sp.spatial_exposure(torch.cat([rel, rbf], dim=-1)) * (1.0 + scale.tanh()[:, None]) + shift[:, None]

        log_w = data["multi_log_w"][rows].masked_fill(~valid, 0.0)
        node = sp.type_embedding(ty) + self.multiring(self.ring_ids)[None] + exposure + self.weight_embed(log_w[..., None])
        node = sp.token_norm(node)

        center_ids = data["center_cell_type"][rows]
        center = self.center_type(center_ids)
        token = group0(sp)[None, None] + center[:, None]
        x = torch.cat([token, node], dim=1)
        adj, edge = graph_geometry(rel, valid, local_edges=True)
        x = self.knorm(self.multilayer(x, adj, edge)[:, 1:])

        b, n, _ = x.shape
        k = self.key(x).reshape(b, n, 4, 32).permute(0, 2, 1, 3)
        v = self.value(x).reshape(b, n, 4, 32).permute(0, 2, 1, 3)
        bias = (self.distance_bias(rbf) + self.relation(center_ids[:, None] * self.ntypes + ty)).permute(0, 2, 1)
        bias = bias + log_w[:, None, :]
        comp = self.composition((data["multi_composition"][rows] - self.composition_mean) / self.composition_std)
        return dict(keys=k, values=v, bias=bias, valid=valid, guide=guide, center=center, composition=comp)

    def fuse_context(
        self,
        features: dict[str, torch.Tensor],
        z0: torch.Tensor,
        *,
        owners: torch.Tensor | None = None,
        return_weights: bool = False,
    ):
        """Module M3 & M5: dynamic state x perturbation query readout & gated residual fusion."""
        if owners is not None:
            features = {k: v[owners] for k, v in features.items()}
        legacy = features["center"]
        z_in = (z0 - self.zmean) / self.zstd
        q = self.query(torch.cat([z_in, features["guide"], legacy], dim=-1))

        query_heads = q.reshape(len(q), 4, 1, 32)
        score = (query_heads * features["keys"]).sum(-1) / (32.0 ** 0.5) + features["bias"]
        valid = features["valid"]

        hs, has_valid, attn_list = [], [], []
        for hi in (16, 32, 64):
            mask = torch.zeros_like(valid)
            mask[:, :hi] = valid[:, :hi]
            any_v = mask.any(1)
            has_valid.append(any_v)
            safe = mask.clone()
            safe[:, 0] |= ~any_v
            weight = torch.softmax(score.masked_fill(~safe[:, None], -1e4), dim=-1) * mask[:, None]
            weight = weight / weight.sum(-1, keepdim=True).clamp_min(1e-8)
            hs.append((weight[..., None] * features["values"]).sum(2).reshape(len(q), 128))
            if return_weights:
                attn_list.append(weight.mean(1))

        logits = self.scale_gate(q)
        win_ok = torch.stack(has_valid, dim=1)
        safe_ok = win_ok | (~win_ok.any(dim=1, keepdim=True))
        logits = logits.masked_fill(~safe_ok, -1e4)
        scale_w = torch.softmax(logits, dim=-1) * win_ok.to(logits.dtype)
        scale_w = scale_w / scale_w.sum(-1, keepdim=True).clamp_min(1e-8)
        h = self.pooled_norm((torch.stack(hs, dim=1) * scale_w[..., None]).sum(dim=1))

        combined = torch.cat([q, h, features["composition"]], dim=-1)
        gate = torch.sigmoid(self.fusion_gate(combined))
        ctx = legacy + gate * self.fusion(combined)

        if return_weights:
            eff_attn = (torch.stack(attn_list, dim=1) * scale_w[..., None]).sum(dim=1)
            return ctx, dict(scale_weights=scale_w, eff_attn=eff_attn, fusion_gate=gate)
        return ctx


def fetch_expression(expr_obj, idx, device: torch.device) -> torch.Tensor:
    if isinstance(expr_obj, torch.Tensor):
        t_idx = idx.to(expr_obj.device) if isinstance(idx, torch.Tensor) else torch.as_tensor(idx, device=expr_obj.device)
        return expr_obj[t_idx].to(device)
    np_idx = idx.cpu().numpy() if isinstance(idx, torch.Tensor) else np.asarray(idx)
    return torch.as_tensor(np.array(expr_obj[np_idx], dtype=np.float32), device=device)


class NicheOracleSystem(nn.Module):
    """Multi-slice NicheOracle system holding per-slice QSGF flows and a shared LogDecoder."""

    def __init__(self, flows: dict[str, NicheOracleQSGFFlow], decoder: NicheOracleDecoder, *, ode_steps: int = 20):
        super().__init__()
        self.flows = nn.ModuleDict(flows)
        self.decoder = decoder
        self.ode_steps = int(ode_steps)

    def compute_loss(
        self,
        fold: str,
        data: dict,
        rows: torch.Tensor,
        src: torch.Tensor,
        tt: torch.Tensor,
        *,
        stage: str,
        rec_weight: float = 0.1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        flow = self.flows[fold]
        flow.train()
        self.decoder.train(stage == "joint")
        z0 = data["latent"][src]
        z1 = data["latent"][rows]
        lab = data["labels"][rows]
        zt = (1.0 - tt[:, None]) * z0 + tt[:, None] * z1

        prep = flow.prepare_multiscale(data, rows)
        ctx = flow.fuse_context(prep, z0)
        fm_loss = (flow(zt, tt, lab, ctx) - (z1 - z0)).square().mean()

        end_loss = fm_loss.new_zeros(())
        rec_loss = fm_loss.new_zeros(())
        if stage == "joint":
            flow.eval()
            self.decoder.eval()
            prep_e = flow.prepare_multiscale(data, rows)
            ctx_e = flow.fuse_context(prep_e, z0)
            ep = heun_integrate(flow, z0, lab, ctx_e, steps=self.ode_steps)
            ex_rows = fetch_expression(data["expression"], rows, ep.device)
            ex_src = fetch_expression(data["expression"], src, ep.device)
            end_loss = (self.decoder(ep) - ex_rows).square().mean()
            rec_loss = 0.5 * (
                (self.decoder(z1) - ex_rows).square().mean()
                + (self.decoder(z0) - ex_src).square().mean()
            )
            flow.train()
            self.decoder.train()

        total = fm_loss + end_loss + rec_weight * rec_loss
        return total, torch.stack((fm_loss.detach(), end_loss.detach(), rec_loss.detach()))

    @torch.no_grad()
    def predict(
        self,
        fold: str,
        data: dict,
        rows: np.ndarray,
        *,
        batch_size: int = 256,
        collect_weights: bool = False,
    ):
        self.eval()
        flow = self.flows[fold]
        device = data["latent"].device
        preds, betas_all, gates_all = [], [], []
        for lo in range(0, len(rows), batch_size):
            rr = torch.as_tensor(rows[lo : lo + batch_size], device=device, dtype=torch.long)
            cand = data["candidates"][rr]
            w = data["weights"][rr]
            legal = (cand >= 0) & (w > 0)
            owner, slot = torch.where(legal)
            prep = flow.prepare_multiscale(data, rr)

            parts, betas, gates = [], [], []
            for ii, jj in zip(owner.split(1024), slot.split(1024)):
                if not len(ii):
                    continue
                z0 = data["latent"][cand[ii, jj]]
                if collect_weights:
                    ctx, winfo = flow.fuse_context(prep, z0, owners=ii, return_weights=True)
                    betas.append(winfo["scale_weights"])
                    gates.append(winfo["fusion_gate"])
                else:
                    ctx = flow.fuse_context(prep, z0, owners=ii, return_weights=False)
                z1 = heun_integrate(flow, z0, data["labels"][rr[ii]], ctx, steps=self.ode_steps)
                parts.append(self.decoder(z1))

            decoded = torch.cat(parts, dim=0)
            dense = decoded.new_zeros((*cand.shape, decoded.shape[-1]))
            dense[owner, slot] = decoded
            preds.append((dense * w[..., None]).sum(1).cpu().numpy().astype(np.float32))

            if collect_weights:
                bcat = torch.cat(betas, dim=0)
                gcat = torch.cat(gates, dim=0)
                bdense = bcat.new_zeros((*cand.shape, bcat.shape[-1]))
                gdense = gcat.new_zeros((*cand.shape, 1))
                bdense[owner, slot] = bcat
                gdense[owner, slot] = gcat
                betas_all.append((bdense * w[..., None]).sum(1).cpu().numpy().astype(np.float32))
                gates_all.append((gdense * w[..., None]).sum(1).squeeze(-1).cpu().numpy().astype(np.float32))

        pred_arr = np.concatenate(preds, axis=0)
        if collect_weights:
            return pred_arr, np.concatenate(betas_all, axis=0), np.concatenate(gates_all, axis=0)
        return pred_arr

    def load_checkpoint(self, ckpt_path: Path, device: torch.device) -> dict:
        """Load official subQ-1_to_5_best.pt or newly trained checkpoint with strict=True."""
        ck = torch.load(Path(ckpt_path), map_location=device, weights_only=False)
        for fold, flow in self.flows.items():
            flow.load_state_dict(ck["flows"][fold], strict=True)
        dec_sd = ck["decoder"]
        if not any(k.startswith("net.") for k in dec_sd):
            dec_sd = {f"net.{k}": v for k, v in dec_sd.items()}
        self.decoder.load_state_dict(dec_sd, strict=True)
        return ck
