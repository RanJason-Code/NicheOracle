"""Tests for QSGFFlow architecture, zero-init identity start, empty-window safety, and ablation variants."""

import numpy as np
import pytest
import torch

from nicheoracle.model.backbone import heun_integrate
from nicheoracle.model.perturbation import ESMGuide, ExternalGuide, GOGuide
from nicheoracle.model.qsgf import QSGF_VARIANTS, QSGFFlow


def _make_batch(batch=6, n_types=4, n_labels=5, latent_dim=64, seed=0):
    rng = np.random.default_rng(seed)
    valid = torch.zeros((batch, 64), dtype=torch.bool)
    valid[:, :10] = True
    valid[:, 16:26] = True
    valid[:, 32:50] = True
    # Leave ring 1 completely empty for row 0 to test empty-window safety
    valid[0, :16] = False
    rel = torch.as_tensor(rng.uniform(-1.5, 1.5, size=(batch, 64, 3)), dtype=torch.float32)
    rel[..., 2] = rel[..., :2].norm(dim=-1).clamp(max=3.9)
    return dict(
        labels=torch.as_tensor(rng.integers(0, n_labels, size=batch), dtype=torch.long),
        center_cell_type=torch.as_tensor(rng.integers(0, n_types, size=batch), dtype=torch.long),
        multi_types=torch.as_tensor(rng.integers(0, n_types, size=(batch, 64)), dtype=torch.long),
        multi_relative=rel,
        multi_valid=valid,
        multi_log_w=torch.as_tensor(rng.uniform(0.0, 2.0, size=(batch, 64)), dtype=torch.float32) * valid,
        multi_composition=torch.as_tensor(rng.uniform(0.0, 3.0, size=(batch, 3 * n_types + 3)), dtype=torch.float32),
        z0=torch.as_tensor(rng.normal(size=(batch, latent_dim)), dtype=torch.float32),
    )


def test_qsgf_zero_init_identity_and_empty_window_safety():
    batch = _make_batch()
    rows = torch.arange(6)
    flow = QSGFFlow(latent_dim=64, labels=5, types=4, center_types=4, variant="qsgf").eval()
    # Local legacy branch must be deleted
    assert not hasattr(flow, "layers")
    assert not hasattr(flow, "pool")

    prep = flow.prepare_multiscale(batch, rows)
    ctx, attn = flow.fuse_context(prep["center"], prep, batch["z0"], return_attention=True)

    # Zero-initialized residual guarantees exact identity cold start h_ij == E_center(c_i)
    assert torch.allclose(ctx, prep["center"], atol=1e-7)
    assert torch.isfinite(attn["effective_attention"]).all()
    assert torch.isfinite(attn["scale_weights"]).all()
    # Empty window 0 for row 0 must receive zero scale weight
    assert attn["scale_weights"][0, 0].item() == 0.0
    assert torch.isclose(attn["scale_weights"][0].sum(), torch.tensor(1.0), atol=1e-5)
    # Composite effective attention sums to 1 across valid slots for every row
    assert torch.allclose(attn["effective_attention"].sum(dim=-1), torch.ones(6), atol=1e-5)
    # Initial fusion gate bias = -2.0 -> sigmoid(-2) ~ 0.1192
    assert attn["fusion_gate"].shape == (6, 1)


@pytest.mark.parametrize("variant", list(QSGF_VARIANTS))
def test_all_qsgf_ablation_variants_forward_and_backward(variant):
    batch = _make_batch()
    rows = torch.arange(6)
    flow = QSGFFlow(latent_dim=64, labels=5, types=4, center_types=4, variant=variant)
    prep = flow.prepare_multiscale(batch, rows)
    ctx, attn = flow.fuse_context(prep["center"], prep, batch["z0"], return_attention=True)
    t = torch.linspace(0.0, 1.0, 6)
    vel = flow(batch["z0"], t, batch["labels"], ctx)
    assert vel.shape == (6, 64) and torch.isfinite(vel).all()
    assert torch.isfinite(attn["scale_weights"]).all()
    loss = vel.square().mean()
    loss.backward()
    if variant == "no_gate":
        assert flow.spatial_proj[-1].weight.grad is not None
        assert flow.flow_center_proj.weight.grad is not None
    else:
        assert flow.fusion[-1].weight.grad is not None

    # Heun ODE integration check
    flow.eval()
    with torch.no_grad():
        end = heun_integrate(flow, batch["z0"], batch["labels"], ctx, steps=4)
    assert end.shape == (6, 64) and torch.isfinite(end).all()


def test_perturbation_guides_mask_unseen_residuals():
    rng = np.random.default_rng(42)
    go256 = GOGuide(rng.normal(size=(6, 256)).astype(np.float32), seen=[0, 1, 2])
    ext234 = ExternalGuide(rng.normal(size=(6, 234)).astype(np.float32), seen=[0, 1])
    esm = ESMGuide(rng.normal(size=(6, 1280)).astype(np.float32))
    idx = torch.tensor([0, 1, 4, 5], dtype=torch.long)
    assert go256(idx).shape == (4, 32)
    assert ext234(idx).shape == (4, 32)
    assert esm(idx).shape == (4, 32)
    # Unified SubQ GOCondition convention: (P, d_GO) features, (P, 1) seen, zero-initialized residual
    assert go256.features.shape == (6, 256)
    assert go256.seen.shape == (6, 1)
    assert go256.residual.weight.shape == (6, 32)
    assert torch.count_nonzero(go256.residual.weight).item() == 0
    assert ext234.seen.shape == (6, 1)
    assert torch.count_nonzero(ext234.residual.weight).item() == 0
    # Unseen target (index 5) must have zero seen mask; seen target (index 0) has mask 1
    assert go256.seen[5, 0].item() == 0.0
    assert go256.seen[0, 0].item() == 1.0
