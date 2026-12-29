"""End-to-end tests for NicheOracle API, NaN zero-leakage poison check, niche swap, save/load, and CLI."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from nicheoracle import NicheOracle, NicheOracleConfig
from nicheoracle.cli import main as cli_main


def _synthetic_anndata(seed=23):
    rng = np.random.default_rng(seed)
    n_targets, n_controls, n_genes, latent_dim = 48, 24, 32, 64
    n = n_targets + n_controls
    xy = rng.uniform(0.0, 400.0, size=(n, 2))
    cell_types = np.array(["Tumor", "T_cell", "Macrophage"][0:3])[rng.integers(0, 3, size=n)]
    perts = np.r_[rng.choice(["sgStat1", "sgIcam1", "sgUtrn"], size=n_targets), np.repeat("NTC", n_controls)]
    splits = np.r_[np.repeat("train", 30), np.repeat("val", 8), np.repeat("test", 10), np.repeat("control", n_controls)]
    obs = pd.DataFrame(dict(perturbation=perts, cell_type=cell_types, slice="S1", niche=0, split=splits))
    latent = rng.normal(size=(n, latent_dim)).astype(np.float32)
    expr = np.abs(rng.normal(loc=1.0, scale=0.4, size=(n, n_genes))).astype(np.float32)
    return SimpleNamespace(X=expr, obs=obs, obsm={"X_scVI": latent, "spatial": xy})


def test_api_end_to_end_zero_leakage_and_serialization(tmp_path):
    adata = _synthetic_anndata()
    model = NicheOracle.from_anndata(adata, device="cpu", top_k=4)
    assert model.config.architecture == "qsgf"
    assert model.config.comp_dim == 3 * 3 + 3  # 3 cell types -> 12-d exposure field

    model.fit(decoder_epochs=2, fm_epochs=2, joint_epochs=2, batch_size=16, center_dropout=0.1, seed=23)
    test_rows = model.data["test_rows"]
    pred = model.predict(rows=test_rows, batch_size=8)
    assert pred.shape == (len(test_rows), 32) and np.isfinite(pred).all()

    # Strict zero-leakage NaN poison check on test rows' latent & expression
    poisoned = dict(model.data)
    poisoned["latent"] = model.data["latent"].detach().cpu().numpy().copy()
    poisoned["expression"] = model.data["expression"].detach().cpu().numpy().copy()
    poisoned["latent"][test_rows] = np.nan
    poisoned["expression"][test_rows] = np.nan
    pred_poisoned = model.predict(poisoned, rows=test_rows, batch_size=8)
    np.testing.assert_allclose(pred_poisoned, pred, atol=1e-6, rtol=1e-6)

    # Virtual niche swap & spatial attention
    donors = np.roll(test_rows, 1)
    swapped = model.predict_niche_swap(rows=test_rows, donor_rows=donors, batch_size=8)
    assert swapped.shape == pred.shape and np.isfinite(swapped).all()

    attn = model.get_spatial_attention(rows=test_rows, batch_size=8)
    assert attn["alpha_eff"].shape == (len(test_rows), 64)
    assert attn["beta"].shape == (len(test_rows), 3)
    assert attn["gamma"].shape == (len(test_rows), 1)
    np.testing.assert_allclose(attn["beta"].sum(axis=1), 1.0, atol=1e-5)

    # Save & load round-trip
    ckpt = model.save(tmp_path / "nicheoracle.pt")
    restored = NicheOracle.load(ckpt, map_location="cpu")
    pred_restored = restored.predict(poisoned, rows=test_rows, batch_size=8)
    np.testing.assert_allclose(pred_restored, pred, atol=1e-6, rtol=1e-6)


def test_cli_train_predict_and_info(tmp_path):
    assert cli_main(["info"]) == 0
    adata = _synthetic_anndata(seed=99)
    model = NicheOracle.from_anndata(adata, device="cpu", top_k=4)
    npz_path = tmp_path / "prepared.npz"
    arrays = {
        k: (v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v))
        for k, v in model.data.items()
        if k in {
            "latent", "expression", "labels", "center_cell_type", "is_control",
            "candidates", "weights", "train_rows", "validation_rows", "test_rows",
            "types", "relative", "valid", "multi_types", "multi_relative",
            "multi_valid", "multi_log_w", "multi_composition",
        }
    }
    np.savez_compressed(npz_path, **arrays)
    ckpt = tmp_path / "cli_model.pt"
    pred_out = tmp_path / "cli_pred.npy"
    assert cli_main([
        "train", "--input", str(npz_path), "--output", str(ckpt),
        "--architecture", "qsgf", "--fm-epochs", "1", "--joint-epochs", "1", "--batch-size", "16",
    ]) == 0
    assert cli_main([
        "predict", "--model", str(ckpt), "--input", str(npz_path), "--output", str(pred_out), "--batch-size", "16",
    ]) == 0
    pred = np.load(pred_out)
    assert pred.shape == (len(arrays["test_rows"]), 32) and np.isfinite(pred).all()
