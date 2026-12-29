"""NicheOracle dataset loader for counterfactual paired spatial perturbation datasets."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import yaml


def load_config(config_path: Path) -> tuple[dict, Path]:
    config_path = Path(config_path).resolve()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    return cfg, config_path.parent


def resolve_expression_root(cfg: dict, root_dir: Path, override: Path | None = None) -> Path:
    if override is not None:
        return Path(override).expanduser().resolve()
    env_val = os.environ.get("NICHEORACLE_EXPR_ROOT") or os.environ.get("NICHEORACLE_SUBQ_EXPR_ROOT")
    if env_val:
        return Path(env_val).expanduser().resolve()
    raw_cfg = cfg["paths"].get("expression_root") or "data/expression"
    raw = Path(raw_cfg)
    return raw if raw.is_absolute() else (root_dir / raw).resolve()


def build_clean_raw_exposure(diff_exp: np.ndarray, device: torch.device) -> torch.Tensor:
    """Build 3T+3 continuous exponential-decay exposure field (`clean_raw`, 48 dims for SubQ)."""
    de = torch.as_tensor(diff_exp, device=device, dtype=torch.float32)  # (N, 3, 15)
    raw_sum = torch.expm1(de).clamp_min(0.0)
    total_exp = torch.log1p(raw_sum.sum(dim=-1, keepdim=True))
    return torch.cat([de, total_exp], dim=-1).flatten(1)


def load_slice_view(
    fold: str,
    cfg: dict,
    root_dir: Path,
    cache_path: Path,
    expr_root: Path,
    device: torch.device,
    *,
    load_expression: bool = True,
) -> SimpleNamespace:
    """Load one spatial tissue slice with train-only Z-stats and role x gene validation weights."""
    paths = cfg["paths"]
    paired_fold = root_dir / paths["paired_dir"] / fold
    records = pd.read_parquet(paired_fold / "records.parquet")
    controls = pd.read_parquet(paired_fold / "controls.parquet")

    tr = np.load(paired_fold / "train_indices.npy").astype(np.int64)
    va = np.load(paired_fold / "val_primary_indices.npy").astype(np.int64)
    te = np.load(paired_fold / "test_primary_indices.npy").astype(np.int64)

    # Zero-leakage split disjointness checks
    assert len(np.intersect1d(tr, va)) == 0 and len(np.intersect1d(tr, te)) == 0 and len(np.intersect1d(va, te)) == 0

    spots = records["index"].astype(str).to_numpy()
    guides = sorted(records["gene"].astype(str).unique())
    labels = pd.Categorical(records["gene"].astype(str), categories=guides).codes.astype(np.int64)
    center_types = sorted(set(records["cell_type"].astype(str)) | set(controls["cell_type"].astype(str)))
    vocab = json.loads((paired_fold / "neighbors_config.json").read_text(encoding="utf-8"))["cell_types"]

    go_dir = root_dir / paths["go_priors_dir"]
    go_genes = np.load(go_dir / "genes.npy", allow_pickle=True).astype(str)
    go_idx = pd.Index(go_genes).get_indexer(guides)
    assert (go_idx >= 0).all(), f"Missing GO priors in {fold}"
    go_features = np.load(go_dir / "go_features.npy")[go_idx].astype(np.float32)

    vae_dir = root_dir / paths["vae_dir"]
    genes = np.asarray(np.load(vae_dir / "shared_representation/genes.npy", allow_pickle=True).astype(str), dtype=str)
    expected_spots = np.load(vae_dir / fold / "spots.npy", allow_pickle=True).astype(str)
    np.testing.assert_array_equal(np.r_[spots, controls["index"].astype(str).to_numpy()], expected_spots)

    latent = np.load(vae_dir / fold / "latent.npy").astype(np.float32)
    expr = None
    if load_expression:
        expr_path = expr_root / fold / "expression.npy"
        if not expr_path.is_file():
            raise FileNotFoundError(
                f"Missing expression matrix: {expr_path}. "
                "Set NICHEORACLE_EXPR_ROOT or pass --expr-root pointing to the per-slice expression.npy directory "
                "(or use --skip-val-check for expression-free inference)."
            )
        expr = np.load(expr_path, mmap_mode="r")

    with np.load(paired_fold / "soft_pairing.npz") as pair:
        cand = np.where(pair["candidates"] >= 0, pair["candidates"] + len(records), -1).astype(np.int64)
        wts = np.asarray(pair["weights"], dtype=np.float32)

    with np.load(cache_path) as cache:
        multi_types = torch.as_tensor(cache["types"], device=device, dtype=torch.long)
        multi_relative = torch.as_tensor(cache["relative"], device=device, dtype=torch.float32)
        multi_valid = torch.as_tensor(cache["valid"], device=device, dtype=torch.bool)
        multi_log_w = torch.as_tensor(cache["log_w"], device=device, dtype=torch.float32)
        multi_composition = build_clean_raw_exposure(cache["diff_exp"], device=device)

    data = dict(
        candidates=torch.as_tensor(cand, device=device, dtype=torch.long),
        weights=torch.as_tensor(wts, device=device, dtype=torch.float32),
        latent=torch.as_tensor(latent, device=device, dtype=torch.float32),
        expression=expr,
        labels=torch.as_tensor(labels, device=device, dtype=torch.long),
        center_cell_type=torch.as_tensor(
            pd.Categorical(records["cell_type"].astype(str), categories=center_types).codes.copy(),
            device=device,
            dtype=torch.long,
        ),
        multi_types=multi_types,
        multi_relative=multi_relative,
        multi_valid=multi_valid,
        multi_log_w=multi_log_w,
        multi_composition=multi_composition,
    )

    # Exact role x target equal-weighted validation weights summing to 1.0
    view_va = records.iloc[va]
    vw = np.zeros(len(records), dtype=np.float64)
    groups = view_va.groupby(["role", "gene"])["gene"].transform("size").to_numpy()
    targets = view_va.groupby("role")["gene"].transform("nunique").to_numpy()
    vw[va] = 1.0 / (groups * targets * view_va["role"].nunique())
    np.testing.assert_allclose(vw.sum(), 1.0)

    # Train-only Z-score statistics
    rr = torch.as_tensor(tr, device=device, dtype=torch.long)
    comp_mean = multi_composition[rr].mean(0)
    comp_std = multi_composition[rr].std(0).clamp_min(0.01)

    cand_tr = data["candidates"][rr].cpu()
    w_tr = data["weights"][rr].cpu()
    ok = (cand_tr >= 0) & (w_tr > 0)
    vals = data["latent"].cpu()[cand_tr[ok]]
    wt = w_tr[ok][:, None]
    zmean = ((vals * wt).sum(0) / wt.sum()).to(device)
    zstd = (((vals - zmean.cpu()).square() * wt).sum(0) / wt.sum()).sqrt().clamp_min(0.01).to(device)

    return SimpleNamespace(
        fold=fold,
        data=data,
        records=records,
        controls=controls,
        spots=spots,
        genes=genes,
        guides=guides,
        vocab=vocab,
        center_types=center_types,
        tr=tr,
        va=va,
        te=te,
        val_weights=vw,
        go_features=go_features,
        seen_labels=set(labels[tr].tolist()),
        comp_dim=int(multi_composition.shape[1]),
        comp_mean=comp_mean,
        comp_std=comp_std,
        zmean=zmean,
        zstd=zstd,
    )
