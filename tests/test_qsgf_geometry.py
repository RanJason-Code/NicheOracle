"""Tests for QSGF multiscale geometry, sqrt(N) sampling, Horvitz-Thompson conservation, and 3T+3 exposure field."""

import numpy as np
import pandas as pd
import pytest

from nicheoracle.geometry.qsgf import (
    BIO_FLOOR_UM,
    _allocate_sqrt_quotas,
    attach_qsgf_features,
    build_exposure_field,
    build_qsgf_geometry,
)
from nicheoracle.pairing.soft_pairing import compute_neighborhood_profiles, counterfactual_soft_pairing


def test_physical_floor_and_horvitz_thompson_conservation():
    rng = np.random.default_rng(7)
    # Dense 8-um-like patch (300 points in 500x500 um) where rho_16 < 30 um
    n = 300
    xy = rng.uniform(0.0, 500.0, size=(n, 2))
    # Skewed cell types including a rare type (type 3)
    types = rng.choice([0, 1, 2, 3], size=n, p=[0.60, 0.25, 0.12, 0.03])
    train_rows = np.arange(0, 150)

    geom = build_qsgf_geometry(xy, types, train_rows=train_rows, floor_um=BIO_FLOOR_UM, n_types=4)
    # Radii must respect biophysical floor [30, 90, 240] um
    assert np.all(geom["radii_um"][:, 0] >= 30.0)
    assert np.all(geom["radii_um"][:, 1] >= 90.0)
    assert np.all(geom["radii_um"][:, 2] >= 240.0)
    assert np.allclose(geom["coord_scale_um"], geom["radii_um"][:, 2] / 4.0)

    # Normalized distances of valid slots must lie in (0, 4]
    valid = geom["valid"]
    dists = geom["relative"][..., 2][valid]
    assert np.all((dists > 0.0) & (dists <= 4.0 + 1e-5))

    # Exact Horvitz-Thompson count conservation per ring: sum_{k in ring s} exp(log_w) == N_s
    w = np.exp(geom["log_w"]) * valid
    for s_idx, (lo, hi) in enumerate(((0, 16), (16, 32), (32, 64))):
        ht_sum = w[:, lo:hi].sum(axis=1)
        true_ring_tot = geom["ring_counts"][:, s_idx].sum(axis=1)
        np.testing.assert_allclose(ht_sum, true_ring_tot, rtol=1e-5, atol=1e-4)

    # Exposure field has exact 3*T + 3 dimensions and is strictly finite and nonnegative
    field_raw = build_exposure_field(geom["diff_exp"], mode="clean_raw")
    field_norm = build_exposure_field(geom["diff_exp"], mode="clean_norm")
    assert field_raw.shape == (n, 3 * 4 + 3)
    assert field_norm.shape == (n, 3 * 4 + 3)
    assert np.isfinite(field_raw.numpy()).all() and (field_raw.numpy() >= 0).all()
    assert np.isfinite(field_norm.numpy()).all() and (field_norm.numpy() >= 0).all()


def test_sqrt_quota_rare_type_safeguard():
    # Even when type 3 has count 1 and type 0 has count 500, type 3 gets >= 1 slot
    counts = np.array([500, 120, 15, 1], dtype=np.int64)
    quotas = _allocate_sqrt_quotas(counts, cap=32)
    assert quotas.sum() == 32
    assert (quotas >= 1).all()
    assert (quotas <= counts).all()
    assert quotas[0] > quotas[1] > quotas[2] >= quotas[3] == 1


def test_rotation_invariance_of_qsgf_sampling():
    rng = np.random.default_rng(11)
    xy = rng.uniform(0.0, 400.0, size=(120, 2))
    types = rng.integers(0, 4, size=120)
    theta = 1.234
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    xy_rot = xy @ rot.T

    g1 = build_qsgf_geometry(xy, types, scale_um=25.0, floor_um=BIO_FLOOR_UM, n_types=4)
    g2 = build_qsgf_geometry(xy_rot, types, scale_um=25.0, floor_um=BIO_FLOOR_UM, n_types=4)

    np.testing.assert_array_equal(g1["indices"], g2["indices"])
    np.testing.assert_allclose(g1["log_w"], g2["log_w"], atol=1e-6)
    np.testing.assert_allclose(g1["diff_exp"], g2["diff_exp"], atol=1e-5)


def test_pool_ab_soft_pairing_and_attach_stats():
    rng = np.random.default_rng(23)
    n_t, n_c = 20, 16
    targets = pd.DataFrame(
        dict(
            x=rng.uniform(0, 300, n_t),
            y=rng.uniform(0, 300, n_t),
            slice="S1",
            cell_type=rng.integers(0, 2, n_t),
            niche=0,
        )
    )
    controls = pd.DataFrame(
        dict(
            x=rng.uniform(0, 300, n_c),
            y=rng.uniform(0, 300, n_c),
            slice="S1",
            cell_type=np.tile([0, 1], n_c // 2),
            niche=0,
            pool=np.repeat(["A", "B"], n_c // 2),
        )
    )
    paired = counterfactual_soft_pairing(targets, controls, pool_col="pool", top_k=4)
    assert set(paired.keys()) == {"A", "B"}
    assert (paired["A"]["candidates"] < 8).all()
    assert (paired["B"]["candidates"] >= 8).all()
    np.testing.assert_allclose(paired["A"]["weights"].sum(1), 1.0, atol=1e-5)
    np.testing.assert_allclose(paired["B"]["weights"].sum(1), 1.0, atol=1e-5)

    # Check attach_qsgf_features produces train-only stats
    all_xy = np.vstack([targets[["x", "y"]].to_numpy(), controls[["x", "y"]].to_numpy()])
    all_ty = np.concatenate([targets["cell_type"].to_numpy(), controls["cell_type"].to_numpy()])
    geom = build_qsgf_geometry(all_xy, all_ty, train_rows=np.arange(12), n_types=2)
    cand = np.full((n_t + n_c, 4), -1, dtype=np.int64)
    w = np.zeros((n_t + n_c, 4), dtype=np.float32)
    cand[:n_t] = paired["A"]["candidates"] + n_t
    w[:n_t] = paired["A"]["weights"]
    data = dict(latent=rng.normal(size=(n_t + n_c, 64)).astype(np.float32), candidates=cand, weights=w)
    stats = attach_qsgf_features(data, geom, train_rows=np.arange(12))
    assert data["multi_composition"].shape == (n_t + n_c, 3 * 2 + 3)
    assert stats["comp_mean"].shape == (9,)
    assert stats["z_mean"].shape == (64,)
    assert compute_neighborhood_profiles(all_xy, all_ty, k=8, n_types=2).shape == (n_t + n_c, 2)
