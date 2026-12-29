"""Expression-free QSGF multiscale spatial graph & continuous exposure cache builder (Modules M1 & M4)."""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

BIO_FLOOR_UM = np.array([30.0, 90.0, 240.0], dtype=np.float64)
RING_CAPS = (16, 16, 32)

# Fork-shared read-only worker state on Linux
_G: dict = {}


def _allocate_sqrt_quotas(type_counts: np.ndarray, cap: int) -> np.ndarray:
    """Deterministic Bankier sqrt(N) quota allocation summing to min(cap, total)."""
    present = np.flatnonzero(type_counts > 0)
    total = int(type_counts[present].sum())
    quotas = np.zeros_like(type_counts, dtype=np.int64)
    if total == 0:
        return quotas
    if total <= cap:
        quotas[present] = type_counts[present]
        return quotas
    if len(present) > cap:
        order = present[np.lexsort((present, -type_counts[present]))][:cap]
        quotas[order] = 1
        return quotas

    quotas[present] = 1
    rem = cap - len(present)
    if rem <= 0:
        return quotas

    weights = np.sqrt(type_counts[present].astype(np.float64))
    while rem > 0:
        room = type_counts[present] - quotas[present]
        eligible = room > 0
        if not eligible.any():
            break
        w = np.where(eligible, weights, 0.0)
        w_sum = w.sum()
        if w_sum <= 0:
            break
        ideal = w / w_sum * rem
        add = np.minimum(np.floor(ideal).astype(np.int64), room)
        quotas[present] += add
        rem -= int(add.sum())
        if rem > 0:
            room = type_counts[present] - quotas[present]
            frac = np.where(room > 0, ideal - np.floor(ideal), -1.0)
            pick_order = np.lexsort((present, -frac))
            given = 0
            for idx in pick_order:
                if rem <= 0:
                    break
                if room[idx] > 0:
                    quotas[present[idx]] += 1
                    room[idx] -= 1
                    rem -= 1
                    given += 1
            if given == 0:
                break
    return quotas


def _angular_quantile_pick(
    local_indices: np.ndarray,
    delta_xy: np.ndarray,
    dist: np.ndarray,
    ann_ids: np.ndarray,
    k: int,
    theta0: float,
) -> np.ndarray:
    """Pick k representatives evenly across rotation-invariant relative angle [0, 2*pi)."""
    m = len(local_indices)
    if m <= k:
        return local_indices
    angles = np.arctan2(delta_xy[local_indices, 1], delta_xy[local_indices, 0])
    rel_ang = (angles - theta0) % (2.0 * np.pi)
    order = np.lexsort((ann_ids[local_indices], dist[local_indices], rel_ang))
    ordered = local_indices[order]
    pick = np.floor((np.arange(k, dtype=np.float64) + 0.5) * m / k).astype(np.int64)
    pick = np.clip(pick, 0, m - 1)
    return ordered[pick]


def _process_chunk(bounds: tuple[int, int]):
    start, end = bounds
    xy = _G["xy"]
    atype = _G["atype"]
    centers = _G["centers"]
    own_idx = _G["own_idx"]
    radii = _G["radii"]
    coord_scale = _G["coord_scale"]
    ntypes = _G["ntypes"]
    caps = _G["caps"]
    tree = _G["tree"]

    chunk_centers = centers[start:end]
    m = end - start
    total_slots = int(sum(caps))
    lists = tree.query_ball_point(chunk_centers, float(radii[-1]))

    types_out = np.zeros((m, total_slots), dtype=np.int64)
    rel_out = np.zeros((m, total_slots, 3), dtype=np.float32)
    valid_out = np.zeros((m, total_slots), dtype=bool)
    ids_out = np.full((m, total_slots), -1, dtype=np.int64)
    logw_out = np.zeros((m, total_slots), dtype=np.float32)

    cum_counts = np.zeros((m, 3, ntypes), dtype=np.float32)
    ring_counts = np.zeros((m, 3, ntypes), dtype=np.float32)
    diff_exp = np.zeros((m, 3, ntypes), dtype=np.float32)
    inv_r = 1.0 / radii

    for local_i, raw_idx in enumerate(lists):
        row = start + local_i
        idx = np.asarray(raw_idx, dtype=np.int64)
        if len(idx) == 0:
            continue
        own = int(own_idx[row])
        if own >= 0:
            idx = idx[idx != own]
        if len(idx) == 0:
            continue

        delta = xy[idx] - chunk_centers[local_i]
        dist = np.hypot(delta[:, 0], delta[:, 1])
        keep = (dist > 1e-5) & (dist <= radii[-1] + 1e-9)
        if not keep.all():
            idx = idx[keep]
            delta = delta[keep]
            dist = dist[keep]
        if len(idx) == 0:
            continue

        ty = atype[idx]
        for s_idx in range(3):
            w_exp = np.exp(-dist * inv_r[s_idx])
            diff_exp[local_i, s_idx] = np.log1p(np.bincount(ty, weights=w_exp, minlength=ntypes))

        ring_masks = (
            dist <= radii[0],
            (dist > radii[0]) & (dist <= radii[1]),
            dist > radii[1],
        )
        offset = 0
        for s_idx, (rmask, cap) in enumerate(zip(ring_masks, caps)):
            cand = np.flatnonzero(rmask)
            n_cand = len(cand)
            if n_cand == 0:
                offset += cap
                continue

            rc = np.bincount(ty[cand], minlength=ntypes).astype(np.int64)
            ring_counts[local_i, s_idx] = rc
            cand_sorted = cand[np.lexsort((idx[cand], dist[cand]))]

            if n_cand <= cap:
                sel = cand_sorted
                logw = np.zeros(len(sel), dtype=np.float32)
            elif s_idx == 0:
                n_near = min(8, cap)
                picked_list = list(cand_sorted[:n_near])
                picked_set = set(picked_list)
                picked_types = set(ty[picked_list].tolist())

                missing_types = [t for t in np.flatnonzero(rc > 0) if int(t) not in picked_types]
                if missing_types and len(picked_list) < cap:
                    missing_picks = []
                    for t in missing_types:
                        t_cand = cand_sorted[ty[cand_sorted] == t]
                        missing_picks.append((float(dist[t_cand[0]]), int(idx[t_cand[0]]), int(t_cand[0])))
                    missing_picks.sort()
                    for _, _, c_pos in missing_picks:
                        if len(picked_list) >= cap:
                            break
                        picked_list.append(c_pos)
                        picked_set.add(c_pos)

                rem_slots = cap - len(picked_list)
                if rem_slots > 0:
                    rem_cand = np.array([c for c in cand_sorted if int(c) not in picked_set], dtype=np.int64)
                    theta0 = float(np.arctan2(delta[cand_sorted[0], 1], delta[cand_sorted[0], 0]))
                    ang_picks = _angular_quantile_pick(rem_cand, delta, dist, idx, rem_slots, theta0)
                    picked_list.extend(ang_picks.tolist())

                sel = np.asarray(picked_list, dtype=np.int64)
                sel = sel[np.lexsort((idx[sel], dist[sel]))]
                sampled_tc = np.bincount(ty[sel], minlength=ntypes)
                w_rep = rc[ty[sel]] / np.maximum(sampled_tc[ty[sel]], 1)
                logw = np.log(np.maximum(w_rep, 1.0)).astype(np.float32)
            else:
                quotas = _allocate_sqrt_quotas(rc, cap)
                theta0 = float(np.arctan2(delta[cand_sorted[0], 1], delta[cand_sorted[0], 0]))
                sel_parts, logw_parts = [], []
                for t in np.flatnonzero(quotas > 0):
                    q = int(quotas[t])
                    t_cand = cand[ty[cand] == t]
                    chosen = _angular_quantile_pick(t_cand, delta, dist, idx, q, theta0)
                    sel_parts.append(chosen)
                    logw_parts.append(np.full(len(chosen), float(np.log(rc[t] / len(chosen))), dtype=np.float32))
                sel = np.concatenate(sel_parts)
                logw = np.concatenate(logw_parts)
                ord2 = np.lexsort((idx[sel], dist[sel]))
                sel = sel[ord2]
                logw = logw[ord2]

            sl = slice(offset, offset + len(sel))
            types_out[local_i, sl] = ty[sel]
            rel_out[local_i, sl, :2] = delta[sel] / coord_scale
            rel_out[local_i, sl, 2] = dist[sel] / coord_scale
            valid_out[local_i, sl] = True
            ids_out[local_i, sl] = idx[sel]
            logw_out[local_i, sl] = logw
            offset += cap

        cum_counts[local_i, 0] = ring_counts[local_i, 0]
        cum_counts[local_i, 1] = ring_counts[local_i, 0] + ring_counts[local_i, 1]
        cum_counts[local_i, 2] = cum_counts[local_i, 1] + ring_counts[local_i, 2]

    return start, end, types_out, rel_out, valid_out, ids_out, logw_out, cum_counts, ring_counts, diff_exp


def build_slice_spatial_cache(
    fold: str,
    paired_fold_dir: Path,
    annotation_csv: Path,
    out_dir: Path,
    *,
    pixel_um: float = 16.0,
    floor_um: tuple[float, float, float] = (30.0, 90.0, 240.0),
    caps: tuple[int, int, int] = RING_CAPS,
    workers: int = 8,
    force: bool = False,
) -> Path:
    """Build and save expression-free QSGF spatial cache (`s2_bio.npz`) for one tissue slice."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "s2_bio.npz"
    meta_path = out_dir / "COMPLETE.json"
    if cache_path.exists() and meta_path.exists() and not force:
        return cache_path

    t0 = time.time()
    rec = pd.read_parquet(Path(paired_fold_dir) / "records.parquet")
    tr = np.load(Path(paired_fold_dir) / "train_indices.npy").astype(np.int64)
    vocab = json.loads((Path(paired_fold_dir) / "neighbors_config.json").read_text(encoding="utf-8"))["cell_types"]

    ann = pd.read_csv(annotation_csv)
    xy = ann["index"].str.extract(r"s_016um_(\d+)_(\d+)-").astype(np.float64).to_numpy()[:, ::-1] * float(pixel_um)
    centers = rec[["array_col", "array_row"]].to_numpy(np.float64) * float(pixel_um)
    ann_ids = ann["index"].astype(str).to_numpy()
    rec_ids = rec["index"].astype(str).to_numpy()

    lookup = {v: i for i, v in enumerate(vocab)}
    atype_series = ann["cell_type"].astype(str).map(lookup)
    assert atype_series.notna().all(), f"Unknown cell type in {annotation_csv}"
    atype = atype_series.to_numpy(np.int64)
    own = pd.Index(ann_ids).get_indexer(rec_ids)
    assert (own >= 0).all(), f"Spot alignment failed in {fold}"
    np.testing.assert_allclose(xy[own], centers, atol=1e-4)

    tree = cKDTree(xy)
    dd, _ = tree.query(centers[tr], k=17, workers=min(workers, 8))
    rho16 = float(np.median(dd[:, -1]))
    radii = np.maximum(rho16 * np.array([1.0, 2.0, 4.0], dtype=np.float64), np.asarray(floor_um, dtype=np.float64))
    coord_scale = float(radii[-1] / 4.0)

    n = len(rec)
    ntypes = len(vocab)
    total_slots = int(sum(caps))

    _G.clear()
    _G.update(
        xy=xy, atype=atype, centers=centers, own_idx=own,
        radii=radii, coord_scale=coord_scale, ntypes=ntypes, caps=caps, tree=tree,
    )

    chunk_size = 512 if n > 4000 else 128
    ranges = [(lo, min(lo + chunk_size, n)) for lo in range(0, n, chunk_size)]

    s2_types = np.zeros((n, total_slots), dtype=np.int64)
    s2_rel = np.zeros((n, total_slots, 3), dtype=np.float32)
    s2_valid = np.zeros((n, total_slots), dtype=bool)
    s2_ids = np.full((n, total_slots), -1, dtype=np.int64)
    s2_logw = np.zeros((n, total_slots), dtype=np.float32)
    cum_counts = np.zeros((n, 3, ntypes), dtype=np.float32)
    ring_counts = np.zeros((n, 3, ntypes), dtype=np.float32)
    diff_exp = np.zeros((n, 3, ntypes), dtype=np.float32)

    if workers > 1 and len(ranges) > 2:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for res in ex.map(_process_chunk, ranges):
                lo, hi = res[0], res[1]
                s2_types[lo:hi], s2_rel[lo:hi], s2_valid[lo:hi], s2_ids[lo:hi], s2_logw[lo:hi] = res[2:7]
                cum_counts[lo:hi], ring_counts[lo:hi], diff_exp[lo:hi] = res[7:10]
    else:
        for rg in ranges:
            res = _process_chunk(rg)
            lo, hi = res[0], res[1]
            s2_types[lo:hi], s2_rel[lo:hi], s2_valid[lo:hi], s2_ids[lo:hi], s2_logw[lo:hi] = res[2:7]
            cum_counts[lo:hi], ring_counts[lo:hi], diff_exp[lo:hi] = res[7:10]
    _G.clear()

    # Horvitz-Thompson exactness audit on sampled rows
    offsets = [(0, caps[0]), (caps[0], caps[0] + caps[1]), (caps[0] + caps[1], total_slots)]
    audit_rows = np.linspace(0, n - 1, min(n, 200), dtype=np.int64)
    max_ht_err = 0.0
    for i in audit_rows:
        for s_idx, (a, b) in enumerate(offsets):
            v = s2_valid[i, a:b]
            if not v.any():
                continue
            if (ring_counts[i, s_idx] > 0).sum() <= (b - a):
                w_sum = float(np.exp(s2_logw[i, a:b][v]).sum())
                true_n = float(ring_counts[i, s_idx].sum())
                max_ht_err = max(max_ht_err, abs(w_sum - true_n) / max(true_n, 1.0))
    assert max_ht_err < 1e-4, f"HT conservation failed on {fold}: {max_ht_err}"

    np.savez(
        cache_path,
        types=s2_types,
        relative=s2_rel,
        valid=s2_valid,
        ids=s2_ids,
        log_w=s2_logw,
        counts=cum_counts,
        ring_counts=ring_counts,
        diff_exp=diff_exp,
        radii=radii.astype(np.float32),
        scale=np.float32(coord_scale),
        rho16=np.float32(rho16),
    )

    meta = dict(
        status="PASS",
        dataset="SubQ_full_pool_basic",
        fold=fold,
        n_records=int(n),
        n_annotations=int(len(ann)),
        vocab=vocab,
        rho16_um=round(rho16, 4),
        radii_um=[round(float(r), 4) for r in radii],
        coord_scale_um=round(coord_scale, 4),
        max_ht_relative_error=max_ht_err,
        empty_ring_fractions=[float((~s2_valid[:, a:b].any(1)).mean()) for a, b in offsets],
        seconds=round(time.time() - t0, 2),
    )
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return cache_path
