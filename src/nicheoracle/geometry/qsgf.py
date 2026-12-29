"""Expression-free, physically guarded QSGF multiscale geometry and exposure fields.

Implements Module M1 and M4 of NicheOracle's Queried Spatial Graph-Field (QSGF):
  - Per-slice density calibration on training centers only (zero leakage):
      R_s = max(c_s * rho_16, F_s),  c = (1, 2, 4),  F = (30, 90, 240) um
    with coordinate normalization s_coord = R_3 / 4 mapping [0, R_3] -> [0, 4].
  - Deterministic, rotation-invariant 3-annulus stratified sampling (16 / 16 / 32 slots):
      * Ring 1 (0, R_1]: strict nearest-8 + rare-type safeguard + relative-angle quantiles.
      * Ring 2 (R_1, R_2] & Ring 3 (R_2, R_3]: Bankier sqrt(N) power allocation with
        >= 1 slot per present cell type + relative-angle quantiles.
  - Exact Horvitz-Thompson inverse-probability log weights log(N_{s,c} / n_{s,c}),
    conserving total ring counts sum_{k in ring s} w_{ik} = N_s.
  - Uncapped continuous 3T + 3 exponential-decay exposure field over all neighbors <= R_3:
      E_{i,s,c} = log(1 + sum_{v != i, c_v = c} exp(-d_{iv} / R_s))
      E_{i,s}^tot = log(1 + sum_{v != i} exp(-d_{iv} / R_s)).
"""

import numpy as np
from scipy.spatial import cKDTree

BIO_FLOOR_UM = (30.0, 90.0, 240.0)
RING_CAPS = (16, 16, 32)


def _rows(selection, size):
    if selection is None:
        return np.arange(size, dtype=np.intp)
    selection = np.asarray(selection)
    return np.flatnonzero(selection) if selection.dtype == bool else selection.astype(np.intp)


def _slices(slices, size):
    labels = np.zeros(size, dtype=int) if slices is None else np.asarray(slices)
    if labels.shape != (size,):
        raise ValueError("slices must have one entry per position")
    return labels, [(label, np.flatnonzero(labels == label)) for label in np.unique(labels)]


def _knn(xy, neighbors, exclude_self="identity"):
    tree = cKDTree(xy)
    count = min(neighbors, len(xy) - 1)
    if count == 0:
        return np.empty((len(xy), 0), dtype=int), np.empty((len(xy), 0))
    distances, indices = tree.query(xy, k=min(count + 2, len(xy)))
    found = np.empty((len(xy), count), dtype=int)
    for row, (near, radius) in enumerate(zip(indices, distances)):
        if exclude_self == "identity" and len(near) > count + 1 and radius[count] == radius[count + 1]:
            near = np.asarray(tree.query_ball_point(xy[row], np.nextafter(radius[count], np.inf)))
        far = np.linalg.norm(xy[near] - xy[row], axis=1)
        ordered = near[np.lexsort((near, far))]
        found[row] = ordered[ordered != row][:count] if exclude_self == "identity" else ordered[1:count + 1]
    return found, np.linalg.norm(xy[found] - xy[:, None], axis=-1)


def _inputs(coordinates, cell_types, n_types):
    xy, types = np.asarray(coordinates, dtype=np.float64), np.asarray(cell_types)
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) != len(types) or not np.isfinite(xy).all():
        raise ValueError("coordinates must be a finite (n, 2) array with one cell type per row")
    if types.ndim != 1:
        raise ValueError("cell types must be a 1D vector")
    if types.dtype.kind not in "iu":
        _, types = np.unique(types, return_inverse=True)
    types = types.astype(np.int64, copy=False)
    n_types = (int(types.max()) + 1 if len(types) else 0) if n_types is None else int(n_types)
    if np.any((types < 0) | (types >= n_types)):
        raise ValueError("cell type code outside the configured vocabulary")
    return xy, types, n_types


def _calibrate_scales(coordinates, cell_types, train_rows, slices, scale_um, n_types, k):
    xy, types, n_types = _inputs(coordinates, cell_types, n_types)
    _, groups = _slices(slices, len(xy))
    train = np.zeros(len(xy), dtype=bool)
    train[_rows(train_rows, len(xy))] = True
    infos, reference = [], []
    for label, rows in groups:
        neighbors, distances = _knn(xy[rows], max(k, 16))
        observed = distances[train[rows], min(16, distances.shape[1]) - 1] if distances.shape[1] else np.empty(0)
        reference.extend(observed.tolist())
        infos.append((label, rows, neighbors, observed))
    global_scale = float(np.median(reference)) if reference else 1.0
    global_scale = global_scale if global_scale > 0 else 1.0
    scales = np.empty(len(xy), dtype=np.float64)
    for label, rows, _, observed in infos:
        if scale_um is None:
            scale = float(np.median(observed)) if len(observed) else global_scale
            scale = scale if scale > 0 else global_scale
        else:
            scale = float(scale_um[label] if isinstance(scale_um, dict) else scale_um)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("scale_um must be finite and positive")
        scales[rows] = scale
    return xy, types, n_types, infos, scales


def _allocate_sqrt_quotas(type_counts, cap):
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


def _angular_quantile_pick(local_indices, delta_xy, dist, global_ids, k, theta0):
    """Pick k representatives evenly across rotation-invariant relative angle [0, 2*pi)."""
    m = len(local_indices)
    if m <= k:
        return local_indices
    angles = np.arctan2(delta_xy[local_indices, 1], delta_xy[local_indices, 0])
    rel_ang = (angles - theta0) % (2.0 * np.pi)
    rel_ang = np.where(rel_ang >= (2.0 * np.pi - 1e-12), 0.0, rel_ang)
    order = np.lexsort((global_ids[local_indices], dist[local_indices], rel_ang))
    ordered = local_indices[order]
    pick = np.floor((np.arange(k, dtype=np.float64) + 0.5) * m / k).astype(np.int64)
    pick = np.clip(pick, 0, m - 1)
    return ordered[pick]


def _empty(size, slots):
    return dict(
        types=np.zeros((size, slots), dtype=np.int64),
        relative=np.zeros((size, slots, 3), dtype=np.float32),
        valid=np.zeros((size, slots), dtype=bool),
        indices=np.full((size, slots), -1, dtype=np.int64),
    )


def build_local_neighbors(coordinates, cell_types, train_rows=None, *, slices=None, k=16,
                          scale_um=None, n_types=None):
    """Return nearest K neighbors with displacements normalized by train-center radius."""
    if k < 1:
        raise ValueError("k must be positive")
    xy, types, _, infos, scales = _calibrate_scales(coordinates, cell_types, train_rows, slices, scale_um, n_types, k)
    result = _empty(len(xy), k)
    for _, rows, neighbors, _ in infos:
        indices = rows[neighbors[:, :k]]
        size = indices.shape[1]
        delta = xy[indices] - xy[rows, None]
        relative = np.concatenate([delta, np.linalg.norm(delta, axis=-1, keepdims=True)], axis=-1)
        result["indices"][rows, :size] = indices
        result["types"][rows, :size] = types[indices]
        result["relative"][rows, :size] = (relative / scales[rows, None, None]).astype(np.float32)
        result["valid"][rows, :size] = True
    result["scale_um"] = scales
    return result


def build_qsgf_geometry(
    coordinates,
    cell_types,
    train_rows=None,
    *,
    slices=None,
    scale_um=None,
    floor_um=BIO_FLOOR_UM,
    caps=RING_CAPS,
    n_types=None,
    min_distance=1e-5,
):
    """Build QSGF three-annulus stratified neighbor graph, HT weights, and 3T+3 exposure field.

    Parameters
    ----------
    coordinates : array-like of shape (N, 2)
        2D physical coordinates (in micrometres for real tissue sections).
    cell_types : array-like of shape (N,)
        Integer cell-type codes (or strings/categoricals).
    train_rows : array-like, optional
        Training center row indices used exclusively to calibrate per-slice rho_16.
    slices : array-like of shape (N,), optional
        Tissue section labels; neighborhoods never cross slice boundaries.
    scale_um : float or dict, optional
        Override calibrated rho_16 per slice.
    floor_um : tuple of 3 floats or None, default (30.0, 90.0, 240.0)
        Biophysical radius lower bounds (R_1, R_2, R_3). Pass ``None`` to use pure
        ``(1, 2, 4) * rho_16`` without a physical floor.
    caps : tuple of 3 ints, default (16, 16, 32)
        Slot capacities for disjoint annuli (0, R_1], (R_1, R_2], (R_2, R_3].
    n_types : int, optional
        Cell-type vocabulary size.
    min_distance : float, default 1e-5
        Minimum Euclidean distance to exclude coincident self-duplicates.
    """
    if len(caps) != 3 or min(caps) < 1:
        raise ValueError("three positive ring caps are required")
    xy, types, n_types, infos, scales = _calibrate_scales(
        coordinates, cell_types, train_rows, slices, scale_um, n_types, 16
    )
    n_total = len(xy)
    total_slots = int(sum(caps))
    result = _empty(n_total, total_slots)
    log_w = np.zeros((n_total, total_slots), dtype=np.float32)

    base_radii = scales[:, None] * np.array([1.0, 2.0, 4.0], dtype=np.float64)
    if floor_um is not None:
        floor_arr = np.asarray(floor_um, dtype=np.float64)
        if floor_arr.shape != (3,) or (floor_arr < 0).any() or not np.isfinite(floor_arr).all():
            raise ValueError("floor_um must be None or three finite nonnegative numbers")
        radii = np.maximum(base_radii, floor_arr[None, :])
    else:
        radii = base_radii
    coord_scale = radii[:, 2] / 4.0

    ring_counts = np.zeros((n_total, 3, n_types), dtype=np.float32)
    cum_counts = np.zeros((n_total, 3, n_types), dtype=np.float32)
    diff_exp = np.zeros((n_total, 3, n_types), dtype=np.float32)

    for _, rows, _, _ in infos:
        points = xy[rows]
        slice_types = types[rows]
        limit = radii[rows[0]]
        cscale = float(coord_scale[rows[0]])
        inv_r = 1.0 / limit
        tree = cKDTree(points)

        for start in range(0, len(rows), 1024):
            batch_pts = points[start:start + 1024]
            candidates = tree.query_ball_point(batch_pts, float(limit[-1]))
            for local_i, raw_nbrs in enumerate(candidates, start):
                row = int(rows[local_i])
                nbr_local = np.asarray(raw_nbrs, dtype=np.int64)
                if len(nbr_local) == 0:
                    continue
                nbr_local = nbr_local[nbr_local != local_i]
                if len(nbr_local) == 0:
                    continue

                delta = points[nbr_local] - points[local_i]
                dist = np.hypot(delta[:, 0], delta[:, 1])
                keep = (dist > min_distance) & (dist <= limit[-1] + 1e-9)
                if not keep.all():
                    nbr_local = nbr_local[keep]
                    delta = delta[keep]
                    dist = dist[keep]
                if len(nbr_local) == 0:
                    continue

                global_ids = rows[nbr_local]
                ty = slice_types[nbr_local]

                # Module M4: Uncapped continuous exponential-decay exposure over ALL neighbors <= R_3
                for s_idx in range(3):
                    w_exp = np.exp(-dist * inv_r[s_idx])
                    diff_exp[row, s_idx] = np.log1p(np.bincount(ty, weights=w_exp, minlength=n_types))

                # Module M1: Partition into 3 disjoint annuli (0, R_1], (R_1, R_2], (R_2, R_3]
                ring_masks = (
                    dist <= limit[0],
                    (dist > limit[0]) & (dist <= limit[1]),
                    dist > limit[1],
                )
                offset = 0
                for s_idx, (rmask, cap) in enumerate(zip(ring_masks, caps)):
                    cand = np.flatnonzero(rmask)
                    n_cand = len(cand)
                    if n_cand == 0:
                        offset += cap
                        continue

                    rc = np.bincount(ty[cand], minlength=n_types).astype(np.int64)
                    ring_counts[row, s_idx] = rc

                    order_dist = np.lexsort((global_ids[cand], dist[cand]))
                    cand_sorted = cand[order_dist]

                    if n_cand <= cap:
                        sel = cand_sorted
                        slot_logw = np.zeros(len(sel), dtype=np.float32)
                    elif s_idx == 0:
                        # Ring 1: strict nearest 8 + rare-type safeguard + relative-angle quantile fill
                        n_near = min(8, cap)
                        picked = list(cand_sorted[:n_near])
                        picked_set = set(picked)
                        picked_types = set(ty[picked].tolist())

                        missing = [t for t in np.flatnonzero(rc > 0) if int(t) not in picked_types]
                        if missing and len(picked) < cap:
                            missing_picks = []
                            for t in missing:
                                t_cand = cand_sorted[ty[cand_sorted] == t]
                                missing_picks.append((float(dist[t_cand[0]]), int(global_ids[t_cand[0]]), int(t_cand[0])))
                            missing_picks.sort()
                            for _, _, c_pos in missing_picks:
                                if len(picked) >= cap:
                                    break
                                picked.append(c_pos)
                                picked_set.add(c_pos)

                        rem_slots = cap - len(picked)
                        if rem_slots > 0:
                            rem_cand = np.array([c for c in cand_sorted if int(c) not in picked_set], dtype=np.int64)
                            theta0 = float(np.arctan2(delta[cand_sorted[0], 1], delta[cand_sorted[0], 0]))
                            ang_picks = _angular_quantile_pick(rem_cand, delta, dist, global_ids, rem_slots, theta0)
                            picked.extend(ang_picks.tolist())

                        sel = np.asarray(picked, dtype=np.int64)
                        sel = sel[np.lexsort((global_ids[sel], dist[sel]))]
                        sampled_tc = np.bincount(ty[sel], minlength=n_types)
                        w_rep = rc[ty[sel]] / np.maximum(sampled_tc[ty[sel]], 1)
                        slot_logw = np.log(np.maximum(w_rep, 1.0)).astype(np.float32)
                    else:
                        # Ring 2 & 3: sqrt(N) cell-type-stratified + rotation-invariant angular quantiles
                        quotas = _allocate_sqrt_quotas(rc, cap)
                        theta0 = float(np.arctan2(delta[cand_sorted[0], 1], delta[cand_sorted[0], 0]))
                        sel_parts, logw_parts = [], []
                        for t in np.flatnonzero(quotas > 0):
                            q = int(quotas[t])
                            t_cand = cand[ty[cand] == t]
                            chosen = _angular_quantile_pick(t_cand, delta, dist, global_ids, q, theta0)
                            sel_parts.append(chosen)
                            logw_parts.append(np.full(len(chosen), float(np.log(rc[t] / len(chosen))), dtype=np.float32))
                        sel = np.concatenate(sel_parts)
                        slot_logw = np.concatenate(logw_parts)
                        canon = np.lexsort((global_ids[sel], dist[sel]))
                        sel = sel[canon]
                        slot_logw = slot_logw[canon]

                    slots = slice(offset, offset + len(sel))
                    result["indices"][row, slots] = global_ids[sel]
                    result["types"][row, slots] = ty[sel]
                    result["relative"][row, slots, :2] = (delta[sel] / cscale).astype(np.float32)
                    result["relative"][row, slots, 2] = (dist[sel] / cscale).astype(np.float32)
                    result["valid"][row, slots] = True
                    log_w[row, slots] = slot_logw
                    offset += cap

                cum_counts[row, 0] = ring_counts[row, 0]
                cum_counts[row, 1] = ring_counts[row, 0] + ring_counts[row, 1]
                cum_counts[row, 2] = cum_counts[row, 1] + ring_counts[row, 2]

    return dict(
        result,
        log_w=log_w,
        diff_exp=diff_exp,
        ring_counts=ring_counts,
        counts=cum_counts,
        radii_um=radii,
        coord_scale_um=coord_scale,
        scale_um=scales,
    )


def build_exposure_field(diff_exp, mode="clean_raw"):
    """Construct the continuous 3T + 3 reaction-diffusion exposure field tensor.

    Parameters
    ----------
    diff_exp : array-like or torch.Tensor of shape (N, 3, T)
        Per-scale, per-type log1p exponential-decay exposure.
    mode : {"clean_raw", "clean_norm"}, default "clean_raw"
        - ``"clean_raw"`` (NicheOracle default): ``[diff_exp, total_exp]`` flattened to ``3T + 3``.
        - ``"clean_norm"``: density-decoupled smooth proportions ``p_tilde`` + ``total_exp``.
    """
    import torch

    if mode not in ("clean_raw", "clean_norm"):
        raise ValueError(f"unsupported exposure mode {mode!r}")
    de = torch.as_tensor(diff_exp, dtype=torch.float32)
    raw_sum = torch.expm1(de).clamp_min(0.0)
    tot = raw_sum.sum(dim=-1, keepdim=True)
    total_exp = torch.log1p(tot)
    if mode == "clean_raw":
        return torch.cat([de, total_exp], dim=-1).flatten(1)
    p_tilde = raw_sum / tot.clamp_min(1e-8)
    return torch.cat([p_tilde, total_exp], dim=-1).flatten(1)


def attach_qsgf_features(data, geometry, train_rows=None, *, exposure_mode="clean_raw", compute_statistics=True):
    """Attach QSGF tensors to ``data`` and return train-only Z-score normalization stats."""
    import torch

    latent = torch.as_tensor(data["latent"])
    device = latent.device
    for key in ("types", "relative", "valid", "log_w"):
        if key in geometry:
            data[f"multi_{key}"] = torch.as_tensor(geometry[key], device=device)
    if "diff_exp" in geometry:
        composition = build_exposure_field(geometry["diff_exp"], mode=exposure_mode).to(device=device, dtype=latent.dtype)
    else:
        # Legacy fallback when only cumulative counts are provided
        distance = data["multi_relative"][..., 2]
        counts = torch.as_tensor(geometry["counts"], device=device, dtype=latent.dtype)
        totals = counts.sum(-1, keepdim=True)
        means, maxima = [], []
        for hi in (16, 32, 64):
            mask = torch.zeros_like(data["multi_valid"])
            mask[:, :hi] = data["multi_valid"][:, :hi]
            means.append((distance * mask).sum(1) / mask.sum(1).clamp_min(1))
            maxima.append(distance.masked_fill(~mask, 0).max(1).values)
        composition = torch.cat(
            [
                counts.log1p(),
                counts / totals.clamp_min(1),
                totals.log1p(),
                torch.stack(means, 1)[..., None],
                torch.stack(maxima, 1)[..., None],
            ],
            dim=-1,
        ).flatten(1)
    data["multi_composition"] = composition

    if not compute_statistics:
        return {}
    rows = torch.as_tensor(_rows(train_rows, len(composition)), device=device)
    if len(rows) == 0:
        raise ValueError("training centers are required to fit QSGF statistics")
    candidates = torch.as_tensor(data["candidates"], device=device)[rows]
    weights = torch.as_tensor(data["weights"], device=device, dtype=latent.dtype)[rows]
    usable = (candidates >= 0) & (weights > 0)
    if not usable.any():
        raise ValueError("training centers require at least one weighted control")
    values, weighted = latent[candidates[usable]], weights[usable][:, None]
    z_mean = (values * weighted).sum(0) / weighted.sum()
    z_std = ((values - z_mean).square() * weighted).sum(0).div(weighted.sum()).sqrt().clamp_min(0.01)
    return dict(
        comp_mean=composition[rows].mean(0),
        comp_std=composition[rows].std(0, correction=int(len(rows) > 1)).clamp_min(0.01),
        z_mean=z_mean,
        z_std=z_std,
    )


# Backward-compatible aliases
build_multiscale_geometry = build_qsgf_geometry
attach_multiscale_features = attach_qsgf_features
