"""Counterfactual soft pairing against same-section, same-cell-type, same-niche control pools."""

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.special import softmax

from ..geometry.qsgf import _inputs, _knn, _slices


def compute_neighborhood_profiles(coordinates, cell_types, *, slices=None, k=32,
                                  exclude_self="identity", n_types=None):
    """Compute neighbor cell-type proportions within each tissue section."""
    if k < 1 or exclude_self not in ("identity", "sorted"):
        raise ValueError("k must be positive and exclude_self must be 'identity' or 'sorted'")
    xy, types, n_types = _inputs(coordinates, cell_types, n_types)
    _, groups = _slices(slices, len(xy))
    profiles = np.zeros((len(xy), n_types), dtype=float)
    for _, rows in groups:
        neighbors, _ = _knn(xy[rows], k, exclude_self)
        if neighbors.shape[1]:
            np.add.at(profiles, (rows[:, None], types[rows[neighbors]]), 1.0 / neighbors.shape[1])
    return profiles


def _js(left, right):
    divergence = cdist(left, right, metric="jensenshannon") ** 2
    empty_left, empty_right = left.sum(1) == 0, right.sum(1) == 0
    divergence[empty_left[:, None] ^ empty_right] = np.log(2)
    divergence[empty_left[:, None] & empty_right] = 0
    return divergence


def counterfactual_soft_pairing(targets, controls, target_profiles=None, control_profiles=None, *,
                                target_coordinates=None, control_coordinates=None, coord_cols=("x", "y"),
                                slice_col="slice", cell_type_col="cell_type", niche_col="niche",
                                pool_col=None, pool=None, alpha=0.05, beta=0.25,
                                lengthscale_um=500.0, tau=0.2, top_k=10):
    """Pair target rows against matched NTC controls using spatial distance + 32-NN JS divergence.

    Candidate indices are positional in ``controls``. When ``pool_col`` is given without
    ``pool``, pool A calibrates the JS scale and outputs are returned per observed pool.
    """
    if top_k < 1 or tau <= 0 or lengthscale_um <= 0:
        raise ValueError("top_k, tau, and lengthscale_um must be positive")
    if pool is not None and pool_col is None:
        raise ValueError("pool requires pool_col")
    targets, controls = pd.DataFrame(targets), pd.DataFrame(controls)
    fields = [slice_col, cell_type_col, niche_col]
    target_xy = np.asarray(targets[list(coord_cols)] if target_coordinates is None else target_coordinates, dtype=float)
    control_xy = np.asarray(controls[list(coord_cols)] if control_coordinates is None else control_coordinates, dtype=float)
    if target_profiles is None and control_profiles is None:
        profiles = compute_neighborhood_profiles(
            np.concatenate([target_xy, control_xy]),
            np.concatenate([targets[cell_type_col], controls[cell_type_col]]),
            slices=np.concatenate([targets[slice_col], controls[slice_col]]),
        )
        target_profiles, control_profiles = profiles[:len(targets)], profiles[len(targets):]
    if target_profiles is None or control_profiles is None:
        raise ValueError("supply both target and control profiles")
    target_profiles, control_profiles = np.asarray(target_profiles, float), np.asarray(control_profiles, float)
    if target_profiles.shape[0] != len(targets) or control_profiles.shape[0] != len(controls):
        raise ValueError("provide one neighborhood profile per row")
    pools = controls[pool_col].to_numpy() if pool_col is not None else np.full(len(controls), None)
    output_pools = [pool] if pool is not None else list(pd.unique(pools)) if pool_col is not None else [None]
    shape = (len(targets), top_k)
    outputs = {
        label: dict(
            candidates=np.full(shape, -1, dtype=np.int64),
            weights=np.zeros(shape, dtype=np.float32),
            distance_um=np.full(shape, np.nan),
            cost=np.full(shape, np.nan),
            scales={},
        )
        for label in output_pools
    }
    control_groups = controls.groupby(fields, sort=False).indices
    for group, rows in targets.groupby(fields, sort=False).indices.items():
        available = control_groups.get(group, np.empty(0, dtype=int))
        reference = available[pools[available] == "A"] if pool_col is not None else available
        if not len(reference):
            reference = available
        positive = []
        for start in range(0, len(rows), 256):
            js = _js(target_profiles[rows[start:start + 256]], control_profiles[reference])
            positive.append(js[js > 0])
        positive = np.concatenate(positive)
        scale = max(float(np.median(positive)), 1e-12) if len(positive) else 1.0
        for label, result in outputs.items():
            result["scales"][group] = scale
            candidates = available if label is None else available[pools[available] == label]
            if not len(candidates):
                continue
            size = min(top_k, len(candidates))
            for start in range(0, len(rows), 256):
                selected = rows[start:start + 256]
                distance = cdist(target_xy[selected], control_xy[candidates])
                cost = (
                    alpha * (distance / lengthscale_um) ** 2
                    + beta * _js(target_profiles[selected], control_profiles[candidates]) / scale
                )
                order = np.argsort(cost, axis=1, kind="stable")[:, :size]
                selected_cost = np.take_along_axis(cost, order, axis=1)
                result["candidates"][selected, :size] = candidates[order]
                result["distance_um"][selected, :size] = np.take_along_axis(distance, order, axis=1)
                result["weights"][selected, :size] = softmax(-selected_cost / tau, axis=1).astype(np.float32)
                result["cost"][selected, :size] = selected_cost
    for result in outputs.values():
        squared = (result["weights"] ** 2).sum(1)
        result["ess"] = np.divide(1.0, squared, out=np.zeros_like(squared), where=squared > 0)
    return outputs[output_pools[0]] if pool_col is None or pool is not None else outputs
