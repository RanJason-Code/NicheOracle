"""Per-slice gene and position-level pathway concordance."""

import numpy as np
import pandas as pd

from .gene_metrics import _corr_cols


def compute_spatial_concordance(observed, predicted, reference, *, slices=None, gsea=None,
                                return_per_slice=False):
    """Macro-average spatial PCC, with each gene or pathway compared over positions.

    L4A uses expression. L4B subtracts the position-matched control baseline.
    With a GSEA engine, each position is scored before comparing spatial NES vectors.
    """
    observed, predicted, reference = (np.asarray(array, float) for array in (observed, predicted, reference))
    if observed.ndim != 2 or any(array.shape != observed.shape for array in (predicted, reference)) or not len(observed):
        raise ValueError("observed, predicted, and reference must share a nonempty position-by-gene shape")
    slices = np.zeros(len(observed), dtype=int) if slices is None else np.asarray(slices)
    if slices.shape != (len(observed),):
        raise ValueError("slices must contain one label per position")
    per_slice = []
    for label in np.unique(slices):
        selected = slices == label
        actual, estimate, baseline = observed[selected], predicted[selected], reference[selected]
        scores = dict(slice=label)
        for level, (left, right) in zip(("L4A", "L4B"), ((actual, estimate), (actual - baseline, estimate - baseline))):
            concordance = _corr_cols(left, right)
            scores[level] = _mean_finite(concordance)
            if gsea is not None:
                left_nes = np.stack([gsea.score(row)[1] for row in left])
                right_nes = np.stack([gsea.score(row)[1] for row in right])
                scores[f"path_{level}"] = _mean_finite(_corr_cols(left_nes, right_nes))
        per_slice.append(scores)
    table = pd.DataFrame(per_slice)
    result = {column: _mean_finite(table[column]) for column in table if column != "slice"}
    if return_per_slice:
        result["per_slice"] = table
    return result


def _mean_finite(values):
    values = np.asarray(values)
    finite = np.isfinite(values)
    return float(values[finite].mean()) if finite.any() else np.nan


def compute_group_ranks(scores, key="scenario", *, lower_is_better=("effect_rmse", "nes_rmse")):
    """Return the ranked group table and paper-style method summaries."""
    groups = pd.DataFrame(scores).copy()
    scenes = [key] if key is not None and key in groups else []
    metrics = [*scenes, "metric"]
    grouping = [*metrics, "group"]
    if groups.duplicated([*grouping, "method"]).any():
        raise ValueError("scores must have one row per group, metric, and method")
    lower = groups.metric.isin(lower_is_better)
    groups["rank"] = groups.groupby(grouping).score.rank(ascending=False, method="min")
    groups.loc[lower, "rank"] = groups[lower].groupby(grouping).score.rank(ascending=True, method="min")
    summary = groups.groupby([*metrics, "method"], as_index=False).agg(
        score=("score", "mean"), mean_rank=("rank", "mean"), n_groups=("score", "count"))
    expected = groups.groupby(metrics, as_index=False).agg(expected_groups=("group", "nunique"))
    summary = summary.merge(expected, on=metrics, how="left")
    incomplete = summary.metric.isin(["path_L4A", "path_L4B"]) & (summary.n_groups < summary.expected_groups)
    summary.loc[incomplete, ["score", "mean_rank"]] = np.nan
    summary = summary.drop(columns="expected_groups")
    lower = summary.metric.isin(lower_is_better)
    summary["score_rank"] = summary.groupby(metrics).score.rank(ascending=False, method="min")
    summary.loc[lower, "score_rank"] = summary[lower].groupby(metrics).score.rank(ascending=True, method="min")
    return groups, summary
