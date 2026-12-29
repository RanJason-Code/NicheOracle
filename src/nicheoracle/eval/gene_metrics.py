"""Gene effect and spatial statistics used in the paper evaluation."""

import numpy as np
from scipy import sparse
from scipy.stats import spearmanr

from ..geometry.qsgf import _knn


def _corr_cols(observed, predicted):
    observed, predicted = np.asarray(observed, float), np.asarray(predicted, float)
    left = observed - observed.mean(0)
    right = predicted - predicted.mean(0)
    left_ss, right_ss = (left ** 2).sum(0), (right ** 2).sum(0)
    denominator = np.sqrt(left_ss * right_ss)
    return np.divide((left * right).sum(0), denominator, out=np.full_like(denominator, np.nan),
                     where=(left_ss > 1e-12) & (right_ss > 1e-12) & (denominator > 1e-12))


def _correlation(left, right, rank=False):
    if len(left) < 2 or not (left.std() > 1e-12 and right.std() > 1e-12):
        return float("nan")
    return float(spearmanr(left, right).statistic if rank else np.corrcoef(left, right)[0, 1])


def vector_metrics(obs, pred):
    observed, predicted = np.asarray(obs, float), np.asarray(pred, float)
    errors = predicted - observed
    total = ((observed - observed.mean()) ** 2).sum()
    variance = predicted.var()
    slope = ((observed - observed.mean()) * (predicted - predicted.mean())).mean() / variance if variance > 1e-12 else np.nan
    intercept = observed.mean() - slope * predicted.mean()
    return dict(pcc=float(_corr_cols(observed, predicted)), r2=1 - (errors ** 2).sum() / total if total > 1e-12 else np.nan,
                rmse=np.sqrt((errors ** 2).mean()), mae=np.abs(errors).mean(), calibration_slope=slope,
                calibration_intercept=intercept, abs_calibration_slope_error=abs(slope - 1),
                abs_calibration_intercept=abs(intercept))


def _top_scores(left, right, names, threshold):
    count = min(50, len(left))
    if count == 0:
        return np.nan, np.nan
    observed_top = np.lexsort((names, -abs(left)))[:count]
    predicted_top = np.lexsort((names, -abs(right)))[:count]
    common = np.intersect1d(observed_top, predicted_top)
    correct = ((np.sign(left[common]) == np.sign(right[common])) & (abs(left[common]) > threshold)
               & (abs(right[common]) > threshold)).sum()
    return len(common) / (2 * count - len(common)), correct / count


def effect_metrics(obs, pred):
    observed, predicted = np.asarray(obs, float), np.asarray(pred, float)
    denominator = np.linalg.norm(observed) * np.linalg.norm(predicted)
    top, _ = _top_scores(observed, predicted, np.arange(len(observed)), 0)
    return dict(vector_metrics(observed, predicted), cosine=observed @ predicted / denominator if denominator > 1e-12 else np.nan,
                sign_concordance=np.mean(np.sign(observed) == np.sign(predicted)), top50_jaccard=top)


def compute_gene_metrics(observed, predicted, reference, predicted_linear=None, genes=None):
    """Score matched gene vectors against a shared control baseline.

    Optional ``predicted_linear`` supplies the paper's distinct LFC prediction vector.
    """
    observed, predicted, reference = (np.asarray(values, float) for values in (observed, predicted, reference))
    predicted_linear = predicted if predicted_linear is None else np.asarray(predicted_linear, float)
    names = np.arange(len(observed)) if genes is None else np.asarray(genes)
    if observed.ndim != 1 or any(values.shape != observed.shape for values in (predicted, reference, predicted_linear, names)):
        raise ValueError("expression and gene names must be aligned vectors")
    actual, estimate = observed - reference, predicted - reference
    top, signed = _top_scores(actual, estimate, names, 1e-12)
    directional = abs(actual) > 0.1
    with np.errstate(invalid="ignore", divide="ignore"):
        base = np.log(reference + 1e-6)
        actual_lfc = np.log(observed + 1e-6) - base
        estimated_lfc = np.log(predicted_linear + 1e-6) - base
    return dict(pcc_delta=_correlation(actual, estimate), effect_rmse=np.sqrt(np.mean((observed - predicted) ** 2)),
                lfc_spearman=_correlation(actual_lfc, estimated_lfc, rank=True),
                sign_acc_0_1=np.mean(np.sign(actual[directional]) == np.sign(estimate[directional])) if directional.any() else np.nan,
                top50_jaccard=top, signed_top50_f1=signed)


def spatial_graph(coordinates, k=8, symmetric=False):
    coordinates = np.asarray(coordinates, float)
    if k < 1:
        raise ValueError("k must be positive")
    size = len(coordinates)
    if size < 2:
        return sparse.csr_matrix((size, size))
    neighbors, _ = _knn(coordinates, k)
    width = neighbors.shape[1]
    weights = sparse.csr_matrix((np.ones(size * width), (np.repeat(np.arange(size), width), neighbors.ravel())),
                                shape=(size, size))
    return ((weights + weights.T) > 0).astype(float) if symmetric else weights / width


def morans_i(expression, weights):
    expression = np.asarray(expression, float)
    centered = expression - expression.mean(0)
    denominator = (centered ** 2).sum(0)
    mass = weights.sum()
    if not mass:
        return np.full_like(denominator, np.nan)
    numerator = (centered * (weights @ centered)).sum(0) * len(expression) / mass
    return np.divide(numerator, denominator, out=np.full_like(denominator, np.nan), where=denominator > 1e-12)
