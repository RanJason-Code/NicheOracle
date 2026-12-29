"""Score pathway L4A and L4B from aligned per-position expression matrices."""

from collections import defaultdict

import numpy as np

from _inputs import gsea_engine, input_parser, load_inputs
from aggregate_ranks import write_tsv

SPATIAL_COLUMNS = ("sample", "method", "metric", "score", "n_positions", "n_features")


def spatial_correlations(observed, prediction):
    finite = np.isfinite(observed).all(axis=0) & np.isfinite(prediction).all(axis=0)
    truth = observed[:, finite] - observed[:, finite].mean(axis=0)
    estimate = prediction[:, finite] - prediction[:, finite].mean(axis=0)
    truth_sq = np.einsum("ij,ij->j", truth, truth)
    estimate_sq = np.einsum("ij,ij->j", estimate, estimate)
    valid = (truth_sq > 1e-12) & (estimate_sq > 1e-12)
    correlations = np.full(observed.shape[1], np.nan)
    correlations[np.flatnonzero(finite)[valid]] = (
        np.einsum("ij,ij->j", truth[:, valid], estimate[:, valid]) / np.sqrt(truth_sq[valid] * estimate_sq[valid])
    )
    return correlations


def spatial_rows(metadata, observed, reference, predicted, min_positions, engine=None):
    samples = defaultdict(list)
    for index, row in enumerate(metadata):
        samples[row["sample"]].append(index)
    for sample, indices in samples.items():
        if len(indices) < min_positions:
            continue
        for metric, subtract in (("L4A", False), ("L4B", True)):
            def features(matrix):
                if engine is not None:
                    return np.stack([engine.score(np.asarray(matrix[idx], dtype=np.float64) - reference[idx]
                                                  if subtract else matrix[idx])[1] for idx in indices])
                values = matrix[indices].astype(np.float64)
                if subtract:
                    values -= reference[indices]
                return values

            adjusted_truth = features(observed)
            different_methods = {}
            for method, matrix in predicted.items():
                adjusted = features(matrix)
                different_methods[method] = spatial_correlations(adjusted_truth, adjusted)
            masks = [np.isfinite(value) for value in different_methods.values() if np.isfinite(value).any()]
            common = np.logical_and.reduce(masks) if masks else np.zeros(adjusted_truth.shape[1], dtype=bool)
            for method, value in different_methods.items():
                yield dict(sample=sample, method=method, metric=f"path_{metric}" if engine else metric,
                           score=float(value[common].mean()) if common.any() and np.isfinite(value[common]).all() else "",
                           n_positions=len(indices), n_features=int(common.sum()))


def main():
    parser = input_parser(__doc__)
    parser.add_argument("--min-positions", type=int, default=20)
    args = parser.parse_args()
    if args.min_positions < 2:
        parser.error("--min-positions must be at least two")
    genes, metadata, observed, reference, predicted, pathways, membership = load_inputs(args)
    with gsea_engine(args, genes, pathways, membership) as engine:
        rows = list(spatial_rows(metadata, observed, reference, predicted, args.min_positions, engine))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_tsv(args.out, rows, SPATIAL_COLUMNS)


if __name__ == "__main__":
    main()
