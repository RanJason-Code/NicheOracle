"""Compute the 15 benchmark metrics on aligned held-out positions."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

from _inputs import gsea_engine, input_parser, load_inputs
from aggregate_ranks import write_tsv
from evaluate_position_nes import spatial_rows


def unit_rows(genes, metadata, observed, reference, predicted, pathways, engine, minimum, pathway_minimum):
    from nicheoracle.eval.gene_metrics import compute_gene_metrics
    from nicheoracle.eval.gsea import compute_nes_metrics

    units = defaultdict(list)
    for index, row in enumerate(metadata):
        if not all(row.get(key) for key in ("target", "unit")):
            raise ValueError("Metadata requires target and frozen unit identifiers")
        units[row["sample"], row["target"], row["unit"]].append(index)
    gene_metrics = ("pcc_delta", "effect_rmse", "lfc_spearman", "top50_jaccard", "signed_top50_f1", "sign_acc_0_1")
    nes_metrics = ("nes_pcc", "nes_rmse", "nes_spearman", "nes_top50_jaccard", "nes_signed_top50_f1")
    for (sample, target, unit), indices in units.items():
        if len(indices) < minimum:
            continue
        offset = reference[indices].mean(axis=0, dtype=np.float64)
        truth = observed[indices].mean(axis=0, dtype=np.float64) - offset
        estimates = {method: matrix[indices].mean(axis=0, dtype=np.float64) - offset for method, matrix in predicted.items()}
        common_genes = (genes != target) & np.isfinite(truth)
        for estimate in estimates.values():
            common_genes &= np.isfinite(estimate)
        truth_nes = engine.score(truth)[1]
        estimates_nes = {method: engine.score(estimate)[1] for method, estimate in estimates.items()}
        common_paths = np.logical_and.reduce([np.isfinite(value) for value in (truth_nes, *estimates_nes.values())])
        for method, estimate in estimates.items():
            gene_scores = dict.fromkeys(gene_metrics, np.nan)
            if common_genes.any():
                gene_scores = compute_gene_metrics((truth + offset)[common_genes], (estimate + offset)[common_genes],
                                                   offset[common_genes], genes=genes[common_genes])
            nes_scores = dict.fromkeys(nes_metrics, np.nan)
            if common_paths.sum() >= pathway_minimum:
                nes_scores = compute_nes_metrics(truth_nes[common_paths], estimates_nes[method][common_paths], pathways[common_paths])
            for scores, features in ((gene_scores, common_genes.sum()), (nes_scores, common_paths.sum())):
                for metric, score in scores.items():
                    yield dict(sample=sample, target=target, unit=unit, group=sample, method=method, metric=metric,
                               score=float(score) if np.isfinite(score) else "", n_positions=len(indices), n_features=int(features))


def main():
    parser = input_parser(__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--spatial-min-positions", type=int, default=20)
    parser.add_argument("--min-pathways", type=int, default=50)
    args = parser.parse_args()
    settings = yaml.safe_load(args.config.read_text(encoding="utf-8"))["evaluation"]
    genes, metadata, observed, reference, predicted, pathways, membership = load_inputs(args)
    if "unique_pathway_sets" in settings and len(pathways) != settings["unique_pathway_sets"]:
        parser.error(f"Expected {settings['unique_pathway_sets']} pathway sets, found {len(pathways)}")
    if args.spatial_min_positions < 2 or args.min_pathways < 1:
        parser.error("Spatial minimum must be at least two and pathway minimum must be positive")
    with gsea_engine(args, genes, pathways, membership) as engine:
        rows = list(unit_rows(genes, metadata, observed, reference, predicted, pathways, engine,
                              settings["min_positions"], args.min_pathways))
        for row in spatial_rows(metadata, observed, reference, predicted, settings["min_positions"]):
            rows.append(dict(row, target="", unit=row["sample"], group=row["sample"]))
        for row in spatial_rows(metadata, observed, reference, predicted, args.spatial_min_positions, engine):
            rows.append(dict(row, target="", unit=row["sample"], group=row["sample"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_tsv(args.out, rows, ("sample", "target", "unit", "group", "method", "metric", "score", "n_positions", "n_features"))


if __name__ == "__main__":
    main()
