# Benchmark evaluation

Install the checkout, then build the frozen GSEA engine with `bash benchmark_evaluation/build_native.sh`.

## Inputs and coverage

Pass `--prediction Method=prediction.npy` once per method and provide `--observed`, `--reference`, `--genes`, `--metadata`, `--pathway_membership`, `--config` and `--out`. Arrays have shape `(positions, genes)` and must use the same held-out rows and frozen gene order. `.npz` inputs can use the fields `prediction`, `observed` and `reference`. The optional `row` metadata field validates row indices in an archive containing `rows`. Gene IDs appear one per line and membership is a TSV with `pathway` and `gene` columns. Metadata is a TSV with `sample`, `target` and `unit` columns, one row per position. `--units` aliases `--metadata`. Supply the frozen unit assignment and the common test-position intersection from all compared methods. An optional `position` column enables duplicate validation within each sample.

| Dataset | Frozen gene and pooled NES units | Minimum positions |
| --- | --- | ---: |
| M | Per slice and target on the 6 × 6 grid | 20 |
| SubQ | Per slice and target on the 6 × 6 grid, Pool A model inputs and Pool B scoring reference | 20 |
| PM | Per slice and target without a grid, 64 measured unique pathway sets | 5 |
| SP | Per slice and target on the 4 × 4 grid | 5 |

Spatial pathway scores use whole slices with at least 20 shared positions and omit undefined correlations. Pool the disjoint out-of-fold M003 predictions before scoring its held-out cell-type spatial pathway scores. The Figure 2 PM score table uses the exploratory epoch24 checkpoint. Figure 6 uses matched Joint20 checkpoints.

## Fifteen metrics

- Six gene metrics use unit means after removing the target gene. Compare observed and predicted differences from the same matched NTC with Pearson PCC, effect RMSE, LFC Spearman, direction agreement for observed effects with magnitude greater than 0.1, absolute Top-50 Jaccard and signed Top-50 F1. Signed F1 counts shared top features with matching nonzero signs divided by the selected top-set size.
- Five pathway metrics compare NES from unit-mean signed effects against the matched NTC. Weighted preranked GSEA uses 1,000 size-matched permutations, seed 20261113 and same-sign normalization. Retain pathways with at least five measured genes and fewer than the whole axis, deduplicating identical measured member sets. Compute NES PCC, RMSE, Spearman, absolute Top-50 Jaccard and signed Top-50 F1 on shared finite pathways. The formal pooled comparison requires at least 50 such pathways per unit.
- Four spatial metrics average feature-wise Pearson correlations across held-out positions. Gene `L4A` compares expression and `L4B` compares expression minus matched NTC. For `path_L4A` and `path_L4B`, apply GSEA separately at each position to expression or NTC-subtracted expression before evaluating correlations. Average over the common valid feature set. Constant vectors yield undefined correlations. `evaluate_position_nes.py` runs the two spatial pathway metrics independently with `--min-positions` defaulting to 20.

## Group-first rankings

Average unit scores within each group. For each scenario, metric and group, rank the methods with `rank(method='min')`, assigning equal scores the lowest tied ordinal. Rank the two RMSE metrics in ascending order and the other thirteen in descending order. Then average the ranks across groups, metrics and scenarios with equal weight at each stage. Undefined group scores have no rank. Incomplete spatial pathway coverage leaves the corresponding summary score and rank undefined. `score_rank` in a summary is the separate rank of the averaged scores.

```text
rank(method) = mean_scenario(mean_metric(mean_group(rank_min(group_score(method)))))
```

`aggregate_ranks.py --basic BASIC --generalization GENERALIZATION --out OUT` accepts group-score tables or summary tables. Figure 3 restricts each panel to common methods **before** group ranking. With summary input, supply the target panel companion via `--target-summary` or keep `Unseen_target_common_mean_ranks.tsv` beside the generalization table. The companion contains per-metric rank averages recomputed from the full group scores for the four methods shared by the three target scenarios.
