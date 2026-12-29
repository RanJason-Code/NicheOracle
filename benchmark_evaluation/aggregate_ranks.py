"""Rebuild figure ranks from metric summaries or individual group scores."""

import argparse
import csv
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import mean

LOWER_IS_BETTER = {"effect_rmse", "nes_rmse"}
SPATIAL_NES = {"path_L4A", "path_L4B"}
PANELS = {
    "Unseen targets": ("M_gene_latest", "SP", "SQ_AB_gene"),
    "Unseen cell types": ("M_cell",),
    "Unseen niches": ("SQ_AB_niche",),
}


def read_tsv(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def write_tsv(path, rows, columns):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, columns, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def competition_ranks(scores, *, ascending):
    ordered = sorted(scores, key=scores.get, reverse=not ascending)
    ranks = {}
    for index, method in enumerate(ordered):
        previous = ordered[index - 1]
        ranks[method] = ranks[previous] if index and scores[method] == scores[previous] else index + 1
    return ranks


def rank_groups(rows, scene_key, *, require_spatial_coverage=True):
    scores = defaultdict(dict)
    coverage = defaultdict(set)
    pooled = defaultdict(list)
    for row in rows:
        scene, metric, group, method = (row[key] for key in (scene_key, "metric", "group", "method"))
        group_scores = scores[scene, metric, group]
        if method in group_scores:
            raise ValueError(f"Duplicate row for {scene}/{metric}/{group}/{method}")
        group_scores[method] = float(row["score"] or "nan")
        coverage[scene, metric].add(group)
        pooled[scene, metric, method]
    for (scene, metric, _), group_scores in scores.items():
        finite = {method: value for method, value in group_scores.items() if isfinite(value)}
        for method, rank in competition_ranks(finite, ascending=metric in LOWER_IS_BETTER).items():
            pooled[scene, metric, method].append(rank)

    result = []
    for (scene, metric, method), ranks in sorted(pooled.items()):
        incomplete = metric in SPATIAL_NES and len(ranks) < len(coverage[scene, metric])
        rank = mean(ranks) if ranks and not (require_spatial_coverage and incomplete) else ""
        result.append({scene_key: scene, "metric": metric, "method": method, "mean_rank": rank})
    return result


def mean_ranks(rows):
    values = defaultdict(list)
    for row in rows:
        rank = float(row["mean_rank"] or "nan")
        if isfinite(rank):
            values[row["method"]].append(rank)
    return sorted(
        ({"method": method, "mean_rank": mean(ranks)} for method, ranks in values.items()),
        key=lambda row: (row["mean_rank"], row["method"]),
    )


def generalization_ranks(rows, target_summary=None):
    result = []
    group_input = "group" in rows[0]
    for panel, scenes in PANELS.items():
        candidates = [row for row in rows if row["scenario"] in scenes]
        common = set.intersection(*(set(row["method"] for row in candidates if row["scenario"] == scene) for scene in scenes))
        candidates = [row for row in candidates if row["method"] in common]
        if group_input:
            candidates = rank_groups(candidates, "scenario", require_spatial_coverage=False)
        elif len(scenes) > 1:
            if target_summary is None:
                raise ValueError("Figure 3 target ranks require group scores or --target-summary")
            expected_keys = {(row["scenario"], row["metric"], row["method"]) for row in candidates}
            supplied_keys = {(row["scenario"], row["metric"], row["method"]) for row in target_summary}
            if supplied_keys != expected_keys or len(target_summary) != len(expected_keys):
                raise ValueError("Common-method target summary keys differ from Figure 3 inputs")
            candidates = target_summary
        result.extend({"panel": panel, **row} for row in mean_ranks(candidates))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--basic", type=Path, required=True)
    parser.add_argument("--generalization", type=Path, required=True)
    parser.add_argument("--target-summary", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    basic = read_tsv(args.basic)
    if "group" in basic[0]:
        basic = rank_groups(basic, "dataset")
    target_path = args.target_summary or args.generalization.with_name("Unseen_target_common_mean_ranks.tsv")
    target_summary = read_tsv(target_path) if target_path.is_file() else None
    figure3 = generalization_ranks(read_tsv(args.generalization), target_summary)
    args.out.mkdir(parents=True, exist_ok=True)
    write_tsv(args.out / "Figure2_rank.tsv", mean_ranks(basic), ("method", "mean_rank"))
    write_tsv(args.out / "Figure3_rank.tsv", figure3, ("panel", "method", "mean_rank"))


if __name__ == "__main__":
    main()
