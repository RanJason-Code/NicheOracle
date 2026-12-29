#!/usr/bin/env python3
"""Step 4: Official 15-metric benchmark evaluation for NicheOracle."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from src.dataset import load_config, resolve_expression_root
from src.metrics import evaluate_predictions


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    ap.add_argument("--pred-dir", type=Path, default=None, help="Directory with NicheOracle__<slice>.npz")
    ap.add_argument("--expr-root", type=Path, default=None, help="Directory with per-slice expression.npy")
    ap.add_argument("--tag", default="official", help="Tag for default input/output subfolders")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory for evaluation TSVs")
    ap.add_argument("--skip-spatial-nes", action="store_true", help="Skip per-position path_L4A/path_L4B (fast 13-metric mode)")
    args = ap.parse_args()

    t0 = time.time()
    cfg, root = load_config(args.config)
    expr_root = resolve_expression_root(cfg, root, args.expr_root)
    out_root = root / cfg["paths"]["output_dir"]

    pred_dir = args.pred_dir if args.pred_dir is not None else (out_root / "predictions" / args.tag)
    if not pred_dir.is_absolute():
        pred_dir = (root / pred_dir).resolve()
    eval_dir = args.out_dir if args.out_dir is not None else (out_root / "evaluation" / args.tag)
    eval_dir.mkdir(parents=True, exist_ok=True)

    ecfg = cfg["evaluation"]
    per_unit_df, summary_df = evaluate_predictions(
        pred_dir=pred_dir,
        paired_dir=root / cfg["paths"]["paired_dir"],
        vae_dir=root / cfg["paths"]["vae_dir"],
        expr_root=expr_root,
        eval_contract_dir=root / cfg["paths"]["eval_contract_dir"],
        native_dir=root / cfg["paths"]["native_dir"],
        folds=list(cfg["dataset"]["folds"]),
        min_unit_positions=int(ecfg["min_unit_positions"]),
        min_pathways=int(ecfg["min_pathways"]),
        gsea_seed=int(ecfg["gsea_seed"]),
        gsea_permutations=int(ecfg["gsea_permutations"]),
        skip_spatial_nes=args.skip_spatial_nes,
        obs_snes_cache_dir=out_root / "evaluation/_obs_snes_cache",
    )

    per_unit_df.to_csv(eval_dir / "per_unit_all.tsv", sep="\t", index=False)
    summary_path = eval_dir / "summary_15metrics.tsv"
    summary_df.to_csv(summary_path, sep="\t", index=False)

    print(f"\n=== NicheOracle 15-Metric Benchmark Evaluation ({args.tag}, {time.time() - t0:.1f}s) ===")
    print(summary_df[["domain", "metric_key", "direction", "n_groups", "score", "paper_ref", "abs_diff"]].to_string(index=False))
    print(f"\nMax |score - paper_ref|: {float(summary_df['abs_diff'].max()):.4e}")
    print(f"Saved: {summary_path}")


if __name__ == "__main__":
    main()
