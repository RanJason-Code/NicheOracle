#!/usr/bin/env python3
"""Step 1: Build expression-free QSGF multiscale spatial caches across tissue sections."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.dataset import load_config
from src.geometry import build_slice_spatial_cache


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    ap.add_argument("--folds", nargs="+", default=None, help="Subset of slices (default: all folds in config.yaml)")
    ap.add_argument("--workers", type=int, default=8, help="Parallel worker processes")
    ap.add_argument("--force", action="store_true", help="Rebuild caches even if they exist")
    args = ap.parse_args()

    cfg, root = load_config(args.config)
    folds = args.folds or list(cfg["dataset"]["folds"])
    paths = cfg["paths"]
    qsgf = cfg["spatial_qsgf"]

    for fold in folds:
        out_dir = root / paths["output_dir"] / "spatial_cache" / fold
        cache_path = build_slice_spatial_cache(
            fold=fold,
            paired_fold_dir=root / paths["paired_dir"] / fold,
            annotation_csv=root / paths["spatial_annotations_dir"] / f"{fold}_cell_annotated.csv",
            out_dir=out_dir,
            pixel_um=float(cfg["dataset"]["pixel_um"]),
            floor_um=tuple(qsgf["physical_floor_um"]),
            caps=tuple(qsgf["ring_caps"]),
            workers=args.workers,
            force=args.force,
        )
        meta = json.loads((out_dir / "COMPLETE.json").read_text(encoding="utf-8"))
        print(
            f"[Step 1 DONE] {fold}: {cache_path.name} | n={meta['n_records']} | "
            f"radii={meta['radii_um']}um | HT_err={meta['max_ht_relative_error']:.2e} | {meta['seconds']}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
