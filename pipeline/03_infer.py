#!/usr/bin/env python3
"""Step 3: Zero-leakage test inference & QSGF attention/gate weight export."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.dataset import load_config, load_slice_view, resolve_expression_root
from src.geometry import build_slice_spatial_cache
from src.model import NicheOracleDecoder, NicheOracleQSGFFlow, NicheOracleSystem, fetch_expression


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    ap.add_argument("--checkpoint", type=Path, default=None, help="Checkpoint (.pt); defaults to paths.official_checkpoint in config.yaml")
    ap.add_argument("--expr-root", type=Path, default=None, help="Directory containing per-slice expression.npy (optional for inference, needed for val MSE check)")
    ap.add_argument("--tag", default="official", help="Output subfolder name under outputs/predictions/")
    ap.add_argument("--out-dir", type=Path, default=None, help="Explicit output directory for predictions")
    ap.add_argument("--device", default="auto", help="Device: auto, cuda:0, cpu")
    ap.add_argument("--skip-val-check", action="store_true", help="Skip computing validation MSE (allows inference without expression.npy)")
    args = ap.parse_args()

    torch.set_num_threads(2)
    cfg, root = load_config(args.config)
    device = resolve_device(args.device)
    expr_root = resolve_expression_root(cfg, root, args.expr_root)
    folds = list(cfg["dataset"]["folds"])

    out_root = root / cfg["paths"]["output_dir"]
    cache_paths = {}
    for fold in folds:
        cache_paths[fold] = build_slice_spatial_cache(
            fold=fold,
            paired_fold_dir=root / cfg["paths"]["paired_dir"] / fold,
            annotation_csv=root / cfg["paths"]["spatial_annotations_dir"] / f"{fold}_cell_annotated.csv",
            out_dir=out_root / "spatial_cache" / fold,
            pixel_um=float(cfg["dataset"]["pixel_um"]),
            floor_um=tuple(cfg["spatial_qsgf"]["physical_floor_um"]),
            caps=tuple(cfg["spatial_qsgf"]["ring_caps"]),
            workers=8,
            force=False,
        )

    need_expr = not args.skip_val_check
    views = {f: load_slice_view(f, cfg, root, cache_paths[f], expr_root, device, load_expression=need_expr) for f in folds}
    flows = {
        f: NicheOracleQSGFFlow(
            latent_dim=int(cfg["model"]["latent_dim"]),
            go_features=views[f].go_features,
            seen_labels=views[f].seen_labels,
            n_types=len(views[f].vocab),
            n_center_types=len(views[f].center_types),
            comp_dim=views[f].comp_dim,
            comp_mean=views[f].comp_mean,
            comp_std=views[f].comp_std,
            zmean=views[f].zmean,
            zstd=views[f].zstd,
            rbf_width=float(cfg["spatial_qsgf"]["rbf_width"]),
        ).to(device)
        for f in folds
    }
    decoder = NicheOracleDecoder(int(cfg["model"]["latent_dim"]), int(cfg["dataset"]["n_genes"])).to(device)
    system = NicheOracleSystem(flows, decoder, ode_steps=int(cfg["model"]["ode_steps"])).eval()

    ckpt_path = args.checkpoint if args.checkpoint is not None else (root / cfg["paths"]["official_checkpoint"])
    if not ckpt_path.is_absolute():
        ckpt_path = (root / ckpt_path).resolve()
    ck = system.load_checkpoint(ckpt_path, device)

    val_by_fold = {}
    val_mean = float("nan")
    if need_expr:
        for f in folds:
            v = views[f]
            vp = system.predict(f, v.data, v.va, batch_size=256).astype(np.float64)
            vt = fetch_expression(v.data["expression"], v.va, torch.device("cpu")).numpy().astype(np.float64)
            err = np.mean((vp - vt) ** 2, axis=1)
            w = v.val_weights[v.va]
            val_by_fold[f] = float((err * w).sum() / w.sum())
        val_mean = float(np.mean(list(val_by_fold.values())))

    pred_dir = args.out_dir if args.out_dir is not None else (out_root / "predictions" / args.tag)
    pred_dir.mkdir(parents=True, exist_ok=True)

    def _rel(p: Path) -> str:
        try:
            return str(p.resolve().relative_to(root.resolve()))
        except ValueError:
            return p.name

    meta = dict(
        status="PASS",
        checkpoint=_rel(ckpt_path),
        checkpoint_epoch=int(ck.get("epoch", -1)),
        checkpoint_best_val_mse=float(ck.get("best", float("nan"))),
        computed_val_mse=val_mean,
        computed_val_by_fold=val_by_fold,
        folds={},
    )

    total_test_spots = 0
    for f in folds:
        v = views[f]
        probe = v.te[: min(8, len(v.te))]
        before = system.predict(f, v.data, probe, batch_size=32)
        te_tensor = torch.as_tensor(v.te, device=device, dtype=torch.long)
        v.data["latent"][te_tensor] = float("nan")
        v.data["expression"] = None
        after = system.predict(f, v.data, probe, batch_size=32)
        np.testing.assert_allclose(after, before, atol=1e-6, rtol=1e-6)

        pred, betas, gates = system.predict(f, v.data, v.te, batch_size=256, collect_weights=True)
        assert pred.shape == (len(v.te), len(v.genes)) and np.isfinite(pred).all()
        total_test_spots += len(v.te)

        out_p = pred_dir / f"NicheOracle__{f}.npz"
        w_p = pred_dir / f"NicheOracle__{f}_weights.npz"
        np.savez_compressed(
            out_p,
            prediction=pred,
            supported=np.ones(len(v.te), dtype=bool),
            spots=v.spots[v.te],
            genes=v.genes,
            record_indices=v.te.astype(np.int64),
        )
        np.savez_compressed(
            w_p,
            scale_weights=betas,
            fusion_gate=gates,
            spots=v.spots[v.te],
            labels=v.data["labels"][te_tensor].cpu().numpy(),
            label_names=np.asarray(v.guides, dtype=str),
        )
        meta["folds"][f] = dict(
            path=_rel(out_p),
            shape=list(pred.shape),
            mean_beta=[round(float(x), 4) for x in betas.mean(0)],
            mean_gate=round(float(gates.mean()), 4),
            poison_invariant=True,
        )
        print(
            f"[Step 3] {f}: shape={pred.shape} | mean_beta={meta['folds'][f]['mean_beta']} | "
            f"gate={meta['folds'][f]['mean_gate']} | poison_check=PASS",
            flush=True,
        )

    meta["total_test_spots"] = total_test_spots
    (pred_dir / "INFERENCE_SUMMARY.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"[Step 3 DONE] Checkpoint={ckpt_path.name} (ep={meta['checkpoint_epoch']}) | "
        f"val_mse={val_mean:.6f} (ckpt={meta['checkpoint_best_val_mse']:.6f}) | total_test_spots={total_test_spots}",
        flush=True,
    )


if __name__ == "__main__":
    main()
