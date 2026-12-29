#!/usr/bin/env python3
"""Step 2: Two-stage training (per-slice Stage-1 FM50 -> shared-decoder Stage-2 Joint20) & validation."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.dataset import load_config, load_slice_view, resolve_expression_root
from src.geometry import build_slice_spatial_cache
from src.model import NicheOracleDecoder, NicheOracleQSGFFlow, NicheOracleSystem, fetch_expression


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


@torch.no_grad()
def validate_system(system: NicheOracleSystem, views: dict) -> tuple[dict[str, float], float]:
    """Role x target equal-weighted validation MSE per slice, averaged across slices."""
    scores: dict[str, float] = {}
    for fold, v in views.items():
        pred = system.predict(fold, v.data, v.va, batch_size=256).astype(np.float64)
        truth = fetch_expression(v.data["expression"], v.va, torch.device("cpu")).numpy().astype(np.float64)
        err_per_row = np.mean((pred - truth) ** 2, axis=1)
        w = v.val_weights[v.va]
        scores[fold] = float((err_per_row * w).sum() / w.sum())
    return scores, float(np.mean(list(scores.values())))


def build_flow_for_view(v, cfg: dict, seed: int, device: torch.device) -> NicheOracleQSGFFlow:
    set_seed(seed)
    return NicheOracleQSGFFlow(
        latent_dim=int(cfg["model"]["latent_dim"]),
        go_features=v.go_features,
        seen_labels=v.seen_labels,
        n_types=len(v.vocab),
        n_center_types=len(v.center_types),
        comp_dim=v.comp_dim,
        comp_mean=v.comp_mean,
        comp_std=v.comp_std,
        zmean=v.zmean,
        zstd=v.zstd,
        rbf_width=float(cfg["spatial_qsgf"]["rbf_width"]),
    ).to(device)


def build_shared_decoder(cfg: dict, root: Path, device: torch.device) -> NicheOracleDecoder:
    dec = NicheOracleDecoder(int(cfg["model"]["latent_dim"]), int(cfg["dataset"]["n_genes"])).to(device)
    init_path = root / cfg["paths"]["vae_dir"] / "shared_representation/decoder.pt"
    sd = torch.load(init_path, map_location=device, weights_only=True)
    if not any(k.startswith("net.") for k in sd):
        sd = {f"net.{k}": v for k, v in sd.items()}
    dec.load_state_dict(sd, strict=True)
    return dec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    ap.add_argument("--expr-root", type=Path, default=None, help="Directory containing per-slice expression.npy")
    ap.add_argument("--device", default="auto", help="Device: auto, cuda:0, cpu")
    ap.add_argument("--fm-epochs", type=int, default=None, help="Override Stage-1 FM epochs (default: 50)")
    ap.add_argument("--joint-epochs", type=int, default=None, help="Override Stage-2 Joint epochs (default: 20)")
    ap.add_argument("--seed", type=int, default=None, help="Override random seed (default: 23)")
    ap.add_argument("--workers", type=int, default=8, help="Workers if spatial cache needs building")
    ap.add_argument("--smoke", action="store_true", help="Fast 1-epoch smoke run across all 5 slices")
    args = ap.parse_args()

    torch.set_num_threads(2)
    cfg, root = load_config(args.config)
    device = resolve_device(args.device)
    expr_root = resolve_expression_root(cfg, root, args.expr_root)
    folds = list(cfg["dataset"]["folds"])

    tcfg = cfg["training"]
    seed = int(tcfg["seed"] if args.seed is None else args.seed)
    batch_size = int(tcfg["batch_size"])
    wd = float(tcfg["weight_decay"])
    clip = float(tcfg["grad_clip"])
    rec_weight = float(tcfg["joint"]["rec_weight"])
    fm_epochs = 1 if args.smoke else int(tcfg["fm"]["epochs"] if args.fm_epochs is None else args.fm_epochs)
    joint_epochs = 1 if args.smoke else int(tcfg["joint"]["epochs"] if args.joint_epochs is None else args.joint_epochs)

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
            workers=args.workers,
            force=False,
        )

    ckpt_root = out_root / ("checkpoints_smoke" if args.smoke else "checkpoints")
    fm_dir = ckpt_root / "fm"
    joint_ckpt = ckpt_root / "subQ-1_to_5_best.pt"
    fm_dir.mkdir(parents=True, exist_ok=True)

    # Stage 1: Per-slice FM50
    fm_summary = {}
    for fold in folds:
        fm_ckpt = fm_dir / f"{fold}_best.pt"
        set_seed(seed)
        v = load_slice_view(fold, cfg, root, cache_paths[fold], expr_root, device)
        flow = build_flow_for_view(v, cfg, seed, device)
        dec = build_shared_decoder(cfg, root, device)
        dec.requires_grad_(False)
        system = NicheOracleSystem({fold: flow}, dec, ode_steps=int(cfg["model"]["ode_steps"]))
        opt = torch.optim.AdamW([{"params": system.flows.parameters(), "lr": float(tcfg["fm"]["lr"])}], weight_decay=wd)

        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        history, best = [], float("inf")
        for ep in range(1, fm_epochs + 1):
            t0 = time.time()
            losses = np.zeros(3, dtype=np.float64)
            steps = 0
            order = rng.permutation(v.tr)
            pieces = np.array_split(order, max(1, math.ceil(len(order) / batch_size)))
            if args.smoke:
                pieces = pieces[:4]
            for chunk in pieces:
                rr = torch.as_tensor(chunk, device=device, dtype=torch.long)
                probs = v.data["weights"][rr].cpu().numpy()
                u = rng.random(len(chunk))
                ks = (u[:, None] > probs.cumsum(1)).sum(1).clip(0, probs.shape[1] - 1)
                src = v.data["candidates"][rr, torch.as_tensor(ks, device=device, dtype=torch.long)]
                tt = torch.as_tensor(rng.random(len(chunk)).astype(np.float32), device=device)

                opt.zero_grad(set_to_none=True)
                loss, parts = system.compute_loss(fold, v.data, rr, src, tt, stage="fm", rec_weight=rec_weight)
                assert torch.isfinite(loss), f"Non-finite FM loss at {fold} ep={ep}"
                loss.backward()
                nn.utils.clip_grad_norm_([p for p in system.parameters() if p.requires_grad], clip, error_if_nonfinite=True)
                opt.step()
                losses += parts.cpu().numpy()
                steps += 1

            by_fold, vm = validate_system(system, {fold: v})
            row = dict(epoch=ep, validation_mse=vm, by_fold=by_fold, losses=(losses / max(steps, 1)).tolist(), sec=round(time.time() - t0, 2))
            history.append(row)
            improved = vm < best
            if improved:
                best = vm
                torch.save(
                    dict(flows={fold: system.flows[fold].state_dict()}, decoder=system.decoder.state_dict(), epoch=ep, best=best, history=history),
                    fm_ckpt,
                )
            if ep in (1, 10, 20, 30, 40, 50) or ep == fm_epochs or improved:
                print(f"[NicheOracle/fm/{fold}] ep={ep:02d}/{fm_epochs} val_mse={vm:.6f} (best={best:.6f}) sec={row['sec']}", flush=True)
        fm_summary[fold] = dict(best_val_mse=best, checkpoint=str(fm_ckpt))
        del system, v, flow, dec
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Stage 2: Shared-decoder Joint20 across all 5 slices
    set_seed(seed)
    views = {f: load_slice_view(f, cfg, root, cache_paths[f], expr_root, device) for f in folds}
    flows = {f: build_flow_for_view(views[f], cfg, seed, device) for f in folds}
    dec = build_shared_decoder(cfg, root, device)
    dec.requires_grad_(True)
    system = NicheOracleSystem(flows, dec, ode_steps=int(cfg["model"]["ode_steps"]))

    for f in folds:
        ck_fm = torch.load(fm_dir / f"{f}_best.pt", map_location=device, weights_only=False)
        system.flows[f].load_state_dict(ck_fm["flows"][f], strict=True)
        print(f"[LOAD FM] {f} ep={ck_fm['epoch']} val_mse={ck_fm['best']:.6f}", flush=True)

    opt = torch.optim.AdamW(
        [
            {"params": system.flows.parameters(), "lr": float(tcfg["joint"]["flow_lr"])},
            {"params": system.decoder.parameters(), "lr": float(tcfg["joint"]["decoder_lr"])},
        ],
        weight_decay=wd,
    )
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    history, best = [], float("inf")
    for ep in range(0, joint_epochs + 1):
        t0 = time.time()
        losses = np.zeros(3, dtype=np.float64)
        steps = 0
        if ep > 0:
            jobs = []
            for f, v in views.items():
                order = rng.permutation(v.tr)
                pieces = np.array_split(order, max(1, math.ceil(len(order) / batch_size)))
                jobs.extend((f, c) for c in pieces)
            rng.shuffle(jobs)
            if args.smoke:
                jobs = jobs[:5]
            for f, chunk in jobs:
                v = views[f]
                rr = torch.as_tensor(chunk, device=device, dtype=torch.long)
                probs = v.data["weights"][rr].cpu().numpy()
                u = rng.random(len(chunk))
                ks = (u[:, None] > probs.cumsum(1)).sum(1).clip(0, probs.shape[1] - 1)
                src = v.data["candidates"][rr, torch.as_tensor(ks, device=device, dtype=torch.long)]
                tt = torch.as_tensor(rng.random(len(chunk)).astype(np.float32), device=device)

                opt.zero_grad(set_to_none=True)
                loss, parts = system.compute_loss(f, v.data, rr, src, tt, stage="joint", rec_weight=rec_weight)
                assert torch.isfinite(loss), f"Non-finite Joint loss at ep={ep}"
                loss.backward()
                nn.utils.clip_grad_norm_([p for p in system.parameters() if p.requires_grad], clip, error_if_nonfinite=True)
                opt.step()
                losses += parts.cpu().numpy()
                steps += 1

        by_fold, vm = validate_system(system, views)
        row = dict(epoch=ep, validation_mse=vm, by_fold=by_fold, losses=(losses / max(steps, 1)).tolist(), sec=round(time.time() - t0, 2))
        history.append(row)
        improved = vm < best
        if improved:
            best = vm
            torch.save(
                dict(
                    flows={f: m.state_dict() for f, m in system.flows.items()},
                    decoder=system.decoder.state_dict(),
                    epoch=ep,
                    best=best,
                    history=history,
                ),
                joint_ckpt,
            )
        if ep in (0, 1, 5, 10, 15, 20) or ep == joint_epochs or improved:
            print(
                f"[NicheOracle/joint] ep={ep:02d}/{joint_epochs} val_mse={vm:.6f} (best={best:.6f}) "
                f"fm={row['losses'][0]:.4f} end={row['losses'][1]:.4f} rec={row['losses'][2]:.4f} sec={row['sec']}",
                flush=True,
            )

    summary = dict(
        status="SMOKE_PASS" if args.smoke else "TRAINED",
        device=str(device),
        seed=seed,
        fm_summary=fm_summary,
        joint_best_val_mse=best,
        joint_best_epoch=min(history, key=lambda r: r["validation_mse"])["epoch"],
        joint_checkpoint=str(joint_ckpt),
    )
    (ckpt_root / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Step 2 DONE] Joint best val_mse={best:.6f} (ep={summary['joint_best_epoch']}) -> {joint_ckpt}", flush=True)


if __name__ == "__main__":
    main()
