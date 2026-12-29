"""Shared CLI arguments and prepared-array I/O for NicheOracle paper experiments."""

import argparse
import os
from pathlib import Path

ROOT = Path(os.environ.get("NICHEORACLE_ROOT") or Path(__file__).resolve().parents[1])


def root(kind):
    variables = {
        "data": "NICHEORACLE_DATA_DIR",
        "checkpoints": "NICHEORACLE_CHECKPOINT_ROOT",
        "runs": "NICHEORACLE_WORKDIR",
    }
    return Path(os.environ.get(variables[kind]) or ROOT / kind).expanduser()


def parser(description, default_config):
    result = argparse.ArgumentParser(description=description)
    result.add_argument("--config", type=Path, default=ROOT / "configs" / f"{default_config}.yaml")
    return result


def read_config(path):
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8"))


def npz(path):
    import numpy as np

    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def output(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def model_parser(description, task, dataset, checkpoint=False):
    result = parser(description, dataset)
    result.add_argument("--input", type=Path)
    result.add_argument("--out", type=Path)
    result.add_argument("--device", default="cpu")
    if checkpoint:
        result.add_argument("--checkpoint", type=Path)
        result.add_argument("--paper-checkpoint", action="store_true", help="Load a trusted NicheOracle paper checkpoint")
        result.add_argument("--slice-id", help="Select the flow in a multi-slice paper checkpoint")
    result.set_defaults(task=task)
    return result


def model_inputs(args):
    config = read_config(args.config)
    task_path = Path(config["dataset"]) / args.task
    return config, npz(args.input or root("data") / task_path / "prepared.npz"), task_path


def load_model(args, config, task_path):
    from nicheoracle.api import NicheOracle

    checkpoint = args.checkpoint or (
        root("checkpoints") / task_path / "nicheoracle.pt"
        if args.paper_checkpoint
        else root("runs") / task_path / "qsgf" / "nicheoracle.pt"
    )
    if args.paper_checkpoint:
        return NicheOracle.load_paper_checkpoint(checkpoint, slice_id=args.slice_id, map_location=args.device)
    return NicheOracle.load(checkpoint, map_location=args.device)
