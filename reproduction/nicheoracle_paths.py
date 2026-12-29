"""Print the expected NicheOracle data, checkpoint and work locations."""

import argparse
import os
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]


def resolve_paths():
    root = Path(os.environ.get("NICHEORACLE_ROOT") or REPOSITORY).expanduser().resolve()
    paths = {"NICHEORACLE_ROOT": root}
    defaults = {"NICHEORACLE_DATA_DIR": "data", "NICHEORACLE_CHECKPOINT_ROOT": "checkpoints", "NICHEORACLE_WORKDIR": "runs"}
    paths.update({name: Path(os.environ.get(name) or root / directory).expanduser().resolve()
                  for name, directory in defaults.items()})
    return paths


def availability():
    paths = resolve_paths()
    data, checkpoints = (paths[name] for name in ("NICHEORACLE_DATA_DIR", "NICHEORACLE_CHECKPOINT_ROOT"))
    locations = [(name, path, path.is_dir()) for name, path in paths.items()]
    for dataset in ("M", "SubQ", "PM", "SP"):
        paired = data / dataset
        if not paired.is_dir() and (data / "01_paired_counterfactual" / dataset).is_dir():
            paired = data / "01_paired_counterfactual" / dataset
        locations.append((f"{dataset} dataset", paired, paired.is_dir() and any(paired.iterdir())))
        prepared = checkpoints / dataset
        published = checkpoints / "06_trained_checkpoints" / "basic" / dataset / "checkpoints"
        flat = checkpoints / "basic" / dataset / "checkpoints"
        candidates = (prepared, published, flat)
        available = next((path for path in candidates if path.is_dir() and any(path.rglob("*.pt"))), None)
        locations.append((f"{dataset} checkpoints", available or published, available is not None))
    return locations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", action="store_true", help="Return nonzero if any listed directory is missing")
    args = parser.parse_args()
    locations = availability()
    print(f"{'Resource':<28} {'Status':<11} Path")
    print(f"{'-' * 28} {'-' * 11} {'-' * 20}")
    for name, path, available in locations:
        status = "available" if available else "missing"
        print(f"{name:<28} {status:<11} {path}")
    return int(args.strict and not all(available for _, _, available in locations))


if __name__ == "__main__":
    raise SystemExit(main())
