"""Reproduce Figure 2 Basic benchmark outputs."""

from _runner import run

STAGES = {
    "train": "03_basic_benchmark/train_nicheoracle.py",
    "evaluate": "../benchmark_evaluation/evaluate_predictions.py",
}


if __name__ == "__main__":
    raise SystemExit(run(__doc__, STAGES))
