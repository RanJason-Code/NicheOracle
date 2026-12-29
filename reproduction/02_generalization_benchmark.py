"""Reproduce Figure 3 held-out benchmarks."""

from _runner import run

STAGES = {
    "unseen_target": "04_generalization_benchmark/run_unseen_target.py",
    "unseen_cell_type": "04_generalization_benchmark/run_unseen_cell_type.py",
    "unseen_niche": "04_generalization_benchmark/run_unseen_niche.py",
}


if __name__ == "__main__":
    raise SystemExit(run(__doc__, STAGES))
