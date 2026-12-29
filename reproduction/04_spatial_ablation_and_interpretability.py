"""Reproduce Figure 6 ablation and spatial interpretation outputs."""

from _runner import run

STAGES = {
    "center_only": "07_spatial_ablation_and_interpretability/run_qsgf_ablations.py",
    "attention": "07_spatial_ablation_and_interpretability/run_attention_and_masking.py",
}


if __name__ == "__main__":
    raise SystemExit(run(__doc__, STAGES))
