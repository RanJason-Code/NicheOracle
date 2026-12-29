"""Export NicheOracle composite effective attention (alpha_eff), scale weights (beta), gate (gamma), and masking shifts (Figure 6c-h)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import load_model, model_inputs, model_parser, output, root


def main():
    parser = model_parser(__doc__, "basic", "m_spacseq", checkpoint=True)
    parser.add_argument("--masks", type=Path, help="Optional NPZ containing boolean multi_valid masks for counterfactual ablation")
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    import numpy as np

    config, data, task_path = model_inputs(args)
    model = load_model(args, config, task_path)
    rows = data["test_rows"]
    attn = model.get_spatial_attention(data, rows=rows, batch_size=args.batch_size)
    out_dir = root("runs") / task_path / "interpretability"
    out_path = output(args.out or out_dir / "qsgf_attention.npz")
    payload = dict(
        rows=rows,
        effective_attention=attn["effective_attention"],
        attention_weights=attn["attention_weights"],
        scale_weights=attn["scale_weights"],
        fusion_gate=attn["fusion_gate"],
    )
    if args.masks is not None:
        with np.load(args.masks, allow_pickle=False) as archive:
            masks = dict(archive)
        base_pred = model.predict(data, rows=rows, batch_size=args.batch_size)
        for name, mask in masks.items():
            masked_data = dict(data, multi_valid=mask)
            masked_pred = model.predict(masked_data, rows=rows, batch_size=args.batch_size)
            payload[f"l2_shift_{name}"] = np.linalg.norm(masked_pred - base_pred, axis=1)
    with out_path.open("wb") as stream:
        np.savez_compressed(stream, **payload)


if __name__ == "__main__":
    main()
