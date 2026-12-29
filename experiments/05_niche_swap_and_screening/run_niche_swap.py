"""Predict paired original and donor-niche expression in Figure 4."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _common import load_model, model_inputs, model_parser, npz, output, root


def main():
    parser = model_parser(__doc__, "basic", "m_spacseq", checkpoint=True)
    parser.add_argument("--pairs", type=Path)
    args = parser.parse_args()
    import numpy as np

    config, data, task_path = model_inputs(args)
    pairs = npz(args.pairs or root("data") / config["dataset"] / "figure4" / "donor_rows.npz")
    model = load_model(args, config, task_path)
    rows, donors = pairs["rows"], pairs["donor_rows"]
    native = model.predict(data, rows=rows)
    swapped = model.predict_niche_swap(data, rows=rows, donor_rows=donors)
    with output(args.out or root("runs") / config["dataset"] / "figure4" / "niche_swap.npz").open("wb") as stream:
        np.savez_compressed(stream, rows=rows, donor_rows=donors, native=native, swapped=swapped, difference=swapped - native)


if __name__ == "__main__":
    main()
