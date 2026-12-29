"""Export Figure 4 M001 Icam1 spatial scores for registered T-cell rows."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _common import load_model, model_inputs, model_parser, npz, output, root


def main():
    parser = model_parser(__doc__, "basic", "m_spacseq", checkpoint=True)
    parser.add_argument("--screen", type=Path)
    args = parser.parse_args()
    import numpy as np

    config, data, task_path = model_inputs(args)
    screen = npz(args.screen or root("data") / config["dataset"] / "figure4" / "tcell_screen.npz")
    rows, coordinates, reference = (screen[key] for key in ("rows", "coordinates", "reference"))
    if coordinates.shape != (len(rows), 2) or reference.shape != (len(rows), config["n_genes"]):
        raise ValueError("Screen coordinates and paired expression must align to registered rows")
    if np.unique(screen["genes"]).size != config["n_genes"] or "Icam1" not in screen["genes"]:
        raise ValueError("Screen requires a unique gene axis with Icam1")
    model = load_model(args, config, task_path)
    prediction = model.predict(data, rows=rows)
    with output(args.out or root("runs") / config["dataset"] / "figure4" / "tcell_screen.npz").open("wb") as stream:
        np.savez_compressed(stream, rows=rows, coordinates=coordinates, genes=screen["genes"],
                            prediction=prediction, effect=prediction - reference)


if __name__ == "__main__":
    main()
