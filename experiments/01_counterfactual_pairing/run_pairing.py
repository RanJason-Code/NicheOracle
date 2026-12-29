"""Freeze matched NTC candidates and weights from spatial metadata tables."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _common import output, parser, read_config, root


def main():
    cli = parser(__doc__, "m_spacseq")
    cli.add_argument("--targets", type=Path)
    cli.add_argument("--controls", type=Path)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--pool-column")
    args = cli.parse_args()

    import numpy as np
    import pandas as pd
    from nicheoracle.pairing.soft_pairing import counterfactual_soft_pairing

    config = read_config(args.config)
    base = root("data") / config["dataset"]
    targets = pd.read_csv(args.targets or base / "targets.tsv", sep="\t")
    controls = pd.read_csv(args.controls or base / "controls.tsv", sep="\t")
    pairing = config.get("pairing", {})
    pool_column = args.pool_column or ("pool" if "input_pool" in pairing else None)
    result = counterfactual_soft_pairing(
        targets, controls, pool_col=pool_column, alpha=pairing.get("alpha", 0.05), beta=pairing.get("beta", 0.25),
        lengthscale_um=pairing.get("length_um", 500), tau=pairing.get("tau", 0.2), top_k=pairing.get("top_k", 10),
    )
    if pool_column is None:
        result = {"": result}
    arrays = {f"{key}_{pool}" if pool else key: value for pool, fields in result.items()
              for key, value in fields.items() if key != "scales"}
    with output(args.out or root("runs") / config["dataset"] / "pairing.npz").open("wb") as stream:
        np.savez_compressed(stream, **arrays)


if __name__ == "__main__":
    main()
