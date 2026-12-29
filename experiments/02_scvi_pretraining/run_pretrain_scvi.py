"""Pretrain the shared scVI encoder using frozen training and validation rows."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _common import npz, output, parser, read_config, root


def main():
    cli = parser(__doc__, "m_spacseq")
    cli.add_argument("--input", type=Path)
    cli.add_argument("--split", type=Path)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--layer")
    cli.add_argument("--accelerator", default="auto")
    args = cli.parse_args()

    from nicheoracle.pretrain.scvi_vae import pretrain_scvi

    config = read_config(args.config)
    base = root("data") / config["dataset"]
    split = npz(args.split or base / "scvi_split.npz")
    destination = output(args.out or root("runs") / config["dataset"] / "scvi")
    pretrain_scvi(args.input or base / "scvi_input.h5ad", train_rows=split["train_rows"],
                  validation_rows=split["validation_rows"], layer=args.layer, accelerator=args.accelerator,
                  seed=config["training"]["seed"], output_dir=destination)


if __name__ == "__main__":
    main()
