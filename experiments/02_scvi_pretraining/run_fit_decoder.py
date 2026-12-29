"""Fit the log-expression decoder to cached scVI posterior means."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _common import npz, output, parser, read_config, root


def main():
    cli = parser(__doc__, "m_spacseq")
    cli.add_argument("--input", type=Path)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--device", default="cpu")
    args = cli.parse_args()

    import torch
    from nicheoracle.pretrain.scvi_vae import fit_log_decoder

    config = read_config(args.config)
    dataset = config["dataset"]
    arrays = npz(args.input or root("data") / dataset / "decoder_input.npz")
    decoder = fit_log_decoder(arrays["latent"], arrays["expression"], train_rows=arrays["train_rows"],
                              validation_rows=arrays["validation_rows"], seed=config["training"]["seed"], device=args.device)
    torch.save(decoder.state_dict(), output(args.out or root("runs") / dataset / "decoder.pt"))


if __name__ == "__main__":
    main()
