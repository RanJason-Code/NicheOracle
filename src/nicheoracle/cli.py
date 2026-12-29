"""Command-line entry points for the NicheOracle workflow."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import NicheOracle, NicheOracleConfig, __version__, counterfactual_soft_pairing
from .eval.gene_metrics import compute_gene_metrics
from .eval.gsea import PrerankedGSEA, compute_nes_metrics
from .eval.spatial_metrics import compute_spatial_concordance
from .model.qsgf import QSGF_VARIANTS
from .pretrain.scvi_vae import fit_log_decoder, pretrain_scvi


def _arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def _table(path):
    return pd.read_csv(path, sep="\t" if path.suffix in (".tsv", ".tab") else ",")


def _pair(args):
    targets, controls = (_table(path) for path in (args.targets, args.controls))
    paired = counterfactual_soft_pairing(targets, controls, pool_col=args.pool_col, pool=args.pool, top_k=args.top_k)
    if args.pool_col and args.pool is None:
        output = {
            f"{label}_{key}": value
            for label, fields in paired.items()
            for key, value in fields.items()
            if key != "scales"
        }
    else:
        output = {key: value for key, value in paired.items() if key != "scales"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **output)


def _pretrain(args):
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.input.suffix == ".npz":
        import torch

        data = _arrays(args.input)
        kwargs = {key: data[key] for key in ("train_rows", "validation_rows") if key in data}
        decoder = fit_log_decoder(
            data["latent"],
            data["expression"],
            epochs=args.epochs,
            batch_size=args.batch_size,
            seed=args.seed,
            **kwargs,
        )
        torch.save(decoder.state_dict(), args.output)
    else:
        pretrain_scvi(
            args.input,
            n_epochs=args.epochs,
            batch_size=args.batch_size,
            seed=args.seed,
            output_dir=args.output,
        )


def _train(args):
    data = _arrays(args.input) if args.input.suffix == ".npz" else args.input
    model = NicheOracle.from_anndata(data, device=args.device)
    if args.architecture and args.architecture != model.config.architecture:
        cfg = NicheOracleConfig(**{**model.config.__dict__, "architecture": args.architecture})
        trained = NicheOracle(cfg, device=args.device)
        trained.data, trained.vocabularies = model.data, model.vocabularies
        trained._anndata_options = getattr(model, "_anndata_options", {})
        model = trained
    model.fit(
        fm_epochs=args.fm_epochs,
        joint_epochs=args.joint_epochs,
        decoder_epochs=args.decoder_epochs,
        batch_size=args.batch_size,
        center_dropout=args.center_dropout,
        seed=args.seed,
    )
    model.save(args.output)


def _predict(args):
    model = NicheOracle.load(args.model, map_location=args.device)
    data = _arrays(args.input) if args.input.suffix == ".npz" else args.input
    rows = None if args.rows is None else np.load(args.rows, allow_pickle=False)
    predicted = model.predict(data, rows=rows, batch_size=args.batch_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, predicted)


def _evaluate(args):
    data = _arrays(args.input)
    observed, predicted, reference = (data[key] for key in ("observed", "predicted", "reference"))
    genes = data.get("genes")
    gsea = None
    if args.pathways is not None:
        if genes is None:
            raise ValueError("the input archive requires gene names for GSEA")
        gsea = PrerankedGSEA(json.loads(args.pathways.read_text()), genes)
    if observed.ndim == 2:
        scores = compute_spatial_concordance(observed, predicted, reference, slices=data.get("slices"), gsea=gsea)
        observed, predicted, reference = (values.mean(0) for values in (observed, predicted, reference))
    else:
        scores = {}
    scores.update(compute_gene_metrics(observed, predicted, reference, genes=genes))
    if gsea is not None:
        scores.update(
            compute_nes_metrics(
                gsea.score(observed - reference)[1],
                gsea.score(predicted - reference)[1],
                gsea.pathway_names,
            )
        )
        gsea.close()
    text = json.dumps({key: float(value) if np.isfinite(value) else None for key, value in scores.items()}, indent=2)
    if args.output is None:
        print(text)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")


def _info(_args):
    print(f"NicheOracle {__version__} (QSGF multiscale spatial perturbation flow matching)")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="nicheoracle", description="NicheOracle spatial perturbation modeling and evaluation")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)

    pair = commands.add_parser("pair", help="pair target and control CSV/TSV metadata")
    pair.add_argument("--targets", type=Path, required=True)
    pair.add_argument("--controls", type=Path, required=True)
    pair.add_argument("--output", "--out", type=Path, required=True)
    pair.add_argument("--pool-col")
    pair.add_argument("--pool")
    pair.add_argument("--top-k", type=int, default=10)
    pair.set_defaults(handler=_pair)

    pretrain = commands.add_parser("pretrain", help="fit 64-d NB scVI from H5AD or LogDecoder from NPZ")
    pretrain.add_argument("--input", type=Path, required=True)
    pretrain.add_argument("--output", "--out", type=Path, required=True)
    pretrain.add_argument("--epochs", type=int, default=100)
    pretrain.add_argument("--batch-size", type=int, default=1024)
    pretrain.add_argument("--seed", type=int, default=23)
    pretrain.set_defaults(handler=_pretrain)

    train = commands.add_parser("train", help="fit NicheOracle (QSGF) from prepared NPZ or H5AD")
    train.add_argument("--input", type=Path, required=True)
    train.add_argument("--output", "--out", type=Path, required=True)
    train.add_argument("--architecture", choices=[*QSGF_VARIANTS, "graph", "center", "none"], default="qsgf")
    train.add_argument("--fm-epochs", type=int, default=50)
    train.add_argument("--joint-epochs", type=int, default=20)
    train.add_argument("--decoder-epochs", type=int, default=0)
    train.add_argument("--batch-size", type=int, default=256)
    train.add_argument("--center-dropout", type=float, default=0.0)
    train.add_argument("--device", default="cpu")
    train.add_argument("--seed", type=int, default=23)
    train.set_defaults(handler=_train)

    predict = commands.add_parser("predict", help="predict post-perturbation expression with a saved NicheOracle model")
    predict.add_argument("--model", type=Path, required=True)
    predict.add_argument("--input", type=Path, required=True)
    predict.add_argument("--output", "--out", type=Path, required=True)
    predict.add_argument("--rows", type=Path)
    predict.add_argument("--batch-size", type=int, default=256)
    predict.add_argument("--device", default="cpu")
    predict.set_defaults(handler=_predict)

    evaluate = commands.add_parser("evaluate", help="score matched observed, predicted, and reference arrays")
    evaluate.add_argument("--input", type=Path, required=True)
    evaluate.add_argument("--output", "--out", type=Path)
    evaluate.add_argument("--pathways", type=Path)
    evaluate.set_defaults(handler=_evaluate)

    commands.add_parser("info", help="show installed NicheOracle version").set_defaults(handler=_info)
    args = parser.parse_args(argv)
    args.handler(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
