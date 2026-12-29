"""Fit NicheOracle (QSGF or ablation variant) on a prepared split and export NaN-verified predictions."""

from pathlib import Path

from _common import model_inputs, model_parser, output, root

HOLDOUT_FIELDS = {
    "unseen_target": "labels",
    "unseen_cell_type": "center_cell_type",
    "unseen_niche": "niche",
}


def run(task, dataset, architecture="qsgf"):
    parser = model_parser(__doc__, task, dataset)
    parser.add_argument("--decoder", type=Path, help="Pretrained LogDecoder state dictionary")
    parser.add_argument("--predictions", type=Path)
    parser.add_argument(
        "--architecture",
        default=architecture,
        choices=["qsgf", "no_spatial", "no_graph", "no_field", "single_scale", "disjoint_rings", "no_gate", "static_niche", "no_state_query", "center"],
        help="QSGF full model or component ablation variant",
    )
    parser.add_argument("--fm-epochs", type=int, help="Override Stage-1 FM epoch count")
    parser.add_argument("--joint-epochs", type=int, help="Override Stage-2 Joint epoch count")
    parser.add_argument("--skip-poison-check", action="store_true", help="Skip NaN test-row zero-leakage check")
    args = parser.parse_args()

    import numpy as np
    import torch
    from nicheoracle.api import NicheOracle, NicheOracleConfig
    from nicheoracle.model.decoder import LogDecoder
    from nicheoracle.model.perturbation import ExternalGuide, GOGuide

    config, data, task_path = model_inputs(args)
    train, validation, test = (data[key] for key in ("train_rows", "validation_rows", "test_rows"))
    if train.dtype.kind not in "iu" or validation.dtype.kind not in "iu" or test.dtype.kind not in "iu":
        raise ValueError("Frozen splits require integer row indices")
    if not len(train) or not len(validation) or not len(test):
        raise ValueError("Frozen train, validation and test splits must be nonempty")
    if task in HOLDOUT_FIELDS:
        field = np.asarray(data[HOLDOUT_FIELDS[task]])
        if np.intersect1d(field[np.r_[train, validation]], field[test]).size:
            raise ValueError(f"Held-out values leak into training or validation for {task}")

    features = data.pop("go_features")
    if features.ndim != 2 or features.shape[1] != config["perturbation"]["go_dims"][0]:
        raise ValueError("GO feature dimensions differ from the dataset configuration")
    seen = np.unique(data["labels"][train])
    guide = (ExternalGuide if features.shape[1] == 234 else GOGuide)(features, seen=seen)

    decoder = LogDecoder(config["latent_dim"], config["n_genes"])
    decoder_path = args.decoder or root("data") / config["dataset"] / "decoder.pt"
    dec_state = torch.load(decoder_path, map_location="cpu", weights_only=True)
    if isinstance(dec_state, dict) and "state_dict" in dec_state:
        dec_state = dec_state["state_dict"]
    if isinstance(dec_state, dict) and "net.0.weight" in dec_state:
        dec_state = {k.removeprefix("net."): v for k, v in dec_state.items()}
    decoder.load_state_dict(dec_state)

    training = config["training"]
    n_types = int(data["multi_types"].max()) + 1 if "multi_types" in data else int(data["types"].max()) + 1
    comp_dim = int(data["multi_composition"].shape[1]) if "multi_composition" in data else None
    model_config = NicheOracleConfig(
        n_genes=config["n_genes"],
        latent_dim=config["latent_dim"],
        n_labels=len(features),
        n_types=n_types,
        n_center_types=int(data["center_cell_type"].max()) + 1,
        comp_dim=comp_dim,
        architecture=args.architecture,
        seed=training["seed"],
    )
    model = NicheOracle(model_config, device=args.device, guide=guide, decoder=decoder)
    fm, joint = training["fm"], training["joint"]
    batch_size = training.get("batch_size", 256)
    center_dropout = training.get("unseen_cell_type_center_dropout", 0.0) if task == "unseen_cell_type" else 0.0

    model.fit(
        data,
        fm_epochs=fm["epochs"] if args.fm_epochs is None else args.fm_epochs,
        joint_epochs=joint["epochs"] if args.joint_epochs is None else args.joint_epochs,
        batch_size=batch_size,
        lr_fm=fm["lr"],
        lr_joint=joint["lr"],
        lr_decoder=joint["decoder_lr"],
        center_dropout=center_dropout,
        seed=training["seed"],
    )

    work = root("runs") / task_path / args.architecture
    model.save(output(args.out or work / "nicheoracle.pt"))

    # Zero-leakage NaN poison verification on held-out test rows before export
    if not args.skip_poison_check:
        probe = test[: min(8, len(test))]
        before = model.predict(data, rows=probe, batch_size=batch_size)
        poisoned = dict(data)
        poisoned["latent"] = np.array(data["latent"], copy=True)
        poisoned["latent"][test] = np.nan
        if "expression" in poisoned:
            poisoned["expression"] = np.array(data["expression"], copy=True)
            poisoned["expression"][test] = np.nan
        after = model.predict(poisoned, rows=probe, batch_size=batch_size)
        np.testing.assert_allclose(after, before, atol=1e-6, rtol=1e-6)

    prediction = model.predict(data, rows=test, batch_size=batch_size)
    with output(args.predictions or work / "predictions.npz").open("wb") as stream:
        np.savez_compressed(stream, rows=test, prediction=prediction)
