"""Fit the frozen-feature Figure 5 receiver readout and export held-out estimates."""

from _common import model_inputs, model_parser, output, root


def run(substitute=False):
    description = "Evaluate Chip2 source substitution" if substitute else __doc__
    parser = model_parser(description, "figure5", "sp_stereoseq")
    args = parser.parse_args()

    import numpy as np
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    from nicheoracle.eval.gene_metrics import vector_metrics

    config, data, task_path = model_inputs(args)
    features, reference, observed = (data[key] for key in ("features", "reference", "observed"))
    folds = data["folds"]
    if folds.ndim != 2 or folds.shape[1] != len(features) or reference.shape != observed.shape or len(observed) != len(features):
        raise ValueError("Receiver folds, features and expression arrays must share the same row axis")
    replacement = data["substituted_features"] if substitute else features
    if replacement.shape != features.shape:
        raise ValueError("Substituted features must align with native features")
    penalties = data["penalties"]
    if penalties.shape != (6,) or not np.isfinite(penalties).all() or (penalties <= 0).any():
        raise ValueError("The Figure 5 protocol requires six finite positive penalties")
    native = np.full(observed.shape, np.nan, dtype=float)
    counterfactual = np.full_like(native, np.nan)
    used = np.zeros(len(observed), dtype=bool)
    selected = []
    for fold in folds:
        train, validation, test = (fold == label for label in ("train", "validation", "test"))
        if not (train.any() and validation.any() and test.any()) or (test & used).any():
            raise ValueError("Each split needs disjoint held-out receiver rows and nonempty training and validation sets")
        scale = StandardScaler().fit(features[train])
        training = scale.transform(features[train])
        validation_features = scale.transform(features[validation])
        residuals = observed[train] - reference[train]
        fits = [Ridge(alpha=penalty).fit(training, residuals) for penalty in penalties]
        errors = [np.square(np.maximum(reference[validation] + fit.predict(validation_features), 0) - observed[validation]).mean() for fit in fits]
        best = int(np.argmin(errors))
        selected.append(penalties[best])
        fit = fits[best]
        native[test] = np.maximum(reference[test] + fit.predict(scale.transform(features[test])), 0)
        counterfactual[test] = np.maximum(reference[test] + fit.predict(scale.transform(replacement[test])), 0)
        used |= test
    metrics = vector_metrics(observed[used].ravel(), native[used].ravel())
    print(f"{config['dataset']} held-out receiver MSE: {metrics['rmse'] ** 2:.6g}")
    name = "virtual_source_substitution.npz" if substitute else "receiver_readout.npz"
    with output(args.out or root("runs") / task_path / name).open("wb") as stream:
        np.savez_compressed(stream, rows=np.flatnonzero(used), native=native[used], substituted=counterfactual[used],
                            difference=counterfactual[used] - native[used], penalties=selected)
