"""Optional 64-dimensional NB scVI pretraining (with strict test-exclusion support) and LogDecoder fit."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from ..geometry.qsgf import _rows
from ..model.decoder import LogDecoder


def pretrain_scvi(adata, *, train_rows=None, validation_rows=None, layer=None, size_factor_key=None,
                  n_epochs=100, batch_size=2048, seed=23, accelerator="auto", devices="auto",
                  max_kl_weight=0.5, n_epochs_kl_warmup=20, output_dir=None):
    """Fit a 64-dimensional negative-binomial scVI encoder on train/validation rows only.

    Pass explicit ``train_rows`` and ``validation_rows`` (excluding all held-out test
    observations) to guarantee strict out-of-distribution representation isolation.
    """
    import anndata
    import scvi
    from lightning.pytorch import seed_everything

    archive = anndata.read_h5ad(adata) if isinstance(adata, (str, Path)) else adata
    if (train_rows is None) != (validation_rows is None):
        raise ValueError("supply both training and validation rows for a fixed data split")
    options = {}
    if train_rows is not None:
        train = _rows(train_rows, len(archive))
        validation = _rows(validation_rows, len(archive))
        if not len(train) or not len(validation) or len(np.unique(np.r_[train, validation])) != len(train) + len(validation):
            raise ValueError("training and validation must be nonempty and disjoint")
        archive = archive[np.r_[train, validation]].copy()
        options["datasplitter_kwargs"] = dict(
            external_indexing=[
                np.arange(len(train)),
                np.arange(len(train), len(archive)),
                np.empty(0, dtype=int),
            ]
        )
    else:
        archive = archive.copy()
    if size_factor_key is None and "full_library" in archive.obs:
        size_factor_key = "size_factor"
        archive.obs[size_factor_key] = archive.obs["full_library"].to_numpy(float) / 10_000.0
    scvi.settings.seed = seed
    seed_everything(seed)
    scvi.model.SCVI.setup_anndata(archive, layer=layer, size_factor_key=size_factor_key)
    model = scvi.model.SCVI(
        archive,
        n_hidden=256,
        n_latent=64,
        n_layers=2,
        dropout_rate=0.1,
        dispersion="gene",
        gene_likelihood="nb",
        latent_distribution="normal",
    )
    model.train(
        max_epochs=n_epochs,
        batch_size=batch_size,
        accelerator=accelerator,
        devices=devices,
        check_val_every_n_epoch=1,
        enable_progress_bar=False,
        enable_checkpointing=True,
        plan_kwargs=dict(lr=1e-3, max_kl_weight=max_kl_weight, n_epochs_kl_warmup=n_epochs_kl_warmup),
        **options,
    )
    if output_dir is not None:
        model.save(output_dir)
    return model


def fit_log_decoder(latent, expression, *, train_rows=None, validation_rows=None, epochs=100,
                    batch_size=1024, lr=1e-3, patience=10, seed=23, device="cpu", decoder=None):
    """Fit LogDecoder with Adam and restore weights achieving the lowest validation MSE."""
    latent = torch.as_tensor(latent, dtype=torch.float32, device=device)
    expression = torch.as_tensor(expression, dtype=torch.float32, device=device)
    if latent.ndim != 2 or expression.ndim != 2 or len(latent) != len(expression):
        raise ValueError("latent and expression must be aligned two-dimensional arrays")
    train = _rows(train_rows, len(latent))
    validation = train if validation_rows is None else _rows(validation_rows, len(latent))
    if not len(train) or not len(validation) or batch_size < 1 or epochs < 1 or patience < 1:
        raise ValueError("training and validation sets, epochs, batch size, and patience must be positive")
    rng = np.random.default_rng(seed)
    if decoder is None:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            decoder = LogDecoder(latent.shape[1], expression.shape[1])
    decoder = decoder.to(device)
    optimizer = torch.optim.Adam(decoder.parameters(), lr=lr)
    best, stale, weights = float("inf"), 0, None
    for _ in range(epochs):
        decoder.train()
        order = rng.permutation(train)
        for start in range(0, len(order), batch_size):
            indices = torch.as_tensor(order[start:start + batch_size], dtype=torch.long, device=device)
            loss = (decoder(latent[indices]) - expression[indices]).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        decoder.eval()
        with torch.no_grad():
            score = sum(
                (
                    decoder(latent[torch.as_tensor(rows, dtype=torch.long, device=device)])
                    - expression[torch.as_tensor(rows, dtype=torch.long, device=device)]
                )
                .square()
                .sum()
                .item()
                for rows in np.array_split(validation, max(1, (len(validation) + batch_size - 1) // batch_size))
            )
            score /= len(validation) * expression.shape[1]
        if not np.isfinite(score):
            raise ValueError("decoder validation loss is nonfinite")
        if score < best:
            best, stale, weights = score, 0, deepcopy(decoder.state_dict())
        else:
            stale += 1
            if stale >= patience:
                break
    decoder.load_state_dict(weights)
    return decoder.eval()
