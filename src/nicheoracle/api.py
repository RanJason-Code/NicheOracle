"""NicheOracle high-level training, counterfactual inference, interpretability, and checkpoint API."""

from collections.abc import Mapping
from copy import deepcopy
import ctypes
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from torch import nn

from .geometry.qsgf import (
    BIO_FLOOR_UM,
    RING_CAPS,
    _rows,
    attach_qsgf_features,
    build_local_neighbors,
    build_qsgf_geometry,
)
from .model.backbone import SpatialFlow, heun_integrate
from .model.decoder import LogDecoder
from .model.graph import GraphFlow
from .model.perturbation import ESMGuide, ExternalGuide, GOGuide
from .model.qsgf import QSGF_VARIANTS, QSGFFlow
from .pairing.soft_pairing import counterfactual_soft_pairing
from .pretrain.scvi_vae import fit_log_decoder

_TORCH_TO_NP_DTYPE = {
    torch.float32: np.float32,
    torch.float64: np.float64,
    torch.float16: np.float16,
    torch.int64: np.int64,
    torch.int32: np.int32,
    torch.int16: np.int16,
    torch.int8: np.int8,
    torch.uint8: np.uint8,
    torch.bool: np.bool_,
}

try:
    _probe = torch.zeros(1, dtype=torch.float32).numpy()
    _SAFE_TORCH_NUMPY = (_probe.dtype == np.float32) and bool(np.isfinite(_probe).all())
except Exception:
    _SAFE_TORCH_NUMPY = False


def _tensor_to_numpy(tensor):
    cpu = tensor.detach().cpu().contiguous()
    if _SAFE_TORCH_NUMPY:
        return cpu.numpy()
    np_dtype = _TORCH_TO_NP_DTYPE.get(cpu.dtype)
    if np_dtype is None:
        return np.asarray(cpu.tolist())
    if cpu.numel() == 0:
        return np.empty(tuple(cpu.shape), dtype=np_dtype)
    buf = (ctypes.c_char * (cpu.numel() * cpu.element_size())).from_address(cpu.data_ptr())
    return np.frombuffer(buf, dtype=np_dtype).reshape(tuple(cpu.shape)).copy()


@dataclass
class NicheOracleConfig:
    """Configuration for NicheOracle conditional latent flow models."""

    n_genes: int = 5000
    n_labels: int = 1
    n_types: int = 1
    n_center_types: int = 1
    latent_dim: int = 64
    comp_dim: int | None = None
    architecture: str = "qsgf"
    arm: str = "G11"
    ode_steps: int = 20
    seed: int = 23


def _dense(values):
    return values.toarray() if sparse.issparse(values) else values


def _get(source, key, default=None):
    return source.get(key, default) if isinstance(source, Mapping) else getattr(source, key, default)


def _path_input(data):
    if isinstance(data, (str, Path)):
        import anndata

        return anndata.read_h5ad(data)
    return data


def _data_from_anndata(
    adata,
    *,
    latent_key="X_scVI",
    spatial_key="spatial",
    expression_layer=None,
    perturbation_col="perturbation",
    cell_type_col="cell_type",
    slice_col="slice",
    niche_col="niche",
    split_col="split",
    control_label="NTC",
    control_col=None,
    pool_col=None,
    pool="A",
    train_rows=None,
    top_k=10,
    floor_um=BIO_FLOOR_UM,
    caps=RING_CAPS,
    exposure_mode="clean_raw",
    latent=None,
    expression=None,
    coordinates=None,
    vocabularies=None,
    include_expression=True,
):
    adata = _path_input(adata)
    obs = pd.DataFrame(_get(adata, "obs"))
    obsm = _get(adata, "obsm", {})
    if expression is None and include_expression:
        expression = _get(adata, "X") if expression_layer is None else _get(adata, "layers", {})[expression_layer]
    latent = obsm.get(latent_key) if latent is None else latent
    coordinates = obsm.get(spatial_key) if coordinates is None else coordinates
    if latent is None or coordinates is None:
        raise ValueError(f"supply precomputed latents and coordinates or obsm[{latent_key!r}] and obsm[{spatial_key!r}]")
    control = obs[perturbation_col].eq(control_label).to_numpy() if control_col is None else obs[control_col].to_numpy(bool)
    if vocabularies is None:
        vocabularies = dict(
            labels=sorted(obs.loc[~control, perturbation_col].unique().tolist()),
            types=sorted(obs[cell_type_col].unique().tolist()),
        )
    labels = pd.Index(vocabularies["labels"]).get_indexer(obs[perturbation_col])
    if (labels[~control] < 0).any():
        raise ValueError("input contains a perturbation outside the fitted label vocabulary")
    labels[control] = -1
    types = pd.Index(vocabularies["types"]).get_indexer(obs[cell_type_col])
    if (types < 0).any():
        raise ValueError("input contains a cell type outside the fitted vocabulary")
    slices = obs[slice_col].to_numpy() if slice_col in obs else np.zeros(len(obs), dtype=int)
    metadata = pd.DataFrame(dict(slice=slices, cell_type=types, niche=obs[niche_col] if niche_col in obs else 0))
    if pool_col is not None:
        metadata[pool_col] = obs[pool_col]
    target_rows, control_rows = np.flatnonzero(~control), np.flatnonzero(control)
    if not len(control_rows):
        raise ValueError("at least one non-targeting control is required")
    if train_rows is None:
        train_rows = target_rows if split_col not in obs else np.flatnonzero(obs[split_col].eq("train") & ~control)
    validation = np.flatnonzero(obs[split_col].astype(str).str.startswith("val") & ~control) if split_col in obs else np.empty(0, dtype=int)
    test = np.flatnonzero(obs[split_col].astype(str).str.startswith("test") & ~control) if split_col in obs else np.empty(0, dtype=int)
    xy = np.asarray(coordinates, dtype=np.float64)
    pairing = counterfactual_soft_pairing(
        metadata.iloc[target_rows],
        metadata.iloc[control_rows],
        target_coordinates=xy[target_rows],
        control_coordinates=xy[control_rows],
        pool_col=pool_col,
        pool=pool if pool_col is not None else None,
        top_k=top_k,
    )
    candidates = np.full((len(obs), top_k), -1, dtype=np.int64)
    weights = np.zeros_like(candidates, dtype=np.float32)
    positions = pairing["candidates"]
    candidates[target_rows] = np.where(positions >= 0, control_rows[positions.clip(min=0)], -1)
    weights[target_rows] = pairing["weights"]

    n_types = len(vocabularies["types"])
    qsgf = build_qsgf_geometry(
        xy, types, train_rows, slices=slices, floor_um=floor_um, caps=caps, n_types=n_types
    )
    local = build_local_neighbors(xy, types, train_rows, slices=slices, n_types=n_types)
    result = dict(
        latent=latent,
        labels=labels,
        center_cell_type=types,
        is_control=control,
        candidates=candidates,
        weights=weights,
        train_rows=train_rows,
        validation_rows=validation,
        test_rows=test,
        radii_um=qsgf["radii_um"],
        coord_scale_um=qsgf["coord_scale_um"],
        **{key: local[key] for key in ("types", "relative", "valid")},
    )
    if include_expression and expression is not None:
        result["expression"] = _dense(expression)
    if include_expression and len(train_rows):
        result.update(attach_qsgf_features(result, qsgf, train_rows, exposure_mode=exposure_mode))
    else:
        result.update(attach_qsgf_features(result, qsgf, exposure_mode=exposure_mode, compute_statistics=False))
    return result, vocabularies


def _make_flow(config):
    arch = config.architecture
    if arch in QSGF_VARIANTS:
        return QSGFFlow(
            config.latent_dim,
            config.n_labels,
            config.n_types,
            config.n_center_types,
            comp_dim=config.comp_dim,
            variant=arch,
            arm=config.arm,
        )
    if arch == "backbone":
        return SpatialFlow(config.latent_dim, config.n_labels, config.n_types)
    if arch in ("graph", "center", "none"):
        flow = GraphFlow(config.latent_dim, config.n_labels, config.n_types, config.n_center_types, config.arm)
        if arch in ("center", "none"):
            del flow.spatial, flow.status, flow.layers, flow.pool
            if arch == "none":
                del flow.center_type
                flow.condition[0] = nn.Linear(48, 192)
        return flow
    raise ValueError(f"unknown flow architecture {arch!r}")


def _normalize_guide_state(state):
    """Normalize legacy (+3 padded, 1D seen) guide_embedding checkpoints to unified (P, d_GO) / (P, 1) format."""
    prefix = "guide_embedding."
    features = state.get(prefix + "features")
    seen = state.get(prefix + "seen")
    if features is not None and seen is not None and seen.ndim == 1:
        if features.shape[0] > 3 and float(features[:3].abs().max()) == 0.0 and float(seen[:3].abs().max()) == 0.0:
            normalized = state.copy()
            if hasattr(state, "_metadata"):
                normalized._metadata = deepcopy(state._metadata)
            normalized[prefix + "features"] = features[3:].contiguous()
            normalized[prefix + "seen"] = seen[3:].unsqueeze(-1).contiguous()
            if prefix + "residual.weight" in normalized:
                normalized[prefix + "residual.weight"] = normalized[prefix + "residual.weight"][3:].contiguous()
            return normalized
        normalized = state.copy()
        if hasattr(state, "_metadata"):
            normalized._metadata = deepcopy(state._metadata)
        normalized[prefix + "seen"] = seen.unsqueeze(-1).contiguous()
        return normalized
    return state


def _guide_from_state(state):
    prefix = "guide_embedding."
    features = state.get(prefix + "features")
    if features is None:
        return None
    if prefix + "nonprotein" in state or prefix + "special.weight" in state:
        return ESMGuide(features)
    if prefix + "project.weight" in state:
        return ExternalGuide(features)
    return GOGuide(features)


class NicheOracle:
    """Spatial-context-informed counterfactual flow matching model (QSGF)."""

    def __init__(self, config=None, *, device="cpu", guide=None, decoder=None):
        self.config = NicheOracleConfig() if config is None else config
        self.device = torch.device(device)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.config.seed)
            self.flow = _make_flow(self.config)
            self.decoder = LogDecoder(self.config.latent_dim, self.config.n_genes) if decoder is None else decoder
        if guide is not None:
            self.flow.guide_embedding = guide
        self.flow.to(self.device)
        self.decoder.to(self.device)
        self.data = None
        self.vocabularies = None
        self.history = []

    @classmethod
    def from_anndata(cls, adata=None, *, config=None, device="cpu", guide=None, decoder=None, **kwargs):
        """Instantiate NicheOracle from an AnnData (.h5ad or in-memory) or precomputed array mapping."""
        adata = _path_input(adata)
        options = dict(kwargs)
        if _get(adata, "obs") is None:
            data = dict(adata) if isinstance(adata, Mapping) else (vars(adata).copy() if adata is not None else {})
            data.update(kwargs)
            vocabularies = None
        else:
            data, vocabularies = _data_from_anndata(adata, **options)
        if config is None:
            if "expression" not in data:
                raise ValueError("provide expression or a NicheOracleConfig specifying n_genes")
            labels = len(vocabularies["labels"]) if vocabularies is not None else int(np.asarray(data["labels"]).max()) + 1
            if vocabularies is not None:
                n_types = len(vocabularies["types"])
            else:
                candidates_t = [0]
                if "multi_types" in data:
                    candidates_t.append(int(np.asarray(data["multi_types"]).max()) + 1)
                if "types" in data:
                    candidates_t.append(int(np.asarray(data["types"]).max()) + 1)
                n_types = max(candidates_t)
            comp_dim = int(data["multi_composition"].shape[1]) if "multi_composition" in data else None
            config = NicheOracleConfig(
                n_genes=int(data["expression"].shape[1]),
                n_labels=max(int(labels), 1),
                n_types=int(n_types),
                n_center_types=int(np.asarray(data["center_cell_type"]).max()) + 1,
                latent_dim=int(data["latent"].shape[1]),
                comp_dim=comp_dim,
                architecture="qsgf" if "multi_types" in data else "graph",
            )
        model = cls(config, device=device, guide=guide, decoder=decoder)
        model.data, model.vocabularies = data, vocabularies
        model._anndata_options = (
            {
                key: value
                for key, value in options.items()
                if key not in ("latent", "expression", "coordinates", "train_rows", "vocabularies", "include_expression")
            }
            if vocabularies
            else {}
        )
        return model

    def _inputs(self, data, *, include_expression=True):
        data = self.data if data is None else _path_input(data)
        if data is None:
            raise ValueError("supply data or instantiate NicheOracle.from_anndata")
        if _get(data, "obs") is not None:
            data, _ = _data_from_anndata(
                data,
                vocabularies=self.vocabularies,
                include_expression=include_expression,
                **getattr(self, "_anndata_options", {}),
            )
        elif not isinstance(data, Mapping):
            data = vars(data)
        ints = ("labels", "center_cell_type", "types", "multi_types", "candidates")
        masks = ("valid", "multi_valid", "is_control")
        floats = ("latent", "expression", "relative", "multi_relative", "multi_log_w", "multi_composition", "weights")
        tensor_data = dict(data)
        for fields, dtype in ((ints, torch.long), (masks, torch.bool), (floats, torch.float32)):
            for key in fields:
                if key in data and (include_expression or key != "expression"):
                    tensor_data[key] = torch.as_tensor(_dense(data[key]), dtype=dtype, device=self.device)
        return tensor_data

    def _selection(self, rows, size):
        if isinstance(rows, torch.Tensor):
            rows = _tensor_to_numpy(rows)
        result = torch.as_tensor(_rows(rows, size), dtype=torch.long, device=self.device)
        if result.ndim != 1 or ((result < 0) | (result >= size)).any():
            raise ValueError("row indices must be a 1D vector within the dataset")
        return result

    def _paired(self, data, rows):
        candidates, weights = data["candidates"][rows], data["weights"][rows]
        if candidates.ndim != 2 or candidates.shape != weights.shape:
            raise ValueError("candidates and weights must have matching (rows, controls) shapes")
        active = weights > 0
        sources = candidates[active]
        if not torch.isfinite(weights).all() or (weights < 0).any() or not active.any(1).all():
            raise ValueError("each target requires finite nonnegative weights and at least one matched control")
        if not torch.allclose(weights.sum(1), torch.ones_like(weights[:, 0]), rtol=1e-5, atol=1e-6):
            raise ValueError("fixed candidate weights must sum to one per target")
        if ((sources < 0) | (sources >= len(data["latent"]))).any():
            raise ValueError("positive weights must index a valid control row")
        controls = data.get("is_control")
        if controls is None and (data["labels"] == -1).any():
            controls = data["labels"] == -1
        if controls is None:
            controls = torch.ones(len(data["latent"]), dtype=torch.bool, device=self.device)
            for split in ("train_rows", "validation_rows", "test_rows"):
                if split in data:
                    controls[self._selection(data[split], len(controls))] = False
        if (controls is not None and not controls[sources].all()) or torch.isin(sources, rows).any():
            raise ValueError("target rows cannot serve as matched controls")
        return candidates, weights

    def _prepare(self, data, rows, donors=None, *, keep_center_type=True, center_dropout=0.0):
        if donors is not None:
            swap_keys = ("types", "relative", "valid", "multi_types", "multi_relative", "multi_valid", "multi_log_w", "multi_composition")
            context_data = {key: data[key][donors] for key in swap_keys if key in data}
            context_data["center_cell_type"] = data["center_cell_type"][rows if keep_center_type else donors]
            context_data["labels"] = data["labels"][rows]
            selection = torch.arange(len(rows), device=rows.device)
        else:
            context_data, selection = data, rows

        arch = self.config.architecture
        if arch == "none":
            return data["latent"].new_empty((len(rows), 0)), None
        if arch == "center":
            return self.flow.center_type(context_data["center_cell_type"][selection]), None
        if arch == "backbone":
            fields = (context_data[key][selection] for key in ("types", "relative", "valid", "labels"))
            return self.flow.spatial_context(*fields), None
        if arch in QSGF_VARIANTS:
            features = self.flow.prepare_multiscale(context_data, selection)
            if center_dropout > 0.0 and self.flow.training:
                drop_mask = torch.rand(len(selection), device=selection.device) < center_dropout
                if drop_mask.any():
                    unk = self.flow.center_type(torch.zeros(int(drop_mask.sum().item()), dtype=torch.long, device=selection.device))
                    center = features["center"].clone()
                    center[drop_mask] = unk
                    features = dict(features, center=center)
            return features["center"], features
        return self.flow.context(context_data, selection), None

    def _context(self, prepared, initial, subset=None, return_attention=False):
        legacy, features = prepared
        if subset is not None:
            legacy = legacy[subset]
            features = None if features is None else {key: value[subset] for key, value in features.items()}
        return legacy if features is None else self.flow.fuse_context(legacy, features, initial, return_attention)

    def fit(
        self,
        data=None,
        fm_epochs=50,
        joint_epochs=20,
        batch_size=256,
        lr_fm=1e-3,
        lr_joint=1e-4,
        lr_decoder=1e-5,
        seed=23,
        *,
        train_rows=None,
        validation_rows=None,
        decoder_epochs=0,
        center_dropout=0.0,
    ):
        """Two-stage training: conditional flow matching (FM50) -> joint endpoint + decoder refinement (Joint20)."""
        data = self._inputs(data)
        if batch_size < 1 or min(fm_epochs, joint_epochs, decoder_epochs) < 0:
            raise ValueError("batch size must be positive and epoch counts nonnegative")
        latent = data["latent"]
        rows = train_rows if train_rows is not None else data.get("train_rows")
        if rows is None:
            rows = (data["weights"].sum(1) > 0).nonzero().flatten()
        train = self._selection(rows, len(latent))
        validation = data.get("validation_rows", []) if validation_rows is None else validation_rows
        validation = self._selection(validation, len(latent))
        if not len(train) or torch.isin(train, validation).any():
            raise ValueError("training rows are required and must be disjoint from validation")
        if "test_rows" in data:
            test = self._selection(data["test_rows"], len(latent))
            if torch.isin(torch.cat([train, validation]), test).any():
                raise ValueError("training and validation must be disjoint from test rows")
        candidates, weights = self._paired(data, train)
        if self.config.architecture in QSGF_VARIANTS:
            composition = data["multi_composition"][train]
            valid = weights > 0
            controls, mass = latent[candidates[valid]], weights[valid][:, None]
            z_mean = (controls * mass).sum(0) / mass.sum()
            z_std = (((controls - z_mean).square() * mass).sum(0) / mass.sum()).sqrt().clamp_min(0.01)
            self.flow.composition_mean.copy_(composition.mean(0))
            self.flow.composition_std.copy_(composition.std(0, correction=int(len(train) > 1)).clamp_min(0.01))
            self.flow.zmean.copy_(z_mean)
            self.flow.zstd.copy_(z_std)
        expression = data.get("expression")
        if (decoder_epochs or joint_epochs or len(validation)) and expression is None:
            raise ValueError("log-expression is required for decoder fit, joint fit, and validation")
        if decoder_epochs:
            self.decoder = fit_log_decoder(
                latent,
                expression,
                train_rows=_tensor_to_numpy(train),
                validation_rows=_tensor_to_numpy(validation) if len(validation) else None,
                epochs=decoder_epochs,
                batch_size=batch_size,
                seed=seed,
                device=self.device,
                decoder=self.decoder,
            )
        rng = np.random.default_rng(seed)
        generator = torch.Generator(device=self.device).manual_seed(seed)
        fork_devices = (
            [self.device.index if self.device.index is not None else torch.cuda.current_device()]
            if self.device.type == "cuda"
            else []
        )
        with torch.random.fork_rng(devices=fork_devices):
            torch.random.default_generator.manual_seed(seed)
            if fork_devices:
                torch.cuda.default_generators[fork_devices[0]].manual_seed(seed)
            for stage, epochs, lr in (("fm", fm_epochs, lr_fm), ("joint", joint_epochs, lr_joint)):
                if epochs == 0:
                    continue
                joint = stage == "joint"
                parameters = [dict(params=self.flow.parameters(), lr=lr)]
                if joint:
                    parameters.append(dict(params=self.decoder.parameters(), lr=lr_decoder))
                optimizer = torch.optim.AdamW(parameters, weight_decay=1e-6)
                best, best_states = float("inf"), None
                for epoch in range(epochs):
                    self.flow.train()
                    self.decoder.train(joint)
                    total = 0.0
                    order = rng.permutation(len(train))
                    for start in range(0, len(order), batch_size):
                        batch = torch.as_tensor(order[start:start + batch_size], device=self.device)
                        targets = train[batch]
                        rank = torch.multinomial(weights[batch], 1, generator=generator)
                        sources = candidates[batch].gather(1, rank).flatten()
                        initial, target = latent[sources], latent[targets]
                        labels = data["labels"][targets]
                        time = torch.rand(len(targets), device=self.device, generator=generator)
                        interpolated = (1.0 - time[:, None]) * initial + time[:, None] * target
                        context = self._context(self._prepare(data, targets, center_dropout=center_dropout), initial)
                        loss = (self.flow(interpolated, time, labels, context) - (target - initial)).square().mean()
                        if joint:
                            self.flow.eval()
                            endpoint_context = self._context(self._prepare(data, targets, center_dropout=0.0), initial)
                            endpoint = heun_integrate(self.flow, initial, labels, endpoint_context, self.config.ode_steps)
                            self.flow.train()
                            endpoint_loss = (self.decoder(endpoint) - expression[targets]).square().mean()
                            reconstruction = (
                                (self.decoder(initial) - expression[sources]).square().mean()
                                + (self.decoder(target) - expression[targets]).square().mean()
                            ) / 2.0
                            loss = loss + endpoint_loss + 0.1 * reconstruction
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(
                            [param for group in optimizer.param_groups for param in group["params"]],
                            10.0,
                            error_if_nonfinite=True,
                        )
                        optimizer.step()
                        total += float(loss.detach()) * len(targets)
                    record = dict(stage=stage, epoch=epoch + 1, loss=total / len(train))
                    if len(validation):
                        predicted = self._predict(data, validation, batch_size=batch_size)
                        score = float(
                            (torch.as_tensor(predicted, device=self.device, dtype=expression.dtype) - expression[validation])
                            .square()
                            .mean()
                            .item()
                        )
                        record["validation_mse"] = score
                        if score < best:
                            best = score
                            best_states = deepcopy(self.flow.state_dict()), deepcopy(self.decoder.state_dict())
                    self.history.append(record)
                if best_states is not None:
                    self.flow.load_state_dict(best_states[0])
                    self.decoder.load_state_dict(best_states[1])
        self.data = data
        self.flow.eval()
        self.decoder.eval()
        return self

    @torch.no_grad()
    def _predict(self, data, rows, donors=None, batch_size=256, *, keep_center_type=True):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.flow.eval()
        self.decoder.eval()
        result = np.empty((len(rows), self.config.n_genes), dtype=np.float32)
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            neighborhood_rows = None if donors is None else donors[start:start + batch_size]
            candidates, weights = self._paired(data, batch)
            prepared = self._prepare(data, batch, neighborhood_rows, keep_center_type=keep_center_type)
            prediction = data["latent"].new_zeros((len(batch), self.config.n_genes))
            for rank in range(candidates.shape[1]):
                selected = weights[:, rank] > 0
                if selected.any():
                    initial = data["latent"][candidates[selected, rank]]
                    context = self._context(prepared, initial, selected)
                    endpoint = heun_integrate(self.flow, initial, data["labels"][batch[selected]], context, self.config.ode_steps)
                    prediction[selected] += self.decoder(endpoint) * weights[selected, rank, None]
            result[start:start + len(batch)] = _tensor_to_numpy(prediction)
        return result

    def predict(self, data=None, rows=None, batch_size=256):
        """Integrate and decode each matched control pair, then aggregate by pairing weights."""
        data = self._inputs(data, include_expression=False)
        if rows is None:
            test = data.get("test_rows")
            rows = test if test is not None and len(test) else (data["weights"].sum(1) > 0).nonzero().flatten()
        return self._predict(data, self._selection(rows, len(data["latent"])), batch_size=batch_size)

    def predict_niche_swap(self, data=None, rows=None, donor_rows=None, batch_size=256, *, keep_center_type=True):
        """Keep target guides, control pairs, and focal identity fixed while swapping neighborhood context."""
        data = self._inputs(data, include_expression=False)
        if rows is None or donor_rows is None:
            raise ValueError("supply aligned target rows and donor rows")
        rows, donors = (self._selection(selection, len(data["latent"])) for selection in (rows, donor_rows))
        if len(rows) != len(donors):
            raise ValueError("supply exactly one donor row per target row")
        return self._predict(data, rows, donors=donors, batch_size=batch_size, keep_center_type=keep_center_type)

    @torch.no_grad()
    def get_spatial_attention(self, data=None, rows=None, batch_size=256):
        """Return pair-weighted window attention, composite effective attention α̃, scale weights β, and gate γ."""
        if self.config.architecture not in QSGF_VARIANTS or batch_size < 1:
            raise ValueError("attention requires a QSGF flow and positive batch size")
        self.flow.eval()
        data = self._inputs(data, include_expression=False)
        if rows is None:
            rows = (data["weights"].sum(1) > 0).nonzero().flatten()
        rows = self._selection(rows, len(data["latent"]))
        n_slots = int(data["multi_types"].shape[1]) if "multi_types" in data else 64
        n_windows = 1 if self.flow.spec["readout"] == "single" else 3
        shapes = dict(
            attention_weights=(n_windows, 4, n_slots),
            effective_attention=(n_slots,),
            scale_weights=(n_windows,),
            fusion_gate=(1,),
        )
        result = {key: np.zeros((len(rows), *shape), dtype=np.float32) for key, shape in shapes.items()}
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            candidates, weights = self._paired(data, batch)
            prepared = self._prepare(data, batch)
            totals = {key: weights.new_zeros((len(batch), *shape)) for key, shape in shapes.items()}
            for rank in range(candidates.shape[1]):
                selected = weights[:, rank] > 0
                if selected.any():
                    initial = data["latent"][candidates[selected, rank]]
                    _, attention = self._context(prepared, initial, selected, return_attention=True)
                    for key, values in attention.items():
                        mass = weights[selected, rank].reshape(-1, *([1] * (values.ndim - 1)))
                        totals[key][selected] += values * mass
            for key, values in totals.items():
                result[key][start:start + len(batch)] = _tensor_to_numpy(values)
        return dict(result, alpha_eff=result["effective_attention"], beta=result["scale_weights"], gamma=result["fusion_gate"])

    def save(self, path, overwrite=True):
        """Save config, model weights, decoder weights, and vocabularies to a PyTorch checkpoint."""
        path = Path(path)
        if path.is_dir():
            path = path / "nicheoracle.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb" if overwrite else "xb") as stream:
            torch.save(
                dict(
                    config=asdict(self.config),
                    model=self.flow.state_dict(),
                    decoder=self.decoder.state_dict(),
                    vocabularies=self.vocabularies,
                    anndata_options=getattr(self, "_anndata_options", {}),
                ),
                stream,
            )
        return path

    @classmethod
    def load(cls, path, map_location="cpu"):
        """Restore a saved NicheOracle checkpoint."""
        path = Path(path)
        if path.is_dir():
            path = path / "nicheoracle.pt"
        saved = torch.load(path, map_location=map_location, weights_only=True)
        model = cls(NicheOracleConfig(**saved["config"]), device=map_location, guide=_guide_from_state(saved["model"]))
        if "multi_status.weight" in saved["model"]:
            model.flow.multi_status = nn.Embedding(3, 128, padding_idx=0, device=model.device)
        model.flow.load_state_dict(saved["model"])
        model.decoder.load_state_dict(saved["decoder"])
        model.vocabularies = saved.get("vocabularies")
        model._anndata_options = saved.get("anndata_options", {})
        model.flow.eval()
        model.decoder.eval()
        return model

    @classmethod
    def load_paper_checkpoint(
        cls,
        checkpoint_path,
        n_genes=None,
        n_labels=None,
        n_types=None,
        n_center_types=None,
        decoder_path=None,
        *,
        slice_id=None,
        arm=None,
        architecture=None,
        map_location="cpu",
    ):
        """Load a trusted NicheOracle / CleanM_Raw paper checkpoint (single or multi-slice)."""
        saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if "flows" in saved:
            flows = saved["flows"]
            if slice_id is None:
                if len(flows) != 1:
                    raise ValueError(f"select slice_id from {list(flows)}")
                slice_id = next(iter(flows))
            state = flows[slice_id]
        else:
            state = saved.get("model", saved)

        if decoder_path is not None:
            decoder = torch.load(decoder_path, map_location="cpu", weights_only=False)
            decoder = decoder.get("state_dict", decoder.get("decoder", decoder.get("log", decoder.get("log_state_dict", decoder))))
        else:
            decoder = saved.get("decoder", saved.get("log"))
        if decoder is None:
            raise ValueError("checkpoint lacks a log decoder; supply decoder_path")
        if "net.0.weight" in decoder:
            decoder = {key.removeprefix("net."): value for key, value in decoder.items()}

        state = _normalize_guide_state(state)
        guide = _guide_from_state(state)
        comp_dim = int(state["composition_mean"].shape[0]) if "composition_mean" in state else None
        if architecture is None:
            if "composition_mean" in state:
                if "scale_gate.weight" not in state:
                    architecture = "single_scale"
                elif "spatial_proj.0.weight" in state or "fusion_gate.weight" not in state:
                    architecture = "no_gate"
                elif "weight_embed.weight" not in state and "pooled_norm.weight" not in state:
                    architecture = "no_spatial"
                else:
                    architecture = "qsgf"
            elif "layers.0.qkv.weight" in state:
                architecture = "graph"
            elif "spatial.type_embedding.weight" in state:
                architecture = "backbone"
            else:
                architecture = "center" if "center_type.weight" in state else "none"

        if n_labels is None:
            if isinstance(guide, ESMGuide):
                n_labels = len(guide.features)
            else:
                n_labels = state["guide_embedding.features" if guide is not None else "guide_embedding.weight"].shape[0]
        inferred_types = state["spatial.type_embedding.weight"].shape[0] if "spatial.type_embedding.weight" in state else 1
        inferred_centers = state["center_type.weight"].shape[0] if "center_type.weight" in state else 1
        if arm is None:
            historical_arm = saved.get("config", {}).get("arm")
            arm = historical_arm if historical_arm in ("G00", "G01", "G10", "G11") else "G11"

        config = NicheOracleConfig(
            n_genes=decoder["4.weight"].shape[0] if n_genes is None else n_genes,
            n_labels=int(n_labels),
            n_types=int(inferred_types if n_types is None else n_types),
            n_center_types=int(inferred_centers if n_center_types is None else n_center_types),
            latent_dim=int(state["state.0.weight"].shape[1]),
            comp_dim=comp_dim,
            architecture=architecture,
            arm=arm,
        )
        model = cls(config, device=map_location, guide=guide)
        if "multi_status.weight" in state:
            model.flow.multi_status = nn.Embedding(3, 128, padding_idx=0, device=model.device)
        model.flow.load_state_dict(state)
        model.decoder.load_state_dict(decoder)
        model.flow.eval()
        model.decoder.eval()
        return model
