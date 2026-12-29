# NicheOracle Training Guide

## 1. End-to-End Training from `AnnData` (Custom Spatial Perturbation Dataset)

```python
import anndata as ad
from nicheoracle import NicheOracle, GOGuide

adata = ad.read_h5ad("my_spatial_perturb.h5ad")
# Required fields:
#   adata.X                 : normalized log1p expression (N x G)
#   adata.obsm["X_scVI"]    : 64-d NB scVI posterior means (N x 64)
#   adata.obsm["spatial"]   : 2D physical coordinates in micrometres (N x 2)
#   adata.obs["perturbation"], adata.obs["cell_type"], adata.obs["slice"], adata.obs["niche"], adata.obs["split"]

model = NicheOracle.from_anndata(
    adata,
    latent_key="X_scVI",
    spatial_key="spatial",
    perturbation_col="perturbation",
    cell_type_col="cell_type",
    slice_col="slice",
    niche_col="niche",
    split_col="split",
    control_label="NTC",
    floor_um=(30.0, 90.0, 240.0),  # QSGF biophysical lower bounds
    device="cuda",
)

# Stage 0 (optional): fit LogDecoder if starting from a freshly trained scVI encoder
# Stage 1: Flow matching (FM50, lr=1e-3)
# Stage 2: Joint endpoint ODE + decoder refinement (Joint20, lr=1e-4, decoder lr=1e-5)
model.fit(
    decoder_epochs=50,
    fm_epochs=50,
    joint_epochs=20,
    batch_size=256,
    seed=23,
)

model.save("runs/my_dataset/nicheoracle.pt")
```

## 2. Out-of-Distribution (OOD) Training Best Practices

1. **Strict Test-Excluded scVI Pretraining**: Pass explicit `train_rows` and `validation_rows` (excluding all held-out test targets, cell types, or niches) to `nicheoracle.pretrain.pretrain_scvi(...)` and `fit_log_decoder(...)`.
2. **Unseen Target Generalization**: Attach a `GOGuide(go_features_256, seen=train_labels)` (or `ExternalGuide(go_features_234, seen=train_labels)` for Perturb-Map) when constructing `NicheOracle`. The ID residual is automatically masked to `0` for unseen targets.
3. **Unseen Cell-Type Generalization**: Set `center_dropout=0.1` in `model.fit(...)` so the model learns to rely on spatial context and intrinsic latent state when focal cell-type embeddings are unseen.
4. **Zero-Leakage Verification**: Both `experiments/_train.py` and `tests/test_api_end_to_end.py` verify that setting held-out test rows' `latent` and `expression` to `NaN` leaves predictions bit-identical.

## 3. Running Component Ablations

All Figure 6 ablations are built directly into `NicheOracleConfig(architecture=...)` and the `nicheoracle train --architecture ...` CLI:

| `--architecture` | Manuscript Name | Description |
| --- | --- | --- |
| `qsgf` | **NicheOracle** | Full QSGF (graph + 3T+3 field + 3-scale gate + HT weights + gated fusion) |
| `no_spatial` | `w/o spatial` | Zeros both graph readout and exposure field (`QueryOnly`) |
| `no_graph` | `w/o graph` | Retains continuous 3T+3 exposure field only (`MOnly`) |
| `no_field` | `w/o field` | Retains 64-slot geometric graph readout only (`HOnly`) |
| `single_scale` | `Single-scale` | Single $\le R_3$ attention window without 3-scale gate |
| `no_gate` | `w/o gate` | Un-gated residual fusion ($\gamma \equiv 1$) |
| `static_niche` | `StaticNiche` | Removes perturbation FiLM modulation and perturbation query |
| `no_state_query` | `NoStateQuery` | Removes initial control latent $\tilde{z}_0$ from query $Q_{ij}$ |
