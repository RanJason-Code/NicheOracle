<p align="center">
  <img src="./assets/nicheoracle_logo.png" alt="NicheOracle Logo" width="420" />
</p>

<h3 align="center">
  NicheOracle predicts niche-dependent responses to genetic perturbations through multiscale spatial modelling
</h3>

<p align="center">
  <a href="#installation"><img src="https://img.shields.io/badge/python-%3E%3D3.10-blue.svg" alt="Python >=3.10" /></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License: MIT" /></a>
  <a href="https://doi.org/10.5281/zenodo.25750300"><img src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25750300-blue.svg" alt="Zenodo DOI" /></a>
  <a href="https://huggingface.co/RanJason/NicheOracle"><img src="https://img.shields.io/badge/Hugging%20Face-Checkpoints-yellow.svg" alt="Hugging Face Checkpoints" /></a>
  <a href="./tutorials/"><img src="https://img.shields.io/badge/Tutorials-01%E2%80%9304-orange.svg" alt="Tutorials" /></a>
</p>

**NicheOracle** is a spatial-context-informed conditional flow-matching framework for predicting single-cell and spot-level transcriptional responses to genetic perturbations in intact tissues. It couples a frozen 64-dimensional negative-binomial scVI representation with an **expression-free Queried Spatial Graph–Field (QSGF)** encoder—integrating a physically guarded three-scale (`30 / 90 / 240 µm`) $\sqrt{N}$-stratified geometric graph with Horvitz–Thompson inverse-probability weighting and an uncapped continuous $3T+3$ exponential-decay exposure field—followed by a 20-step Heun ODE conditional latent flow model (`~1.13M` parameters per flow). Because QSGF never accesses neighbor gene expression or histology images, NicheOracle guarantees zero information leakage at inference and directly supports prospective perturbation prediction, virtual niche swapping, and *in silico* cell insertion/deletion.

<p align="center">
  <img src="./assets/figure1_overview.png" alt="NicheOracle Overview (Figure 1)" width="96%" />
</p>

## Key Highlights

- **Expression-Free Multiscale Spatial Modelling (QSGF)**: Couples a single shared 65-node geometric graph attention layer (physically guarded radii $R_s = \max(c_s \rho_{16}, [30, 90, 240]\,\mu\text{m})$, rotation-invariant $\sqrt{N}$ stratified sampling, dual-entry Horvitz–Thompson unbiased weights) with an uncapped continuous $3T+3$ exponential-decay exposure field and identity-anchored zero-initialized scalar-gated residual fusion ([`docs/ARCHITECTURE_QSGF.md`](./docs/ARCHITECTURE_QSGF.md)).
- **State × Perturbation Dynamic Receptive Field**: Shared query $Q_{ij}$ conditioned on matched control latent state, target perturbation (with Gene Ontology priors for unseen targets), and focal identity dynamically reweights three nested spatial scales ($\beta_{ij}$) and neighbor attention ($\tilde{\alpha}_{ijk}$).
- **Consistent #1 Across 9/9 Benchmark Scenarios**: Across four spatial perturbation platforms (`M`, `SubQ`, `PM`, `SP`) and 15 gene, pathway (weighted preranked Reactome GSEA NES), and spatial concordance metrics:
  - **Basic Benchmark (Fig. 2)**: **$R_m = 1.337$** (#1/7, winning **58/60** dataset-by-metric comparisons vs. BioLORD `2.720`, PerturbNet `3.676`, scGen `3.761`, CONCERT `4.853`, scDFM `5.605`, GEARS `5.899`).
  - **Out-of-Distribution Generalization (Fig. 3, strictly test-excluded scVI)**: **Unseen targets** ($R_m = 1.184$, #1/4, **45/45** wins across 37 targets), **Unseen cell types** ($R_m = 1.697$, #1/7 across 5 folds), and **Unseen niches** ($R_m = 1.847$, #1/7 across 5 sections).
- **Fast Counterfactual Tissue Screening**: ~1.13M parameters per flow; screens >52,000 tissue positions × 5,000 genes on a single GPU in under 1 minute.

## Installation

Requires **Python `>=3.10`** and **PyTorch `>=2.1`** (for GPU acceleration, install the CUDA/ROCm PyTorch build from [pytorch.org](https://pytorch.org/get-started/locally/) first).

```bash
git clone https://github.com/RanJason-Code/NicheOracle.git
cd NicheOracle

# Core editable install
pip install -e .

# Optional extras
pip install -e ".[anndata]"   # AnnData, Scanpy, PyArrow
pip install -e ".[scvi]"      # scvi-tools, Lightning (for scVI pretraining)
pip install -e ".[all]"       # Full development + single-cell environment
# Or install all pinned scientific & notebook dependencies:
pip install -r env_requirements.txt && pip install -e .
```

Optional C++11 multi-threaded acceleration for large-scale position-level GSEA (`PrerankedGSEA` falls back to pure NumPy automatically):

```bash
bash benchmark_evaluation/build_native.sh
```

## Quick Start

### Python API

```python
import numpy as np
from nicheoracle import NicheOracle

# `adata`: AnnData (or .h5ad path) with log1p expression in X, 64-d scVI latents in
# obsm["X_scVI"], 2D physical coordinates (µm) in obsm["spatial"], and obs columns for
# perturbation / cell_type / slice / niche / split.
model = NicheOracle.from_anndata(
    adata,
    latent_key="X_scVI",
    spatial_key="spatial",
    perturbation_col="perturbation",
    cell_type_col="cell_type",
    control_label="NTC",
    floor_um=(30.0, 90.0, 240.0),
    device="cuda",  # or "cpu"
)

# Two-stage training: conditional flow matching (FM50) -> joint endpoint + decoder refinement (Joint20)
model.fit(fm_epochs=50, joint_epochs=20, batch_size=256, seed=23)

# Expression-free counterfactual prediction, virtual niche swap, and QSGF interpretability
test_rows = model.data["test_rows"]
pred = model.predict(rows=test_rows)
swapped = model.predict_niche_swap(rows=test_rows, donor_rows=np.roll(test_rows, 1))
attn = model.get_spatial_attention(rows=test_rows)  # keys: alpha_eff, attention_weights, beta, gamma

model.save("runs/nicheoracle.pt")
restored = NicheOracle.load("runs/nicheoracle.pt", map_location="cpu")
```

### Command-Line Interface

```bash
nicheoracle info
nicheoracle pair     --targets targets.tsv --controls controls.tsv --output paired.npz
nicheoracle pretrain --input counts.h5ad --output scvi_out/ --epochs 100
nicheoracle train    --input prepared.npz --output model.pt --architecture qsgf --fm-epochs 50 --joint-epochs 20 --device cuda
nicheoracle predict  --model model.pt --input prepared.npz --output pred.npy --device cuda
nicheoracle evaluate --input eval.npz --pathways pathways.json --output scores.json
```

See [`docs/TRAINING_GUIDE.md`](./docs/TRAINING_GUIDE.md) for full training workflows, strict test-excluded OOD scVI pretraining, and built-in QSGF ablation flags (`--architecture {qsgf,no_spatial,no_graph,no_field,single_scale,no_gate}`).

### Official End-to-End Pipeline (`pipeline/`)

For standalone, end-to-end training (`FM50` → `Joint20`), zero-leakage NaN-verified inference, and official 15-metric benchmark evaluation on the released **SubQ Full-Pool Basic** dataset (`subQ-1..5`), see [`pipeline/README.md`](./pipeline/README.md):

```bash
cd pipeline
# Download data/tutorial_data.tar.gz and checkpoints from Hugging Face (RanJason/NicheOracle), then:
python3 01_build_spatial_cache.py
python3 03_infer.py --skip-val-check   # expression-free zero-leakage inference
# Or full verification / training once NICHEORACLE_EXPR_ROOT is set:
bash run_all.sh --official
```

## Tutorials

Four executed notebooks are included in [`tutorials/`](./tutorials/README.md):

- [`01_quickstart_nicheoracle.ipynb`](./tutorials/01_quickstart_nicheoracle.ipynb) — Synthetic spatial tissue walkthrough covering QSGF geometry, two-stage training, zero-leakage checks, niche swapping, and attention visualization.
- [`02_benchmark_and_ood_reproduction.ipynb`](./tutorials/02_benchmark_and_ood_reproduction.ipynb) — Cross-platform Basic (Fig. 2) and out-of-distribution generalization (Fig. 3) benchmarks with live SubQ checkpoint verification.
- [`03_virtual_niche_swap_and_screening.ipynb`](./tutorials/03_virtual_niche_swap_and_screening.ipynb) — Bidirectional *Icam1* virtual niche swap, targeted *in silico* T-cell ablation, and whole-section screening on `M001` (Fig. 4).
- [`04_qsgf_interpretability_and_attention.ipynb`](./tutorials/04_qsgf_interpretability_and_attention.ipynb) — Multiscale QSGF ablation, progressive ring restoration, dual-branch attribution, perturbation-specific attention reallocation, and distance-resolved virtual T-cell insertion on `M001` (Fig. 6).

## Datasets, Checkpoints & Offline Verification

- **Counterfactual Paired Datasets (Zenodo)**: [doi:10.5281/zenodo.25750300](https://doi.org/10.5281/zenodo.25750300) (`M`, `SubQ`, `PM`, and `SP` standardized Basic paired cohorts)
- **Pretrained Checkpoints & Tutorial Data (Hugging Face)**: [RanJason/NicheOracle](https://huggingface.co/RanJason/NicheOracle) (13 self-contained main checkpoints and `data/tutorial_data.tar.gz`)
- **Setup & Unpacking Guide**: [`docs/ZENODO_DATA_GUIDE.md`](./docs/ZENODO_DATA_GUIDE.md)

| Dataset | Biological System & Assay | Scale | Public Raw Accession |
| --- | --- | --- | --- |
| **M** | Mouse MC38 lung metastasis (SPAC-seq, Visium HD 8 µm) | 3 sections · 5,000 genes | [GSA CRA023189](https://ngdc.cncb.ac.cn/gsa/browse/CRA023189) |
| **SubQ** | Mouse subcutaneous tumor (SPAC-seq, Visium HD 16 µm) | 5 sections · 5,000 genes | [GSA CRA023189](https://ngdc.cncb.ac.cn/gsa/browse/CRA023189) |
| **PM** | Mouse KP lung adenocarcinoma (Perturb-map, Visium) | 4 samples · 1,053 genes | [GEO GSE193460](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE193460) · [Figshare 29198468](https://figshare.com/articles/dataset/Datasets_-_Perturb-Map/29198468) |
| **SP** | Mouse brain hippocampus (Spatial Perturb-seq, Stereo-seq) | Chip2 · 5,000 genes | [GEO GSE274447](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE274447) |

Configure paths via [`configs/paths.sh`](./configs/paths.sh) and run offline verification & unit tests:

```bash
export NICHEORACLE_DATA_DIR="/path/to/nicheoracle_data"
source configs/paths.sh

python3 reproduction/nicheoracle_paths.py        # check dataset & directory wiring
python3 reproduction/verify_reported_tables.py   # verify frozen manuscript tables offline
pytest -q                                        # run unit & integration test suite
```

## Repository Layout

| Path | Contents |
| --- | --- |
| [`src/nicheoracle/`](./src/nicheoracle/) | Core Python package (`api`, `cli`, `model/qsgf`, `geometry/qsgf`, `pairing`, `pretrain`, `eval`) |
| [`pipeline/`](./pipeline/) | Official standalone training, validation, zero-leakage inference & 15-metric evaluation pipeline ([`pipeline/README.md`](./pipeline/README.md)) |
| [`configs/`](./configs/) | Dataset YAML configs (`m_spacseq`, `subq_spacseq`, `pm_perturbmap`, `sp_stereoseq`) and [`paths.sh`](./configs/paths.sh) |
| [`experiments/`](./experiments/) | Modular training & manuscript analysis scripts `01`–`07` ([`experiments/README.md`](./experiments/README.md)) |
| [`benchmark_evaluation/`](./benchmark_evaluation/) | 15-metric spatial evaluator, group-first rank aggregator, and optional C++ GSEA engine |
| [`reproduction/`](./reproduction/) | Stage-based reproduction runners (`01`–`04`), frozen manuscript tables, and offline verifier |
| [`tutorials/`](./tutorials/) | Four executed Jupyter notebooks (`01`–`04`) covering quickstart, Basic/OOD benchmarks, Fig. 4 case study, and Fig. 6 QSGF interpretability ([`tutorials/README.md`](./tutorials/README.md)) |
| [`datasets/`](./datasets/) & [`docs/`](./docs/) | [Dataset schema](./datasets/README.md), [QSGF architecture](./docs/ARCHITECTURE_QSGF.md), [training guide](./docs/TRAINING_GUIDE.md) |
| [`tests/`](./tests/) | Comprehensive `pytest` suite covering QSGF geometry, model, ablations, zero-leakage API, and metrics |

## License & Citation

NicheOracle is released under the [MIT License](./LICENSE).

```bibtex
@article{nicheoracle2026,
  title   = {NicheOracle predicts niche-dependent responses to genetic perturbations through multiscale spatial modelling},
  year    = {2026},
  url     = {https://github.com/RanJason-Code/NicheOracle}
}
```
