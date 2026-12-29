# Datasets & Prepared Input Schema

NicheOracle is evaluated across **four public spatial genetic perturbation datasets** spanning three distinct spatial transcriptomics platforms (Visium HD 8 µm / 16 µm, Visium spot, and Stereo-seq cellbin).

## 1. Public Raw Data Accessions

| Dataset | Biological System & Assay | Resolution & Scale | Public Accession |
| --- | --- | --- | --- |
| **M** | Mouse MC38 lung metastasis (SPAC-seq, Visium HD) | 8 µm · 3 sections (`M001`–`M003`) · 5,000 genes · 8 cell types | [SPAC-seq Portal](https://spac.pku-genomics.org/#/download) · [GSA CRA023189](https://ngdc.cncb.ac.cn/gsa/browse/CRA023189) |
| **SubQ** | Mouse subcutaneous tumor (SPAC-seq, Visium HD) | 16 µm · 5 sections (`subQ-1`–`subQ-5`) · 5,000 genes · 15 cell types | [SPAC-seq Portal](https://spac.pku-genomics.org/#/download) · [GSA CRA023189](https://ngdc.cncb.ac.cn/gsa/browse/CRA023189) |
| **PM** | Mouse KP lung adenocarcinoma (Perturb-map, Visium) | 55 µm spot · 4 samples (2 eval sections) · 1,053 genes · 2 types (`normal`, `tumor`) | [GEO GSE193460](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE193460) · [Figshare 29198468](https://figshare.com/articles/dataset/Datasets_-_Perturb-Map/29198468) |
| **SP** | Mouse brain hippocampus (Spatial Perturb-seq, Stereo-seq) | Cellbin · `Chip2` (`GSM9659883`) · 5,000 genes | [GEO GSE274447](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE274447) |

## 2. Standard Prepared Training Archive (`prepared.npz` / `.h5ad`)

You can train NicheOracle either directly from an `AnnData` (`.h5ad`) object via `NicheOracle.from_anndata(...)` or from a precomputed `prepared.npz` archive with the following keys:

| Key | Shape & Dtype | Description |
| --- | --- | --- |
| `latent` | `(N, 64)` `float32` | Frozen 64-d NB scVI posterior means (joint target + NTC control rows) |
| `expression` | `(N, G)` `float32` | Normalized `log1p` gene expression (never accessed at inference time) |
| `labels` | `(N,)` `int64` | Perturbation target IDs (`0..P-1` for perturbed rows, `-1` for NTC controls) |
| `center_cell_type` | `(N,)` `int64` | Focal cell/spot type IDs (`0..T-1`) |
| `candidates` | `(N, K)` `int64` | Top-$K$ (`K=10`) matched NTC row indices (`-1` for unused slots) |
| `weights` | `(N, K)` `float32` | Softmax counterfactual pairing weights summing to 1 per target row |
| `multi_types` | `(N, 64)` `int64` | QSGF stratified neighbor cell types across `(16, 16, 32)` disjoint-ring slots |
| `multi_relative` | `(N, 64, 3)` `float32` | Normalized `(Δx, Δy, d) / (R_3 / 4)` mapping `[0, R_3] → [0, 4]` |
| `multi_valid` | `(N, 64)` `bool` | Valid neighbor slot mask |
| `multi_log_w` | `(N, 64)` `float32` | Horvitz–Thompson log representation weights `log(N_{s,c} / n_{s,c})` |
| `multi_composition` | `(N, 3T+3)` `float32` | Uncapped continuous 3-scale exponential-decay exposure field |
| `train_rows`, `validation_rows`, `test_rows` | `1D int64` | Strictly disjoint target row indices |
| `go_features` | `(P, D_go)` `float32` | Optional gene functional prior matrix (256-d GO or 234-d UniProt GO) |

## 3. Environment Setup

```bash
export NICHEORACLE_DATA_DIR="/path/to/nicheoracle_data"
source configs/paths.sh
python3 reproduction/nicheoracle_paths.py
```
