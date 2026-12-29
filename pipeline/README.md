# NicheOracle — Official Training, Validation, Inference & Evaluation Pipeline

Clean, modular, zero-hardcoded-path official codebase for **NicheOracle** (Queried Spatial Graph-Field, **QSGF**), configured out of the box on the **SubQ Full-Pool Basic** spatial CRISPR perturbation benchmark (`subQ-1..5`, Visium HD 16 µm, `79,131` perturbed bins, `1,159` merged NTC controls, `5,000` genes, `15` neighbor cell types, `7,220` primary test bins; **Figure 2 & Table 1** of the manuscript).

## Pipeline Stages

1. **`01_build_spatial_cache.py` (Modules M1 & M4)**: Builds the expression-free three-annulus (`[30, 90, 240] µm`) $\sqrt{N}$-stratified geometric graph, Horvitz–Thompson inverse-probability weights, and continuous `3T+3` exponential-decay exposure field strictly from physical coordinates and neighbor cell-type labels.
2. **`02_train_and_validate.py` (Modules M2–M5 & Two-Stage Flow Matching)**: Runs Stage-1 Conditional Flow Matching (`FM50`, `lr=1e-3`, `batch=256`) per slice followed by Stage-2 Joint Endpoint ODE + shared `LogDecoder` refinement (`Joint20`, `flow_lr=1e-4`, `decoder_lr=1e-5`, $\lambda_{\text{rec}}=0.1$), monitored by `role × target` equal-weighted validation MSE.
3. **`03_infer.py` (Zero-Leakage Inference & Interpretability)**: Enforces a mandatory **NaN poison test** (`latent[test] = NaN`, `expression = None`) before exporting held-out test predictions (`NicheOracle__<slice>.npz`) and QSGF scale/gate weights ($\beta, \gamma$).
4. **`04_evaluate.py` (Official 15-Metric Benchmark)**: Evaluates all 6 gene-level metrics, 5 Reactome GSEA NES pathway metrics (`seed=20261113`, 1,000 permutations), 2 spatial gene metrics (`L4A`/`L4B`), and 2 per-position spatial pathway metrics (`path_L4A`/`path_L4B`), comparing directly against the frozen manuscript reference table.

## Directory Layout

```text
NicheOracle_Pipeline/
├── config.yaml                    # Model, QSGF, training & evaluation configuration
├── run_all.sh                     # One-command runner (--official, --smoke, or full)
├── 01_build_spatial_cache.py      # Step 1: Expression-free QSGF spatial cache builder
├── 02_train_and_validate.py       # Step 2: Stage-1 FM50 + Stage-2 Joint20 training & validation
├── 03_infer.py                    # Step 3: Zero-leakage test inference & QSGF weight export
├── 04_evaluate.py                 # Step 4: Official 15-metric benchmark evaluation
├── src/
│   ├── geometry.py                # QSGF Modules M1 & M4 (radii, sqrt(N) sampling, HT weights, exposure field)
│   ├── model.py                   # QSGF Modules M2–M5 + GOGuide + NicheOracleDecoder + Heun ODE
│   ├── dataset.py                 # Counterfactual paired dataset loader & train-only Z-score stats
│   └── metrics.py                 # Official 15-metric evaluator (native C++/GPU GSEA + pure-NumPy fallback)
├── data/                          # Paired splits, GO priors, scVI latents/decoder, annotations & eval contract
├── checkpoints/                   # Official verified checkpoint (zero legacy status keys)
├── native/                        # Optional C++/GPU GSEA acceleration libraries
└── outputs/                       # Generated caches, checkpoints, predictions & evaluation tables
```

## Quick Start

### 1. Expression Matrix Preparation (`NICHEORACLE_EXPR_ROOT`)

- **Expression-free stages (work out of the box with `data/` + `checkpoints/` alone)**:
  - `01_build_spatial_cache.py` (QSGF spatial graph & exposure field construction)
  - `03_infer.py --skip-val-check` (zero-leakage held-out prediction & $\beta/\gamma$ weight export)
  - All tutorial notebooks (`tutorials/01`–`04`)
- **Stages requiring per-slice `expression.npy`** (`02_train_and_validate.py` Stage-2 Joint training, validation MSE verification in `03_infer.py`, and `04_evaluate.py`):
  - Provide a directory `<NICHEORACLE_EXPR_ROOT>` containing `subQ-{1..5}/expression.npy` (`float32`, shape `(len(spots), 5000)`).
  - Each matrix stores `log1p(CP10K)` normalized expression built from the public SPAC-seq SubQ raw counts (SPAC-seq portal / GSA `CRA023189`), with rows ordered exactly by `data/vae/<slice>/spots.npy` (perturbed bins followed by merged NTC controls) and columns ordered exactly by `data/vae/shared_representation/genes.npy` (`5,000` genes).
  - Point to this directory via `export NICHEORACLE_EXPR_ROOT=/path/to/subq_expression` or `--expr-root /path/to/subq_expression` (defaults to `data/expression` in [`config.yaml`](./config.yaml)).

### 2. Running the Pipeline

```bash
# Option A1: Expression-free inference using the official checkpoint (no expression.npy required)
python3 01_build_spatial_cache.py
python3 03_infer.py --skip-val-check

# Option A2: Full official verification (cache -> 7,220-spot inference + val MSE -> 15-metric eval)
export NICHEORACLE_EXPR_ROOT="/path/to/subq_expression"
bash run_all.sh --official

# Option B: Fast 1-epoch smoke test of train -> infer -> eval
bash run_all.sh --smoke

# Option C: Full from-scratch training (FM50 + Joint20) -> infer -> 15-metric eval
bash run_all.sh
```

All staged data and checkpoint SHA-256 checksums are recorded in [`data/DATA_MANIFEST.tsv`](./data/DATA_MANIFEST.tsv).
