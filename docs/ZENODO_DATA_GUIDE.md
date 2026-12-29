# Data, Checkpoints & Archive Guide

NicheOracle separates lightweight source code and executed tutorials (GitHub) from archived counterfactual datasets (Zenodo) and pretrained checkpoints (Hugging Face).

## 1. Hosted Resources

| Resource | Platform | Contents |
| --- | --- | --- |
| **Counterfactual Paired Datasets** | Zenodo ([doi:10.5281/zenodo.25750300](https://doi.org/10.5281/zenodo.25750300)) | `nicheoracle_counterfactual_datasets.tar.gz`: standardized Basic counterfactual paired datasets across `M`, `SubQ`, `PM`, and `SP` (`13` sections, `267,439` paired units) with SHA-256 manifest |
| **Pretrained Checkpoints & Tutorial Inputs** | Hugging Face ([RanJason/NicheOracle](https://huggingface.co/RanJason/NicheOracle)) | All 13 self-contained main-experiment `.pt` checkpoints (`M`, `SubQ`, `PM`, `SP` — Basic & Generalization), `manifest.tsv`, and `data/tutorial_data.tar.gz` (SubQ pipeline inputs + `M001` case-study bundle) |

## 2. Unpacking for Live Tutorials & Pipeline Execution

```bash
# 1. Download tutorial_data.tar.gz and main checkpoints from Hugging Face
python3 - <<'PY'
import shutil
from pathlib import Path
from huggingface_hub import hf_hub_download

repo = "RanJason/NicheOracle"
Path("pipeline/checkpoints").mkdir(parents=True, exist_ok=True)
shutil.copy2(hf_hub_download(repo, "data/tutorial_data.tar.gz"), "tutorial_data.tar.gz")
shutil.copy2(hf_hub_download(repo, "SubQ/basic/subQ-1_to_5_best.pt"), "pipeline/checkpoints/subQ-1_to_5_best.pt")
shutil.copy2(hf_hub_download(repo, "M/basic/M001_M002_M003_best.pt"), "pipeline/checkpoints/M001_M002_M003_best.pt")
PY

# 2. Extract tutorial & pipeline inputs into pipeline/
tar -xzf tutorial_data.tar.gz -C pipeline/

# 3. Build SubQ QSGF spatial cache and run expression-free zero-leakage inference
cd pipeline
python3 01_build_spatial_cache.py
python3 03_infer.py --skip-val-check
```

Once unpacked, all four notebooks in [`tutorials/`](../tutorials/README.md) (`01`–`04`) execute end-to-end with live GPU inference on both `SubQ` and `M001`.

## 3. Environment Variables

For full repository runners in [`reproduction/`](../reproduction/README.md) and [`configs/paths.sh`](../configs/paths.sh):

| Variable | Default | Purpose |
| --- | --- | --- |
| `NICHEORACLE_ROOT` | Repository root | Repository checkout path |
| `NICHEORACLE_DATA_DIR` | `${NICHEORACLE_ROOT}/data` | Prepared datasets (`M/`, `SubQ/`, `PM/`, `SP/`) |
| `NICHEORACLE_CHECKPOINT_ROOT` | `${NICHEORACLE_ROOT}/checkpoints` | Official model checkpoints directory |
| `NICHEORACLE_EXPR_ROOT` | `pipeline/data/expression` | Optional per-slice `expression.npy` directory for full `Joint20` retraining & 15-metric evaluation |
| `NICHEORACLE_WORKDIR` | `${NICHEORACLE_ROOT}/runs` | Output directory for training runs & predictions |

Raw public sequencing accessions (GSA `CRA023189`, GEO `GSE193460`, Figshare `29198468`, GEO `GSE274447`) and the prepared archive schema are documented in [`datasets/README.md`](../datasets/README.md).
