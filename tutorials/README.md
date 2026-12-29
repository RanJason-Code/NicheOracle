# Tutorials

| Notebook | What it reproduces | Requirements |
| --- | --- | --- |
| [`01_quickstart_nicheoracle.ipynb`](./01_quickstart_nicheoracle.ipynb) | End-to-end walkthrough on synthetic spatial tissue: multiscale QSGF neighborhood construction, two-stage flow training, zero-leakage verification, virtual niche swapping, and attention inspection. | CPU only, runs out of the box |
| [`02_benchmark_and_ood_reproduction.ipynb`](./02_benchmark_and_ood_reproduction.ipynb) | Cross-platform Basic benchmark (Fig. 2) and out-of-distribution generalization across unseen targets, cell types, and spatial niches (Fig. 3), together with live verification of the released SubQ checkpoint. | Offline tables or live GPU checkpoint |
| [`03_virtual_niche_swap_and_screening.ipynb`](./03_virtual_niche_swap_and_screening.ipynb) | Bidirectional *Icam1* virtual niche swap between immune-rich and immune-desert domains on `M001`, targeted *in silico* T-cell ablation against housekeeping controls, and whole-section virtual screening (Fig. 4). | Offline tables or live `M001` checkpoint |
| [`04_qsgf_interpretability_and_attention.ipynb`](./04_qsgf_interpretability_and_attention.ipynb) | Perturbation-dependent neighbor attention reallocation on an `M001` tumor-boundary spot, counterfactual ring masking, module ablation, dual-branch attribution, and virtual T-cell insertion across distance (Fig. 6). | Offline tables or live `M001` checkpoint |

## Running the Notebooks

Install the package (`pip install -e ".[anndata]"`) and open JupyterLab inside `tutorials/`.

- **Offline mode**: Notebooks `02`–`04` automatically fall back to the archived tables in [`reproduction/tables/`](../reproduction/tables/) when checkpoints are not present locally (or when `RUN_LIVE_* = False`).
- **Live inference mode**: Download `data/tutorial_data.tar.gz` and the `SubQ`/`M001` checkpoints from [Hugging Face (`RanJason/NicheOracle`)](https://huggingface.co/RanJason/NicheOracle) into `pipeline/` following [`docs/ZENODO_DATA_GUIDE.md`](../docs/ZENODO_DATA_GUIDE.md), then run with `RUN_LIVE_* = True`.
