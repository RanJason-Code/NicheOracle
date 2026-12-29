# NicheOracle Paper Experiments (`01`–`07`)

Modular, reproducible scripts covering every stage of the NicheOracle manuscript:

| Directory | Manuscript Stage | Key Scripts |
| --- | --- | --- |
| [`01_counterfactual_pairing/`](./01_counterfactual_pairing/) | Fig. 1 / Stage 0 | `run_pairing.py`, `run_pairing.sh` — same-section / cell-type / niche soft NTC pairing |
| [`02_scvi_pretraining/`](./02_scvi_pretraining/) | Fig. 1 / Stage 1 | `run_pretrain_scvi.py`, `run_fit_decoder.py` — 64-d NB scVI (supports strict test-excluded OOD pretraining) & `LogDecoder` |
| [`03_basic_benchmark/`](./03_basic_benchmark/) | Fig. 2 | `train_nicheoracle.py`, `train_all_basic.sh`, `evaluate_basic.sh` — 4-platform Basic benchmark (`M`, `SubQ`, `PM`, `SP`) |
| [`04_generalization_benchmark/`](./04_generalization_benchmark/) | Fig. 3 | `run_unseen_target.py`, `run_unseen_cell_type.py`, `run_unseen_niche.py` — OOD generalization with holdout leakage checks |
| [`05_niche_swap_and_screening/`](./05_niche_swap_and_screening/) | Fig. 4 | `run_niche_swap.py`, `run_tcell_spatial_screen.py` — *Icam1* N1↔N2 niche swap & tissue-wide virtual T-cell screening |
| [`06_receiver_cell_analysis/`](./06_receiver_cell_analysis/) | Fig. 5 | `run_receiver_readout.py`, `run_virtual_source_substitution.py` — 4D-matched, spatially buffered 5-fold CV hippocampal receiver readout |
| [`07_spatial_ablation_and_interpretability/`](./07_spatial_ablation_and_interpretability/) | Fig. 6 | `run_qsgf_ablations.py`, `run_attention_and_masking.py` — QSGF component ablations, effective attention ($\tilde{\alpha}, \beta, \gamma$), and counterfactual masking |

Configure paths once before running:

```bash
source configs/paths.sh
nicheoracle_check_paths
```
