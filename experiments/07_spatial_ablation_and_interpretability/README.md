# 07 QSGF Spatial Ablation & Interpretability (Figure 6)

Reproduces the from-scratch QSGF component ablations and frozen-model causal attribution analyses:

- **Component ablations (`run_qsgf_ablations.py`)**: `--architecture` accepts `qsgf` (full), `no_spatial` (`w/o spatial`), `no_graph` (`w/o graph`), `no_field` (`w/o field`), `single_scale` (`Single-scale`), `no_gate` (`w/o gate`), `static_niche`, and `no_state_query`.
- **Attention & counterfactual masking (`run_attention_and_masking.py`)**: exports composite effective attention $\tilde{\alpha}_{ijk} = \sum_r \beta_{ij,r}\,\bar{\alpha}_{ij,r,k}$, multi-scale weights $\beta$, scalar fusion gate $\gamma$, and optional neighbor-masking transcriptional L2 shifts.
