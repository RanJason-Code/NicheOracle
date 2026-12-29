# Queried Spatial Graph–Field (QSGF) Architecture

NicheOracle's core spatial encoder is the **Queried Spatial Graph–Field (QSGF)** module (code identifier `qsgf` / `CleanM_Raw`). It is strictly **expression-free**: it takes only focal and neighbor cell-type annotations and 2D relative physical coordinates—never neighbor gene expression or histology images—enabling prospective prediction, virtual cell insertion/deletion, and counterfactual niche swapping without information leakage.

## Overview of Modules M1–M5

### M1. Physically Guarded Multi-Scale Radii, $\sqrt{N}$ Stratified Sampling & Horvitz–Thompson Weights
- Per-slice density calibration is computed **strictly on training centers** (`rho_16` = median distance to the 16th non-self neighbor):
  $$R_s = \max\!\left(c_s \rho_{16},\, F_s\right), \quad (c_1, c_2, c_3) = (1, 2, 4), \quad (F_1, F_2, F_3) = (30, 90, 240)\,\mu\text{m}$$
- Relative displacements and distances are normalized by $s_{\text{coord}} = R_3 / 4$, mapping $[0, R_3]$ onto $[0, 4]$ consistently across spatial platforms.
- Three disjoint annuli $(0, R_1]$, $(R_1, R_2]$, $(R_2, R_3]$ receive fixed budgets of **16 / 16 / 32 = 64** slots:
  - **Ring 1 $(0, R_1]$ (16 slots)**: strict nearest 8 neighbors + closest representative of every missing present cell type + rotation-invariant relative-angle quantiles.
  - **Rings 2 & 3 (16 & 32 slots)**: deterministic Bankier $\sqrt{N_{s,c}}$ power allocation ($\ge 1$ slot per present cell type) + rotation-invariant relative-angle quantiles.
- **Horvitz–Thompson (HT) inverse-probability weights**: $w_{ik} = N_{s_k, c_k} / n_{s_k, c_k} \ge 1$, guaranteeing exact ring count conservation $\sum_{k \in \text{ring } s} w_{ik} = N_s$.

### M2. Single Shared Perturbation-Modulated Geometric Graph Attention (`GraphLayer`)
- Replaces dual local/global branches with one shared 65-node (1 center + 64 neighbor) Pre-LN 4-head geometric graph attention layer (~1.13M parameters total per flow).
- Distance is expanded with 8 Gaussian RBF kernels on $[0, 4]$ ($\sigma = 0.65$) and modulated by target perturbation embedding $e_{p_i} \in \mathbb{R}^{32}$ via bounded FiLM:
  $$\tilde{a}_{ik} = a_{ik} \odot \big(1 + \tanh S(e_{p_i})\big) + B(e_{p_i})$$
- **HT entry #1**: $\log w_{ik}$ is embedded via $W_w \log w_{ik}$ into neighbor tokens.
- Sparse edges connect the center bidirectionally to all valid neighbors plus symmetric 4-NN neighbor edges, with 11-d pairwise geometric edge bias $\beta_{ab}^{(m)}$.

### M3. State × Perturbation Shared Query & Cumulative 3-Window Readout
- For each matched unperturbed control latent $z_j$ (standardized using training-only $\mu_z, \sigma_z$):
  $$Q_{ij} = \operatorname{LayerNorm}\!\Big(\operatorname{GELU}\!\big(\operatorname{Linear}_{224 \to 128}([\tilde{z}_j \Vert e_{p_i} \Vert E_{\text{center}}(c_i)])\big)\Big)$$
- Cross-attention logits combine content similarity, RBF radial bias, center–neighbor type-pair bias, and **HT entry #2** ($+\log w_{ik}$ importance sampling log-prior):
  $$s_{ijk}^{(m)} = \frac{(Q_{ij}^{(m)})^\top K_{ik}^{(m)}}{\sqrt{32}} + [W_d \mathcal{R}(d_{ik}) + b_d]_m + E_{\text{pair}}^{(m)}(c_i, c_k) + \log w_{ik}$$
- Three nested cumulative windows ($\le R_1$: slots `0:16`, $\le R_2$: `0:32`, $\le R_3$: `0:64`) are aggregated with empty-window-safe Softmax scale weights $\beta_{ij} = \operatorname{softmax}_{\text{non-empty}}(W_s Q_{ij} + b_s)$ followed by `LayerNorm`.

### M4. Uncapped Continuous $3T+3$ Multi-Scale Exposure Field
- Computed over **all** annotated non-self neighbors within $R_3$ (no slot cap, zero sampling variance):
  $$E_{i,s,c} = \log\!\left(1 + \sum_{v \neq i:\, c_v = c,\, d_{iv} \le R_3} \exp\!\left(-\frac{d_{iv}}{R_s}\right)\right), \quad E_{i,s}^{\text{tot}} = \log\!\left(1 + \sum_{v \neq i,\, d_{iv} \le R_3} \exp\!\left(-\frac{d_{iv}}{R_s}\right)\right)$$
- Standardized using training-only statistics and encoded into $h_i^{\text{field}} \in \mathbb{R}^{128}$.

### M5. Identity-Anchored Zero-Initialized Scalar-Gated Residual Fusion
- Concatenates $u_{ij} = [Q_{ij} \Vert h_{ij}^{\text{scale}} \Vert h_i^{\text{field}}] \in \mathbb{R}^{384}$ and injects the spatial residual into the focal cell-type identity anchor:
  $$\gamma_{ij} = \sigma(w_g^\top u_{ij} + b_g), \qquad h_{ij} = E_{\text{center}}(c_i) + \gamma_{ij}\, F_{\text{fus}}(u_{ij})$$
- $F_{\text{fus}}$ has zero-initialized final weights/bias and $b_g = -2.0$, guaranteeing clean identity cold start and adaptive high-entropy suppression in out-of-distribution niches.
