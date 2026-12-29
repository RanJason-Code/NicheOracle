# Reproduction Suite

Stage-based runners and frozen manuscript result tables for verifying and reproducing Figures 2–6 of **NicheOracle**.

## Offline Verification (No GPU or External Data Required)

```bash
python3 reproduction/verify_reported_tables.py
```

Verifies all frozen manuscript tables in [`tables/`](./tables/) using only the Python standard library:
- **Figure 2 (Basic)**: 4 datasets × 15 metrics = 60 comparisons; NicheOracle ranks **#1/7** ($R_m = 1.337$, 58/60 first places).
- **Figure 3 (Generalization, strict test-excluded scVI)**: Unseen targets ($R_m = 1.184$, 45/45), Unseen cell types ($R_m = 1.697$), Unseen niches ($R_m = 1.847$).
- **All 9/9 scenarios**: NicheOracle ranks **#1** in every Basic and Generalization scenario.
- **Figure 6 (QSGF ablation)**: Full NicheOracle vs `w/o graph`, `Single-scale`, `w/o gate`, `w/o field`, and `w/o spatial`.

## Full Stage Runners

```bash
export NICHEORACLE_DATA_DIR="/path/to/nicheoracle_data"
source configs/paths.sh

python3 reproduction/nicheoracle_paths.py
python3 reproduction/01_basic_benchmark.py --steps check verify
python3 reproduction/02_generalization_benchmark.py --steps check verify
python3 reproduction/03_niche_swap_case_study.py --steps check verify
python3 reproduction/04_spatial_ablation_and_interpretability.py --steps check verify
```
