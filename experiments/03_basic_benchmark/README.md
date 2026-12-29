# 03 Basic Benchmark (Figure 2)

Trains **NicheOracle (QSGF)** across the four standardized spatial perturbation datasets (`M`, `SubQ`, `PM`, `SP`) using two-stage conditional flow matching (`FM50` → `Joint20`) and verifies zero-leakage inference via NaN poisoning of test-row latents and expression.

```bash
source configs/paths.sh
python3 experiments/03_basic_benchmark/train_nicheoracle.py \
  --config configs/m_spacseq.yaml --device cuda
```
