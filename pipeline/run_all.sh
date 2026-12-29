#!/usr/bin/env bash
set -euo pipefail

# Official one-command runner for NicheOracle Training, Validation, Inference & 15-Metric Evaluation
# Usage:
#   bash run_all.sh --official   # Verify released official checkpoint (spatial cache -> infer -> 15-metric eval)
#   bash run_all.sh --smoke      # 1-epoch smoke test of train -> infer -> evaluate
#   bash run_all.sh              # Full from-scratch training (Stage-1 FM50 + Stage-2 Joint20) -> infer -> 15-metric eval

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

MODE="${1:-full}"

echo "=== [1/4] Building expression-free QSGF spatial caches ==="
python3 01_build_spatial_cache.py --config config.yaml

if [[ "${MODE}" == "--official" ]]; then
  echo "=== [2/4] Skipping training (using official checkpoint from config.yaml) ==="
  echo "=== [3/4] Running zero-leakage test inference ==="
  python3 03_infer.py --config config.yaml --tag official
  echo "=== [4/4] Running official 15-metric benchmark evaluation ==="
  python3 04_evaluate.py --config config.yaml --tag official
elif [[ "${MODE}" == "--smoke" ]]; then
  echo "=== [2/4] Running 1-epoch smoke training (Stage-1 FM + Stage-2 Joint) ==="
  python3 02_train_and_validate.py --config config.yaml --smoke
  echo "=== [3/4] Running zero-leakage test inference (smoke checkpoint) ==="
  python3 03_infer.py --config config.yaml --checkpoint outputs/checkpoints_smoke/subQ-1_to_5_best.pt --tag smoke
  echo "=== [4/4] Running 13-metric smoke evaluation ==="
  python3 04_evaluate.py --config config.yaml --tag smoke --skip-spatial-nes
else
  echo "=== [2/4] Full training: Stage-1 FM50 -> Stage-2 Joint20 (shared decoder) ==="
  python3 02_train_and_validate.py --config config.yaml
  echo "=== [3/4] Running zero-leakage test inference (retrained checkpoint) ==="
  python3 03_infer.py --config config.yaml --checkpoint outputs/checkpoints/subQ-1_to_5_best.pt --tag retrained
  echo "=== [4/4] Running official 15-metric benchmark evaluation ==="
  python3 04_evaluate.py --config config.yaml --tag retrained
fi
