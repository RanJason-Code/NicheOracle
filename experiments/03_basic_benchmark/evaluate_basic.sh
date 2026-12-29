#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
ROOT="${NICHEORACLE_ROOT:-$(cd -- "${SCRIPT_DIR}/../.." && pwd -P)}"
source "${ROOT}/configs/paths.sh"

echo "Use benchmark_evaluation/evaluate_predictions.py with dataset prediction NPZs and frozen pathway contracts."
echo "Example:"
echo "  python3 ${ROOT}/benchmark_evaluation/evaluate_predictions.py --help"
