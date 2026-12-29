#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
ROOT="${NICHEORACLE_ROOT:-$(cd -- "${SCRIPT_DIR}/../.." && pwd -P)}"
source "${ROOT}/configs/paths.sh"

DEVICE="${1:-cuda}"
for cfg in m_spacseq subq_spacseq pm_perturbmap sp_stereoseq; do
    echo "=== Training NicheOracle (QSGF) on ${cfg} (device=${DEVICE}) ==="
    python3 "${SCRIPT_DIR}/train_nicheoracle.py" --config "${ROOT}/configs/${cfg}.yaml" --device "${DEVICE}"
done
