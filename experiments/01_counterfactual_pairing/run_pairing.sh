#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
source "$here/../../configs/paths.sh"
exec "${PYTHON:-python3}" "$here/run_pairing.py" "$@"
