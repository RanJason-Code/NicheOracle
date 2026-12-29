#!/usr/bin/env bash
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
"${CXX:-g++}" -O3 -shared -fPIC "$script_dir/gsea_native.cpp" -o "${1:-$script_dir/gsea_native.so}"
