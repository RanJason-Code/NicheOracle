#!/usr/bin/env bash

export NICHEORACLE_ROOT="${NICHEORACLE_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)}"
export NICHEORACLE_DATA_DIR="${NICHEORACLE_DATA_DIR:-${NICHEORACLE_ROOT}/data}"
export NICHEORACLE_CHECKPOINT_ROOT="${NICHEORACLE_CHECKPOINT_ROOT:-${NICHEORACLE_ROOT}/checkpoints}"
export NICHEORACLE_WORKDIR="${NICHEORACLE_WORKDIR:-${NICHEORACLE_ROOT}/runs}"

nicheoracle_check_paths() {
    local name
    for name in NICHEORACLE_ROOT NICHEORACLE_DATA_DIR NICHEORACLE_CHECKPOINT_ROOT NICHEORACLE_WORKDIR; do
        printf '%-28s %s\n' "$name" "${!name}"
    done
}
