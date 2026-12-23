#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0

set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
python=$(command -v "${PYTHON:-python}")
root=$(cd "${PPU_BUILD_DIR:-$here/.ppu}" && pwd)
card=${CUDA_VISIBLE_DEVICES:-0}
source "${PPU_SDK_ROOT:-/usr/local/PPU_SDK}/envsetup.sh" >/dev/null
set -u
if [[ ! -f "$root/single-stream-ready" || ! -s "$root/pkgs/warp/bin/warp.so" ]]; then
    echo "Build the PPU runtime with bash build.sh first." >&2
    exit 2
fi
export CUDA_VISIBLE_DEVICES="$card" PYTHONNOUSERSITE=1
export PYTHONPATH="$root/pkgs" PPU_BUILD_DIR="$root"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 WARP_CACHE_PATH="$root/cache"
exec "$python" -B -u "$here/verify.py" "$@"
