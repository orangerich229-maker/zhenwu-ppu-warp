#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0

# Build a separate Warp runtime without modifying the active Python installation.
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
python=$(command -v "${PYTHON:-python}")
sdk=${PPU_SDK_ROOT:-/usr/local/PPU_SDK}
if [[ ! -r "$sdk/envsetup.sh" ]]; then
    echo "Set PPU_SDK_ROOT to a locally installed Zhenwu PPU SDK." >&2
    exit 2
fi
source "$sdk/envsetup.sh" >/dev/null
set -u
: "${CUDA_HOME:?SDK setup did not set CUDA_HOME}"
compiler="$CUDA_HOME/bin/nvcc"
test -x "$compiler" || { echo "Missing PPU compiler: $compiler" >&2; exit 2; }
out=${PPU_BUILD_DIR:-"$here/.ppu"}
if ! mkdir "$out"; then
    echo "Choose a new PPU_BUILD_DIR. Existing builds are never overwritten." >&2
    exit 2
fi
index=(--index-url https://pypi.org/simple/)
if [[ -n ${PPU_WHEELS:-} ]]; then
    index=(--no-index --find-links "$(cd "$PPU_WHEELS" && pwd)")
fi
cd "$out"
mkdir objects logs
"$python" -B -m pip install --disable-pip-version-check --no-deps --no-compile \
    --only-binary=:all: --require-hashes --target "$PWD/pkgs" "${index[@]}" -r "$here/wheels.txt"
mv pkgs/warp/bin/warp.so objects/unused-upstream.so
"$python" -B "$here/prepare.py" "$PWD/pkgs/warp"
cd pkgs/warp
compile() {
    local src=$1 base=${1##*/}
    local opts=(-std=c++17 -DNDEBUG -DWP_ENABLE_DEBUG=0 -DWP_ENABLE_CUDA=1
        -DWP_ENABLE_MATHDX=0 -DWP_ENABLE_CUDA_COMPATIBILITY=0 -D_GLIBCXX_USE_CXX11_ABI=0
        -Inative "-I$CUDA_HOME/include")
    local cc=(g++ -O2 -fPIC -fvisibility=hidden -fvisibility-inlines-hidden -fno-rtti -include cstddef)
    if [[ $src == *.cu ]]; then
        cc=("$compiler" -arch=sm_80 -O2 -Xcompiler -fPIC,-fvisibility=hidden,-fvisibility-inlines-hidden)
    fi
    "${cc[@]}" "${opts[@]}" -c "$src" -o "../../objects/$base.o" >"../../logs/$base.log" 2>&1 || {
        echo "Compile failed for $src. See logs/$base.log" >&2
        exit 1
    }
    echo "Built $base"
}
export -f compile
export compiler
# Warp includes the CPU BVH and scan code in warp.cpp. This build omits volumes.
for src in native/*.cu native/*.cpp; do
    case "$src" in
        native/crt.cpp|native/bvh.cpp|native/scan.cpp|native/volume.cpp|native/volume.cu|native/volume_builder.cu) continue ;;
    esac
    printf '%s\n' "$src"
done | xargs -n1 -P "${JOBS:-2}" bash -c 'compile "$1"' _
g++ -shared -o bin/warp.so ../../objects/*.o -L"$CUDA_HOME/lib64" -lnvrtc -lcudart \
    -lnvptxcompiler_static -ldl -lpthread -Wl,-z,defs
touch ../../single-stream-ready
echo "Built the isolated PPU runtime. Run bash verify.sh to check it."
