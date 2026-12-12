#!/usr/bin/env bash
# Build a patched llama.cpp checkout for one backend on this machine.
#
# usage: scripts/build.sh BACKEND [CMAKE_ARGS...]
#
#   BACKEND  cpu | cuda | vulkan | metal | sycl | hip | openvino
#
# Run scripts/prepare.sh first. The toolkit of the backend (CUDA, Vulkan SDK,
# oneAPI, ROCm, OpenVINO) must be installed and on PATH.
# Output goes to llama.cpp/build-BACKEND/bin.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="${LLAMA_CPP_DIR:-$ROOT/llama.cpp}"
BACKEND="${1:-}"
shift || true

case "$BACKEND" in
    cpu)      args=() ;;
    cuda)     args=(-DGGML_CUDA=ON) ;;
    vulkan)   args=(-DGGML_VULKAN=ON) ;;
    metal)    args=(-DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON) ;;
    sycl)     args=(-DGGML_SYCL=ON -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx) ;;
    hip)      args=(-DGGML_HIP=ON) ;;
    openvino) args=(-DGGML_OPENVINO=ON) ;;
    *)
        echo "usage: $0 cpu|cuda|vulkan|metal|sycl|hip|openvino [CMAKE_ARGS...]" >&2
        exit 1
        ;;
esac

[[ -f "$SRC/CMakeLists.txt" ]] || { echo "no llama.cpp checkout in $SRC, run scripts/prepare.sh first" >&2; exit 1; }

if command -v nproc >/dev/null; then
    jobs="$(nproc)"
else
    jobs="$(sysctl -n hw.logicalcpu 2>/dev/null || echo 4)"
fi

cmake -S "$SRC" -B "$SRC/build-$BACKEND" -DCMAKE_BUILD_TYPE=Release ${args[@]+"${args[@]}"} "$@"
cmake --build "$SRC/build-$BACKEND" --config Release -j "$jobs"
