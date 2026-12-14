#!/usr/bin/env bash
# Check SealKV on one backend of this machine against the CPU reference.
#
# usage: scripts/test.sh BACKEND [MODES]
#
#   BACKEND  cpu | cuda | vulkan | metal | sycl | hip
#   MODES    SealKV modes to test, default "4:4 4:2 2:2"
#
# Run scripts/prepare.sh first. Builds test-backend-ops and test-llama-archs in
# llama.cpp/build-test-BACKEND, then runs
#   1. the SealKV op tests (STORE, ENCODE, ATTN), backend against the CPU,
#   2. every architecture with random weights, SealKV against the regular cache
#      on the same device, for each mode.
# Exits non-zero when any test fails, or when the device cannot run SealKV
# (with SEALKV_ALLOW_UNSUPPORTED=1 that case only prints a warning).

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="${LLAMA_CPP_DIR:-$ROOT/llama.cpp}"
BACKEND="${1:-}"
MODES="${2:-4:4 4:2 2:2}"

case "$BACKEND" in
    cpu)    args=();                                              dev=CPU ;;
    cuda)   args=(-DGGML_CUDA=ON);                                dev=CUDA0 ;;
    vulkan) args=(-DGGML_VULKAN=ON);                              dev=Vulkan0 ;;
    metal)  args=(-DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON); dev=MTL0 ;;
    sycl)   args=(-DGGML_SYCL=ON -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx); dev=SYCL0 ;;
    hip)    args=(-DGGML_HIP=ON);                                 dev=ROCm0 ;;
    *)
        echo "usage: $0 cpu|cuda|vulkan|metal|sycl|hip [MODES]" >&2
        exit 1
        ;;
esac

[[ -f "$SRC/CMakeLists.txt" ]] || { echo "no llama.cpp checkout in $SRC, run scripts/prepare.sh first" >&2; exit 1; }

if command -v nproc >/dev/null; then
    jobs="$(nproc)"
else
    jobs="$(sysctl -n hw.logicalcpu 2>/dev/null || echo 4)"
fi

BUILD="$SRC/build-test-$BACKEND"
cmake -S "$SRC" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_OPENSSL=OFF ${args[@]+"${args[@]}"}
cmake --build "$BUILD" --config Release --target test-backend-ops test-llama-archs -j "$jobs"

bin="$BUILD/bin"
[[ -x "$bin/test-llama-archs" ]] || bin="$BUILD/bin/Release"

# the CPU threads only feed the device, spinning OpenMP workers slow the CPU reference down
export OMP_WAIT_POLICY="${OMP_WAIT_POLICY:-passive}"

status=0
if [[ "$dev" != CPU ]]; then
    echo "== SealKV ops on $dev"
    log="$(mktemp)"
    "$bin/test-backend-ops" test -b "$dev" -o 'SEAL_KV.*' 2>&1 | tee "$log" || status=1
    if grep -qE 'failed to (create|initialize|compile)' "$log"; then
        echo "error: the $dev backend failed to start, see the log above" >&2
        exit 1
    fi
    if ! grep -E '^ +SEAL_KV_' "$log" | grep -qv 'not supported'; then
        msg="SealKV is not supported on this $dev device, nothing was tested"
        rm -f "$log"
        if [[ "${SEALKV_ALLOW_UNSUPPORTED:-0}" == 1 ]]; then
            echo "warning: $msg"
            [[ -n "${GITHUB_ACTIONS:-}" ]] && echo "::warning::$msg"
            # test-backend-ops fails when no case can run, the backend itself started
            exit 0
        fi
        echo "error: $msg" >&2
        exit 1
    fi
    rm -f "$log"
fi
for mode in $MODES; do
    echo "== SealKV $mode, every architecture on $dev"
    "$bin/test-llama-archs" --seal-kv "$mode" -b "$dev" || status=1
done
exit $status
