# SealKV for llama.cpp

SealKV is an experimental compressed KV cache for [llama.cpp](https://github.com/ggml-org/llama.cpp), based on the [SealKV paper](https://arxiv.org/abs/2612.02036). This repository holds only the patch and the tooling around it. CI takes the newest llama.cpp build, applies the patch and publishes binaries for every major backend.

## Download

Get a package from the [releases page](../../releases). Each release is named after the llama.cpp build it is based on, for example `b13209-sealkv-18e06370` (the last part identifies the patch).

| Package | Backend | SealKV kernels |
| --- | --- | --- |
| `macos-metal-arm64` | Metal, Apple silicon | Metal |
| `ubuntu-cpu-{x64,arm64}`, `win-cpu-{x64,arm64}` | CPU | CPU |
| `ubuntu-vulkan-{x64,arm64}`, `win-vulkan-{x64,arm64}` | Vulkan: AMD, Intel, NVIDIA and other GPUs | Vulkan |
| `ubuntu-cuda-{12.8,13.5}-*`, `win-cuda-{12.4,13.5}-*` | NVIDIA CUDA, runtime libraries included | CUDA |
| `ubuntu-rocm-10.0-x64`, `win-rocm-10.0-x64` | AMD ROCm/HIP | CPU fallback |
| `ubuntu-sycl-{fp32,fp16}-x64`, `win-sycl-x64` | Intel GPUs, oneAPI SYCL | CPU fallback |
| `ubuntu-openvino-*-x64` | Intel CPU, GPU and NPU, OpenVINO | CPU fallback |

On ROCm, SYCL and OpenVINO the model runs on the GPU but the SealKV ops run on the CPU backend, which is slow. For SealKV on AMD or Intel GPUs, use the Vulkan package.

## Usage

SealKV is off unless `LLAMA_SEAL_KV` is set. The value selects the K and V payload widths in bits: `4:4`, `4:2` or `2:2`. `0` or unset selects the regular cache.

```sh
LLAMA_SEAL_KV=4:2 ./llama-cli -m model.gguf -ngl 99 -c 8192 -ub 128 --no-context-shift
```

In PowerShell, run `$env:LLAMA_SEAL_KV = '4:2'` before the executable.

Limits of the current version:

- Causal Llama and Qwen3 models with 64- or 128-channel K and V heads.
- One sequence (ID 0) with contiguous positions, default `-ctk f16 -ctv f16`.
- The microbatch is capped at 256 tokens.
- No context shifting, sequence sharing or batched serving.
- State restore needs the same model, SealKV mode, context size and microbatch size.

The patch adds `docs/backend/SealKV.md` to llama.cpp with details on the codec, kernels and benchmarks.

## Repository layout

| Path | Purpose |
| --- | --- |
| `patches/sealkv.patch` | The SealKV change, as a diff against llama.cpp |
| `patches/BASE` | llama.cpp commit the patch was last rebased on |
| `scripts/prepare.sh` | Check out llama.cpp and apply the patch |
| `scripts/build.sh` | Build one backend on this machine |
| `scripts/refresh-patch.sh` | Write the patch back from a modified llama.cpp checkout |
| `.github/workflows/build.yml` | CI: apply, test, build all backends, release |

## Build locally

```sh
scripts/prepare.sh                # newest llama.cpp build tag, into ./llama.cpp
scripts/build.sh vulkan           # or cpu, cuda, metal, sycl, hip, openvino
LLAMA_SEAL_KV=4:2 llama.cpp/build-vulkan/bin/llama-cli -m model.gguf -ngl 99
```

`scripts/prepare.sh master` uses the tip of master. Any upstream tag, branch or commit also works. Extra arguments to `scripts/build.sh` go to CMake.

Run the SealKV op tests against the CPU reference on a GPU backend:

```sh
scripts/build.sh vulkan -DLLAMA_BUILD_TESTS=ON
llama.cpp/build-vulkan/bin/test-backend-ops test -b Vulkan0 -o 'SEAL_KV.*'
```

## CI

`.github/workflows/build.yml` runs daily, on pushes and pull requests that change the patch, scripts or workflow, and on manual runs. A manual run can target any llama.cpp ref.

1. `prepare` resolves the newest llama.cpp build tag (`bNNNNN`) and applies the patch. A daily run stops here when a release for this llama.cpp build and patch already exists.
2. `test` runs the SealKV op tests on Vulkan (Mesa lavapipe) against the CPU backend.
3. The build jobs produce the packages in the table above. Windows backend jobs build only the backend library. The `release` job merges each with the full Windows CPU toolset.
4. `release` publishes a GitHub release and deletes all but the newest 10 SealKV releases.

When the patch does not apply cleanly, `prepare.sh` tries a 3-way merge. If that succeeds and every build passes, the `update-patch` job commits the rebased patch to `main`, so the next run applies cleanly.

Toolkit versions (CUDA, Vulkan SDK, ROCm, oneAPI, OpenVINO) follow `.github/workflows/release.yml` in llama.cpp. Update them here when upstream changes them.

## Rebase the patch by hand

When the 3-way merge fails, the CI run stops in `prepare` and lists the files with conflicts. To fix it:

```sh
scripts/prepare.sh latest         # leaves conflict markers in llama.cpp/
# resolve the conflicts in llama.cpp/, then build and test
scripts/refresh-patch.sh          # writes patches/sealkv.patch and patches/BASE
git commit -am "patches : rebase sealkv.patch on llama.cpp bNNNNN"
```

To change SealKV itself, run `scripts/prepare.sh`, edit the files in `llama.cpp/`, and run `scripts/refresh-patch.sh`.

## License

MIT, like llama.cpp. See [LICENSE](LICENSE).
