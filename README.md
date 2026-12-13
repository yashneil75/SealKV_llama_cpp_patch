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

### Supported models

SealKV works with 127 llama.cpp architectures. Every one of them passes `test-llama-archs --seal-kv` on CPU in all three modes: a random-weight model of that architecture must give the same logits as the regular cache in the uncompressed region and close logits in the compressed one. CI runs this test on every build.

| Kind | Examples | What SealKV compresses |
| --- | --- | --- |
| Dense and MoE transformers | Llama, Qwen 2/3, MiniCPM, MiniCPM5, Mistral 3, Phi 2/3, Falcon, GLM-4, Granite, OLMo, StarCoder, ... | every layer |
| ALiBi, soft-capping, attention sinks | BLOOM, MPT, Jais, Baichuan, Refact, Grok | every layer |
| Sliding-window attention | Gemma 2/3/3n/4, gpt-oss, Cohere2, Llama 4, OLMo2, EXAONE 4, ... | the full-attention layers |
| Hybrid recurrent | Qwen3.5, Qwen3-Next, Qwen4EXP, Jamba, Falcon-H1, Granite 4, Nemotron-H, LFM2, LFM3, ... | the attention layers that are not sliding-window |
| Multi-head latent attention (MLA) | DeepSeek V2/V3, Kimi K2, Mistral 4 | the latent row |
| Vision models with M-RoPE | Qwen2-VL, Qwen3-VL, Hunyuan-VL, PaddleOCR, CogVLM | every layer, images included |

The full list is the `llama_seal_kv_arch_supported()` switch in the patch; any other architecture fails with an error when the context is created. Not supported: sparse attention (DeepSeek 3.2, MiniMax-M3, Qwen4EXP beyond its QSA budget), K and V heads of different sizes (MiniCPM3), heads above 256 channels, attention with a per-token bias (Inkling2), encoder-decoder and embedding models. An LFM2 file with a sliding window has only window layers, so SealKV runs but compresses nothing there.

Only the CPU and Vulkan kernels run in this repository's tests. CUDA and Metal share their code with Vulkan but are only compiled by CI, so check output quality on those backends before relying on them.

### Limits

- Attention heads of 64 to 256 channels in steps of 16, the same size for K and V (MLA excepted).
- One sequence (ID 0), positions appended in order, default `-ctk f16 -ctv f16`.
- The microbatch is capped at 256 tokens.
- No context shifting, sequence sharing or batched serving. A sequence can only be rolled back within the last 240 or so tokens.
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
llama.cpp/build-vulkan/bin/test-llama-archs --seal-kv 4:2 -b Vulkan0
```

## CI

`.github/workflows/build.yml` runs daily, on pushes and pull requests that change the patch, scripts or workflow, and on manual runs. A manual run can target any llama.cpp ref.

1. `prepare` resolves the newest llama.cpp build tag (`bNNNNN`) and applies the patch. A daily run stops here when a release for this llama.cpp build and patch already exists.
2. `test` runs the SealKV op tests on Vulkan (Mesa lavapipe) against the CPU backend, and `test-llama-archs --seal-kv` for every architecture in all three modes on CPU.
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
