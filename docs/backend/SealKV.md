# SealKV

SealKV is an experimental inference cache for Vulkan, CUDA, Metal, and CPU. This port implements the [SealKV paper](https://arxiv.org/abs/2612.02036) with a 128-token BF16 prefix, a BF16 ring that retains 240 to 255 recent tokens during decode, and a compressed middle. Select the K and V payload widths with `LLAMA_SEAL_KV=4:4`, `4:2`, or `2:2`. Use `0` or unset the variable to select the regular cache.

## Build and run

```sh
cmake -S . -B build -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --target llama-cli llama-bench test-backend-ops
LLAMA_SEAL_KV=4:2 ./build/bin/llama-cli -m model.gguf -ngl 99 -c 8192 -ub 128 --no-context-shift
```

Configure with `-DGGML_CUDA=ON` for NVIDIA CUDA or `-DGGML_METAL=ON` for Metal on Apple7-class and newer Apple GPUs. In PowerShell, set `$env:LLAMA_SEAL_KV = '4:2'` before launching the executable. Use `-ngl 0` for CPU-only inference. With `--no-kv-offload`, the cache and SealKV attention run on the CPU while model layers can still be offloaded.

SealKV currently accepts causal Llama and Qwen3 models with 64- or 128-channel K and V heads. Use one sequence, sequence ID 0, with contiguous positions and the default `-ctk f16 -ctv f16` arguments. SealKV supplies its own BF16 and packed storage. It caps the microbatch at 256 tokens and reserves that many extra dense ring slots at most, so a prefill write can run alongside sealing. Keep the same model, SealKV mode, context size, and microbatch size when restoring state. Context shifting, sequence sharing, and batched serving require a different cache.

## Codec and kernels

Each aligned group of 16 rows shares an INT4 channel-mean record. The encoder applies a balanced signed Hadamard rotation, subtracts the reconstructed mean, and stores BF16 residual scales and circular L=10 CPTC codes. The codebook is reconstructed from the paper's constants. This port chooses the tail-biting boundary with short forward and backward searches around the wrap point, then runs a full closed Viterbi search.

The cache groups layers by device, head shape, and payload width. A graph prologue encodes the rows leaving the ring in each batch. Each attention layer then appends its current rows. Vulkan, CUDA, and Metal rotate Q, reconstruct packed K and V inside attention, and apply the shared INT4 mean corrections per block. Split softmax statistics keep long sequences parallel. CPU implements the same storage and attention math.

## Verify

```sh
./build/bin/test-backend-ops test -b Vulkan0 -o 'SEAL_KV_STORE,SEAL_KV_ATTN'
LLAMA_SEAL_KV=0   ./build/bin/llama-bench -m model.gguf -ngl 99 -fa 1 -p 0 -n 32 -d 2049 -ub 128 -t 8 -r 2 --no-warmup
LLAMA_SEAL_KV=2:2 ./build/bin/llama-bench -m model.gguf -ngl 99 -fa 1 -p 0 -n 32 -d 2049 -ub 128 -t 8 -r 2 --no-warmup
```

Use `-b CUDA0` or `-b MTL0` to run the same codec and attention cases on those backends. CUDA compiled on Windows for SM 86. CUDA and Metal GPU execution require separate validation.

On an Intel Arc 140T with Qwen3-0.6B Q4_K_M, two runs of 32-token generation after a 2,049-token prefix gave the following results. The allocated context was 2,304 tokens. All SealKV settings reduced KV memory and decoded more slowly than F16 on this device.

| Cache | KV buffer (MiB) | Per-layer sealing (tokens/s) | Batched sealing (tokens/s) |
| --- | ---: | ---: | ---: |
| F16 | 252.00 | 55.98 | 61.60 |
| K4V4 | 115.76 | 30.15 | 37.66 |
| K4V2 | 102.53 | 27.95 | 33.66 |
| K2V2 | 89.29 | 31.05 | 37.69 |

In a separate Vulkan profile, the K2V2 encode and append kernels fell from 10.38 ms to 2.17 ms total per decode step. Batched sealing used one encode dispatch across 56 K and V cache entries for this model.
