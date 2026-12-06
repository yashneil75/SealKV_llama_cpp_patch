#ifndef GGML_SEAL_KV_H
#define GGML_SEAL_KV_H

#define GGML_SEAL_KV_PREFIX 128
#define GGML_SEAL_KV_BLOCK 16
#define GGML_SEAL_KV_LAG 240
#define GGML_SEAL_KV_BOUNDARY_STEPS 16
#define GGML_SEAL_KV_WINDOW (GGML_SEAL_KV_LAG + GGML_SEAL_KV_BLOCK)
#define GGML_SEAL_KV_MAX_BATCH 256

#ifndef GGML_SEAL_KV_GLSL
#include <stdint.h>

static inline int32_t ggml_seal_kv_ring(int32_t batch) {
    return GGML_SEAL_KV_WINDOW + batch;
}

static inline int32_t ggml_seal_kv_boundary(int32_t end) {
    const int32_t eligible = end - GGML_SEAL_KV_PREFIX - GGML_SEAL_KV_LAG;
    return GGML_SEAL_KV_PREFIX + (eligible > 0 ? eligible / GGML_SEAL_KV_BLOCK * GGML_SEAL_KV_BLOCK : 0);
}

static inline int32_t ggml_seal_kv_code_words(int32_t dim, int32_t bits) {
    return dim * bits / 32;
}

static inline int32_t ggml_seal_kv_mean_words(int32_t dim) {
    return 1 + dim / 8;
}

static inline int32_t ggml_seal_kv_block_words(int32_t dim, int32_t bits) {
    return ggml_seal_kv_mean_words(dim) + GGML_SEAL_KV_BLOCK * (1 + ggml_seal_kv_code_words(dim, bits));
}

static inline int64_t ggml_seal_kv_words(int32_t dim, int32_t heads, int32_t capacity, int32_t ring, int32_t bits) {
    const int64_t slots = GGML_SEAL_KV_PREFIX + ring;
    const int64_t dense = capacity < slots ? capacity : slots;
    const int64_t middle = ggml_seal_kv_boundary(capacity) - GGML_SEAL_KV_PREFIX;
    return heads * (dense * (dim / 2) + middle / GGML_SEAL_KV_BLOCK * ggml_seal_kv_block_words(dim, bits));
}
#endif
#endif
