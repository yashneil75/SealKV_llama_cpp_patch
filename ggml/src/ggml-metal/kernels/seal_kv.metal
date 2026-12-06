#include "common.h"
#include "ggml-seal-kv-gpu.h"

kernel void kernel_seal_kv_store(
        constant seal_kv_store_args & args [[buffer(0)]],
        device const float * x             [[buffer(1)]],
        device const int * positions       [[buffer(2)]],
        device uint * cache                [[buffer(3)]],
        uint3 group [[threadgroup_position_in_grid]],
        uint i [[thread_index_in_threadgroup]]) {
    threadgroup float features[seal_kv_gpu::threads];
    seal_kv_gpu::store(args, x, positions, cache, features, group.x, group.y, i);
}

#define SEAL_KV_ENCODE(BITS) \
kernel void kernel_seal_kv_encode_##BITS( \
        constant seal_kv_encode_args & args [[buffer(0)]], \
        device const int * positions        [[buffer(1)]], \
        device uint * cache                 [[buffer(2)]], \
        uint3 group [[threadgroup_position_in_grid]], \
        uint i [[thread_index_in_threadgroup]]) { \
    threadgroup seal_kv_gpu::encode_work<BITS> work; \
    seal_kv_gpu::encode<BITS>(args, positions, cache, work, group.x, group.y, group.z, i); \
}

SEAL_KV_ENCODE(2)
SEAL_KV_ENCODE(4)
#undef SEAL_KV_ENCODE

#define SEAL_KV_ATTN(DIM, K, V) \
kernel void kernel_seal_kv_attn_##DIM##_##K##_##V( \
        constant seal_kv_attn_args & args [[buffer(0)]], \
        device const float * q            [[buffer(1)]], \
        device const uint * k             [[buffer(2)]], \
        device const uint * v             [[buffer(3)]], \
        device const int * positions      [[buffer(4)]], \
        device float * dst                [[buffer(5)]], \
        device float * partial            [[buffer(6)]], \
        uint3 group [[threadgroup_position_in_grid]], \
        uint lane [[thread_index_in_simdgroup]], \
        uint simdgroup [[simdgroup_index_in_threadgroup]]) { \
    threadgroup seal_kv_gpu::attn_work<DIM> work; \
    seal_kv_gpu::attention<DIM,K,V>(args, q, k, v, positions, dst, partial, work, group.x, group.y, group.z, \
            simdgroup*seal_kv_gpu::lanes + lane); \
}

SEAL_KV_ATTN(64, 2, 2)
SEAL_KV_ATTN(64, 4, 2)
SEAL_KV_ATTN(64, 4, 4)
SEAL_KV_ATTN(128, 2, 2)
SEAL_KV_ATTN(128, 4, 2)
SEAL_KV_ATTN(128, 4, 4)
#undef SEAL_KV_ATTN

kernel void kernel_seal_kv_merge(
        constant seal_kv_merge_args & args [[buffer(0)]],
        device const float * partial       [[buffer(1)]],
        device float * dst                 [[buffer(2)]],
        uint3 group [[threadgroup_position_in_grid]],
        uint i [[thread_index_in_threadgroup]]) {
    threadgroup seal_kv_gpu::merge_work work;
    seal_kv_gpu::merge(args, partial, dst, work, group.x, i);
}
