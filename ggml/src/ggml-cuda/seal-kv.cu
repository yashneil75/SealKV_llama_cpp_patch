#include "seal-kv.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "ggml-seal-kv-gpu.h"

namespace {

using namespace seal_kv_gpu;

__global__ void store_kernel(seal_kv_store_args p, const float * x, const int * positions, unsigned * cache) {
    __shared__ float features[threads];
    store(p, x, positions, cache, features, blockIdx.x, blockIdx.y, threadIdx.x);
}

template<unsigned Bits>
__global__ void encode_kernel(seal_kv_encode_args p, const int * positions, unsigned * cache) {
    __shared__ encode_work<Bits> work;
    encode<Bits>(p, positions, cache, work, blockIdx.x, blockIdx.y, blockIdx.z, threadIdx.x);
}

template<unsigned Dim, unsigned KBits, unsigned VBits>
__global__ void attention_kernel(seal_kv_attn_args p, const float * q, const unsigned * k, const unsigned * v,
        const int * positions, float * dst, float * split) {
    __shared__ attn_work<Dim> work;
    attention<Dim,KBits,VBits>(p, q, k, v, positions, dst, split, work, blockIdx.x, blockIdx.y, blockIdx.z, threadIdx.x);
}

__global__ void merge_kernel(seal_kv_merge_args p, const float * split, float * dst) {
    __shared__ merge_work work;
    merge(p, split, dst, work, blockIdx.x, threadIdx.x);
}

template<unsigned Dim>
void launch_attention(ggml_backend_cuda_context & ctx, ggml_tensor * dst, seal_kv_attn_args p, float * split) {
    const unsigned kb = ggml_get_op_params_i32(dst, 2);
    const unsigned vb = ggml_get_op_params_i32(dst, 3);
    const dim3 grid(p.q_heads, unsigned(dst->ne[2]), p.splits);
    auto kernel = kb == 2 ? attention_kernel<Dim,2,2> : vb == 2 ? attention_kernel<Dim,4,2> : attention_kernel<Dim,4,4>;
    kernel<<<grid, threads, 0, ctx.stream()>>>(p, static_cast<const float *>(dst->src[0]->data),
            static_cast<const unsigned *>(dst->src[1]->data), static_cast<const unsigned *>(dst->src[2]->data),
            static_cast<const int *>(dst->src[3]->data), static_cast<float *>(dst->data), split);
}

} // namespace

void ggml_cuda_op_seal_kv_store(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const auto * x = dst->src[0];
    const seal_kv_store_args p{unsigned(x->ne[0]), unsigned(x->ne[1]), unsigned(ggml_get_op_params_i32(dst, 0)),
        unsigned(x->nb[1]/sizeof(float)), unsigned(x->nb[2]/sizeof(float))};
    const dim3 grid(unsigned(x->ne[2]), p.heads);
    store_kernel<<<grid, seal_kv_gpu::threads, 0, ctx.stream()>>>(p, static_cast<const float *>(x->data),
            static_cast<const int *>(dst->src[1]->data), static_cast<unsigned *>(dst->data));
}

void ggml_cuda_op_seal_kv_encode(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const auto * positions = dst->src[0];
    const seal_kv_encode_args p{unsigned(ggml_get_op_params_i32(dst, 0)), unsigned(ggml_get_op_params_i32(dst, 1)),
        unsigned(ggml_get_op_params_i32(dst, 2)), unsigned(dst->ne[0]), unsigned(dst->nb[1]/sizeof(unsigned))};
    const dim3 grid(unsigned(positions->ne[0]), p.heads, unsigned(dst->ne[1]));
    const auto * pos = static_cast<const int *>(positions->data);
    auto * cache = static_cast<unsigned *>(dst->data);
    if (ggml_get_op_params_i32(dst, 3) == 4) {
        encode_kernel<4><<<grid, seal_kv_gpu::threads, 0, ctx.stream()>>>(p, pos, cache);
    } else {
        encode_kernel<2><<<grid, seal_kv_gpu::threads, 0, ctx.stream()>>>(p, pos, cache);
    }
}

void ggml_cuda_op_seal_kv_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const auto * q = dst->src[0];
    const unsigned dim = q->ne[0];
    const unsigned tokens = q->ne[2];
    const auto plan = seal_kv_split_plan(ggml_get_op_params_i32(dst, 0), tokens);
    const seal_kv_attn_args p{unsigned(q->ne[1]), unsigned(ggml_get_op_params_i32(dst, 4)),
        unsigned(ggml_get_op_params_i32(dst, 1)), unsigned(q->nb[1]/sizeof(float)), unsigned(q->nb[2]/sizeof(float)),
        plan.count, plan.chunk, ggml_get_op_params_f32(dst, 5)};
    const unsigned rows = tokens*p.q_heads;
    ggml_cuda_pool_alloc<float> split(ctx.pool());
    if (plan.count > 1) {
        split.alloc(size_t(rows) * plan.count * (dim+2));
    }
    if (dim == 128) {
        launch_attention<128>(ctx, dst, p, split.get());
    } else {
        launch_attention<64>(ctx, dst, p, split.get());
    }
    if (plan.count > 1) {
        merge_kernel<<<rows, seal_kv_gpu::threads, 0, ctx.stream()>>>({dim, plan.count}, split.get(),
                static_cast<float *>(dst->data));
    }
}
#endif
