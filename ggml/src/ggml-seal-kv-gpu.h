#pragma once

struct seal_kv_store_args {
    unsigned dim, heads, ring, head_stride, token_stride;
};

struct seal_kv_encode_args {
    unsigned dim, heads, ring, words, cache_stride;
};

struct seal_kv_attn_args {
    unsigned q_heads, kv_heads, ring, head_stride, token_stride, splits, chunk;
    float scale;
};

struct seal_kv_merge_args {
    unsigned dim, splits;
};

struct seal_kv_split {
    unsigned chunk, count;
};

inline seal_kv_split seal_kv_split_plan(unsigned extent, unsigned tokens) {
    const unsigned minimum = tokens <= 8 ? 128 : 1024;
    const unsigned balanced = (extent + 127) / 128;
    const unsigned chunk = ((minimum > balanced ? minimum : balanced) + 15) & ~15u;
    return {chunk, (extent + chunk - 1) / chunk};
}

#if defined(__METAL_VERSION__) || defined(__CUDACC__)
#if defined(__METAL_VERSION__)
#define GGML_SEAL_KV_GLSL
#define SEAL_INLINE inline
#define SEAL_DEVICE device
#define SEAL_GROUP threadgroup
#define SEAL_THREAD thread
#define SEAL_CONSTANT constant
#define SEAL_F2U(x) as_type<uint>(x)
#define SEAL_U2F(x) as_type<float>(x)
#define SEAL_F16(x) float(half(x))
#define SEAL_SYNC() threadgroup_barrier(mem_flags::mem_threadgroup)
#define SEAL_SHUFFLE(x, offset) simd_shuffle_xor(x, ushort(offset))
#define SEAL_SUM(x) simd_sum(x)
#else
#define SEAL_INLINE __device__ __forceinline__
#define SEAL_DEVICE
#define SEAL_GROUP
#define SEAL_THREAD
#define SEAL_CONSTANT __device__ __constant__
#define SEAL_F2U(x) __float_as_uint(x)
#define SEAL_U2F(x) __uint_as_float(x)
#define SEAL_F16(x) __half2float(__float2half_rn(x))
#define SEAL_SYNC() __syncthreads()
#define SEAL_SHUFFLE(x, offset) ggml_cuda_shfl_xor(x, offset, lanes)
#define SEAL_SUM(x) seal_warp_sum(x)
#endif

#include "ggml-seal-kv.h"

namespace seal_kv_gpu {

SEAL_CONSTANT const float gaussian[64] = {
#include "ggml-seal-kv-codebook.inc"
};

constexpr unsigned threads = 128;
#if defined(__METAL_VERSION__)
constexpr unsigned lanes = 32;
#else
constexpr unsigned lanes = ggml_cuda_get_physical_warp_size();
#endif
constexpr unsigned subgroups = threads / lanes;
constexpr unsigned prefix = GGML_SEAL_KV_PREFIX;
constexpr unsigned lag = GGML_SEAL_KV_LAG;
constexpr unsigned block = GGML_SEAL_KV_BLOCK;

#if !defined(__METAL_VERSION__)
SEAL_INLINE float seal_warp_sum(float x) {
    for (unsigned shift = lanes / 2; shift > 0; shift /= 2) {
        x += SEAL_SHUFFLE(x, shift);
    }
    return x;
}
#endif

SEAL_INLINE float centroid(unsigned w) {
    const unsigned h = (((231u*w) & 1023u) >> 4) + (((312u*w) & 1023u) >> 4);
    return h < 64 ? -gaussian[h] : gaussian[126 - h];
}

SEAL_INLINE float bf16_float(unsigned x) {
    return SEAL_U2F(x << 16);
}

SEAL_INLINE unsigned float_bf16(float x) {
    const unsigned u = SEAL_F2U(x);
    return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}

SEAL_INLINE float rotation_sign(unsigned d, unsigned dim) {
    unsigned x = (d & (dim / 2 - 1)) + 1;
    x = (x ^ (x >> 16)) * 0x45d9f3bu;
    x = (x ^ (x >> 16)) * 0x45d9f3bu;
    return ((x ^ (x >> 16) ^ (d / (dim / 2))) & 1) ? -1.0f : 1.0f;
}

SEAL_INLINE float rotation_scale(unsigned dim) {
    return dim == 64 ? 0.125f : 0.08838834764831845f;
}

SEAL_INLINE unsigned dense_offset(unsigned pos, unsigned head, unsigned dim, unsigned heads, unsigned ring) {
    const unsigned slot = pos < prefix ? pos : prefix + (pos - prefix) % ring;
    return (slot * heads + head) * (dim / 2);
}

SEAL_INLINE unsigned sealed_offset(unsigned pos, unsigned head, unsigned dim, unsigned heads, unsigned ring, unsigned words) {
    return (prefix + ring) * heads * (dim / 2) + (((pos - prefix) / block) * heads + head) * words;
}

SEAL_INLINE float dense_value(SEAL_DEVICE const unsigned * row, unsigned d) {
    return bf16_float(row[d/2] >> (16 * (d & 1)));
}

SEAL_INLINE float mean_value(SEAL_DEVICE const unsigned * row, unsigned d, float scale) {
    return float(int((row[1 + d/8] >> (4*(d%8))) & 15) - 8) * scale;
}

SEAL_INLINE void hadamard(SEAL_GROUP float * a, unsigned dim, unsigned i) {
    SEAL_SYNC();
    for (unsigned step = 1; step < dim; step *= 2) {
        const float x = a[i];
        const float y = a[i ^ step];
        SEAL_SYNC();
        a[i] = (i & step) ? y - x : x + y;
        SEAL_SYNC();
    }
}

SEAL_INLINE void store(seal_kv_store_args p, SEAL_DEVICE const float * x, SEAL_DEVICE const int * positions,
        SEAL_DEVICE unsigned * cache, SEAL_GROUP float * features, unsigned token, unsigned head, unsigned i) {
    features[i] = i < p.dim ? x[token*p.token_stride + head*p.head_stride + i] : 0.0f;
    hadamard(features, p.dim, i);
    if (2*i < p.dim) {
        const unsigned d = 2*i;
        const float s = rotation_scale(p.dim);
        cache[dense_offset(positions[token], head, p.dim, p.heads, p.ring) + i] =
            float_bf16(features[d] * s * rotation_sign(d, p.dim)) |
            (float_bf16(features[d+1] * s * rotation_sign(d+1, p.dim)) << 16);
    }
}

template<unsigned Bits>
struct encode_work {
    static constexpr unsigned states = 1024u >> Bits;
    static constexpr unsigned symbols = 32u / Bits;
    float x[threads];
    float tmp[threads];
    float costs[2][states];
    float book[1024];
    unsigned trace[states * threads / symbols];
    unsigned boundary;
};

template<unsigned Bits>
SEAL_INLINE void encode(seal_kv_encode_args p, SEAL_DEVICE const int * positions, SEAL_DEVICE unsigned * base,
        SEAL_GROUP encode_work<Bits> & work, unsigned token, unsigned head, unsigned batch, unsigned i) {
    const unsigned current = positions[token];
    if (current < prefix + lag) {
        return;
    }
    constexpr unsigned states = encode_work<Bits>::states;
    constexpr unsigned symbols = encode_work<Bits>::symbols;
    constexpr unsigned alphabet = 1u << Bits;
    constexpr unsigned states_per_thread = (states + threads - 1) / threads;
    const float inf = SEAL_U2F(0x7f800000u);
    const unsigned pos = current - lag;
    const unsigned offset = (pos - prefix) % block;
    const unsigned mean_words = 1 + p.dim/8;
    const unsigned residual_words = 1 + p.dim/symbols;
    const unsigned block_words = mean_words + block * residual_words;
    const unsigned record = sealed_offset(pos, head, p.dim, p.heads, p.ring, block_words);
    if (record + block_words > p.words) {
        return;
    }
    SEAL_DEVICE unsigned * cache = base + batch*p.cache_stride;
    float mean = 0.0f;
    if (i < p.dim) {
        for (unsigned j = 0; j < block; ++j) {
            mean += dense_value(cache + dense_offset(pos - offset + j, head, p.dim, p.heads, p.ring), i);
        }
        mean /= float(block);
    }
    work.tmp[i] = fabs(mean);
    SEAL_SYNC();
    for (unsigned step = threads / 2; step > 0; step /= 2) {
        if (i < step) {
            work.tmp[i] = fmax(work.tmp[i], work.tmp[i+step]);
        }
        SEAL_SYNC();
    }
    const unsigned mean_scale = float_bf16(work.tmp[0] / 7.0f);
    const float ms = bf16_float(mean_scale);
    const int code = int(fmax(-8.0f, fmin(7.0f, rint(mean / fmax(ms, 1e-30f)))));
    if (offset == 0) {
        work.x[i] = float(code + 8);
        SEAL_SYNC();
        if (i < p.dim/8) {
            unsigned word = 0;
            for (unsigned d = 0; d < 8; ++d) {
                word |= unsigned(work.x[8*i+d]) << (4*d);
            }
            cache[record + 1 + i] = word;
        }
        if (i == 0) {
            cache[record] = mean_scale;
        }
        SEAL_SYNC();
    }
    const float e = i < p.dim ? dense_value(cache + dense_offset(pos, head, p.dim, p.heads, p.ring), i) - code*ms : 0.0f;
    work.x[i] = e;
    SEAL_SYNC();
    for (unsigned step = threads / 2; step > 0; step /= 2) {
        if (i < step) {
            work.x[i] += work.x[i+step];
        }
        SEAL_SYNC();
    }
    const float centered = i < p.dim ? e - work.x[0] / p.dim : 0.0f;
    SEAL_SYNC();
    work.tmp[i] = centered*centered;
    SEAL_SYNC();
    for (unsigned step = threads / 2; step > 0; step /= 2) {
        if (i < step) {
            work.tmp[i] += work.tmp[i+step];
        }
        SEAL_SYNC();
    }
    const float rho = sqrt(fmax(work.tmp[0] / p.dim, 1e-24f));
    work.x[i] = SEAL_F16(fmax(-65504.0f, fmin(65504.0f, e*(2.0f/rho))));
    for (unsigned w = i; w < 1024; w += threads) {
        work.book[w] = centroid(w);
    }
    if (i == 0) {
        work.boundary = 0;
    }
    SEAL_SYNC();
    for (unsigned pass = 0; pass < 3; ++pass) {
        const bool close = pass == 2;
        const bool reverse = pass == 1;
        const unsigned steps = close ? p.dim : GGML_SEAL_KV_BOUNDARY_STEPS;
        for (unsigned s = i; s < states; s += threads) {
            work.costs[0][s] = !close || s == work.boundary ? 0.0f : inf;
        }
        unsigned packed[states_per_thread] = {};
        SEAL_SYNC();
        for (unsigned j = 0; j < steps; ++j) {
            const unsigned d = close ? j : reverse ? steps-1-j : p.dim-steps+j;
            const unsigned plane = j & 1;
            for (unsigned s = i; s < states; s += threads) {
                float best = inf;
                unsigned symbol = 0;
                for (unsigned c = 0; c < alphabet; ++c) {
                    const unsigned w = reverse ? s + c*states : s*alphabet + c;
                    const unsigned next = reverse ? w >> Bits : w & (states-1);
                    const float diff = work.x[d] - work.book[w];
                    const float error = work.costs[plane][next] + diff*diff;
                    if (error < best) {
                        best = error;
                        symbol = c;
                    }
                }
                work.costs[1-plane][s] = best;
                if (close) {
                    const unsigned shift = d % symbols;
                    packed[s/threads] |= symbol << (shift*Bits);
                    if (shift == symbols-1) {
                        work.trace[(d/symbols)*states + s] = packed[s/threads];
                        packed[s/threads] = 0;
                    }
                }
            }
            SEAL_SYNC();
        }
        if (pass == 0) {
            for (unsigned s = i; s < states; s += threads) {
                work.trace[s] = SEAL_F2U(work.costs[0][s]);
            }
        } else if (reverse && i == 0) {
            float best = inf;
            for (unsigned s = 0; s < states; ++s) {
                const float value = SEAL_U2F(work.trace[s]) + work.costs[0][s];
                if (value < best) {
                    best = value;
                    work.boundary = s;
                }
            }
        }
        SEAL_SYNC();
    }
    if (i == 0) {
        SEAL_DEVICE unsigned * out = cache + record + mean_words + offset*residual_words;
        out[0] = float_bf16(0.5f*rho);
        unsigned s = work.boundary;
        unsigned packed = 0;
        for (int d = int(p.dim)-1; d >= 0; --d) {
            const unsigned word = unsigned(d)/symbols;
            const unsigned shift = (unsigned(d)%symbols)*Bits;
            const unsigned symbol = (work.trace[word*states+s] >> shift) & (alphabet-1);
            packed |= symbol << shift;
            s = ((s << Bits) | symbol) & (states-1);
            if (shift == 0) {
                out[1+word] = packed;
                packed = 0;
            }
        }
    }
}

template<unsigned Dim>
SEAL_INLINE void rotate(SEAL_THREAD float * x, unsigned lane, bool inverse) {
    constexpr unsigned channels = Dim / lanes;
    if (inverse) {
        for (unsigned j = 0; j < channels; ++j) {
            x[j] *= rotation_sign(lane + j*lanes, Dim);
        }
    }
    for (unsigned step = 1; step < lanes; step *= 2) {
        for (unsigned j = 0; j < channels; ++j) {
            const float y = SEAL_SHUFFLE(x[j], step);
            x[j] = (lane & step) ? y - x[j] : x[j] + y;
        }
    }
    for (unsigned step = 1; step < channels; step *= 2) {
        for (unsigned i = 0; i < channels; i += 2*step) {
            for (unsigned j = i; j < i+step; ++j) {
                const float a = x[j];
                const float b = x[j+step];
                x[j] = a + b;
                x[j+step] = a - b;
            }
        }
    }
    for (unsigned j = 0; j < channels; ++j) {
        x[j] *= rotation_scale(Dim) * (inverse ? 1.0f : rotation_sign(lane + j*lanes, Dim));
    }
}

template<unsigned Dim, unsigned Bits>
SEAL_INLINE float residual(SEAL_DEVICE const unsigned * row, SEAL_GROUP const float * book, unsigned d) {
    constexpr unsigned words = Dim*Bits/32;
    const unsigned word = d*Bits/32;
    const unsigned shift = d*Bits%32;
    unsigned w = row[1+word] >> shift;
    if (shift > 22) {
        w |= row[1+(word+1)%words] << (32-shift);
    }
    return book[w & 1023];
}

template<unsigned Dim>
struct attn_work {
    float book[1024];
    float values[subgroups][Dim + 2];
};

template<unsigned Dim, unsigned KBits, unsigned VBits>
SEAL_INLINE void attention(seal_kv_attn_args p, SEAL_DEVICE const float * q, SEAL_DEVICE const unsigned * k,
        SEAL_DEVICE const unsigned * v, SEAL_DEVICE const int * positions, SEAL_DEVICE float * out,
        SEAL_DEVICE float * partial, SEAL_GROUP attn_work<Dim> & shared, unsigned q_head, unsigned token, unsigned split, unsigned i) {
    constexpr unsigned channels = Dim / lanes;
    constexpr unsigned kw = 1 + Dim*KBits/32;
    constexpr unsigned vw = 1 + Dim*VBits/32;
    constexpr unsigned mw = 1 + Dim/8;
    const float neg_inf = SEAL_U2F(0xff800000u);
    const unsigned lane = i % lanes;
    const unsigned group = i / lanes;
    const unsigned head = q_head / (p.q_heads / p.kv_heads);
    const unsigned first = split*p.chunk;
    const unsigned end = positions[token] + 1;
    const unsigned stop = min(first + p.chunk, end);
    const unsigned boundary = end < prefix + lag ? prefix : prefix + ((end-prefix-lag)/block)*block;
    if (first < boundary && stop > prefix && first < stop) {
        for (unsigned w = i; w < 1024; w += threads) {
            shared.book[w] = centroid(w);
        }
        SEAL_SYNC();
    }
    float query[channels];
    float result[channels] = {};
    for (unsigned j = 0; j < channels; ++j) {
        query[j] = q[token*p.token_stride + q_head*p.head_stride + lane+j*lanes];
    }
    rotate<Dim>(query, lane, false);
    float max_score = neg_inf;
    float denom = 0.0f;
    for (unsigned pos = first + group*block; pos < stop; pos += subgroups*block) {
        const bool coded = pos >= prefix && pos < boundary;
        unsigned km = 0;
        unsigned vm = 0;
        float k_mean = 0.0f;
        float v_mean[channels];
        if (coded) {
            km = sealed_offset(pos, head, Dim, p.kv_heads, p.ring, mw + block*kw);
            vm = sealed_offset(pos, head, Dim, p.kv_heads, p.ring, mw + block*vw);
            const float ks = bf16_float(k[km]);
            const float vs = bf16_float(v[vm]);
            for (unsigned j = 0; j < channels; ++j) {
                const unsigned d = lane+j*lanes;
                k_mean += query[j]*mean_value(k+km, d, ks);
                v_mean[j] = mean_value(v+vm, d, vs);
            }
            k_mean = SEAL_SUM(k_mean);
        }
        const unsigned count = min(block, stop-pos);
        float scores[block];
        float new_max = max_score;
        for (unsigned t = 0; t < count; ++t) {
            SEAL_DEVICE const unsigned * kr = k + (coded ? km+mw+t*kw : dense_offset(pos+t, head, Dim, p.kv_heads, p.ring));
            float score = 0.0f;
            for (unsigned j = 0; j < channels; ++j) {
                const unsigned d = lane+j*lanes;
                score += query[j] * (coded ? residual<Dim,KBits>(kr, shared.book, d) : dense_value(kr, d));
            }
            score = SEAL_SUM(score);
            scores[t] = (coded ? score*bf16_float(kr[0]) + k_mean : score) * p.scale;
            new_max = fmax(new_max, scores[t]);
        }
        const float rescale = exp(max_score-new_max);
        max_score = new_max;
        for (unsigned j = 0; j < channels; ++j) {
            result[j] *= rescale;
        }
        float weight_sum = 0.0f;
        for (unsigned t = 0; t < count; ++t) {
            SEAL_DEVICE const unsigned * vr = v + (coded ? vm+mw+t*vw : dense_offset(pos+t, head, Dim, p.kv_heads, p.ring));
            float w = exp(scores[t]-max_score);
            weight_sum += w;
            w *= coded ? bf16_float(vr[0]) : 1.0f;
            for (unsigned j = 0; j < channels; ++j) {
                const unsigned d = lane+j*lanes;
                result[j] += w * (coded ? residual<Dim,VBits>(vr, shared.book, d) : dense_value(vr, d));
            }
        }
        denom = denom*rescale + weight_sum;
        if (coded) {
            for (unsigned j = 0; j < channels; ++j) {
                result[j] += weight_sum*v_mean[j];
            }
        }
    }
    for (unsigned j = 0; j < channels; ++j) {
        shared.values[group][lane+j*lanes] = result[j];
    }
    if (lane == 0) {
        shared.values[group][Dim] = max_score;
        shared.values[group][Dim+1] = denom;
    }
    SEAL_SYNC();
    if (group != 0) {
        return;
    }
    max_score = neg_inf;
    denom = 0.0f;
    for (unsigned s = 0; s < subgroups; ++s) {
        max_score = fmax(max_score, shared.values[s][Dim]);
    }
    for (unsigned j = 0; j < channels; ++j) {
        result[j] = 0.0f;
    }
    if (first < stop) {
        for (unsigned s = 0; s < subgroups; ++s) {
            const float w = exp(shared.values[s][Dim]-max_score);
            denom += w*shared.values[s][Dim+1];
            for (unsigned j = 0; j < channels; ++j) {
                result[j] += w*shared.values[s][lane+j*lanes];
            }
        }
    }
    const unsigned row = token*p.q_heads + q_head;
    if (p.splits == 1) {
        rotate<Dim>(result, lane, true);
        for (unsigned j = 0; j < channels; ++j) {
            out[row*Dim + lane+j*lanes] = result[j]/denom;
        }
    } else {
        SEAL_DEVICE float * target = partial + (row*p.splits + split)*(Dim+2);
        for (unsigned j = 0; j < channels; ++j) {
            target[lane+j*lanes] = result[j];
        }
        if (lane == 0) {
            target[Dim] = max_score;
            target[Dim+1] = denom;
        }
    }
}

struct merge_work {
    float weights[128];
    float values[threads];
    float denom;
};

SEAL_INLINE void merge(seal_kv_merge_args p, SEAL_DEVICE const float * partial, SEAL_DEVICE float * out,
        SEAL_GROUP merge_work & work, unsigned row, unsigned i) {
    const unsigned stride = p.dim + 2;
    partial += row*p.splits*stride;
    if (i == 0) {
        float m = SEAL_U2F(0xff800000u);
        for (unsigned s = 0; s < p.splits; ++s) {
            m = fmax(m, partial[s*stride+p.dim]);
        }
        float d = 0.0f;
        for (unsigned s = 0; s < p.splits; ++s) {
            work.weights[s] = exp(partial[s*stride+p.dim]-m);
            d += work.weights[s]*partial[s*stride+p.dim+1];
        }
        work.denom = d;
    }
    SEAL_SYNC();
    float sum = 0.0f;
    if (i < p.dim) {
        for (unsigned s = 0; s < p.splits; ++s) {
            sum += work.weights[s]*partial[s*stride+i];
        }
    }
    work.values[i] = sum * rotation_sign(i, p.dim);
    hadamard(work.values, p.dim, i);
    if (i < p.dim) {
        out[row*p.dim+i] = work.values[i] * rotation_scale(p.dim) / work.denom;
    }
}

} // namespace seal_kv_gpu

#undef SEAL_INLINE
#undef SEAL_DEVICE
#undef SEAL_GROUP
#undef SEAL_THREAD
#undef SEAL_CONSTANT
#undef SEAL_F2U
#undef SEAL_U2F
#undef SEAL_F16
#undef SEAL_SYNC
#undef SEAL_SHUFFLE
#undef SEAL_SUM
#if defined(__METAL_VERSION__)
#undef GGML_SEAL_KV_GLSL
#endif
#endif
