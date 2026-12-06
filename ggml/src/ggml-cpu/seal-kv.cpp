#include "ggml-cpu-impl.h"
#include "ggml-impl.h"
#include "ggml-seal-kv.h"
#include "ops.h"
#include "simd-mappings.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace {

constexpr int max_dim = 128;
constexpr int block = GGML_SEAL_KV_BLOCK;
constexpr int prefix = GGML_SEAL_KV_PREFIX;

constexpr float gaussian_cells[64] = {
#include "ggml-seal-kv-codebook.inc"
};

struct codebook {
    float values[1024];

    codebook() {
        for (uint32_t w = 0; w < 1024; ++w) {
            const uint32_t h = (((231 * w) & 1023) >> 4) + (((312 * w) & 1023) >> 4);
            values[w] = h < 64 ? -gaussian_cells[h] : gaussian_cells[126 - h];
        }
    }
};

const codebook book;

float sign(int channel, int dim) {
    uint32_t x = (channel & (dim / 2 - 1)) + 1;
    x = (x ^ (x >> 16)) * 0x45d9f3bu;
    x = (x ^ (x >> 16)) * 0x45d9f3bu;
    return ((x ^ (x >> 16) ^ (channel / (dim / 2))) & 1) ? -1.0f : 1.0f;
}

void rotate(float * x, int dim, bool inverse) {
    const float scale = dim == 64 ? 0.125f : 0.08838834764831845f;
    if (inverse) {
        for (int d = 0; d < dim; ++d) {
            x[d] *= sign(d, dim);
        }
    }
    for (int stride = 1; stride < dim; stride *= 2) {
        for (int i = 0; i < dim; i += 2 * stride) {
            for (int j = i; j < i + stride; ++j) {
                const float a = x[j];
                const float b = x[j + stride];
                x[j] = a + b;
                x[j + stride] = a - b;
            }
        }
    }
    for (int d = 0; d < dim; ++d) {
        x[d] *= scale * (inverse ? 1.0f : sign(d, dim));
    }
}

float sum_tree(float * x, int dim) {
    for (int step = dim / 2; step > 0; step /= 2) {
        for (int d = 0; d < step; ++d) {
            x[d] += x[d+step];
        }
    }
    return x[0];
}

float from_bf16(uint32_t x) {
    return GGML_BF16_TO_FP32(ggml_bf16_t{uint16_t(x)});
}

uint32_t to_bf16(float x) {
    return GGML_FP32_TO_BF16(x).bits;
}

const float * row(const ggml_tensor * x, int head, int token) {
    return reinterpret_cast<const float *>(static_cast<const char *>(x->data) + head*x->nb[1] + token*x->nb[2]);
}

struct cache_view {
    int dim;
    int heads;
    int ring;
    int bits;

    size_t dense(int pos, int head) const {
        const size_t slot = pos < prefix ? pos : prefix + (pos - prefix) % ring;
        return (slot * heads + head) * (dim / 2);
    }

    size_t sealed(int pos, int head) const {
        return size_t(prefix + ring) * heads * (dim / 2) +
               (size_t((pos - prefix) / block) * heads + head) * ggml_seal_kv_block_words(dim, bits);
    }

    int residual_words() const { return 1 + ggml_seal_kv_code_words(dim, bits); }
};

float dense_value(const uint32_t * row, int d) {
    return from_bf16(row[d/2] >> (16 * (d % 2)));
}

float mean_value(const uint32_t * means, int d, float scale) {
    const int q = (means[1 + d/8] >> (4 * (d % 8))) & 15;
    return scale * (q - 8);
}

float residual_value(const uint32_t * row, int d, const cache_view & view) {
    const int bit = d * view.bits;
    const int word = bit / 32;
    const int shift = bit % 32;
    uint32_t w = row[1 + word] >> shift;
    if (shift > 22) {
        w |= row[1 + (word + 1) % (view.residual_words() - 1)] << (32 - shift);
    }
    return book.values[w & 1023];
}

template<int bits>
void encode(const float * x, int dim, uint32_t * codes) {
    constexpr int nstates = 1 << (10 - bits);
    constexpr int alphabet = 1 << bits;
    constexpr int mask = nstates - 1;
    constexpr float inf = std::numeric_limits<float>::infinity();
    float cost[nstates];
    float next[nstates];
    float entry[nstates];
    uint8_t history[max_dim][nstates];
    int boundary = 0;

    // Pick a boundary from its two neighboring windows, then solve the closed path.
    for (int pass = 0; pass < 3; ++pass) {
        const bool close = pass == 2;
        const bool reverse = pass == 1;
        const int steps = close ? dim : GGML_SEAL_KV_BOUNDARY_STEPS;
        for (int s = 0; s < nstates; ++s) {
            cost[s] = !close || s == boundary ? 0.0f : inf;
        }
        for (int step = 0; step < steps; ++step) {
            const int d = close ? step : reverse ? steps - 1 - step : dim - steps + step;
            for (int s = 0; s < nstates; ++s) {
                float best = inf;
                int choice = 0;
                for (int symbol = 0; symbol < alphabet; ++symbol) {
                    const int w = reverse ? s + symbol * nstates : s * alphabet + symbol;
                    const int neighbor = reverse ? w >> bits : w & mask;
                    const float diff = x[d] - book.values[w];
                    const float error = cost[neighbor] + diff * diff;
                    if (error < best) {
                        choice = symbol;
                        best = error;
                    }
                }
                next[s] = best;
                if (close) {
                    history[d][s] = uint8_t(choice);
                }
            }
            std::copy_n(next, nstates, cost);
        }
        if (pass == 0) {
            std::copy_n(cost, nstates, entry);
        } else if (reverse) {
            for (int s = 0; s < nstates; ++s) {
                cost[s] += entry[s];
            }
            boundary = int(std::min_element(cost, cost + nstates) - cost);
        }
    }
    std::fill_n(codes, ggml_seal_kv_code_words(dim, bits), 0);
    int state = boundary;
    for (int d = dim - 1; d >= 0; --d) {
        const uint32_t symbol = history[d][state];
        codes[d * bits / 32] |= symbol << (d * bits % 32);
        state = ((state << bits) | symbol) & mask;
    }
}

void seal(uint32_t * cache, const cache_view & view, int pos, int head) {
    const int first = pos - (pos - prefix) % block;
    uint32_t * record = cache + view.sealed(pos, head);
    float residual[max_dim];
    float peak = 0.0f;
    for (int d = 0; d < view.dim; ++d) {
        float sum = 0.0f;
        for (int i = first; i < first + block; ++i) {
            sum += dense_value(cache + view.dense(i, head), d);
        }
        residual[d] = sum / block;
        peak = std::max(peak, std::abs(residual[d]));
    }

    const uint32_t mean_scale = to_bf16(peak / 7.0f);
    const float scale = from_bf16(mean_scale);
    const uint32_t * dense = cache + view.dense(pos, head);
    for (int d = 0; d < view.dim; d += 8) {
        uint32_t packed = 0;
        for (int j = 0; j < 8; ++j) {
            const int q = int(std::clamp(std::nearbyint(residual[d+j] / std::max(scale, 1e-30f)), -8.0f, 7.0f));
            packed |= uint32_t(q + 8) << (4 * j);
            const float e = dense_value(dense, d+j) - q * scale;
            residual[d+j] = e;
        }
        if (pos == first) {
            record[1 + d/8] = packed;
        }
    }
    if (pos == first) {
        record[0] = mean_scale;
    }
    float stats[max_dim];
    std::copy_n(residual, view.dim, stats);
    const float mean = sum_tree(stats, view.dim) / view.dim;
    for (int d = 0; d < view.dim; ++d) {
        const float centered = residual[d] - mean;
        stats[d] = centered * centered;
    }
    const float stddev = std::sqrt(std::max(sum_tree(stats, view.dim) / view.dim, 1e-24f));
    uint32_t * encoded = record + ggml_seal_kv_mean_words(view.dim) + (pos - first) * view.residual_words();
    encoded[0] = to_bf16(stddev * 0.5f);
    for (int d = 0; d < view.dim; ++d) {
        residual[d] = GGML_CPU_FP16_TO_FP32(GGML_CPU_FP32_TO_FP16(std::clamp(residual[d] * (2.0f / stddev), -65504.0f, 65504.0f)));
    }
    if (view.bits == 4) {
        encode<4>(residual, view.dim, encoded + 1);
    } else {
        encode<2>(residual, view.dim, encoded + 1);
    }
}

} // namespace

void ggml_compute_forward_seal_kv_store(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0];
    const int * positions = static_cast<const int *>(dst->src[1]->data);
    const int dim = int(x->ne[0]);
    const int heads = int(x->ne[1]);
    const cache_view view{dim, heads, ggml_get_op_params_i32(dst, 0), ggml_get_op_params_i32(dst, 1)};
    auto * cache = static_cast<uint32_t *>(dst->data);
    for (int i = params->ith; i < x->ne[2] * heads; i += params->nth) {
        const int token = i / heads;
        const int head = i % heads;
        float values[max_dim];
        std::copy_n(row(x, head, token), dim, values);
        rotate(values, dim, false);
        uint32_t * dense = cache + view.dense(positions[token], head);
        for (int d = 0; d < dim; d += 2) {
            dense[d/2] = to_bf16(values[d]) | (to_bf16(values[d+1]) << 16);
        }
    }
}

void ggml_compute_forward_seal_kv_encode(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * positions = dst->src[0];
    const auto * indices = static_cast<const int32_t *>(positions->data);
    const int tokens = int(positions->ne[0]);
    if (indices[tokens - 1] < prefix + GGML_SEAL_KV_LAG) {
        return;
    }
    const cache_view view{ggml_get_op_params_i32(dst, 0), ggml_get_op_params_i32(dst, 1),
        ggml_get_op_params_i32(dst, 2), ggml_get_op_params_i32(dst, 3)};
    const int rows = tokens * view.heads;
    const int record_words = ggml_seal_kv_block_words(view.dim, view.bits);
    auto * cache = static_cast<uint32_t *>(dst->data);
    for (int64_t i = params->ith; i < dst->ne[1] * rows; i += params->nth) {
        const int pos = indices[i % rows / view.heads] - GGML_SEAL_KV_LAG;
        const int head = i % view.heads;
        if (pos >= prefix && view.sealed(pos, head) + record_words <= uint64_t(dst->ne[0])) {
            seal(cache + (i / rows) * (dst->nb[1] / sizeof(uint32_t)), view, pos, head);
        }
    }
}

void ggml_compute_forward_seal_kv_attn(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * q = dst->src[0];
    const auto * k = static_cast<const uint32_t *>(dst->src[1]->data);
    const auto * v = static_cast<const uint32_t *>(dst->src[2]->data);
    const auto * positions = static_cast<const int *>(dst->src[3]->data);
    const int dim = int(q->ne[0]);
    const int nq = int(q->ne[1]);
    const int ring = ggml_get_op_params_i32(dst, 1);
    const int heads = ggml_get_op_params_i32(dst, 4);
    const cache_view kv{dim, heads, ring, ggml_get_op_params_i32(dst, 2)};
    const cache_view vv{dim, heads, ring, ggml_get_op_params_i32(dst, 3)};
    const float scale = ggml_get_op_params_f32(dst, 5);
    for (int i = params->ith; i < q->ne[2] * nq; i += params->nth) {
        const int token = i / nq;
        const int head = i % nq;
        const int kv_head = head / (nq / heads);
        const int end = positions[token] + 1;
        const int boundary = ggml_seal_kv_boundary(end);
        float query[max_dim];
        float accum[max_dim] = {};
        std::copy_n(row(q, head, token), dim, query);
        rotate(query, dim, false);
        float max_score = -std::numeric_limits<float>::infinity();
        float sum = 0.0f;
        for (int pos = 0; pos < end; pos += block) {
            const bool sealed = pos >= prefix && pos < boundary;
            const uint32_t * km = sealed ? k + kv.sealed(pos, kv_head) : nullptr;
            const uint32_t * vm = sealed ? v + vv.sealed(pos, kv_head) : nullptr;
            float k_mean_score = 0.0f;
            if (sealed) {
                const float ms = from_bf16(km[0]);
                for (int d = 0; d < dim; ++d) {
                    k_mean_score += query[d] * mean_value(km, d, ms);
                }
            }
            const int count = std::min(block, end - pos);
            float scores[block];
            float new_max = max_score;
            for (int j = 0; j < count; ++j) {
                const uint32_t * kr = sealed ? km + ggml_seal_kv_mean_words(dim) + j*kv.residual_words() : k + kv.dense(pos+j, kv_head);
                float score = 0.0f;
                for (int d = 0; d < dim; ++d) {
                    score += query[d] * (sealed ? residual_value(kr, d, kv) : dense_value(kr, d));
                }
                scores[j] = scale * (sealed ? score * from_bf16(kr[0]) + k_mean_score : score);
                new_max = std::max(new_max, scores[j]);
            }
            const float rescale = std::exp(max_score - new_max);
            max_score = new_max;
            for (int d = 0; d < dim; ++d) {
                accum[d] *= rescale;
            }
            float block_weight = 0.0f;
            for (int j = 0; j < count; ++j) {
                const uint32_t * vr = sealed ? vm + ggml_seal_kv_mean_words(dim) + j*vv.residual_words() : v + vv.dense(pos+j, kv_head);
                float weight = std::exp(scores[j] - max_score);
                block_weight += weight;
                weight *= sealed ? from_bf16(vr[0]) : 1.0f;
                for (int d = 0; d < dim; ++d) {
                    const float value = sealed ? residual_value(vr, d, vv) : dense_value(vr, d);
                    accum[d] += weight * value;
                }
            }
            sum = sum * rescale + block_weight;
            if (sealed) {
                const float ms = from_bf16(vm[0]);
                for (int d = 0; d < dim; ++d) {
                    accum[d] += block_weight * mean_value(vm, d, ms);
                }
            }
        }
        rotate(accum, dim, true);
        float * out = static_cast<float *>(dst->data) + size_t(i) * dim;
        for (int d = 0; d < dim; ++d) {
            out[d] = accum[d] / sum;
        }
    }
}
