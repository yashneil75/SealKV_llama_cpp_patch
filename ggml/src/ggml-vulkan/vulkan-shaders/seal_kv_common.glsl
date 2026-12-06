#define GGML_SEAL_KV_GLSL
#include "../../ggml-seal-kv.h"

const uint PREFIX = GGML_SEAL_KV_PREFIX;
const uint BLOCK = GGML_SEAL_KV_BLOCK;
const uint LAG = GGML_SEAL_KV_LAG;

const float gaussian[64] = float[64](
#include "../../ggml-seal-kv-codebook.inc"
);

float cptc_value(uint w) {
    uint h = (((231u*w) & 1023u) >> 4) + (((312u*w) & 1023u) >> 4);
    return h < 64 ? -gaussian[h] : gaussian[126 - h];
}

uint dense_offset(uint pos, uint head, uint dim, uint heads, uint ring) {
    uint slot = pos < PREFIX ? pos : PREFIX + (pos - PREFIX) % ring;
    return (slot * heads + head) * (dim / 2);
}

uint mean_words(uint dim) {
    return 1 + dim / 8;
}

uint residual_words(uint dim, uint bits) {
    return 1 + dim * bits / 32;
}

uint block_words(uint dim, uint bits) {
    return mean_words(dim) + BLOCK * residual_words(dim, bits);
}

uint sealed_offset(uint pos, uint head, uint dim, uint heads, uint ring, uint bits) {
    return (PREFIX + ring) * heads * (dim / 2) +
        (((pos - PREFIX) / BLOCK) * heads + head) * block_words(dim, bits);
}

float rotation_sign(uint d, uint dim) {
    uint x = (d & (dim / 2 - 1)) + 1;
    x = (x ^ (x >> 16)) * 0x45d9f3bu;
    x = (x ^ (x >> 16)) * 0x45d9f3bu;
    return ((x ^ (x >> 16) ^ (d / (dim / 2))) & 1) != 0 ? -1.0 : 1.0;
}

float rotation_scale(uint dim) {
    return dim == 64 ? 0.125 : 0.08838834764831845;
}

float bf16_float(uint x) {
    return uintBitsToFloat(x << 16);
}

uint float_bf16(float x) {
    uint u = floatBitsToUint(x);
    return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}
