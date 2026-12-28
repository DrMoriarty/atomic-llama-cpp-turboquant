#include "llama-hadamard.h"

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {

// f64 -> f32 with round-to-nearest-even, like a plain C cast
inline float f64_to_f32(double v) {
    return (float) v;
}

inline uint16_t f32_to_bf16_bits(float f) {
    // round to nearest even, like fp32 -> bf16 conversion in the backends
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    u += 0x7FFF + ((u >> 16) & 1);
    return (uint16_t) (u >> 16);
}

inline float bf16_bits_to_f32(uint16_t bits) {
    const uint32_t u = (uint32_t) bits << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// direct f64 -> f16 with round-to-nearest-even (numpy astype semantics)
uint16_t f64_to_f16_bits(double v) {
    uint64_t u;
    std::memcpy(&u, &v, sizeof(u));
    const uint16_t sign = (uint16_t) ((u >> 48) & 0x8000);
    const uint32_t e64  = (uint32_t) ((u >> 52) & 0x7FF);
    const uint64_t m64  = u & 0xFFFFFFFFFFFFULL;

    if (e64 == 0x7FF) {
        // inf stays inf, nan becomes quiet nan
        return (uint16_t) (sign | 0x7C00 | (m64 ? 0x0200 : 0));
    }

    // value = sig * 2^(te - 52), sig carries the implicit bit for normals
    const uint64_t sig = (e64 == 0) ? m64 : (m64 | (1ULL << 52));
    const int32_t  te  = (e64 == 0) ? -1022 : (int32_t) e64 - 1023;

    // round_even drops `shift` least significant bits of sig with round-to-nearest-even
    const auto round_even = [](uint64_t x, uint32_t shift) -> uint64_t {
        if (shift == 0) { return x; }
        if (shift >= 64) { return 0; }
        const uint64_t rem  = x & ((1ULL << shift) - 1);
        const uint64_t half = 1ULL << (shift - 1);
        uint64_t q = x >> shift;
        if (rem > half || (rem == half && (q & 1))) { q++; }
        return q;
    };

    uint32_t exp_bits;
    uint32_t mant;
    if (te < -14) {
        // subnormal f16, grid 2^-24
        const int32_t shift = 28 - te; // 43..66
        const uint64_t k = round_even(sig, (uint32_t) shift);
        if (k >= 1024) {
            exp_bits = 1;  // rounded up to the smallest normal
            mant = 0;
        } else {
            exp_bits = 0;
            mant = (uint32_t) k;
        }
    } else {
        // normal f16: k = round(sig / 2^42), value = k * 2^(te-10)
        const uint64_t k = round_even(sig, 42);
        if (k >= 2048) {
            if (te >= 15) {
                return (uint16_t) (sign | 0x7C00); // overflow to inf
            }
            exp_bits = (uint32_t) te + 16;
            mant = 0;
        } else {
            exp_bits = (uint32_t) te + 15;
            mant = (uint32_t) k - 1024;
        }
    }
    return (uint16_t) (sign | (exp_bits << 10) | mant);
}

inline double f16_bits_to_f64(uint16_t bits) {
    return (double) ggml_fp16_to_fp32((ggml_fp16_t) bits);
}

// unnormalized FWHT along blocks of the f64 buffer, then 1/sqrt(n) scale
// (matches gguf.hadamard_fold._fold_rows with no sign vector)
void fold_blocks_f64(double * data, int64_t n_blocks, int block_size) {
    const double scale = 1.0 / std::sqrt((double) block_size);
    for (int64_t b = 0; b < n_blocks; ++b) {
        double * block = data + b * block_size;
        for (int h = 1; h < block_size; h <<= 1) {
            for (int i = 0; i < block_size; i += 2 * h) {
                double * x = block + i;
                double * y = block + i + h;
                for (int j = 0; j < h; ++j) {
                    const double a = x[j];
                    const double c = y[j];
                    x[j] = a + c;
                    y[j] = a - c;
                }
            }
        }
        for (int j = 0; j < block_size; ++j) {
            block[j] *= scale;
        }
    }
}

// keep the f64 scratch below ~16 MiB
constexpr int64_t FOLD_CHUNK_ELEMS = 2 * 1024 * 1024;

} // namespace

void llama_hadamard_fold_data(
        const void * src, void * dst, enum ggml_type type,
        int64_t n_rows, int64_t ne0, uint32_t block_size) {
    if (block_size == 0 || (block_size & (block_size - 1)) != 0) {
        throw std::runtime_error("hadamard fold: block size must be a power of two");
    }
    if (ne0 % block_size != 0) {
        throw std::runtime_error("hadamard fold: block size does not divide the input dimension");
    }
    if (type != GGML_TYPE_BF16 && type != GGML_TYPE_F16 && type != GGML_TYPE_F32) {
        throw std::runtime_error("hadamard fold: only BF16/F16/F32 sources can be folded");
    }

    // rows fold independently, so chunking at block boundaries keeps the result
    // identical to folding the whole tensor at once
    const int64_t n_blocks = n_rows * (ne0 / block_size);
    const int64_t blocks_per_chunk = std::max<int64_t>(1, FOLD_CHUNK_ELEMS / block_size);

    std::vector<double> scratch;
    scratch.resize(std::min(blocks_per_chunk, n_blocks) * block_size);

    const uint8_t * in = (const uint8_t *) src;
    uint8_t * out = (uint8_t *) dst;
    const size_t elem_size = type == GGML_TYPE_F32 ? 4 : 2;

    for (int64_t start = 0; start < n_blocks; start += blocks_per_chunk) {
        const int64_t count = std::min(blocks_per_chunk, n_blocks - start);
        const size_t raw_off = (size_t) start * block_size * elem_size;
        double * f64 = scratch.data();

        switch (type) {
            case GGML_TYPE_BF16: {
                const uint16_t * rows = (const uint16_t *) (in + raw_off);
                for (int64_t i = 0; i < count * block_size; ++i) {
                    f64[i] = (double) bf16_bits_to_f32(rows[i]);
                }
            } break;
            case GGML_TYPE_F16: {
                const uint16_t * rows = (const uint16_t *) (in + raw_off);
                for (int64_t i = 0; i < count * block_size; ++i) {
                    f64[i] = f16_bits_to_f64(rows[i]);
                }
            } break;
            case GGML_TYPE_F32: {
                const float * rows = (const float *) (in + raw_off);
                for (int64_t i = 0; i < count * block_size; ++i) {
                    f64[i] = (double) rows[i];
                }
            } break;
            default:
                throw std::runtime_error("hadamard fold: unsupported tensor type");
        }

        fold_blocks_f64(f64, count, (int) block_size);

        switch (type) {
            case GGML_TYPE_BF16: {
                uint16_t * rows = (uint16_t *) (out + raw_off);
                for (int64_t i = 0; i < count * block_size; ++i) {
                    rows[i] = f32_to_bf16_bits(f64_to_f32(f64[i]));
                }
            } break;
            case GGML_TYPE_F16: {
                uint16_t * rows = (uint16_t *) (out + raw_off);
                for (int64_t i = 0; i < count * block_size; ++i) {
                    rows[i] = f64_to_f16_bits(f64[i]);
                }
            } break;
            case GGML_TYPE_F32: {
                float * rows = (float *) (out + raw_off);
                for (int64_t i = 0; i < count * block_size; ++i) {
                    rows[i] = f64_to_f32(f64[i]);
                }
            } break;
            default:
                throw std::runtime_error("hadamard fold: unsupported tensor type");
        }
    }
}
