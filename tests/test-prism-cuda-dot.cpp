// Host mirror of the PQ2_0 / PQ2_0M / PTQ1_0 CUDA vec_dot decode paths.
// nvcc is unavailable here, so this cannot prove the kernels compile, but it
// proves the dot-product math and the element mapping agree with the CPU codec
// on real data. The mirrors are transcribed from ggml-cuda/vecdotq.cuh and
// ggml-cuda/dequantize.cuh; update both together.

#include "../ggml/src/ggml-quants.h"

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cmath>

// ---- CUDA intrinsic stubs (host semantics of the device instructions) ------
static inline int dp4a_cuda(int a, int b, int c) {
    const int8_t * pa = (const int8_t *) &a;
    const int8_t * pb = (const int8_t *) &b;
    return c + pa[0]*pb[0] + pa[1]*pb[1] + pa[2]*pb[2] + pa[3]*pb[3];
}

// CUDA __byte_perm: output byte i = selector nibble i; nibble bit 2 picks b, else a.
static inline uint32_t byte_perm_cuda(uint32_t a, uint32_t b, uint32_t s) {
    uint32_t r = 0;
    for (int i = 0; i < 4; ++i) {
        const uint32_t sel = (s >> (4*i)) & 7;
        const uint32_t byte = ((sel & 4) == 0) ? (a >> (8*(sel & 3))) : (b >> (8*(sel & 3)));
        r |= (byte & 0xFFu) << (8*i);
    }
    return r;
}

// HIP __builtin_amdgcn_perm: sel bit 2 = 0 picks the SECOND arg (inverted vs CUDA).
static inline uint32_t amdgcn_perm(uint32_t a, uint32_t b, uint32_t s) {
    uint32_t r = 0;
    for (int i = 0; i < 4; ++i) {
        const uint32_t sel = (s >> (8*i)) & 7;
        const uint32_t byte = ((sel & 4) == 0) ? (b >> (8*(sel & 3))) : (a >> (8*(sel & 3)));
        r |= (byte & 0xFFu) << (8*i);
    }
    return r;
}

static inline int get_int_b4_host(const void * x, const int & i32) {
    return ((const int *) x)[i32]; // assume at least 4 byte alignment
}

static inline float low2float(ggml_half2 ds) {
    return ggml_fp16_to_fp32((ggml_half) (ds & 0xFFFF)); // the q8_1 activation scale
}

// ---- mirrors of ggml-cuda/vecdotq.cuh --------------------------------------

// NVIDIA branch of vec_dot_ptq1_0_q8_1: AoS activations, raw digits {0,1,2},
// the -1 bias corrected with an activation row sum.
static float vec_dot_ptq1_0_q8_1_cuda(const void * vbq, const block_q8_1 * bq8_1,
                                      const int & kbx, const int & iqs, int * chunk_sum) {
    const block_ptq1_0 * bq = (const block_ptq1_0 *) vbq + kbx;
    int sumi[4] = { 0, 0, 0, 0 };
    int sumu[4] = { 0, 0, 0, 0 };

    const uint32_t * qs32 = (const uint32_t *) bq->qs;

    for (int w = 0; w < 4; ++w) {
        const uint32_t packed = qs32[w];
        uint32_t v_lo = byte_perm_cuda(packed, 0, 0x4140);
        uint32_t v_hi = byte_perm_cuda(packed, 0, 0x4342);

        for (int t = 0; t < 5; ++t) {
            const uint32_t w_lo = v_lo * 3u;
            const uint32_t w_hi = v_hi * 3u;
            v_lo = w_lo & 0x00FF00FFu;
            v_hi = w_hi & 0x00FF00FFu;
            const int e = t * 16 + 4 * w;
            const int u = get_int_b4_host(bq8_1[iqs + (e >> 5)].qs, (e & 31) >> 2);
            const int q = (int) byte_perm_cuda(w_lo, w_hi, 0x7531);
            sumi[e >> 5] += dp4a_cuda(q, u, 0);
            sumu[e >> 5] += dp4a_cuda(0x01010101, u, 0);
        }
    }

    for (int w = 0; w < 2; ++w) {
        const uint32_t packed = qs32[4 + w];
        uint32_t v_lo = byte_perm_cuda(packed, 0, 0x4140);
        uint32_t v_hi = byte_perm_cuda(packed, 0, 0x4342);

        for (int t = 0; t < 5; ++t) {
            const uint32_t w_lo = v_lo * 3u;
            const uint32_t w_hi = v_hi * 3u;
            v_lo = w_lo & 0x00FF00FFu;
            v_hi = w_hi & 0x00FF00FFu;
            const int e = 80 + t * 8 + 4 * w;
            const int u = get_int_b4_host(bq8_1[iqs + (e >> 5)].qs, (e & 31) >> 2);
            const int q = (int) byte_perm_cuda(w_lo, w_hi, 0x7531);
            sumi[e >> 5] += dp4a_cuda(q, u, 0);
            sumu[e >> 5] += dp4a_cuda(0x01010101, u, 0);
        }
    }

    for (int h = 0; h < 2; ++h) {
        uint32_t v = bq->qh[h];
        for (int t = 0; t < 4; ++t) {
            const uint32_t w = v * 3;
            const int      q = (int) (w >> 8);
            v                = w & 0xFF;
            const int e      = 120 + t * 2 + h;
            const int a      = (int) bq8_1[iqs + (e >> 5)].qs[e & 31];
            sumi[e >> 5] += q * a;
            sumu[e >> 5] += a;
        }
    }

    if (chunk_sum) {
        for (int k = 0; k < 4; ++k) {
            chunk_sum[k] = sumi[k] - sumu[k];
        }
    }
    float acc = 0.0f;
    for (int k = 0; k < 4; ++k) {
        acc += low2float(bq8_1[iqs + k].ds) * (float) (sumi[k] - sumu[k]);
    }
    return ggml_fp16_to_fp32(bq->d) * acc;
}

// HIP branch of vec_dot_ptq1_0_q8_1 (same math, amdgcn_perm lanes).
static float vec_dot_ptq1_0_q8_1_hip(const void * vbq, const block_q8_1 * bq8_1,
                                     const int & kbx, const int & iqs, int * chunk_sum) {
    const block_ptq1_0 * bq = (const block_ptq1_0 *) vbq + kbx;
    int sumi[4] = { 0, 0, 0, 0 };
    int sumu[4] = { 0, 0, 0, 0 };

    const uint32_t * qs32 = (const uint32_t *) bq->qs;

    for (int w = 0; w < 4; ++w) {
        const uint32_t packed = qs32[w];
        uint32_t v_lo = amdgcn_perm(0, packed, 0x0C010C00);
        uint32_t v_hi = amdgcn_perm(0, packed, 0x0C030C02);

        for (int t = 0; t < 5; ++t) {
            const uint32_t w_lo = v_lo * 3u;
            const uint32_t w_hi = v_hi * 3u;
            v_lo = w_lo & 0x00FF00FFu;
            v_hi = w_hi & 0x00FF00FFu;
            const int e = t * 16 + 4 * w;
            const int u = get_int_b4_host(bq8_1[iqs + (e >> 5)].qs, (e & 31) >> 2);
            const int q = (int) amdgcn_perm(w_hi, w_lo, 0x07050301);
            sumi[e >> 5] += dp4a_cuda(q, u, 0);
            sumu[e >> 5] += dp4a_cuda(0x01010101, u, 0);
        }
    }

    for (int w = 0; w < 2; ++w) {
        const uint32_t packed = qs32[4 + w];
        uint32_t v_lo = amdgcn_perm(0, packed, 0x0C010C00);
        uint32_t v_hi = amdgcn_perm(0, packed, 0x0C030C02);

        for (int t = 0; t < 5; ++t) {
            const uint32_t w_lo = v_lo * 3u;
            const uint32_t w_hi = v_hi * 3u;
            v_lo = w_lo & 0x00FF00FFu;
            v_hi = w_hi & 0x00FF00FFu;
            const int e = 80 + t * 8 + 4 * w;
            const int u = get_int_b4_host(bq8_1[iqs + (e >> 5)].qs, (e & 31) >> 2);
            const int q = (int) amdgcn_perm(w_hi, w_lo, 0x07050301);
            sumi[e >> 5] += dp4a_cuda(q, u, 0);
            sumu[e >> 5] += dp4a_cuda(0x01010101, u, 0);
        }
    }

    for (int h = 0; h < 2; ++h) {
        uint32_t v = bq->qh[h];
        for (int t = 0; t < 4; ++t) {
            const uint32_t w = v * 3;
            const int      q = (int) (w >> 8);
            v                = w & 0xFF;
            const int e      = 120 + t * 2 + h;
            const int a      = (int) bq8_1[iqs + (e >> 5)].qs[e & 31];
            sumi[e >> 5] += q * a;
            sumu[e >> 5] += a;
        }
    }

    if (chunk_sum) {
        for (int k = 0; k < 4; ++k) {
            chunk_sum[k] = sumi[k] - sumu[k];
        }
    }
    float acc = 0.0f;
    for (int k = 0; k < 4; ++k) {
        acc += low2float(bq8_1[iqs + k].ds) * (float) (sumi[k] - sumu[k]);
    }
    return ggml_fp16_to_fp32(bq->d) * acc;
}

// MUSA branch of vec_dot_ptq1_0_q8_1: scalar decode, digits folded to trits.
static float vec_dot_ptq1_0_q8_1_musa(const void * vbq, const block_q8_1 * bq8_1,
                                      const int & kbx, const int & iqs, int * chunk_sum) {
    const block_ptq1_0 * bq = (const block_ptq1_0 *) vbq + kbx;
    int sumi[4] = { 0, 0, 0, 0 };

    for (int m = 0; m < 16; ++m) {
        uint32_t v = bq->qs[m];
        for (int t = 0; t < 5; ++t) {
            const uint32_t w = v * 3;
            const int      q = (int) (w >> 8) - 1;
            v                = w & 0xFF;
            const int e      = t * 16 + m;
            sumi[e >> 5] += q * (int) bq8_1[iqs + (e >> 5)].qs[e & 31];
        }
    }

    for (int m = 0; m < 8; ++m) {
        uint32_t v = bq->qs[16 + m];
        for (int t = 0; t < 5; ++t) {
            const uint32_t w = v * 3;
            const int      q = (int) (w >> 8) - 1;
            v                = w & 0xFF;
            const int e      = 80 + t * 8 + m;
            sumi[e >> 5] += q * (int) bq8_1[iqs + (e >> 5)].qs[e & 31];
        }
    }

    for (int h = 0; h < 2; ++h) {
        uint32_t v = bq->qh[h];
        for (int t = 0; t < 4; ++t) {
            const uint32_t w = v * 3;
            const int      q = (int) (w >> 8) - 1;
            v                = w & 0xFF;
            const int e      = 120 + t * 2 + h;
            sumi[e >> 5] += q * (int) bq8_1[iqs + (e >> 5)].qs[e & 31];
        }
    }

    if (chunk_sum) {
        for (int k = 0; k < 4; ++k) {
            chunk_sum[k] = sumi[k];
        }
    }
    float acc = 0.0f;
    for (int k = 0; k < 4; ++k) {
        acc += low2float(bq8_1[iqs + k].ds) * (float) sumi[k];
    }
    return ggml_fp16_to_fp32(bq->d) * acc;
}

// vec_dot_pq2_0_q8_1: iqs selects one of the 4 chunks of 32 elements.
static float vec_dot_pq2_0_q8_1_mirror(const void * vbq, const block_q8_1 * bq8_1,
                                       const int & kbx, const int & iqs, int * chunk_sum) {
    const block_pq2_0 * bq2_0 = (const block_pq2_0 *) vbq + kbx;

    const float     d2 = ggml_fp16_to_fp32(bq2_0->d);
    const int16_t * qs = (const int16_t *) bq2_0->qs + iqs * 4;

    const block_q8_1 * bq8_1_chunk = bq8_1 + iqs;

    int sumi = 0;
    for (int j = 0; j < 4; ++j) {
        const int q  = qs[j];
        const int u  = get_int_b4_host(bq8_1_chunk->qs, j*2+0);
        const int v  = get_int_b4_host(bq8_1_chunk->qs, j*2+1);

        const int qe = (int) byte_perm_cuda(0x020100FF, 0x020100FF, q >> 0);
        const int qo = (int) byte_perm_cuda(0x020100FF, 0x020100FF, q >> 2);
        const int qx = (int) byte_perm_cuda(qe, qo, 0x5140);
        const int qy = (int) byte_perm_cuda(qe, qo, 0x7362);

        sumi = dp4a_cuda(u, qx, sumi);
        sumi = dp4a_cuda(v, qy, sumi);
    }

    if (chunk_sum) {
        chunk_sum[0] = sumi;
    }
    const float d8 = low2float(bq8_1_chunk->ds);
    return d2 * d8 * sumi;
}

// vec_dot_pq2_0m_q8_1: raw codes {0,1,2,3}, offset m folded in via the row sum.
static float vec_dot_pq2_0m_q8_1_mirror(const void * vbq, const block_q8_1 * bq8_1,
                                        const int & kbx, const int & iqs, int chunk_sum[2]) {
    const block_pq2_0m * bq2_0m = (const block_pq2_0m *) vbq + kbx;

    const float     d2 = ggml_fp16_to_fp32(bq2_0m->d);
    const float      m = ggml_fp16_to_fp32(bq2_0m->m);
    const int16_t * qs = (const int16_t *) bq2_0m->qs + iqs * 4;

    const block_q8_1 * bq8_1_chunk = bq8_1 + iqs;

    int sumi = 0;
    int sumu = 0;
    for (int j = 0; j < 4; ++j) {
        const int q  = qs[j];
        const int u  = get_int_b4_host(bq8_1_chunk->qs, j*2+0);
        const int v  = get_int_b4_host(bq8_1_chunk->qs, j*2+1);

        const int qe = (int) byte_perm_cuda(0x03020100, 0x03020100, q >> 0);
        const int qo = (int) byte_perm_cuda(0x03020100, 0x03020100, q >> 2);
        const int qx = (int) byte_perm_cuda(qe, qo, 0x5140);
        const int qy = (int) byte_perm_cuda(qe, qo, 0x7362);

        sumi = dp4a_cuda(u, qx, sumi);
        sumi = dp4a_cuda(v, qy, sumi);
        sumu = dp4a_cuda(0x01010101, u, sumu);
        sumu = dp4a_cuda(0x01010101, v, sumu);
    }

    if (chunk_sum) {
        chunk_sum[0] = sumi;
        chunk_sum[1] = sumu;
    }
    const float d8 = low2float(bq8_1_chunk->ds);
    return d8 * (m * (float) sumu + d2 * (float) sumi);
}

// ---- mirrors of ggml-cuda/dequantize.cuh accessors -------------------------

static void dequantize_pq2_0_mirror(const void * vx, const int64_t ib, const int iqs, float v[2]) {
    const block_pq2_0 * x = (const block_pq2_0 *) vx;

    const float d = ggml_fp16_to_fp32(x[ib].d);

    const int byte_index_0 = iqs / 4;
    const int bit_offset_0 = (iqs % 4) * 2;
    const int byte_index_1 = (iqs + 1) / 4;
    const int bit_offset_1 = ((iqs + 1) % 4) * 2;

    const int c0 = (x[ib].qs[byte_index_0] >> bit_offset_0) & 0x3;
    const int c1 = (x[ib].qs[byte_index_1] >> bit_offset_1) & 0x3;

    v[0] = (c0 - 1) * d;
    v[1] = (c1 - 1) * d;
}

static void dequantize_pq2_0m_mirror(const void * vx, const int64_t ib, const int iqs, float v[2]) {
    const block_pq2_0m * x = (const block_pq2_0m *) vx;

    const float d = ggml_fp16_to_fp32(x[ib].d);
    const float m = ggml_fp16_to_fp32(x[ib].m);

    const int byte_index_0 = iqs / 4;
    const int bit_offset_0 = (iqs % 4) * 2;
    const int byte_index_1 = (iqs + 1) / 4;
    const int bit_offset_1 = ((iqs + 1) % 4) * 2;

    const int c0 = (x[ib].qs[byte_index_0] >> bit_offset_0) & 0x3;
    const int c1 = (x[ib].qs[byte_index_1] >> bit_offset_1) & 0x3;

    v[0] = m + c0 * d;
    v[1] = m + c1 * d;
}

static void dequantize_ptq1_0_mirror(const void * vx, const int64_t ib, const int iqs, float v[2]) {
    const block_ptq1_0 * x = (const block_ptq1_0 *) vx;

    const float d = ggml_fp16_to_fp32(x[ib].d);

    // trit accessor from ggml-cuda/common.cuh
    auto trit = [&](const block_ptq1_0 * xx, const int e) {
        uint8_t b;
        int n;
        if (e < 80) {                    // qs[0..15], chunk of 16
            b = xx->qs[e & 15];      n = e >> 4;
        } else if (e < 120) {            // qs[16..23], chunk of 8
            const int t = e - 80;
            b = xx->qs[16 + (t & 7)];n = t >> 3;
        } else {                         // qh[0..1], four trits per byte
            const int t = e - 120;
            b = xx->qh[t & 1];       n = t >> 1;
        }
        uint32_t w = b;
        for (int i = 0; i < 4; ++i) {
            if (i < n) {
                w = (w * 3) & 0xFF;
            }
        }
        return (int) ((w * 3) >> 8) - 1;
    };

    v[0] = trit(&x[ib], iqs + 0) * d;
    v[1] = trit(&x[ib], iqs + 1) * d;
}

// ---- shared test data -------------------------------------------------------

static uint64_t rng_state = 99;
static inline uint32_t rng(void) {
    rng_state = rng_state*6364136223846793005ull + 1442695040888963407ull;
    return (uint32_t) (rng_state >> 33);
}

static const int NB = 4; // 32-element chunks per 128-wide block

static void fill_activations(block_q8_1 * y) {
    for (int b = 0; b < NB; ++b) {
        y[b].ds = (uint32_t) ggml_fp32_to_fp16(0.005f + (rng() % 1000)/80000.0f);
        for (int i = 0; i < 32; ++i) {
            y[b].qs[i] = (int8_t) ((int) (rng() % 255) - 127);
        }
    }
}

static long int_bad = 0, int_checks = 0;
static double worst_scaled = 0.0;

// compare one PTQ1_0 block: per-chunk integer sums must match the CPU codec
// exactly, and the float dot must track the dequantized reference
static void check_ptq1_0(const block_ptq1_0 * w, const block_q8_1 * y, const char * tag, long trial) {
    float wf[QK_PTQ1_0];
    ggml_get_type_traits(GGML_TYPE_PTQ1_0)->to_float(w, wf, QK_PTQ1_0);
    const float d = ggml_fp16_to_fp32(w->d);

    int ref_sumi[NB];
    for (int c = 0; c < NB; ++c) {
        ref_sumi[c] = 0;
        for (int i = 0; i < 32; ++i) {
            ref_sumi[c] += (int) llround((double) wf[c*32+i] / (double) d) * (int) y[c].qs[i];
        }
    }

    const char * impls[3] = { "cuda", "hip", "musa" };
    for (int impl = 0; impl < 3; ++impl) {
        int got[NB];
        const float got_f = impl == 0 ? vec_dot_ptq1_0_q8_1_cuda(w, y, 0, 0, got)
                          : impl == 1 ? vec_dot_ptq1_0_q8_1_hip (w, y, 0, 0, got)
                                      : vec_dot_ptq1_0_q8_1_musa(w, y, 0, 0, got);
        for (int c = 0; c < NB; ++c) {
            ++int_checks;
            if (got[c] != ref_sumi[c]) {
                ++int_bad;
                if (int_bad < 12) {
                    printf("  %s %s MISMATCH trial %ld chunk %d: ref %d got %d\n",
                           tag, impls[impl], trial, c, ref_sumi[c], got[c]);
                }
            }
        }

        double ref_total = 0.0, mag = 0.0;
        for (int c = 0; c < NB; ++c) {
            for (int i = 0; i < 32; ++i) {
                const double t = (double) wf[c*32+i] * (double) y[c].qs[i];
                ref_total += t * low2float(y[c].ds);
                mag += fabs(t * low2float(y[c].ds));
            }
        }
        if (mag > 0) {
            const double sc = fabs((double) got_f - ref_total) / mag;
            if (sc > worst_scaled) {
                worst_scaled = sc;
            }
        }
    }
}

static void check_pq2_0(const block_pq2_0 * w, const block_q8_1 * y, long trial) {
    float wf[QK_PQ2_0];
    ggml_get_type_traits(GGML_TYPE_PQ2_0)->to_float(w, wf, QK_PQ2_0);
    const float d = ggml_fp16_to_fp32(w->d);

    for (int c = 0; c < NB; ++c) {
        int ref_sumi = 0;
        for (int i = 0; i < 32; ++i) {
            // kernel accumulates sum((crumb - 1) * a), and wf = (crumb - 1) * d
            ref_sumi += (int) llround((double) wf[c*32+i] / (double) d) * (int) y[c].qs[i];
        }
        int got = 0;
        const float got_f = vec_dot_pq2_0_q8_1_mirror(w, y, 0, c, &got);
        ++int_checks;
        if (got != ref_sumi) {
            ++int_bad;
            if (int_bad < 12) {
                printf("  pq2_0 MISMATCH trial %ld chunk %d: ref %d got %d\n", trial, c, ref_sumi, got);
            }
        }
        double ref_total = 0.0, mag = 0.0;
        for (int i = 0; i < 32; ++i) {
            const double t = (double) wf[c*32+i] * (double) y[c].qs[i];
            ref_total += t * low2float(y[c].ds);
            mag += fabs(t * low2float(y[c].ds));
        }
        if (mag > 0) {
            const double sc = fabs((double) got_f - ref_total) / mag;
            if (sc > worst_scaled) {
                worst_scaled = sc;
            }
        }
    }
}

static void check_pq2_0m(const block_pq2_0m * w, const block_q8_1 * y, long trial) {
    float wf[QK_PQ2_0];
    ggml_get_type_traits(GGML_TYPE_PQ2_0M)->to_float(w, wf, QK_PQ2_0);
    const float d = ggml_fp16_to_fp32(w->d);
    const float m = ggml_fp16_to_fp32(w->m);

    for (int c = 0; c < NB; ++c) {
        int ref_sumi = 0, ref_sumu = 0;
        for (int i = 0; i < 32; ++i) {
            const int q = (int) llround(((double) wf[c*32+i] - (double) m) / (double) d);
            ref_sumi += q * (int) y[c].qs[i];
            ref_sumu += (int) y[c].qs[i];
        }
        int got[2] = { 0, 0 };
        const float got_f = vec_dot_pq2_0m_q8_1_mirror(w, y, 0, c, got);
        ++int_checks;
        if (got[0] != ref_sumi || got[1] != ref_sumu) {
            ++int_bad;
            if (int_bad < 12) {
                printf("  pq2_0m MISMATCH trial %ld chunk %d: ref (%d,%d) got (%d,%d)\n",
                       trial, c, ref_sumi, ref_sumu, got[0], got[1]);
            }
        }
        double ref_total = 0.0, mag = 0.0;
        for (int i = 0; i < 32; ++i) {
            const double t = (double) wf[c*32+i] * (double) y[c].qs[i];
            ref_total += t * low2float(y[c].ds);
            mag += fabs(t * low2float(y[c].ds));
        }
        if (mag > 0) {
            const double sc = fabs((double) got_f - ref_total) / mag;
            if (sc > worst_scaled) {
                worst_scaled = sc;
            }
        }
    }
}

int main(void) {
    printf("test-prism-cuda-dot: host mirror of PQ2_0 / PQ2_0M / PTQ1_0 vec_dot\n");

    // ---- random blocks: every branch against the CPU codec -----------------
    const int trials = 2000;
    for (int trial = 0; trial < trials; ++trial) {
        block_ptq1_0 w1;
        for (int i = 0; i < 24; ++i) w1.qs[i] = rng() & 0xFF;
        for (int i = 0; i <  2; ++i) w1.qh[i] = rng() & 0xFF;
        w1.d = ggml_fp32_to_fp16(0.01f + (rng() % 1000)/50000.0f);
        block_q8_1 y[NB];
        fill_activations(y);
        check_ptq1_0(&w1, y, "ptq1_0", trial);

        block_pq2_0 w2;
        for (int i = 0; i < 32; ++i) w2.qs[i] = rng() & 0xFF;
        w2.d = ggml_fp32_to_fp16(0.01f + (rng() % 1000)/50000.0f);
        fill_activations(y);
        check_pq2_0(&w2, y, trial);

        block_pq2_0m w3;
        for (int i = 0; i < 32; ++i) w3.qs[i] = rng() & 0xFF;
        w3.d = ggml_fp32_to_fp16(0.01f + (rng() % 1000)/50000.0f);
        w3.m = ggml_fp32_to_fp16(-0.5f + (rng() % 1000)/500.0f);
        fill_activations(y);
        check_pq2_0m(&w3, y, trial);
    }

    // ---- exhaustive byte sweep ---------------------------------------------
    // Every packed-byte value at every qs word position (PTQ1_0), and every
    // int16 value at every qs position (PQ2_0 / PQ2_0M). Any lane-packing or
    // selector-order regression breaks the integer equality without a GPU.
    for (int pos = 0; pos < 8; ++pos) {
        for (int v = 0; v < 256; ++v) {
            block_ptq1_0 w;
            memset(&w, 0xA5, sizeof(w));
            if (pos < 6) ((uint32_t *) w.qs)[pos] = (uint32_t) v * 0x01010101u;
            else         w.qh[pos - 6] = (uint8_t) v;
            w.d = ggml_fp32_to_fp16(0.03f);
            block_q8_1 y[NB];
            fill_activations(y);
            check_ptq1_0(&w, y, "exh-ptq1_0", pos*256 + v);
        }
    }

    for (int pos = 0; pos < 4; ++pos) {
        for (int v = 0; v < 65536; ++v) {
            block_pq2_0 w2;
            memset(&w2, 0xA5, sizeof(w2));
            ((int16_t *) w2.qs)[pos] = (int16_t) v;
            w2.d = ggml_fp32_to_fp16(0.03f);
            block_q8_1 y[NB];
            fill_activations(y);
            check_pq2_0(&w2, y, pos*65536 + v);

            block_pq2_0m w3;
            memset(&w3, 0xA5, sizeof(w3));
            ((int16_t *) w3.qs)[pos] = (int16_t) v;
            w3.d = ggml_fp32_to_fp16(0.03f);
            w3.m = ggml_fp32_to_fp16(0.125f);
            check_pq2_0m(&w3, y, pos*65536 + v);
        }
    }

    // ---- element mapping: device accessors vs the CPU codec ----------------
    long map_bad = 0, map_checks = 0;
    for (int trial = 0; trial < 200; ++trial) {
        block_pq2_0 w2;
        for (int i = 0; i < 32; ++i) w2.qs[i] = rng() & 0xFF;
        w2.d = ggml_fp32_to_fp16(0.02f + (rng() % 100)/2000.0f);
        float wf[QK_PQ2_0];
        ggml_get_type_traits(GGML_TYPE_PQ2_0)->to_float(&w2, wf, QK_PQ2_0);
        for (int iqs = 0; iqs < QK_PQ2_0 - 1; ++iqs) {
            float v[2];
            dequantize_pq2_0_mirror(&w2, 0, iqs, v);
            ++map_checks;
            // qr = 1: v.x is element iqs, v.y is element iqs + 1
            if (v[0] != wf[iqs] || v[1] != wf[iqs+1]) {
                ++map_bad;
                if (map_bad < 6) printf("  pq2_0 MAP e=%d: cuda (%.9g,%.9g) cpu (%.9g,%.9g)\n",
                                        iqs, v[0], v[1], wf[iqs], wf[iqs+1]);
            }
        }

        block_pq2_0m w3;
        for (int i = 0; i < 32; ++i) w3.qs[i] = rng() & 0xFF;
        w3.d = ggml_fp32_to_fp16(0.02f + (rng() % 100)/2000.0f);
        w3.m = ggml_fp32_to_fp16(-0.25f + (rng() % 100)/100.0f);
        ggml_get_type_traits(GGML_TYPE_PQ2_0M)->to_float(&w3, wf, QK_PQ2_0);
        for (int iqs = 0; iqs < QK_PQ2_0 - 1; ++iqs) {
            float v[2];
            dequantize_pq2_0m_mirror(&w3, 0, iqs, v);
            ++map_checks;
            if (v[0] != wf[iqs] || v[1] != wf[iqs+1]) {
                ++map_bad;
                if (map_bad < 6) printf("  pq2_0m MAP e=%d: cuda (%.9g,%.9g) cpu (%.9g,%.9g)\n",
                                        iqs, v[0], v[1], wf[iqs], wf[iqs+1]);
            }
        }

        block_ptq1_0 w1;
        for (int i = 0; i < 24; ++i) w1.qs[i] = rng() & 0xFF;
        for (int i = 0; i <  2; ++i) w1.qh[i] = rng() & 0xFF;
        w1.d = ggml_fp32_to_fp16(0.02f + (rng() % 100)/2000.0f);
        float wf1[QK_PTQ1_0];
        ggml_get_type_traits(GGML_TYPE_PTQ1_0)->to_float(&w1, wf1, QK_PTQ1_0);
        for (int iqs = 0; iqs < QK_PTQ1_0 - 1; ++iqs) {
            float v[2];
            dequantize_ptq1_0_mirror(&w1, 0, iqs, v);
            ++map_checks;
            if (v[0] != wf1[iqs] || v[1] != wf1[iqs+1]) {
                ++map_bad;
                if (map_bad < 6) printf("  ptq1_0 MAP e=%d: cuda (%.9g,%.9g) cpu (%.9g,%.9g)\n",
                                        iqs, v[0], v[1], wf1[iqs], wf1[iqs+1]);
            }
        }
    }

    printf("  exact integer checks     : %ld, mismatches %ld\n", int_checks, int_bad);
    printf("  worst err / sum|terms|   : %.3e (immune to cancellation)\n", worst_scaled);
    printf("  element map checks       : %ld, mismatches %ld\n", map_checks, map_bad);
    if (int_bad == 0 && map_bad == 0) {
        printf("  LOGIC EXACT: mirrors match the CPU codec on every chunk\n");
    } else {
        printf("  LOGIC BUG in the mirrored kernel\n");
    }
    return (int_bad != 0) || (map_bad != 0);
}
