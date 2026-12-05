#if defined(DATA_A_Q4_0)
void quantize(uint dst_idx, uint src_idx)
{
    float amax = 0.0;
    float vmax = 0.0;

    [[unroll]] for (int j = 0; j < QUANT_K_Q4_0; ++j) {
        const float v = float(data_s[src_idx + j]);
        if (amax < abs(v)) {
            amax = abs(v);
            vmax = v;
        }
    }

    const float d  = vmax / -8;
    const float id = (d != 0.0) ? 1.0/d : 0.0;

    data_q[dst_idx].d = float16_t(d);

    [[unroll]] for (int j = 0; j < QUANT_K_Q4_0/2; ++j) {
        const float x0 = float(data_s[src_idx + 0              + j])*id;
        const float x1 = float(data_s[src_idx + QUANT_K_Q4_0/2 + j])*id;

        const uint xi0 = min(15, int(x0 + 8.5));
        const uint xi1 = min(15, int(x1 + 8.5));

        data_q[dst_idx].qs[j]  = uint8_t(xi0 | (xi1 << 4));
    }
}
#endif

#if defined(DATA_A_Q4_1)
void quantize(uint dst_idx, uint src_idx)
{
    float vmin = 1.0/0.0;
    float vmax = -vmin;

    [[unroll]] for (int j = 0; j < QUANT_K_Q4_1; ++j) {
        const float v = float(data_s[src_idx + j]);

        if (v < vmin) vmin = v;
        if (v > vmax) vmax = v;
    }

    const float d  = (vmax - vmin) / ((1 << 4) - 1);
    const float id = (d != 0.0) ? 1.0/d : 0.0;

    data_q[dst_idx].d = float16_t(d);
    data_q[dst_idx].m = float16_t(vmin);

    [[unroll]] for (int j = 0; j < QUANT_K_Q4_1/2; ++j) {
        const float x0 = (float(data_s[src_idx + 0              + j]) - vmin)*id;
        const float x1 = (float(data_s[src_idx + QUANT_K_Q4_1/2 + j]) - vmin)*id;

        const uint xi0 = min(15, int(x0 + 0.5));
        const uint xi1 = min(15, int(x1 + 0.5));

        data_q[dst_idx].qs[j]  = uint8_t(xi0 | (xi1 << 4));
    }
}
#endif

#if defined(DATA_A_Q5_0)
void quantize(uint dst_idx, uint src_idx)
{
    float amax = 0.0;
    float vmax = 0.0;

    [[unroll]] for (int j = 0; j < QUANT_K_Q5_0; ++j) {
        const float v = float(data_s[src_idx + j]);
        if (amax < abs(v)) {
            amax = abs(v);
            vmax = v;
        }
    }

    const float d  = vmax / -16;
    const float id = (d != 0.0) ? 1.0/d : 0.0;

    data_q[dst_idx].d = float16_t(d);

    uint32_t qh = 0;
    [[unroll]] for (int j = 0; j < QUANT_K_Q5_0/2; ++j) {
        const float x0 = float(data_s[src_idx + 0              + j])*id;
        const float x1 = float(data_s[src_idx + QUANT_K_Q5_0/2 + j])*id;

        const uint xi0 = min(31, int(x0 + 16.5));
        const uint xi1 = min(31, int(x1 + 16.5));

        data_q[dst_idx].qs[j]  = uint8_t((xi0 & 0xf) | ((xi1 & 0xf) << 4));
        qh |= ((xi0 & 0x10u) >> 4) << (j + 0);
        qh |= ((xi1 & 0x10u) >> 4) << (j + QUANT_K_Q5_0/2);
    }
    data_q[dst_idx].qh[0] = uint16_t(qh & 0xFFFF);
    data_q[dst_idx].qh[1] = uint16_t(qh >> 16);
}
#endif

#if defined(DATA_A_Q5_1)
void quantize(uint dst_idx, uint src_idx)
{
    float min = float(data_s[src_idx + 0]);
    float max = min;

    [[unroll]] for (int j = 1; j < QUANT_K_Q5_1; ++j) {
        const float v = float(data_s[src_idx + j]);
        min = v < min ? v : min;
        max = v > max ? v : max;
    }

    const float d  = (max - min) / 31;
    const float id = (d != 0) ? 1.0/d : 0.0;

    data_q[dst_idx].d = float16_t(d);
    data_q[dst_idx].m = float16_t(min);

    uint32_t qh = 0;
    [[unroll]] for (int j = 0; j < QUANT_K_Q5_1/2; ++j) {
        const float x0 = (float(data_s[src_idx + 0              + j]) - min)*id;
        const float x1 = (float(data_s[src_idx + QUANT_K_Q5_1/2 + j]) - min)*id;

        const uint xi0 = uint(x0 + 0.5);
        const uint xi1 = uint(x1 + 0.5);

        data_q[dst_idx].qs[j]  = uint8_t((xi0 & 0xf) | ((xi1 & 0xf) << 4));
        qh |= ((xi0 & 0x10u) >> 4) << (j + 0);
        qh |= ((xi1 & 0x10u) >> 4) << (j + QUANT_K_Q5_1/2);
    }
    data_q[dst_idx].qh = qh;
}
#endif

#if defined(DATA_A_Q8_0)
void quantize(uint dst_idx, uint src_idx)
{
    float amax = 0.0; // absolute max

    [[unroll]] for (int j = 0; j < QUANT_K_Q8_0; j++) {
        const float v = float(data_s[src_idx + j]);
        amax = max(amax, abs(v));
    }

    const float d = amax / ((1 << 7) - 1);
    const float id = (d != 0.0) ? 1.0/d : 0.0;

    data_q[dst_idx].d = float16_t(d);

    [[unroll]] for (int j = 0; j < QUANT_K_Q8_0; ++j) {
        const float x0 = float(data_s[src_idx + j])*id;

        data_q[dst_idx].qs[j] = int8_t(round(x0));
    }
}
#endif

#if defined(DATA_A_Q1_0)
void quantize(uint dst_idx, uint src_idx)
{
    float sum_abs = 0.0;

    [[unroll]] for (int j = 0; j < QUANT_K_Q1_0; j++) {
        sum_abs += abs(float(data_s[src_idx + j]));
    }

    const float d = sum_abs / QUANT_K_Q1_0;

    data_q[dst_idx].d = float16_t(d);

    [[unroll]] for (int j = 0; j < QUANT_K_Q1_0 / 8; ++j) {
        data_q[dst_idx].qs[j] = uint8_t(0);
    }

    [[unroll]] for (int j = 0; j < QUANT_K_Q1_0; ++j) {
        if (float(data_s[src_idx + j]) >= 0.0) {
            data_q[dst_idx].qs[j / 8] |= uint8_t(1 << (j % 8));
        }
    }
}
#endif

#if defined(DATA_A_Q2_0)
uint quantize_q2_0(float x)
{
    const int q = int(x >= 0.0f ? floor(x + 0.5f) : ceil(x - 0.5f)) + 1;
    return uint(clamp(q, 0, 3));
}

void quantize(uint dst_idx, uint src_idx)
{
    float amax = 0.0f;

    [[unroll]] for (int j = 0; j < QUANT_K_Q2_0; ++j) {
        amax = max(amax, abs(float(data_s[src_idx + j])));
    }

    const float d = amax;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;

    data_q[dst_idx].d = float16_t(d);

    [[unroll]] for (int j = 0; j < QUANT_K_Q2_0 / 4; ++j) {
        const uint q0 = quantize_q2_0(float(data_s[src_idx + 4*j    ]) * id);
        const uint q1 = quantize_q2_0(float(data_s[src_idx + 4*j + 1]) * id);
        const uint q2 = quantize_q2_0(float(data_s[src_idx + 4*j + 2]) * id);
        const uint q3 = quantize_q2_0(float(data_s[src_idx + 4*j + 3]) * id);
        data_q[dst_idx].qs[j] = uint8_t(q0 | (q1 << 2u) | (q2 << 4u) | (q3 << 6u));
    }
}
#endif

// PQ2_0M (Prism min/max Q2_0 at group 128): range-based scale d = (max - min) / 3
// and per-block offset m = min, so all four 2-bit levels span the full block
// range [min, min+d, min+2d, min+3d=max]. Dequant is m + q * d. Same 2-bit code
// packing as PQ2_0 (4 codes per byte); the only differences are the range-based
// d, the stored m, and the (w - min) normalization.
#if defined(DATA_A_PQ2_0M)
// round half away from zero, matching CPU roundf. The floor(x + 0.5) idiom rounds
// up when x sits within an ulp below a boundary, because the addition itself
// rounds; comparing x - floor(x) against 0.5 does not.
uint quantize_pq2_0m(float x)
{
    const float f = floor(x);
    const int q = int(f) + ((x - f) >= 0.5f ? 1 : 0);
    return uint(clamp(q, 0, 3));
}

void quantize(uint dst_idx, uint src_idx)
{
    float vmin = 1.0f / 0.0f;
    float vmax = -vmin;

    [[unroll]] for (int j = 0; j < QUANT_K_PQ2_0M; ++j) {
        const float v = float(data_s[src_idx + j]);
        if (v < vmin) vmin = v;
        if (v > vmax) vmax = v;
    }

    const float d = (vmax - vmin) / 3.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;

    data_q[dst_idx].d = float16_t(d);
    data_q[dst_idx].m = float16_t(vmin);

    [[unroll]] for (int j = 0; j < QUANT_K_PQ2_0M / 4; ++j) {
        const uint q0 = quantize_pq2_0m((float(data_s[src_idx + 4*j    ]) - vmin) * id);
        const uint q1 = quantize_pq2_0m((float(data_s[src_idx + 4*j + 1]) - vmin) * id);
        const uint q2 = quantize_pq2_0m((float(data_s[src_idx + 4*j + 2]) - vmin) * id);
        const uint q3 = quantize_pq2_0m((float(data_s[src_idx + 4*j + 3]) - vmin) * id);
        data_q[dst_idx].qs[j] = uint8_t(q0 | (q1 << 2u) | (q2 << 4u) | (q3 << 6u));
    }
}
#endif
#if defined(DATA_A_TURBO3_0)
const float TS1[128] = float[128](
    -1,  1,  1, -1, -1,  1, -1,  1, -1, -1,  1,  1,  1,  1,  1,  1,
     1, -1,  1, -1,  1, -1, -1,  1,  1,  1, -1,  1,  1, -1, -1, -1,
    -1,  1,  1, -1,  1,  1, -1,  1, -1,  1,  1, -1, -1,  1, -1,  1,
     1,  1,  1, -1, -1, -1, -1, -1,  1, -1,  1,  1,  1,  1, -1,  1,
    -1, -1,  1, -1, -1, -1,  1, -1, -1, -1,  1, -1, -1, -1,  1,  1,
     1, -1, -1,  1,  1,  1, -1, -1,  1,  1, -1,  1,  1, -1,  1, -1,
    -1,  1,  1, -1,  1, -1,  1, -1,  1,  1,  1,  1, -1,  1, -1,  1,
     1, -1,  1,  1, -1, -1, -1, -1, -1,  1,  1, -1,  1,  1, -1,  1
);

const float TS2[128] = float[128](
     1,  1,  1,  1, -1,  1,  1, -1,  1, -1, -1, -1,  1, -1, -1, -1,
     1,  1, -1, -1,  1, -1,  1, -1,  1, -1, -1,  1, -1,  1,  1,  1,
     1,  1, -1, -1, -1,  1, -1, -1, -1, -1, -1, -1,  1,  1,  1, -1,
     1, -1,  1,  1,  1, -1, -1,  1, -1, -1, -1, -1, -1, -1,  1,  1,
     1, -1,  1, -1, -1, -1, -1,  1, -1,  1, -1,  1, -1, -1,  1,  1,
    -1,  1, -1,  1,  1, -1,  1, -1, -1, -1, -1,  1, -1, -1,  1, -1,
     1, -1,  1,  1,  1, -1, -1,  1, -1,  1, -1,  1,  1, -1, -1,  1,
    -1,  1, -1,  1,  1, -1,  1, -1,  1, -1, -1, -1, -1, -1,  1, -1
);

const float TINV = 0.08838834764831845;  // 1 / sqrt(128)

const float TC[8] = float[8](
    -0.190207, -0.118786, -0.066822, -0.021663,
     0.021663,  0.066822,  0.118786,  0.190207
);

const float TM[7] = float[7](
    -0.154496, -0.092804, -0.044243,
     0.0,
     0.044243,  0.092804,  0.154496
);

#if defined(SET_ROWS)

shared float wht[128];
shared float sg_acc[16];
shared float gnrm;

void quantize_block(uint b, uint o) {
    [[unroll]] for (int j = 0; j < 32; ++j) data_q[b].qs[j]    = uint8_t(0);
    [[unroll]] for (int j = 0; j < 16; ++j) data_q[b].signs[j] = uint8_t(0);
    float rs = 0.0;
    [[unroll]] for (int j = 0; j < 128; ++j) {
        float v  = wht[o + j];
        uint  i  = v < TM[0] ? 0 : v < TM[1] ? 1 : v < TM[2] ? 2 : v < TM[3] ? 3 :
                   v < TM[4] ? 4 : v < TM[5] ? 5 : v < TM[6] ? 6 : 7;
        rs += TC[i] * TC[i];
        uint low2 = i & 0x3;
        uint hi1  = (i >> 2) & 0x1;
        data_q[b].qs[j / 4]    |= uint8_t(low2 << ((j % 4) * 2));
        data_q[b].signs[j / 8] |= uint8_t(hi1  << (j % 8));
    }
    float rn = sqrt(rs);
    data_q[b].norm = float16_t((rn > 1e-10) ? (gnrm / rn) : gnrm);
}

#endif // defined(SET_ROWS)
#endif // defined(DATA_A_TURBO3_0)

#if defined(DATA_A_TQ4_1S)

const float TQ4_SIGNS[32] = float[32](
    +1, -1, +1, -1, +1, +1, -1, +1,
    -1, -1, +1, -1, +1, +1, -1, +1,
    -1, -1, +1, -1, +1, -1, -1, +1,
    -1, +1, +1, -1, +1, -1, -1, +1
);

const float TQ4_INV_SQRT32 = 0.17677669529663688;  // 1 / sqrt(32)

const float TQ4_CENTROIDS[16] = float[16](
    -2.732590, -2.069017, -1.618046, -1.256231,
    -0.942340, -0.656759, -0.388048, -0.128395,
     0.128395,  0.388048,  0.656759,  0.942340,
     1.256231,  1.618046,  2.069017,  2.732590
);

// Midpoint thresholds for nearest-centroid binary search (16 centroids)
uint tq4_choose_index(float val) {
    if (val < -2.400804) return 0u;
    if (val < -1.843532) return 1u;
    if (val < -1.437139) return 2u;
    if (val < -1.099286) return 3u;
    if (val < -0.799550) return 4u;
    if (val < -0.522404) return 5u;
    if (val < -0.258222) return 6u;
    if (val <  0.000000) return 7u;
    if (val <  0.258222) return 8u;
    if (val <  0.522404) return 9u;
    if (val <  0.799550) return 10u;
    if (val <  1.099286) return 11u;
    if (val <  1.437139) return 12u;
    if (val <  1.843532) return 13u;
    if (val <  2.400804) return 14u;
    return 15u;
}

void quantize(uint dst_idx, uint src_idx) {
    // Read 32 elements, forward WHT, quantize
    float buf[32];
    for (int j = 0; j < 32; j++) {
        buf[j] = float(data_s[src_idx + j]) * TQ4_SIGNS[j];
    }

    // Forward WHT butterfly (5 stages)
    for (uint step = 1u; step < 32u; step <<= 1u) {
        for (uint i = 0u; i < 32u; i += step * 2u) {
            for (uint k = i; k < i + step; k++) {
                float a = buf[k], b = buf[k + step];
                buf[k]        = a + b;
                buf[k + step] = a - b;
            }
        }
    }

    // Normalize
    for (int j = 0; j < 32; j++) {
        buf[j] *= TQ4_INV_SQRT32;
    }

    // Dual half-block RMS scale
    float sq_lo = 0.0, sq_hi = 0.0;
    for (int j = 0; j < 32; j++) {
        float sq = buf[j] * buf[j];
        if (j < 16) sq_lo += sq; else sq_hi += sq;
    }
    float rms_lo = sqrt(sq_lo / 16.0);
    float rms_hi = sqrt(sq_hi / 16.0);

    // Scale search
    const float SCALES[9] = float[9](0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.35, 1.5);
    float best_d0 = rms_lo, best_d1 = rms_hi;
    float best_err = 1e30;
    for (int s0 = 0; s0 < 9; s0++) {
        for (int s1 = 0; s1 < 9; s1++) {
            float d0 = rms_lo * SCALES[s0];
            float d1 = rms_hi * SCALES[s1];
            if (d0 < 1e-10) d0 = 1e-10;
            if (d1 < 1e-10) d1 = 1e-10;
            float err = 0.0;
            for (int j = 0; j < 32; j++) {
                float inv_d = (j < 16) ? 1.0/d0 : 1.0/d1;
                float v = buf[j] * inv_d;
                uint idx = tq4_choose_index(v);
                float diff = v - TQ4_CENTROIDS[idx];
                err += diff * diff;
            }
            if (err < best_err) {
                best_err = err;
                best_d0 = d0;
                best_d1 = d1;
            }
        }
    }

    data_q[dst_idx].d0 = float16_t(best_d0);
    data_q[dst_idx].d1 = float16_t(best_d1);

    float inv_d0 = 1.0 / best_d0;
    float inv_d1 = 1.0 / best_d1;
    for (int j = 0; j < 32; j += 2) {
        float v0 = buf[j] * (j < 16 ? inv_d0 : inv_d1);
        float v1 = buf[j+1] * (j+1 < 16 ? inv_d0 : inv_d1);
        uint idx0 = tq4_choose_index(v0);
        uint idx1 = tq4_choose_index(v1);
        data_q[dst_idx].qs[j / 2] = uint8_t(idx0 | (idx1 << 4));
    }
}

#endif // defined(DATA_A_TQ4_1S)

#if defined(DATA_A_IQ4_NL)
uint best_index(float x) {
    if (x <= kvalues_iq4nl[0]) return 0;
    if (x >= kvalues_iq4nl[15]) return 15;
    int ml = 0, mu = 15;
    while (mu-ml > 1) {
        int mav = (ml+mu)/2;
        if (x < kvalues_iq4nl[mav]) mu = mav; else ml = mav;
    }
    return x - kvalues_iq4nl[mu-1] < kvalues_iq4nl[mu] - x ? mu-1 : mu;
}

void quantize(uint dst_idx, uint src_idx)
{
    float amax = 0.0;
    float vmax = 0.0;

    [[unroll]] for (int j = 0; j < QUANT_K_IQ4_NL; ++j) {
        const float v = float(data_s[src_idx + j]);
        if (amax < abs(v)) {
            amax = abs(v);
            vmax = v;
        }
    }

    float d = vmax / kvalues_iq4nl[0];
    const float id = (d != 0.0) ? 1.0/d : 0.0;

    float sumqx = 0, sumq2 = 0;
    [[unroll]] for (int j = 0; j < QUANT_K_IQ4_NL/2; ++j) {
        const float x0 = float(data_s[src_idx + 0                + j])*id;
        const float x1 = float(data_s[src_idx + QUANT_K_IQ4_NL/2 + j])*id;
        const uint xi0 = best_index(x0);
        const uint xi1 = best_index(x1);
        data_q[dst_idx].qs[j] = uint8_t(xi0 | (xi1 << 4));
        const float v0 = kvalues_iq4nl[xi0];
        const float v1 = kvalues_iq4nl[xi1];
        const float w0 = float(data_s[src_idx + 0                + j])*float(data_s[src_idx + 0                + j]);
        const float w1 = float(data_s[src_idx + QUANT_K_IQ4_NL/2 + j])*float(data_s[src_idx + QUANT_K_IQ4_NL/2 + j]);
        sumqx += w0*v0*float(data_s[src_idx + j]) + w1*v1*float(data_s[src_idx + QUANT_K_IQ4_NL/2 + j]);
        sumq2 += w0*v0*v0 + w1*v1*v1;
    }

    data_q[dst_idx].d = float16_t(sumq2 > 0 ? sumqx/sumq2 : d);

}
#endif

#if defined(DATA_A_F32) || defined(DATA_A_F16)
void quantize(uint dst_idx, uint src_idx)
{
    data_q[dst_idx] = A_TYPE(float(data_s[src_idx]));
}
#endif

#if defined(DATA_A_BF16)
void quantize(uint dst_idx, uint src_idx)
{
    data_q[dst_idx] = A_TYPE(fp32_to_bf16(float(data_s[src_idx])));
}
#endif
