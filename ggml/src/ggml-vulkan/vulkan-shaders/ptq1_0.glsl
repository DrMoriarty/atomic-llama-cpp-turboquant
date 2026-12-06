#ifndef PTQ1_0_GLSL
#define PTQ1_0_GLSL

// Shared PTQ1_0 trit accessor. Lives in its own header because two consumers need it
// from different include chains: dequant_funcs.glsl (mul_mat_vec, get_rows,
// copy_from_quant) and mul_mm.comp (via mul_mm_funcs.glsl), and mul_mm.comp does not
// include dequant_funcs.glsl. Duplicating it would leave two copies that must stay in
// step with the CPU codec in ggml-quants.c, where a divergence shows up as wrong
// matmul results rather than a build error.
//
// Element order is not positional: a 16-byte chunk of qs where byte j carries
// elements t*16+j, then an 8-byte chunk carrying 80 + t*8 + (j-16), then qh at four
// trits per byte carrying 120 + t*2 + h. Trits come out by the base-3 remainder
// recurrence t = (v*3)>>8, v = (v*3)&0xFF.
float ptq1_0_trit(uint ib, uint a_offset, uint e) {
    uint b;
    uint n;
    if (e < 80u) {
        b = uint(data_a[a_offset + ib].qs[e & 15u]);
        n = e >> 4u;
    } else if (e < 120u) {
        const uint t = e - 80u;
        b = uint(data_a[a_offset + ib].qs[16u + (t & 7u)]);
        n = t >> 3u;
    } else {
        const uint t = e - 120u;
        b = uint(data_a[a_offset + ib].qh[t & 1u]);
        n = t >> 1u;
    }

    uint v = b;
    for (uint i = 0u; i < n; ++i) {
        v = (v * 3u) & 0xFFu;
    }
    return float(int((v * 3u) >> 8u) - 1);
}

// Packed variants used by the mul_mm prefill path (mul_mm_funcs.glsl): one 32-bit
// load covers four bytes, and the base-3 recurrence runs in both 16-bit lanes of
// the word at once (255*3 = 765 stays inside a lane, so lanes never interfere).

// The 4 trits at `level` (0..4) of the 4 bytes of `w`, in byte order: the trit of
// byte j is the value of the recurrence after `level` iterations, which is what
// ptq1_0_trit computes with `level` multiplies per byte.
void ptq1_0_word_level(const uint w, const uint level, out vec4 q) {
    uint ev = w & 0x00FF00FFu;         // bytes 0 and 2
    uint od = (w >> 8u) & 0x00FF00FFu; // bytes 1 and 3
    for (uint t = 0u; t < level; ++t) {
        const uint me = ev * 3u;
        const uint mo = od * 3u;
        ev = me & 0x00FF00FFu;
        od = mo & 0x00FF00FFu;
    }
    const uint te = (ev * 3u) >> 8u;
    const uint to = (od * 3u) >> 8u;
    q = vec4(float(te & 3u), float(to & 3u), float(te >> 16u), float(to >> 16u));
}

// qh word (w6 = qh[0] | qh[1] << 8): 4 trits per byte, decoded level by level.
// qa holds the qh[0] trits of levels 0..3, qb the qh[1] trits (elements
// 120 + 2*t + h, so level t pairs qh[0] with qh[1]).
void ptq1_0_qh_levels(const uint w6, out vec4 qa, out vec4 qb) {
    uint x = (w6 & 0xFFu) | (((w6 >> 8u) & 0xFFu) << 16u);
    vec2 q[4];
    for (uint t = 0u; t < 4u; ++t) {
        const uint m = x * 3u;
        x = m & 0x00FF00FFu;
        q[t] = vec2(float((m >> 8u) & 3u), float((m >> 24u) & 3u));
    }
    qa = vec4(q[0].x, q[1].x, q[2].x, q[3].x);
    qb = vec4(q[0].y, q[1].y, q[2].y, q[3].y);
}

#endif // PTQ1_0_GLSL
