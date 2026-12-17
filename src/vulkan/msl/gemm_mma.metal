// gemm_mma: the prefill GEMM of gemm_f_dp2 (the same push constants and contract: tile lists of up to 128 positions,
// act, sc) as native Metal on simdgroup matrices (8 x 8 f16 products summed in f32), which SPIR-V through MoltenVK
// cannot reach (no VK_KHR_cooperative_matrix). MoltenVK takes this MSL source in place of SPIR-V
// (kMVKMagicNumberMSLSourceCode) and its workgroup size from vkSetWorkgroupSizeMVK; see `Inner::pipeline_msl`.
// A workgroup takes BN weight rows x MP positions (half a tile by default, so the empty half of a part-full expert tile
// costs nothing); the grid is (rows / BN, tiles * 128 / MP). Inputs are gemm_f_dp2's: x clamped to the f16 range and
// rounded to f16, weights decoded to f32 as deq8 does (d * q - m) and rounded to f16. The products are exact in f32;
// only the order of the sums differs, so results match gemm_f_dp2 to ~1e-7 (tests/vulkan_gemm_mma.rs), not bit for bit.
// M2 Max, Q8_0 2048 x 2048 at 4096 positions: 6.3 TFLOP/s (gemm_f_dp2) -> 6.8. Tried: 128 positions x 64 rows of 256
// invocations (6.5), 128-row tiles (spills: 1.0), double-buffered tiles (no gain), f16 x (+3%). A loop with no global
// loads at all runs at 9.4, so the loads and their barriers are what is left.
// Specialization (function) constants as deq.glsl: 1 the ggml type, 2 bytes per 256-value super-block, 3 / 4 the IQ
// tables' address. Types: Q8_0, Q4_K, Q5_K, Q6_K, IQ3_XXS, IQ3_S, IQ4_XS, BF16 (`gemm_mma` in mod.rs).
#include <metal_stdlib>
using namespace metal;

constant uint T [[function_constant(1)]];
constant uint SBB [[function_constant(2)]];
constant uint TAB_LO [[function_constant(3)]];
constant uint TAB_HI [[function_constant(4)]];

struct P { ulong tiles; ulong wd; ulong x; ulong xrow; ulong y; uint nd; uint xs; uint ys; uint rows; uint nk; uint act; float sc; };

#define BM 128u
#ifndef BN
#define BN 64u   // weight rows a workgroup (BN, MP and NT must match `gemm_mma_shape` in mod.rs)
#endif
#ifndef BK
#define BK 16u   // K values a step
#endif
#ifndef PAD
#define PAD 8u
#endif
#define PX (BK + PAD)  // halves per row of the X tile
#define PW (BK + PAD)
#ifndef NT
#define NT 128u  // invocations a workgroup (`MSL` in mod.rs)
#endif
#ifndef MP
#define MP 64u   // positions a workgroup: a tile of 128 split over 128 / MP workgroups (grid y)
#endif
#define NSG (NT / 32u)
#define MSG (MP / 32u)         // simdgroups along positions (32 each)
#define NSGN (NSG / MSG)       // simdgroups along rows
#define SN (BN / NSGN)         // rows a simdgroup
#define NJ (SN / 8u)
#define WPT (BN * BK / 8u / NT)  // deq8 calls an invocation a step
#define XQ (MP * BK / 4u / NT)   // float4 X loads an invocation a step
#define XR (NT / (BK / 4u))      // X rows one pass of the workgroup covers

typedef device const uchar* WP;
static inline uint ld16(WP w, uint o) { return uint(*(device const ushort*)(w + o)); }  // 2-aligned
static inline uint ld32a2(WP w, uint o) { return ld16(w, o) | ld16(w, o + 2) << 16; }
static inline uint ld32(WP w, uint o) { return *(device const uint*)(w + o); }  // 4-aligned
static inline float h2f(uint h) { return float(as_type<half>(ushort(h))); }
static inline int sbyte(uint x) { return int(x << 24) >> 24; }
static inline uint ksign(uint i) { return i | (popcount(i) & 1u) << 7; }
static inline int iq4_lut(uint nib) {
    ulong t = nib < 8u ? 0xF6EADDCFBFAD9881ul : 0x7159453526190D01ul;
    return int(uint(t >> (8u * (nib & 7u))) << 24) >> 24;
}
// 8 bytes at 2-aligned w + o as two words.
static inline uint2 ld8a2(WP w, uint o) { return uint2(ld32a2(w, o), ld32a2(w, o + 4)); }

// Values [8 sub, 8 sub + 8) of the super-block at byte b (deq8 in deq.glsl, the same float d * q - m).
static inline void deq8(WP w, uint b, uint sub, device const uint* g3, thread float o[8]) {
    if (T == 30) {  // BF16
        uint4 q = *(device const uint4*)(w + b + 16u * sub);
        for (uint i = 0; i < 4; i++) { o[2 * i] = as_type<float>(q[i] << 16); o[2 * i + 1] = as_type<float>(q[i] & 0xFFFF0000u); }
        return;
    }
    int q[8]; float d, m = 0.0f;
    if (T == 8) {  // Q8_0, 8 blocks of 34
        uint p = b + 34u * (sub >> 2);
        d = h2f(ld16(w, p));
        uint2 v = ld8a2(w, p + 2u + (sub & 3u) * 8u);
        for (uint i = 0; i < 4; i++) { q[i] = sbyte(v.x >> (8u * i)); q[i + 4] = sbyte(v.y >> (8u * i)); }
    } else if (T == 12 || T == 13) {  // Q4_K, Q5_K
        uint e = sub * 8u, j = e >> 6, h = (e >> 5) & 1u, r = e & 31u, bit = 2u * j + h, s, mi;
        uint dm = ld32(w, b), sh = 8u * (bit & 3u);
        uint sa = (ld32(w, b + 4u) >> sh) & 255u, sc = (ld32(w, b + 8u) >> sh) & 255u, se = (ld32(w, b + 12u) >> sh) & 255u;
        if (bit < 4u) { s = sa & 63u; mi = sc & 63u; }
        else { s = (se & 15u) | (sa >> 6) << 4; mi = (se >> 4) | (sc >> 6) << 4; }
        d = h2f(dm & 0xFFFFu) * float(s); m = h2f(dm >> 16) * float(mi);
        uint2 v = *(device const uint2*)(w + b + (T == 12 ? 16u : 48u) + 32u * j + r);
        uint lo = (v.x >> (4u * h)) & 0x0F0F0F0Fu, hi = (v.y >> (4u * h)) & 0x0F0F0F0Fu;
        if (T == 13) {
            uint2 qh = *(device const uint2*)(w + b + 16u + r);
            lo |= ((qh.x >> bit) & 0x01010101u) << 4; hi |= ((qh.y >> bit) & 0x01010101u) << 4;
        }
        for (uint i = 0; i < 4; i++) { q[i] = int((lo >> (8u * i)) & 255u); q[i + 4] = int((hi >> (8u * i)) & 255u); }
    } else if (T == 14) {  // Q6_K (210-byte blocks: 2-aligned)
        uint e = sub * 8u, n = e >> 7, r = e & 127u, qt = r >> 5, k = r & 31u, ns = 4u * (qt >> 1), hs = 2u * qt;
        d = h2f(ld16(w, b + 208u)) * float(sbyte(uint(w[b + 192u + 8u * n + (k >> 4) + 2u * qt])));
        uint2 l = ld8a2(w, b + 64u * n + (qt & 1u) * 32u + k), hh = ld8a2(w, b + 128u + 32u * n + k);
        for (uint i = 0; i < 8; i++) {
            uint lw = i < 4 ? l.x : l.y, hw = i < 4 ? hh.x : hh.y, s8 = 8u * (i & 3u);
            q[i] = int((((lw >> s8) >> ns) & 15u) | (((hw >> s8) >> hs) & 3u) << 4) - 32;
        }
    } else if (T == 18 || T == 21) {  // IQ3_XXS, IQ3_S: grid bytes with signs
        uint ib = sub >> 2, l = sub & 3u, g0, g1, sg;
        uint qq = ld16(w, b + 2u + 8u * ib + 2u * l);
        if (T == 18) {
            uint aux = ld32a2(w, b + 66u + 4u * ib);
            d = h2f(ld16(w, b)) * (0.5f + float(aux >> 28)) * 0.5f;
            sg = ksign((aux >> (7u * l)) & 127u);
            g0 = g3[qq & 255u]; g1 = g3[qq >> 8];
        } else {
            uint hb = uint(w[b + 66u + ib]);
            sg = uint(w[b + 74u + 4u * ib + l]);
            d = h2f(ld16(w, b)) * float(1u + 2u * ((uint(w[b + 106u + ib / 2u]) >> (4u * (ib & 1u))) & 15u));
            g0 = g3[(qq & 255u) | ((hb << (8u - 2u * l)) & 256u)];
            g1 = g3[(qq >> 8) | ((hb << (7u - 2u * l)) & 256u)];
        }
        for (uint j = 0; j < 8; j++) {
            int v = int(((j < 4 ? g0 : g1) >> (8u * (j & 3u))) & 255u);
            q[j] = ((sg >> j) & 1u) != 0u ? -v : v;
        }
    } else {  // IQ4_XS (23)
        uint ib = sub >> 2, r = (sub & 3u) * 8u;
        uint2 hd = *(device const uint2*)(w + b);
        uint ls = ((hd.y >> (4u * ib)) & 15u) | ((hd.x >> (16u + 2u * ib)) & 3u) << 4;
        d = h2f(hd.x & 0xFFFFu) * float(int(ls) - 32);
        uint2 v = *(device const uint2*)(w + b + 8u + 16u * ib + (r & 15u));
        uint sh = r < 16u ? 0u : 4u;
        for (uint i = 0; i < 8; i++) q[i] = iq4_lut(((i < 4 ? v.x : v.y) >> (8u * (i & 3u) + sh)) & 15u);
    }
    for (uint i = 0; i < 8; i++) o[i] = d * float(q[i]) - m;
}

static inline float silu_(float x) { return x / (1.0f + precise::exp(-x)); }

kernel void main0(constant P& p [[buffer(0)]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                  uint lane [[thread_index_in_simdgroup]], uint3 wg [[threadgroup_position_in_grid]]) {
    threadgroup half xs[MP * PX];
    threadgroup half ws[BN * PW];
    uint n0 = wg.x * BN, ti = wg.y / (128u / MP), m0, cnt;
    WP wt;
    if (p.tiles != 0ul) {
        device const ulong* tl = (device const ulong*)p.tiles;
        ulong t = tl[2u * ti + 1u];
        wt = (WP)tl[2u * ti]; m0 = uint(t); cnt = uint(t >> 32);
    } else {
        wt = (WP)p.wd; m0 = ti * 128u; cnt = min(128u, p.nd - m0);
    }
    uint h0 = (wg.y % (128u / MP)) * MP;  // this workgroup's positions h0 .. h0 + MP of the tile
    if (h0 >= cnt) return;
    m0 += h0; cnt = min(MP, cnt - h0);
    // The IQ3 grids straight from the tables buffer (2 lookups per 8 values, cached).
    device const uint* g3 = (device const uint*)((ulong(TAB_HI) << 32 | ulong(TAB_LO)) + (T == 18 ? 30720ul : 31744ul));
    // X: invocation converts 4 floats at column xc of rows tid / (BK / 4) + XR q per K step.
    device const float* xp = (device const float*)p.x;
    device const int* xr = (device const int*)p.xrow;
    uint xc = (tid % (BK / 4u)) * 4u;
    long xo[XQ];
    for (uint q = 0; q < XQ; q++) {
        uint r = tid / (BK / 4u) + XR * q;
        xo[q] = r < cnt ? long(p.xrow != 0ul ? uint(xr[m0 + r]) : m0 + r) * long(p.xs) + long(xc) : -1;
    }
    // W: deq8 call c of an invocation decodes values 8 j .. 8 j + 7 of the K step for row r (i = tid + NT c).
    uint ns = p.nk * 64u / BK, rb = p.nk * 64u * SBB / 256u;
    float wv[WPT][8];
    for (uint c = 0; c < WPT; c++) {
        uint i = tid + NT * c, r = i / (BK / 8u), j = i % (BK / 8u);
        for (uint e = 0; e < 8; e++) wv[c][e] = 0.0f;
        if (n0 + r < p.rows) deq8(wt, (n0 + r) * rb, j, g3, wv[c]);
        threadgroup half4* d4 = (threadgroup half4*)(ws + r * PW + j * 8u);
        d4[0] = half4(wv[c][0], wv[c][1], wv[c][2], wv[c][3]); d4[1] = half4(wv[c][4], wv[c][5], wv[c][6], wv[c][7]);
    }
    uint sm = sg / NSGN, sn = sg % NSGN;  // positions 32 sm .., rows SN sn ..
    bool busy = 32u * sm < cnt;
    simdgroup_float8x8 acc[4][NJ];
    for (uint i = 0; i < 4; i++) for (uint j = 0; j < NJ; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float4 xv[XQ];
    for (uint q = 0; q < XQ; q++) xv[q] = xo[q] >= 0 ? *(device const float4*)(xp + xo[q]) : float4(0.0f);
    for (uint kb = 0; kb < ns; kb++) {
        for (uint q = 0; q < XQ; q++) {
            uint r = tid / (BK / 4u) + XR * q;
            *(threadgroup half4*)(xs + r * PX + xc) = half4(clamp(xv[q], float4(-65504.0f), float4(65504.0f)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (kb + 1u < ns) {
            for (uint q = 0; q < XQ; q++) xv[q] = xo[q] >= 0 ? *(device const float4*)(xp + xo[q] + long((kb + 1u) * BK)) : float4(0.0f);
            uint k0 = (kb + 1u) * BK;
            for (uint c = 0; c < WPT; c++) {
                uint i = tid + NT * c, r = i / (BK / 8u), j = i % (BK / 8u);
                if (n0 + r < p.rows) deq8(wt, (n0 + r) * rb + (k0 / 256u) * SBB, (k0 % 256u) / 8u + j, g3, wv[c]);
            }
        }
        if (busy) {
            for (uint kk = 0; kk < BK; kk += 8u) {
                simdgroup_half8x8 a[4], bm[NJ];
                for (uint i = 0; i < 4; i++) simdgroup_load(a[i], xs + (32u * sm + 8u * i) * PX + kk, PX);
                for (uint j = 0; j < NJ; j++) simdgroup_load(bm[j], ws + (SN * sn + 8u * j) * PW + kk, PW, ulong2(0, 0), true);
                for (uint i = 0; i < 4; i++) for (uint j = 0; j < NJ; j++) simdgroup_multiply_accumulate(acc[i][j], a[i], bm[j], acc[i][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (kb + 1u < ns) {
            for (uint c = 0; c < WPT; c++) {
                uint i = tid + NT * c, r = i / (BK / 8u), j = i % (BK / 8u);
                threadgroup half4* d4 = (threadgroup half4*)(ws + r * PW + j * 8u);
                d4[0] = half4(wv[c][0], wv[c][1], wv[c][2], wv[c][3]); d4[1] = half4(wv[c][4], wv[c][5], wv[c][6], wv[c][7]);
            }
        }
    }
    if (!busy) return;
    // Each 8 x 8 result through this simdgroup's 256 bytes of the (now free) X tile.
    threadgroup float* scr = (threadgroup float*)xs + sg * 64u;
    device float* y = (device float*)p.y;
    for (uint i = 0; i < 4; i++) for (uint j = 0; j < NJ; j++) {
        simdgroup_store(acc[i][j], scr, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint h = 0; h < 2; h++) {
            uint e = lane + 32u * h, r = 32u * sm + 8u * i + (e >> 3), n = n0 + SN * sn + 8u * j + (e & 7u);
            if (r < cnt && n < p.rows) {
                uint o = (m0 + r) * p.ys + n;
                float v = scr[e] * p.sc;
                y[o] = p.act == 0u ? v : p.act == 1u ? silu_(y[o]) * v : y[o] + v;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}
