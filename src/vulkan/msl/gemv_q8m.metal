// gemv_q8m: the Apple decode GEMV of Q8_0 weights with f32 x (gemv_g's contract and push constants: up to 4 inputs, the
// dual matrix of gemvq2, the row ids of gemv_rows, the hc down silu epilogue) as native Metal, so that the work shape
// can be chosen per matrix: R rows a workgroup sharing each x load, and NSG simdgroups that either split each row's
// blocks (KS 1, summed through threadgroup memory) or take R rows each (KS 0). Specialization (function) constants: 5
// inputs, 7 R, 8 NSG, 9 KS; the host sets the workgroup size to 32 NSG (`gemv_q8m_shape` in mod.rs). Lanes as ggml-metal's
// kernel_mul_mv_q8_0_f32 (MIT, ggml authors): 4 lanes a 34-byte block, 8 values each, 8 blocks a simdgroup step.
// Not bit-identical to gemv_g when the split differs: the partial sums are added in another order.
#include <metal_stdlib>
using namespace metal;

constant uint NTK [[function_constant(5)]];
constant uint R [[function_constant(7)]];
constant uint NSG [[function_constant(8)]];
constant uint KS [[function_constant(9)]];

struct P { ulong w; ulong x; ulong y; ulong w2; ulong y2; ulong ids; uint ys; uint rows; uint rows2; uint cols; float sc1; float sc2; uint xs; float ssc; };

static inline float silu_(float x) { return precise::divide(x, 1.0f + precise::exp(-x)); }

kernel void main0(constant P& p [[buffer(0)]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                  uint3 wg [[threadgroup_position_in_grid]]) {
    threadgroup float red[8][8][4];
    uint tot = p.rows + p.rows2;
    uint row0 = KS != 0 ? wg.x * R : (wg.x * NSG + sg) * R;
    if (row0 >= tot) return;
    uint nb = p.cols / 32u, ix = lane / 4u, il = lane % 4u;
    device const uchar* wb[8];
    bool sec[8];
    uint lr[8];
    device const int* ids = (device const int*)p.ids;
    for (uint r = 0; r < R; r++) {
        uint row = min(row0 + r, tot - 1u);
        sec[r] = row >= p.rows;
        lr[r] = sec[r] ? row - p.rows : row;
        uint wrow = (!sec[r] && p.ids != 0ul) ? uint(ids[lr[r]]) : lr[r];
        wb[r] = (device const uchar*)(sec[r] ? p.w2 : p.w) + ulong(wrow) * nb * 34u + il * 8u;
    }
    float acc[8][4];
    for (uint r = 0; r < R; r++) for (uint t = 0; t < NTK; t++) acc[r][t] = 0.0f;
    device const float* xp = (device const float*)p.x + il * 8u;
    uint st = KS != 0 ? 8u * NSG : 8u, ib0 = (KS != 0 ? sg * 8u : 0u) + ix;
    for (uint ib = ib0; ib < nb; ib += st) {
        float4 ya[4], yb[4];
        for (uint t = 0; t < NTK; t++) {
            device const float4* xv = (device const float4*)(xp + t * p.xs + ib * 32u);
            ya[t] = xv[0]; yb[t] = xv[1];
        }
        for (uint r = 0; r < R; r++) {
            device const uchar* q = wb[r] + ib * 34u;
            float d = float(*(device const half*)(q - il * 8u));
            device const ushort* qs = (device const ushort*)(q + 2u);
            char2 c0 = as_type<char2>(qs[0]), c1 = as_type<char2>(qs[1]), c2 = as_type<char2>(qs[2]), c3 = as_type<char2>(qs[3]);
            float4 qa = float4(c0.x, c0.y, c1.x, c1.y), qb = float4(c2.x, c2.y, c3.x, c3.y);
            for (uint t = 0; t < NTK; t++) acc[r][t] += (dot(qa, ya[t]) + dot(qb, yb[t])) * d;
        }
    }
    if (KS != 0 && NSG > 1) {
        for (uint r = 0; r < R; r++) for (uint t = 0; t < NTK; t++) {
            float v = simd_sum(acc[r][t]);
            if (lane == 0) red[sg][r][t] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg != 0) return;
        for (uint r = 0; r < R; r++) for (uint t = 0; t < NTK; t++) {
            float v = 0.0f;
            for (uint s = 0; s < NSG; s++) v += red[s][r][t];
            acc[r][t] = v;
        }
    } else {
        for (uint r = 0; r < R; r++) for (uint t = 0; t < NTK; t++) acc[r][t] = simd_sum(acc[r][t]);
    }
    if (lane != 0) return;
    for (uint r = 0; r < R; r++) {
        if (row0 + r >= tot) break;
        device float* y = (device float*)(sec[r] ? p.y2 : p.y);
        uint ys = sec[r] ? p.rows2 : p.ys;
        float sc = sec[r] ? p.sc2 : p.sc1;
        for (uint t = 0; t < NTK; t++) {
            float v = acc[r][t] * sc;
            y[t * ys + lr[r]] = (!sec[r] && p.ssc != 0.0f) ? silu_(v * p.ssc) : v;
        }
    }
}
