// hc_upmix: the second half of a qwen4exp hyper-connection read in one dispatch, in place of the up GEMV + hc_mix_q:
// workgroup (x, t) takes outputs i = 32 x .. 32 x + 31 of token t. Its hc simdgroups compute rows c n + i of
// g = up lo * sc (Q8_0, rank columns: 8 lanes a row, one 32-value block each), then
// h[i] = sum_c xn[c n + i] sigmoid(g[c n + i]) / hc, and, with q not null, quantize those 32 values as quant_x does
// (one scale per 32: the non-llama layout, q bytes then nt n / 32 float scales). Workgroup 32 hc (hc <= 8) x NS.
// Then the pending hc_write of hc_down (out not 0): stream c of r += out * 2 sigmoid(injp[c] / hc) for these i,
// out = 0 with clear; and the workgroup that takes the token's last ticket (cnt[t], left 0) copies hc_down's new inj
// from injs over injp, after every workgroup has read the old one.
#include <metal_stdlib>
using namespace metal;
#ifndef NS
#define NS 4u
#endif

struct P { ulong lo; ulong up; ulong xn; ulong h; ulong q; ulong r; ulong out; ulong injp; ulong injs; ulong cnt; uint n; uint hc; uint rank; uint nt; float sc; uint clear; };

static inline float sigmoid_(float x) { return precise::divide(1.0f, 1.0f + precise::exp(-x)); }

kernel void main0(constant P& p [[buffer(0)]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                  uint3 wg [[threadgroup_position_in_grid]], uint3 ng [[threadgroups_per_grid]]) {
    threadgroup float g[8][32];
    // NS simdgroups a stream, each 32 / NS rows (8 lanes a row, 4 rows a pass).
    uint t = wg.y, i0 = wg.x * 32u, c = sg / NS, part = sg % NS, nb = p.rank / 32u, d = p.hc * p.n;
    // Lane: block b = lane % 8 (b < nb, rank <= 256) of rows 4 j + lane / 8.
    uint b = lane % 8u, rl = lane / 8u;
    float yl[32];
    device const float* lo = (device const float*)p.lo + t * p.rank + b * 32u;
    for (uint k = 0; k < 32; k++) yl[k] = b < nb ? lo[k] : 0.0f;
    for (uint j = part * (8u / NS); j < (part + 1u) * (8u / NS); j++) {
        uint row = c * p.n + i0 + 4u * j + rl;
        float a = 0.0f;
        if (b < nb) {
            device const uchar* q = (device const uchar*)p.up + ulong(row) * nb * 34u + b * 34u;
            float dq = float(*(device const half*)q);
            device const ushort* qs = (device const ushort*)(q + 2u);
            for (uint k = 0; k < 16; k++) { char2 cc = as_type<char2>(qs[k]); a = fma(float(cc.x), yl[2 * k], a); a = fma(float(cc.y), yl[2 * k + 1], a); }
            a *= dq;
        }
        a += simd_shuffle_xor(a, 1); a += simd_shuffle_xor(a, 2); a += simd_shuffle_xor(a, 4);
        if (b == 0) g[c][4u * j + rl] = a * p.sc;
    }
    // The pending write: simdgroup c takes stream c of these 32 i (old inj read before this workgroup's ticket).
    uint i = i0 + lane;
    if (p.out != 0ul && part == 0) {
        device float* o = (device float*)p.out + ulong(t) * p.n;
        float fc = 2.0f * sigmoid_(precise::divide(((device const float*)p.injp)[t * p.hc + c], float(p.hc)));
        device float* r = (device float*)p.r + ulong(t) * d + c * p.n;
        r[i] = r[i] + o[i] * fc;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (p.out != 0ul && p.clear != 0u && sg == 0) ((device float*)p.out)[ulong(t) * p.n + i] = 0.0f;
    if (sg == 0 && lane == 0) {
        device atomic_uint* cn = (device atomic_uint*)p.cnt + t;
        if (atomic_fetch_add_explicit(cn, 1u, memory_order_relaxed) == ng.x - 1u) {
            for (uint s = 0; s < p.hc; s++) ((device float*)p.injp)[t * p.hc + s] = ((device const float*)p.injs)[t * p.hc + s];
            atomic_store_explicit(cn, 0u, memory_order_relaxed);
        }
    }
    if (sg != 0) return;
    device const float* xn = (device const float*)p.xn + ulong(t) * d;
    float v = 0.0f;
    for (uint s = 0; s < p.hc; s++) v += precise::divide(xn[s * p.n + i] * sigmoid_(g[s][lane]), float(p.hc));
    ((device float*)p.h)[t * p.n + i] = v;
    if (p.q == 0ul) return;
    float mx = simd_max(fabs(v));
    float dd = precise::divide(mx, 127.0f), id = mx > 0.0f ? precise::divide(127.0f, mx) : 0.0f;
    int r = int(rint(v * id));
    // Pack 4 lanes' bytes into one word (lane 4 k writes word k).
    uint by = uint(r) & 255u;
    uint w4 = by | (simd_shuffle_down(by, 1) << 8) | (simd_shuffle_down(by, 2) << 16) | (simd_shuffle_down(by, 3) << 24);
    uint e = t * p.n + i;
    if ((lane & 3u) == 0) ((device uint*)p.q)[e / 4u] = w4;
    if (lane == 0) ((device float*)(p.q + ulong(p.nt) * p.n))[e / 32u] = dd;
}
