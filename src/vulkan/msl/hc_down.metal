// hc_down: the first half of a qwen4exp hyper-connection read (`hc_read` in gpu_model.rs) in one dispatch, in place of
// rms_norm_streams + the down / inject GEMVs (gemvq2_silu_n): every workgroup recomputes the per-stream RMS of the
// token's stack (hc x n floats, cached), applies it and the gamma to x on the fly, and takes R rows of [down; inject]
// (Q8_0, hc x n columns) with NSG simdgroups splitting each row as gemv_q8m does. lo = silu(down xn * sc1 * ssc),
// inj = inject xn * sc2. Workgroup 0 also stores xn (read by hc_upmix). Grid (rows / R, nt); workgroup 32 NSG.
// With out not 0, the pending hc_write of out into the stack (stream c += out * 2 sigmoid(injp[c] / hc), injp = the
// previous read's inj) is applied to x on the fly; hc_upmix stores it. The new inj goes to injs (a scratch), which
// hc_upmix copies over injp once every workgroup has read the old values.
// Not bit-identical to the three kernels it replaces: the norm and the row sums add in another order.
#include <metal_stdlib>
using namespace metal;

#ifndef R
#define R 4u
#endif
#ifndef NSG
#define NSG 8u
#endif

struct P { ulong r; ulong w; ulong xn; ulong down; ulong inj; ulong lo; ulong injs; ulong out; ulong injp; uint rows; uint rows2; uint n; uint hc; float sc1; float sc2; float ssc; float eps; };
static inline float sigmoid_(float x) { return precise::divide(1.0f, 1.0f + precise::exp(-x)); }

static inline float silu_(float x) { return precise::divide(x, 1.0f + precise::exp(-x)); }

kernel void main0(constant P& p [[buffer(0)]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                  uint lane [[thread_index_in_simdgroup]], uint3 wg [[threadgroup_position_in_grid]]) {
    threadgroup float part[NSG][8];
    threadgroup float scs[8];
    threadgroup float red[NSG][R];
    uint t = wg.y, d = p.hc * p.n, tot = p.rows + p.rows2;
    device const float* x = (device const float*)p.r + ulong(t) * d;
    device const float* w = (device const float*)p.w;
    device const float* o = (device const float*)p.out + ulong(t) * p.n;
    bool pend = p.out != 0ul;
    float f[8];  // hc_write's factor per stream
    for (uint s = 0; s < p.hc; s++) f[s] = pend ? 2.0f * sigmoid_(precise::divide(((device const float*)p.injp)[t * p.hc + s], float(p.hc))) : 0.0f;
    #define XV(i) (pend ? x[i] + o[(i) % p.n] * f[(i) / p.n] : x[i])
    // One pass: the workgroup's simdgroups cover all of x between them, so the per-stream sums of squares and the
    // per-stream row sums of x * gamma come out of the same loop; the RMS scales apply at the end (they are per stream).
    uint row0 = wg.x * R;
    uint nb = d / 32u, ix = lane / 4u, il = lane % 4u;
    device const uchar* wb[R];
    bool sec[R];
    uint lr[R];
    for (uint r = 0; r < R; r++) {
        uint row = min(row0 + r, tot - 1u);
        sec[r] = row >= p.rows;
        lr[r] = sec[r] ? row - p.rows : row;
        wb[r] = (device const uchar*)(sec[r] ? p.inj : p.down) + ulong(lr[r]) * nb * 34u + il * 8u;
    }
    float acc[R][8], ss[8];
    for (uint s = 0; s < p.hc; s++) { ss[s] = 0.0f; for (uint r = 0; r < R; r++) acc[r][s] = 0.0f; }
    for (uint ib = sg * 8u + ix; ib < nb; ib += 8u * NSG) {
        uint e = ib * 32u + il * 8u;  // 8 values, all in one stream (n % 32 == 0)
        uint s = e / p.n;
        float4 xa = ((device const float4*)(x + e))[0], xb = ((device const float4*)(x + e))[1];
        if (pend) { xa += ((device const float4*)(o + e % p.n))[0] * f[s]; xb += ((device const float4*)(o + e % p.n))[1] * f[s]; }
        ss[s] += dot(xa, xa) + dot(xb, xb);
        float4 ya = xa * ((device const float4*)(w + e))[0], yb = xb * ((device const float4*)(w + e))[1];
        for (uint r = 0; r < R; r++) {
            device const uchar* q = wb[r] + ib * 34u;
            float dq = float(*(device const half*)(q - il * 8u));
            device const ushort* qs = (device const ushort*)(q + 2u);
            char2 c0 = as_type<char2>(qs[0]), c1 = as_type<char2>(qs[1]), c2 = as_type<char2>(qs[2]), c3 = as_type<char2>(qs[3]);
            acc[r][s] += (dot(float4(c0.x, c0.y, c1.x, c1.y), ya) + dot(float4(c2.x, c2.y, c3.x, c3.y), yb)) * dq;
        }
    }
    for (uint s = 0; s < p.hc; s++) {
        float v = simd_sum(ss[s]);
        if (lane == 0) part[sg][s] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < p.hc) {
        float a = 0.0f;
        for (uint g = 0; g < NSG; g++) a += part[g][tid];
        scs[tid] = precise::divide(1.0f, precise::sqrt(precise::divide(a, float(p.n)) + p.eps));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wg.x == 0) {
        device float* xn = (device float*)p.xn + ulong(t) * d;
        for (uint i = tid; i < d; i += 32u * NSG) xn[i] = XV(i) * scs[i / p.n] * w[i];
    }
    for (uint r = 0; r < R; r++) { float v = 0.0f; for (uint s = 0; s < p.hc; s++) v += acc[r][s] * scs[s]; acc[r][0] = v; }
    for (uint r = 0; r < R; r++) { float v = simd_sum(acc[r][0]); if (lane == 0) red[sg][r] = v; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row0 >= tot || tid >= R || row0 + tid >= tot) return;
    float v = 0.0f;
    for (uint g = 0; g < NSG; g++) v += red[g][tid];
    if (sec[tid]) ((device float*)p.injs)[t * p.rows2 + lr[tid]] = v * p.sc2;
    else ((device float*)p.lo)[t * p.rows + lr[tid]] = silu_(v * p.sc1 * p.ssc);
}
