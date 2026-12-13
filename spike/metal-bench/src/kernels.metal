// Metal feasibility spike kernels: Q4_K mat-vec and mat-mat on raw GGUF blocks.
//
// Adapted from llama.cpp's ggml-metal (MIT, https://github.com/ggml-org/llama.cpp, ggml/src/ggml-metal/kernels/
// mul_mv.metal kernel_mul_mv_q4_K_f32_impl, mul_mm.metal kernel_mul_mm, dequantize.h dequantize_q4_K).
// Copyright (c) 2023-2026 The ggml authors. Changes: arguments arrive as one constant struct of device pointers
// (each MTLBuffer's gpuAddress, the way Strata's Backend trait passes u64 device addresses), and an optional
// expert-id indirection (the MoE decode / grouped prefill shape) is folded in.

#include <metal_stdlib>
using namespace metal;

#define QK_K 256

typedef struct {
    half d;
    half dmin;
    uchar scales[12];
    uchar qs[QK_K / 2];
} block_q4_K; // 144 bytes, ggml layout (Strata uploads GGUF blocks unchanged)

static_assert(sizeof(block_q4_K) == 144, "block_q4_K");

// ---------------------------------------------------------------------------------------------------------------
// Mat-vec. y[k][row] = W[ids[k]][row] . x[k * x_per_expert]
// Grid: (rows / (NSG * NR0), 1, k). 32 * NSG threads.

struct MvArgs {
    device const uchar * w;      // weights (expert 0 when ids != 0)
    device const float * x;      // input rows
    device float       * y;      // output
    device const int   * ids;    // expert ids, or null for a dense matrix
    device const uint  * tab;    // IQ3_S grid (512 words), for mv_iq3s
    ulong w_expert_stride;       // bytes between experts
    uint  rows;
    uint  cols;
    uint  x_per_expert;          // 0: every expert reads x[0] (gate/up); 1: expert k reads x[k] (down)
};

constant constexpr short NR0 = 2; // rows per simdgroup (ggml N_R0_Q4_K)
constant constexpr short NSG = 2; // simdgroups per threadgroup (ggml N_SG_Q4_K)

kernel void mv_q4k(
        constant MvArgs & a [[buffer(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const short ix = tiisg / 8;
    const short it = tiisg % 8;
    const short iq = it / 4;
    const short ir = it % 4;

    const int nb = a.cols / QK_K;
    const uint nb01 = nb * sizeof(block_q4_K);
    const int first_row = (tgpig.x * NSG + sgitg) * NR0;
    const uint k = tgpig.z;

    device const uchar * wbase = a.w + (a.ids ? (ulong)a.ids[k] * a.w_expert_stride : 0);
    device const block_q4_K * x = (device const block_q4_K *)(wbase + (ulong)first_row * nb01);
    device const float * y = a.x + (ulong)k * a.x_per_expert * a.cols;

    float yl[16];
    float yh[16];
    float sumf[NR0] = {0.f};

    device const float * y4 = y + ix * QK_K + 64 * iq + 8 * ir;

    uint16_t sc16[4];
    thread const uint8_t * sc8 = (thread const uint8_t *)sc16;

    for (int ib = ix; ib < nb; ib += 4) {
        float4 sumy = {0.f, 0.f, 0.f, 0.f};
        for (short i = 0; i < 8; ++i) {
            yl[i + 0] = y4[i +   0]; sumy[0] += yl[i + 0];
            yl[i + 8] = y4[i +  32]; sumy[1] += yl[i + 8];
            yh[i + 0] = y4[i + 128]; sumy[2] += yh[i + 0];
            yh[i + 8] = y4[i + 160]; sumy[3] += yh[i + 8];
        }

        device const uint16_t * sc = (device const uint16_t *)x[ib].scales + iq;
        device const uint16_t * q1 = (device const uint16_t *)x[ib].qs + 16 * iq + 4 * ir;
        device const half     * dh = &x[ib].d;

        for (short row = 0; row < NR0; row++) {
            sc16[0] = sc[0] & kmask1;
            sc16[1] = sc[2] & kmask1;
            sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
            sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);

            device const uint16_t * q2 = q1 + 32;

            float4 acc1 = {0.f, 0.f, 0.f, 0.f};
            float4 acc2 = {0.f, 0.f, 0.f, 0.f};

#pragma unroll
            for (short i = 0; i < 4; ++i) {
                acc1[0] += yl[2 * i + 0] * (q1[i] & 0x000F);
                acc1[1] += yl[2 * i + 1] * (q1[i] & 0x0F00);
                acc1[2] += yl[2 * i + 8] * (q1[i] & 0x00F0);
                acc1[3] += yl[2 * i + 9] * (q1[i] & 0xF000);
                acc2[0] += yh[2 * i + 0] * (q2[i] & 0x000F);
                acc2[1] += yh[2 * i + 1] * (q2[i] & 0x0F00);
                acc2[2] += yh[2 * i + 8] * (q2[i] & 0x00F0);
                acc2[3] += yh[2 * i + 9] * (q2[i] & 0xF000);
            }

            sumf[row] += dh[0] * ((acc1[0] + 1.f / 256.f * acc1[1]) * sc8[0] +
                                  (acc1[2] + 1.f / 256.f * acc1[3]) * sc8[1] * 1.f / 16.f +
                                  (acc2[0] + 1.f / 256.f * acc2[1]) * sc8[4] +
                                  (acc2[2] + 1.f / 256.f * acc2[3]) * sc8[5] * 1.f / 16.f) -
                         dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);

            q1 += nb01 / 2;
            sc += nb01 / 2;
            dh += nb01 / 2;
        }
        y4 += 4 * QK_K;
    }

    device float * dst = a.y + (ulong)k * a.rows;
    for (short row = 0; row < NR0 && first_row + row < (int)a.rows; ++row) {
        const float s = simd_sum(sumf[row]);
        if (tiisg == 0) dst[first_row + row] = s;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Mat-mat with simdgroup_matrix (8x8 half tiles, f32 accumulate). Y[n][row] = sum_c W[row][c] * X[n][c].
// 64 weight rows x 32 positions per threadgroup of 128 threads, K steps of 32. Grid: (n / 32, rows / 64, groups).
// Group g (an expert in the grouped / MoE prefill shape) reads W + ids[g] * stride, X + g * n * cols and writes
// Y + g * n * rows. Shapes must be multiples of the tile (no bounds checks: the spike's shapes are).

struct MmArgs {
    device const uchar * w;
    device const float * x;
    device float       * y;
    device const int   * ids;
    ulong w_expert_stride;
    uint  rows;
    uint  cols;
    uint  n;                     // positions per group
};

static inline uchar2 get_scale_min_k4_just2(int j, int k, device const uchar * q) {
    return j < 4 ? uchar2{uchar(q[j + 0 + k] & 63), uchar(q[j + 4 + k] & 63)}
                 : uchar2{uchar((q[j + 4 + k] & 0xF) | ((q[j - 4 + k] & 0xc0) >> 2)), uchar((q[j + 4 + k] >> 4) | ((q[j - 0 + k] & 0xc0) >> 2))};
}

static inline void dequantize_q4_K(device const block_q4_K * xb, short il, thread half4x4 & reg) {
    device const uchar * q = xb->qs;
    short is = (il / 4) * 2;
    q = q + (il / 4) * 32 + 16 * (il & 1);
    il = il & 3;
    const uchar2 sc = get_scale_min_k4_just2(is, il / 2, xb->scales);
    const float d   = il < 2 ? xb->d : xb->d / 16.h;
    const float min = xb->dmin;
    const float dl = d * sc[0];
    const float ml = min * sc[1];
    const ushort mask = il < 2 ? 0x0F : 0xF0;
    for (int i = 0; i < 16; ++i) {
        reg[i / 4][i % 4] = (half)(dl * (q[i] & mask) - ml);
    }
}

kernel void mm_q4k(
        constant MmArgs & a [[buffer(0)]],
        threadgroup char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int NR0 = 64;
    constexpr int NR1 = 32;
    constexpr int NK  = 32;
    constexpr int NL0 = NK / 16;
    constexpr int NL1 = NK / 8;
    constexpr short nl = 16; // 16x16 sub-blocks per 256-element Q4_K block

    threadgroup half * sa = (threadgroup half *)(shmem);
    threadgroup half * sb = (threadgroup half *)(shmem + NR0 * NK * sizeof(half));

    const uint g  = tgpig.z;
    const int  r0 = tgpig.y * NR0;
    const int  r1 = tgpig.x * NR1;

    const short lr0 = (short)tiitg / NL0;
    const short lr1 = (short)tiitg / NL1;
    const short il0 = tiitg % NL0;
    short il = il0;

    const ulong nb01 = (ulong)(a.cols / QK_K) * sizeof(block_q4_K);
    device const uchar * wbase = a.w + (a.ids ? (ulong)a.ids[g] * a.w_expert_stride : 0);
    device const block_q4_K * x = (device const block_q4_K *)(wbase + nb01 * (r0 + lr0)) + il0 / nl;

    const short iy = 8 * (tiitg % NL1);
    device const float * y = a.x + ((ulong)g * a.n + r1 + lr1) * a.cols + iy;

    simdgroup_half8x8  ma[4];
    simdgroup_half8x8  mb[2];
    simdgroup_float8x8 mc[8];
    for (short i = 0; i < 8; i++) mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);

    for (uint loop_k = 0; loop_k < a.cols; loop_k += NK) {
        half4x4 temp_a;
        dequantize_q4_K(x, il, temp_a);

        threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
        for (short i = 0; i < 16; i++) {
            const short sx = 2 * il0 + i / 8;
            const short sy = (tiitg / NL0) / 8;
            const short lx = (tiitg / NL0) % 8;
            const short ly = i % 8;
            const short ib = 8 * sx + sy;
            *(sa + 64 * ib + 8 * ly + lx) = temp_a[i / 4][i % 4];
        }

        {
            const short sx = (tiitg % NL1);
            const short sy = (tiitg / NL1) / 8;
            const short ly = (tiitg / NL1) % 8;
            const short ib = 4 * sx + sy;
            *(threadgroup half2x4 *)(sb + 64 * ib + 8 * ly) = (half2x4)(*((device const float2x4 *)y));
        }

        il = (il + 2 < nl) ? il + 2 : il % 2;
        x  = (il < 2) ? x + (2 + nl - 1) / nl : x;
        y += NK;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half * lsma = (sa + 4 * 64 * (sgitg % 2));
        threadgroup const half * lsmb = (sb + 2 * 64 * (sgitg / 2));

#pragma unroll
        for (short ik = 0; ik < NK / 8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);
#pragma unroll
            for (short i = 0; i < 4; i++) simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
#pragma unroll
            for (short i = 0; i < 2; i++) simdgroup_load(mb[i], lsmb + 64 * i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
#pragma unroll
            for (short i = 0; i < 8; i++) simdgroup_multiply_accumulate(mc[i], mb[i / 4], ma[i % 4], mc[i]);
            lsma += 8 * 64;
            lsmb += 4 * 64;
        }
    }

    device float * C = a.y + (ulong)g * a.n * a.rows + (r0 + 32 * (sgitg & 1)) + (ulong)(r1 + 16 * (sgitg >> 1)) * a.rows;
    for (short i = 0; i < 8; i++) {
        simdgroup_store(mc[i], C + 8 * (i % 4) + (ulong)8 * a.rows * (i / 4), a.rows, 0, false);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Peak probes: f16 and f32 simdgroup_matrix FMA throughput from registers (no memory traffic), and bf16 compile.

kernel void peak_mma_f16(device float * out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    simdgroup_half8x8 a = make_filled_simdgroup_matrix<half, 8>(0.001h);
    simdgroup_half8x8 b = make_filled_simdgroup_matrix<half, 8>(0.002h);
    simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8>(0.f), c1 = c0, c2 = c0, c3 = c0;
    for (int i = 0; i < 4096; i++) {
        simdgroup_multiply_accumulate(c0, a, b, c0);
        simdgroup_multiply_accumulate(c1, a, b, c1);
        simdgroup_multiply_accumulate(c2, a, b, c2);
        simdgroup_multiply_accumulate(c3, a, b, c3);
    }
    threadgroup float tmp[64];
    simdgroup_store(c0, tmp, 8);
    simdgroup_store(c1, tmp, 8);
    simdgroup_store(c2, tmp, 8);
    simdgroup_store(c3, tmp, 8);
    if (tid % 32 == 0) out[tid / 32] = tmp[0];
}

#if __METAL_VERSION__ >= 310
kernel void peak_mma_bf16(device float * out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    simdgroup_bfloat8x8 a = make_filled_simdgroup_matrix<bfloat, 8>(bfloat(0.001f));
    simdgroup_bfloat8x8 b = make_filled_simdgroup_matrix<bfloat, 8>(bfloat(0.002f));
    simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8>(0.f), c1 = c0, c2 = c0, c3 = c0;
    for (int i = 0; i < 4096; i++) {
        simdgroup_multiply_accumulate(c0, a, b, c0);
        simdgroup_multiply_accumulate(c1, a, b, c1);
        simdgroup_multiply_accumulate(c2, a, b, c2);
        simdgroup_multiply_accumulate(c3, a, b, c3);
    }
    threadgroup float tmp[64];
    simdgroup_store(c0, tmp, 8);
    simdgroup_store(c1, tmp, 8);
    simdgroup_store(c2, tmp, 8);
    simdgroup_store(c3, tmp, 8);
    if (tid % 32 == 0) out[tid / 32] = tmp[0];
}
#endif

// Streaming read bandwidth: each thread sums float4s with a grid stride.
kernel void bw_read(device const float4 * src [[buffer(0)]], device float * out [[buffer(1)]], constant uint & n4 [[buffer(2)]],
                    uint tid [[thread_position_in_grid]], uint nthr [[threads_per_grid]]) {
    float4 s = 0;
    for (uint i = tid; i < n4; i += nthr) s += src[i];
    if (s.x == 12345.f) out[0] = s.y; // keep the loads
}

// ---------------------------------------------------------------------------------------------------------------
// KV row writes in Strata's layout (src/vulkan/shaders/common.glsl kv_put, src/cuda/kernels.cu kv_put):
//   q8 row: hd int8 values, then hd/32 f16 scales.        q4 row: hd/2 nibble bytes (q+8), then hd/32 f16 scales.
// One simdgroup holds one 32-value block. fdiv / f2h are the GLSL helpers ported unchanged (IEEE-rounded divide,
// round-to-nearest-even f16), so the bytes do not depend on the compiler's fast-math division.

static inline float fdiv(float a, float b) {
    float y0 = 1.0f / b;
    float y = fma(fma(-b, y0, 1.0f), y0, y0), q = a * y, r = fma(fma(-q, b, a), y, q);
    return isinf(a) || isinf(b) || b == 0.0f ? a / b : r;
}

static inline uint f2h(float x) {
    uint b = as_type<uint>(x), s = b >> 16 & 0x8000u, a = b & 0x7fffffffu;
    if (a > 0x7f800000u) return s | 0x7e00u;
    if (a >= 0x477ff000u) return s | 0x7c00u;
    if (a < 0x38800000u) return s | uint(rint(as_type<float>(a) * 16777216.0f));
    uint r = a - 0x38000000u;
    return s | (r + 0xfffu + (r >> 13 & 1u)) >> 13;
}

struct KvArgs {
    device const float * x;   // rows x hd values
    device uchar       * k8;  // rows x (hd + hd/16) bytes
    device uchar       * v4;  // rows x (hd/2 + hd/16) bytes
    uint hd;
    uint n;                   // rows * hd
    uint use_fdiv;            // 1: fdiv (portable), 0: the compiler's '/'
};

kernel void kv_put_q8q4(constant KvArgs & a [[buffer(0)]], uint e [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    if (e >= a.n) return;
    const uint hd = a.hd;
    const float x = a.x[e];
    const uint w = e % hd;
    const float amax = simd_max(fabs(x));
    // q8 (KV_MODE 1)
    {
        float d = a.use_fdiv ? fdiv(amax, 127.0f) : amax / 127.0f;
        float y = d == 0.0f ? 0.0f : (a.use_fdiv ? fdiv(x, d) : x / d), q = trunc(y);
        if (fabs(y - q) >= 0.5f) q += sign(y);
        device uchar * r = a.k8 + e / hd * (hd + hd / 16);
        r[w] = uchar(int(q) & 255);
        if (w % 32 == 0) *(device ushort *)(r + hd + 2 * (w / 32)) = ushort(f2h(d));
    }
    // q4 (KV_MODE 2)
    {
        float d = a.use_fdiv ? fdiv(amax, 7.0f) : amax / 7.0f;
        float y = d == 0.0f ? 0.0f : (a.use_fdiv ? fdiv(x, d) : x / d), qf = trunc(y);
        if (fabs(y - qf) >= 0.5f) qf += sign(y);
        uint nib = uint(clamp(int(qf), -7, 7) + 8);
        uint pair = nib | (simd_shuffle_xor(nib, 1) << 4);
        device uchar * r = a.v4 + e / hd * (hd / 2 + hd / 16);
        if ((w & 1u) == 0u) r[w / 2] = uchar(pair);
        if ((w & 31u) == 0u) *(device ushort *)(r + hd / 2 + 2 * (w / 32)) = ushort(f2h(d));
    }
}

// ---------------------------------------------------------------------------------------------------------------
// More mat-vecs for the types this model decodes with (ggml-metal mul_mv.metal kernel_mul_mv_{iq3_s,iq4_xs,q8_0}
// _f32_impl, adapted: dense rows, MvArgs pointers; q8_0 splits K inside one simdgroup instead of across four).

typedef struct { half d; uchar qs[QK_K / 4]; uchar qh[QK_K / 32]; uchar signs[QK_K / 8]; uchar scales[QK_K / 64]; } block_iq3_s;
typedef struct { half d; ushort scales_h; uchar scales_l[QK_K / 64]; uchar qs[QK_K / 2]; } block_iq4_xs;
typedef struct { half d; char qs[32]; } block_q8_0;
static_assert(sizeof(block_iq3_s) == 110, "iq3_s");
static_assert(sizeof(block_iq4_xs) == 136, "iq4_xs");
static_assert(sizeof(block_q8_0) == 34, "q8_0");

constant uchar kmask_iq2xs[8] = {1, 2, 4, 8, 16, 32, 64, 128};
constant float kvalues_iq4nl_f[16] = {-127.f, -104.f, -83.f, -65.f, -49.f, -35.f, -22.f, -10.f, 1.f, 13.f, 25.f, 38.f, 53.f, 69.f, 89.f, 113.f};

// 4 rows a simdgroup, 2 simdgroups (8 rows a threadgroup of 64). Grid: rows / 8.
kernel void mv_iq3s(constant MvArgs & a [[buffer(0)]], uint3 tgpig [[threadgroup_position_in_grid]],
                    ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NR = 4, NS = 2;
    threadgroup uint svalues[512];
    for (int i = 0; i < 8; ++i) svalues[(32 * sgitg + tiisg) * 8 + i] = a.tab[(32 * sgitg + tiisg) * 8 + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int nb = a.cols / QK_K, nb32 = nb * (QK_K / 32);
    const uint nb01 = nb * sizeof(block_iq3_s);
    const int first_row = (tgpig.x * NS + sgitg) * NR;
    device const block_iq3_s * x = (device const block_iq3_s *)(a.w + (ulong)first_row * nb01);
    const short ix = tiisg;
    float yl[32];
    float sumf[NR] = {0.f};
    device const float * y4 = a.x + 32 * ix;
    for (int ib32 = ix; ib32 < nb32; ib32 += 32) {
        for (short i = 0; i < 32; ++i) yl[i] = y4[i];
        const int ibl = ib32 / (QK_K / 32), ib = ib32 % (QK_K / 32);
        device const block_iq3_s * xr = x + ibl;
        device const uchar * qs = xr->qs + 8 * ib;
        device const uchar * qh = xr->qh + ib;
        device const uchar * sc = xr->scales + (ib / 2);
        device const uchar * signs = xr->signs + 4 * ib;
        device const half * dh = &xr->d;
        for (short row = 0; row < NR; row++) {
            const float d = (float)dh[0] * (1 + 2 * ((sc[0] >> 4 * (ib % 2)) & 0xf));
            float2 sum = {0};
            for (short l = 0; l < 4; ++l) {
                const threadgroup uint * t1 = qh[0] & kmask_iq2xs[2 * l + 0] ? svalues + 256 : svalues;
                const threadgroup uint * t2 = qh[0] & kmask_iq2xs[2 * l + 1] ? svalues + 256 : svalues;
                const threadgroup uchar * g1 = (const threadgroup uchar *)(t1 + qs[2 * l + 0]);
                const threadgroup uchar * g2 = (const threadgroup uchar *)(t2 + qs[2 * l + 1]);
                for (short j = 0; j < 4; ++j) {
                    sum[0] += yl[8 * l + j + 0] * g1[j] * select(1, -1, signs[l] & kmask_iq2xs[j + 0]);
                    sum[1] += yl[8 * l + j + 4] * g2[j] * select(1, -1, signs[l] & kmask_iq2xs[j + 4]);
                }
            }
            sumf[row] += d * (sum[0] + sum[1]);
            dh += nb01 / 2; qs += nb01; qh += nb01; sc += nb01; signs += nb01;
        }
        y4 += 32 * 32;
    }
    for (short row = 0; row < NR && first_row + row < (int)a.rows; ++row) {
        const float s = simd_sum(sumf[row]);
        if (tiisg == 0) a.y[first_row + row] = s;
    }
}

// 2 rows a simdgroup, 2 simdgroups. Grid: rows / 4.
kernel void mv_iq4xs(constant MvArgs & a [[buffer(0)]], uint3 tgpig [[threadgroup_position_in_grid]],
                     ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NR = 2, NS = 2;
    threadgroup float shmem_f32[2][32];
    shmem_f32[sgitg][tiisg] = kvalues_iq4nl_f[tiisg % 16];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float * kv = shmem_f32[sgitg];

    const int nb = a.cols / QK_K;
    const int first_row = (tgpig.x * NS + sgitg) * NR;
    device const block_iq4_xs * x = (device const block_iq4_xs *)(a.w + (ulong)first_row * nb * sizeof(block_iq4_xs));
    const short ix = tiisg / 16, it = tiisg % 16, ib = it / 2, il = it % 2;
    float4 yl[4];
    float sumf[NR] = {0.f};
    device const float * yb = a.x + ix * QK_K + ib * 32 + il * 8;
    uint aux32[2];
    thread const uchar * q8 = (thread const uchar *)aux32;
    float4 qf1, qf2;
    for (int ibl = ix; ibl < nb; ibl += 2) {
        device const float4 * y4 = (device const float4 *)yb;
        yl[0] = y4[0]; yl[1] = y4[4]; yl[2] = y4[1]; yl[3] = y4[5];
        for (short row = 0; row < NR; ++row) {
            device const block_iq4_xs & xb = x[row * nb + ibl];
            device const uint * q4 = (device const uint *)(xb.qs + 16 * ib + 8 * il);
            float4 acc1 = {0.f}, acc2 = {0.f};
            aux32[0] = (q4[0]) & 0x0f0f0f0f; aux32[1] = (q4[0] >> 4) & 0x0f0f0f0f;
            qf1 = {kv[q8[0]], kv[q8[1]], kv[q8[2]], kv[q8[3]]};
            qf2 = {kv[q8[4]], kv[q8[5]], kv[q8[6]], kv[q8[7]]};
            acc1 += yl[0] * qf1; acc2 += yl[1] * qf2;
            aux32[0] = (q4[1]) & 0x0f0f0f0f; aux32[1] = (q4[1] >> 4) & 0x0f0f0f0f;
            qf1 = {kv[q8[0]], kv[q8[1]], kv[q8[2]], kv[q8[3]]};
            qf2 = {kv[q8[4]], kv[q8[5]], kv[q8[6]], kv[q8[7]]};
            acc1 += yl[2] * qf1; acc2 += yl[3] * qf2;
            acc1 += acc2;
            const int ls = (((xb.scales_l[ib / 2] >> 4 * (ib % 2)) & 0xf) | (((xb.scales_h >> 2 * ib) & 3) << 4)) - 32;
            sumf[row] += (float)xb.d * ls * (acc1[0] + acc1[1] + acc1[2] + acc1[3]);
        }
        yb += 2 * QK_K;
    }
    for (short row = 0; row < NR && first_row + row < (int)a.rows; ++row) {
        const float s = simd_sum(sumf[row]);
        if (tiisg == 0) a.y[first_row + row] = s;
    }
}

// 4 rows a simdgroup, 2 simdgroups; 4 lanes a 32-value block, 8 blocks per step. Grid: rows / 8.
kernel void mv_q8_0(constant MvArgs & a [[buffer(0)]], uint3 tgpig [[threadgroup_position_in_grid]],
                    ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NR = 4, NS = 2, NQ = 8;
    const int nb = a.cols / 32;
    const int first_row = (tgpig.x * NS + sgitg) * NR;
    device const block_q8_0 * x = (device const block_q8_0 *)(a.w + (ulong)first_row * nb * sizeof(block_q8_0));
    const short ix = tiisg / 4, il = tiisg % 4;
    float yl[NQ];
    float sumf[NR] = {0.f};
    device const float * yb = a.x + ix * 32 + il * NQ;
    for (int ib = ix; ib < nb; ib += 8) {
        for (short i = 0; i < NQ; ++i) yl[i] = yb[i];
        for (short row = 0; row < NR; row++) {
            device const block_q8_0 & b = x[row * nb + ib];
            device const char * qs = b.qs + il * NQ;
            float sumq = 0.f;
            for (short i = 0; i < NQ; ++i) sumq += qs[i] * yl[i];
            sumf[row] += sumq * (float)b.d;
        }
        yb += 8 * 32;
    }
    for (short row = 0; row < NR && first_row + row < (int)a.rows; ++row) {
        const float s = simd_sum(sumf[row]);
        if (tiisg == 0) a.y[first_row + row] = s;
    }
}
