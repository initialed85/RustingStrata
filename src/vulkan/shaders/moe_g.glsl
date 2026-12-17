// moe_gemv_g / moe_down_g: expert GEMV rows of type T (IQ3_S, IQ4_XS, Q4_K) against f32 x, in llama.cpp ggml-metal's
// work mapping (mul_mv.metal kernel_mul_mv_{iq3_s,iq4_xs,q4_K}_f32_impl, MIT, ggml authors). The including kernel
// declares the push constants p with the input p.x (f32) and its width p.cols, after common.glsl and tables.glsl.
layout(constant_id = 1) const uint T = 21;   // ggml type: 21 IQ3_S, 23 IQ4_XS, 12 Q4_K
layout(constant_id = 5) const uint NT = 1;   // slots of one expert a workgroup can take (1, 2 or 4)
layout(constant_id = 6) const uint QS = 4;   // Q4_K: lane groups of 8 along a row (4, 2 or 1; 4 / QS rows side by side)
layout(constant_id = 7) const uint WG = 64;  // invocations: WG / 32 subgroups
layout(constant_id = 8) const uint R = 2;    // rows a subgroup (Q4_K: a lane group); Vk::moe_g_spec
layout(constant_id = 9) const uint BM = 0;   // moe_gemv_g: 1 = workgroup x is block * slots + slot (Vk::moe_g_spec)
const uint NSG = WG / 32;
const uint G = T == 12 ? 4 / QS : 1;         // row groups in a subgroup
const uint RS = R * G;                       // rows a subgroup

shared uint s_grid[T == 21 ? 512 : 1];
shared float s_kv[T == 23 ? 16 : 1];

float h2f(uint h) { return unpackHalf2x16(h).x; }
uint b8(U16 w, uint byte) { return (uint(w.v[byte >> 1]) >> (8u * (byte & 1u))) & 255u; }
uint u32at(U16 w, uint byte) { return uint(w.v[byte >> 1]) | uint(w.v[(byte >> 1) + 1]) << 16; }  // byte even

// IQ3_S, 110 bytes a block: d @0, qs[64] @2, qh[8] @66, signs[32] @74, scales[4] @106. A lane takes a 32-value
// sub-block (ib32), the 32 lanes 32 sub-blocks at a time.
void rows_iq3_s(U16 w, uint wr[R], uint xo[NT], uint nm, uint lane, inout float acc[R][NT]) {
    uint nb32 = p.cols / 32;
    for (uint ib32 = lane; ib32 < nb32; ib32 += 32) {
        float yl[NT][32];
        [[unroll]] for (uint t = 0; t < NT; t++) if (t < nm) [[unroll]] for (uint i = 0; i < 32; i++) yl[t][i] = p.x.v[xo[t] + ib32 * 32 + i];
        uint ibl = ib32 / 8, ib = ib32 % 8;
        [[unroll]] for (uint r = 0; r < R; r++) {
            uint b = wr[r] + ibl * 110;
            float db = h2f(uint(w.v[b >> 1]));
            float d = db * float(1 + 2 * ((b8(w, b + 106 + ib / 2) >> (4 * (ib % 2))) & 15u));
            uint qh = b8(w, b + 66 + ib);
            uint q01 = u32at(w, b + 2 + 8 * ib), q23 = u32at(w, b + 6 + 8 * ib);
            uint sg = u32at(w, b + 74 + 4 * ib);
            [[unroll]] for (uint t = 0; t < NT; t++) if (t < nm) {
                float s0 = 0.0, s1 = 0.0;
                [[unroll]] for (uint l = 0; l < 4; l++) {
                    uint qq = l < 2 ? q01 : q23, sh = 16 * (l & 1);
                    uint g1 = s_grid[((qq >> sh) & 255u) | (((qh >> (2 * l)) & 1u) << 8)];
                    uint g2 = s_grid[((qq >> (sh + 8)) & 255u) | (((qh >> (2 * l + 1)) & 1u) << 8)];
                    uint sl = sg >> (8 * l);
                    [[unroll]] for (uint j = 0; j < 4; j++) {
                        float v1 = float((g1 >> (8 * j)) & 255u), v2 = float((g2 >> (8 * j)) & 255u);
                        s0 += yl[t][8 * l + j] * (((sl >> j) & 1u) != 0u ? -v1 : v1);
                        s1 += yl[t][8 * l + j + 4] * (((sl >> (j + 4)) & 1u) != 0u ? -v2 : v2);
                    }
                }
                acc[r][t] += d * (s0 + s1);
            }
        }
    }
}

// IQ4_XS, 136 bytes a block: d @0, scales_h @2, scales_l[4] @4, qs[128] @8. 16 lanes a block (2 blocks a step), a
// lane 8 bytes of one 32-value sub-block: values 8 il .. +7 (low nibbles) and 16 + 8 il .. +7 (high).
void rows_iq4_xs(U16 w, uint wr[R], uint xo[NT], uint nm, uint lane, inout float acc[R][NT]) {
    uint nb = p.cols / 256, ix = lane / 16, it = lane % 16, ib = it / 2, il = it % 2;
    for (uint ibl = ix; ibl < nb; ibl += 2) {
        vec4 yl[NT][4];
        [[unroll]] for (uint t = 0; t < NT; t++) if (t < nm) {
            uint o = xo[t] + ibl * 256 + ib * 32 + il * 8;
            yl[t][0] = vec4(p.x.v[o], p.x.v[o + 1], p.x.v[o + 2], p.x.v[o + 3]);
            yl[t][1] = vec4(p.x.v[o + 16], p.x.v[o + 17], p.x.v[o + 18], p.x.v[o + 19]);
            yl[t][2] = vec4(p.x.v[o + 4], p.x.v[o + 5], p.x.v[o + 6], p.x.v[o + 7]);
            yl[t][3] = vec4(p.x.v[o + 20], p.x.v[o + 21], p.x.v[o + 22], p.x.v[o + 23]);
        }
        [[unroll]] for (uint r = 0; r < R; r++) {
            uint b = wr[r] + ibl * 136;
            float d = h2f(uint(w.v[b >> 1]));
            uint sh = uint(w.v[(b >> 1) + 1]);
            int ls = int(((b8(w, b + 4 + ib / 2) >> (4 * (ib % 2))) & 15u) | (((sh >> (2 * ib)) & 3u) << 4)) - 32;
            uint q0 = u32at(w, b + 8 + 16 * ib + 8 * il), q1 = u32at(w, b + 12 + 16 * ib + 8 * il);
            vec4 a0 = vec4(s_kv[q0 & 15u], s_kv[(q0 >> 8) & 15u], s_kv[(q0 >> 16) & 15u], s_kv[(q0 >> 24) & 15u]);
            vec4 a1 = vec4(s_kv[(q0 >> 4) & 15u], s_kv[(q0 >> 12) & 15u], s_kv[(q0 >> 20) & 15u], s_kv[q0 >> 28]);
            vec4 a2 = vec4(s_kv[q1 & 15u], s_kv[(q1 >> 8) & 15u], s_kv[(q1 >> 16) & 15u], s_kv[(q1 >> 24) & 15u]);
            vec4 a3 = vec4(s_kv[(q1 >> 4) & 15u], s_kv[(q1 >> 12) & 15u], s_kv[(q1 >> 20) & 15u], s_kv[q1 >> 28]);
            float dl = d * float(ls);
            [[unroll]] for (uint t = 0; t < NT; t++) if (t < nm) {
                vec4 s = yl[t][0] * a0 + yl[t][1] * a1 + yl[t][2] * a2 + yl[t][3] * a3;
                acc[r][t] += dl * ((s.x + s.y) + (s.z + s.w));
            }
        }
    }
}

// Q4_K, 144 bytes a block: d, dmin @0, 12 scale bytes @4, qs @16 (gemv_g's rows_q4_k). 8 lanes a block, QS blocks a
// step; with QS < 4 the other lane groups take other rows (G of them), so a narrow matrix (the down experts, 512
// columns: 2 blocks a row) keeps all 32 lanes busy. wr holds the rows of this lane's group.
void rows_q4_k(U16 w, uint wr[R], uint xo[NT], uint nm, uint lane, inout float acc[R][NT]) {
    uint nb = p.cols / 256, ix = (lane / 8) % QS, it = lane % 8, iq = it / 4, ir = it % 4;
    for (uint ib = ix; ib < nb; ib += QS) {
        float yl[NT][16], yh[NT][16]; vec4 sumy[NT];
        [[unroll]] for (uint t = 0; t < NT; t++) if (t < nm) {
            sumy[t] = vec4(0.0);
            uint yo = xo[t] + ib * 256 + 64 * iq + 8 * ir;
            [[unroll]] for (uint i = 0; i < 8; i++) {
                yl[t][i] = p.x.v[yo + i];            sumy[t][0] += yl[t][i];
                yl[t][i + 8] = p.x.v[yo + i + 32];   sumy[t][1] += yl[t][i + 8];
                yh[t][i] = p.x.v[yo + i + 128];      sumy[t][2] += yh[t][i];
                yh[t][i + 8] = p.x.v[yo + i + 160];  sumy[t][3] += yh[t][i + 8];
            }
        }
        [[unroll]] for (uint r = 0; r < R; r++) {
            uint b = (wr[r] + ib * 144) >> 1, sc = b + 2 + iq, q1 = b + 8 + 16 * iq + 4 * ir, q2 = q1 + 32;
            uint s0 = uint(w.v[sc]), s2 = uint(w.v[sc + 2]), s4 = uint(w.v[sc + 4]);
            uint c0 = s0 & 0x3f3fu, c1 = s2 & 0x3f3fu, c2 = (s4 & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2), c3 = ((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2);
            vec2 dm = unpackHalf2x16(uint(w.v[b]) | (uint(w.v[b + 1]) << 16));
            uint qa[4], qc[4];
            [[unroll]] for (uint i = 0; i < 4; i++) { qa[i] = uint(w.v[q1 + i]); qc[i] = uint(w.v[q2 + i]); }
            [[unroll]] for (uint t = 0; t < NT; t++) if (t < nm) {
                vec4 acc1 = vec4(0.0), acc2 = vec4(0.0);
                [[unroll]] for (uint i = 0; i < 4; i++) {
                    acc1[0] += yl[t][2 * i + 0] * float(qa[i] & 0x000Fu);
                    acc1[1] += yl[t][2 * i + 1] * float(qa[i] & 0x0F00u);
                    acc1[2] += yl[t][2 * i + 8] * float(qa[i] & 0x00F0u);
                    acc1[3] += yl[t][2 * i + 9] * float(qa[i] & 0xF000u);
                    acc2[0] += yh[t][2 * i + 0] * float(qc[i] & 0x000Fu);
                    acc2[1] += yh[t][2 * i + 1] * float(qc[i] & 0x0F00u);
                    acc2[2] += yh[t][2 * i + 8] * float(qc[i] & 0x00F0u);
                    acc2[3] += yh[t][2 * i + 9] * float(qc[i] & 0xF000u);
                }
                acc[r][t] += dm.x * ((acc1[0] + acc1[1] / 256.0) * float(c0 & 255u) + (acc1[2] + acc1[3] / 256.0) * float(c0 >> 8) / 16.0 +
                                              (acc2[0] + acc2[1] / 256.0) * float(c2 & 255u) + (acc2[2] + acc2[3] / 256.0) * float(c2 >> 8) / 16.0) -
                                      dm.y * (sumy[t][0] * float(c1 & 255u) + sumy[t][1] * float(c1 >> 8) + sumy[t][2] * float(c3 & 255u) + sumy[t][3] * float(c3 >> 8));
            }
        }
    }
}

// Sum over the lanes of one row group (all 32 lanes when G is 1).
float group_sum(float v) {
    for (uint o = 32 / (2 * G); o > 0; o >>= 1) v += subgroupShuffleXor(v, o);
    return v;
}

// The lookup tables of T into shared memory (every invocation of the workgroup calls it).
void load_g_tables() {
    if (T == 21) { for (uint i = gl_LocalInvocationID.x; i < 512; i += WG) s_grid[i] = iq3s_grid[i]; barrier(); }
    if (T == 23) { if (gl_LocalInvocationID.x < 16) s_kv[gl_LocalInvocationID.x] = float(kvalues_iq4nl[gl_LocalInvocationID.x]); barrier(); }
}

// Row bytes of T.
uint g_rowb() { return T == 21 ? p.cols / 256 * 110 : T == 23 ? p.cols / 256 * 136 : p.cols / 256 * 144; }

void g_rows(U16 w, uint wr[R], uint xo[NT], uint nm, uint lane, inout float acc[R][NT]) {
    if (T == 21) rows_iq3_s(w, wr, xo, nm, lane, acc);
    else if (T == 23) rows_iq4_xs(w, wr, xo, nm, lane, acc);
    else rows_q4_k(w, wr, xo, nm, lane, acc);
}
