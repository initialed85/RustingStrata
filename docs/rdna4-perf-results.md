# RDNA4 / Mac perf results — Phase 0 (2026-12-21)

Base: `rdna4-perf-rebased` (`74d32029` merge of `origin/main` 580833b7 into the fork) + fast-f32 Apple shader fix.
All benchmarks: `Qwen4-35B-A3B-UD-Q3_K_XL` (30.9 GB, two shards), `--ctx 131072 --k q8 --v q4 --chunk 4096 --vram-margin 64 --cache-ram 8192`,
`STRATA_KV_HOST=all STRATA_KV_GROW_MOE=1` on Linux HIP. `--reps 2` unless noted. No live cutover yet.

## Linux (RX 9070 XT, HIP, 5600X)

| Case | pp 512 | pp 2048 | pp 8192 | notes |
|---|---|---|---|---|
| `mtp 0` chunk 4096 | 1365 / dec 100.2 | 3550 / dec 95.1 | 3740 / dec 94.7 | baseline |
| `mtp 0` chunk 2048 | 1619 / dec 101.3 | 3582 / dec 95.2 | 3540 / dec 95.0 | short prefill +18%, 8k -5% |
| `mtp 1` chunk 4096 | 1271 / dec 149.0 | 3299 / dec 142.6 | 3578 / dec 144.7 | MTP 191/192 (99.5%) |
| `mtp 1` + `STRATA_VERIFY_GEMM=2` | 1239 / dec 149.4 | 3231 / dec 143.0 | 3552 / dec 144.7 | no change; skip |
| `mtp 2` chunk 4096 | 1279 / dec 168.1 | 3299 / dec 158.1 | — | 164/176 (93.2%) |
| `mtp 3` chunk 4096 | 1284 / dec 172.4 | 3236 / dec 156.7 | — | 181/221 (81.9%) |
| `mtp 0` long | pp 16384: 3436 / dec 89.6 | pp 65536: 3214 / dec 89.0 | pp 100000: 2997 / dec 86.9 | reps 1; expert hit 98.5–98.7% |
| `mtp 1` long | pp 16384: 3251 / dec 133.0 | pp 65536: 3081 / dec 132.5 | — | reps 1; 32/32 accept |
| DFlash2 draft (`qwen4-dflash2`, block 8) | 1278 / dec 127.0 | 3174 / dec 89.4 | — | 159/289 (55.0%); slower than MTP 1/2/3 |

Old live 5ca69863 baseline for context (from logs/docs): ~50–56 tok/s per request at ~110k, prefill ~0.9–1.0k tok/s at 100k,
solo calibration 80.9 decode / 1375 prefill. The rebased base alone is a large long-context win.

Server probe on alternate port 18088 (`--parallel 4 --mtp 0`, fresh prompt 4×2771 tokens, 96 tok out):
wall 7.4–7.6 s, aggregate completion 51 tok/s including 4 prefills; `STRATA_BATCH_MIN=2/4/default` made no difference.
`/health` reports 4 slots; MTP remains gated off with `--parallel`.

## Mac (M2 Max, Vulkan/MoltenVK, live env flags)

New binary built and run on GPU (`cargo build --release`, 34.8 MB binary). Bench old 5ca69863 vs rebased, `--mtp 0/1`:

| Binary | mtp | pp 512 (prefill / decode) | pp 2048 | pp 8192 |
|---|---|---|---|---|
| old 5ca69863 | 0 | 446.7 / 42.6 | 649.7 / 40.3 | 611.7 / 40.3 |
| rebased + fixes | 0 | 411.0 / 43.4 | 579.9 / 40.8 | 551.1 / 40.5 |
| old 5ca69863 | 1 | 445.0 / 56.1 | 609.1 / 52.5 | 523.5 / 51.2 |
| rebased + fixes | 1 | 408.9 / 55.3 | 573.3 / 53.1 | 545.5 / 53.7 |

Fixes found while validating the merge (both in this branch):
1. `gpu_model.rs` hc read: upstream pre-quantizes `lo`/`down` to int8 for `nt >= 2`, bypassing Mac's f32-x `gemv_g` path;
   gated those shortcuts off on Vulkan (Mac verify path restored).
2. `common.glsl` / `env`: upstream's no-fp64 shaders use double-float emulation (accurate, slower on Apple). Restored the
   fork's fast-f32 no-fp64 variants (`src/vulkan/spv_nof64/`, `tools/gen_spirv_nof64_fast.sh`, `NO_FP64_FAST` branch) and
   select them on Apple; also added upstream's missing `hc_mix_nofp64` earlier in the merge.

Remaining Mac prefill gap ~10% vs old binary (579 vs 650 at pp 2048) — investigate as Phase 2B (candidate: upstream
`rms_norm`/tile2/gemm_mma changes); decode is at parity/better. Mac vision-encode LaunchAgent
`local.rustingstrata.vision` remains loaded by launchd; serve prod was stopped for testing.

### Phase 1B/2B result (branch `rdna4-perf-mac`, 21 Dec; detail in `macos-moltenvk-results.md`)

The ~10% prefill gap was **not** rms_norm/tile2/gemm_mma — those are wins (`TILE2=0` −8%, `GEMM_MMA=0` −12%). It was
the `deltanet` scan kernel: 9f7d1327's NC/SGS specialization constants (for Intel Arc) do not fold under MoltenVK and
cost the scan's compile-time unrolling — 629 → 1007 µs on a 2048-token prefill. Fix: `deltanet` back to the
hardcoded source for the defaults (NC=4/SGS=32, every device but Intel), `deltanet_gen` (generalized, unchanged)
for Intel. Phase 1B's two-token expert dedup was measured and ruled out: the verified tokens share ~0.25 of 16
expert slots (top-8/256), the NT=2 dedup kernel is 15% slower (register pressure), and R/WG/GQ8 tuning is at its
local optimum; what landed instead is the verify down fusion (`moe_down_g` for t ≥ 2, dropping 40 `moe_combine`
dispatches + the `ye` round-trip a layer, bit-identical).

| mtp | pp | before (prefill / decode) | after (prefill / decode) |
|---|---|---|---|
| 1 | 512 | 352.8 / 46.3 | 443.4 / 57.0 |
| 1 | 2048 | 573.3 / 51.0 | 641.9 / 54.8 (paired A/B tg128: 563.2 → 628.9 prefill, 52.0 → 52.7 decode) |
| 1 | 8192 | 545.5 / 53.8 | 605.9 / 54.5 |
| 0 | 2048 | 568.9 / 40.3 | 650.2 / 40.6 |
| 0 | 8192 | 545.5 / 40.3* | 612.4 / 40.7 |

(*the mtp 0 pp8192 baseline row reuses the mtp 1 prefill number; the paired mtp 0 tg128 A/B was not run — the
fusion only touches t ≥ 2, and mtp 0 decode is unchanged within noise.) Greedy `--mtp 1 --temp 0` output is
byte-identical to the pre-fix build at 160/512 tokens and a ~3.5k-token prompt. Prefill is back at the old
5ca69863 binary's level (629–650 at pp2048); the remaining gap to MLX (818–868) is the known matrix-hardware
ceiling (no cooperative-matrix exposure through Vulkan/MoltenVK outside the native MSL kernels).
