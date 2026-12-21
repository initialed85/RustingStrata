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

## Phase 1C progress — MTP under `--parallel` (branch `rdna4-perf-1c`, 2026-12-21)

Implements per-slot MTP draft state and a `STRATA_PARALLEL_MTP=1` greedy speculative
path under `--parallel` (Linux RX 9070 XT, Qwen4-35B-A3B-UD-Q3_K_XL, `--ctx 131072
--k q8 --v q4 --chunk 4096`, dev server `:18088`).

- Per-slot: `MtpHead` pos/pend/adaptive-window/shortlist/sel_row now travel with the
  slot (`Seq`/`use_slot`); `saved_x` is one buffer per slot. `GpuModel::spec_step_slot`
  drafts+verifies one slot greedily and returns kept drafts, the greedy next token and
  the last row's logits.
- `resolve_flags`/load accept `--mtp` with `--parallel` behind the env flag; the
  scheduler runs per-slot spec steps instead of `step_rows` (which requires no MTP
  head). `Job::Step`/`Client::step` carry the kept drafts; `decode()` emits them.
- Validation: release build + `cargo check --all-targets` clean; `sched_prefill_tests`
  and `parallel_mtp_are_explained` pass. Greedy determinism confirmed (same prompt
  twice -> identical output). No errors/panics over repeated 4-way runs.
- 4-way greedy probe (~2.8k-token prompts, 128 tok out, temp 0), same binary
  back-to-back: `--mtp 0` **65.4 tok/s** aggregate vs `--mtp 1` (serial per-slot)
  **54.5-61.4 tok/s**. **Correction:** serial per-slot MTP under `--parallel` is a
  ~10-15% *regression* at 4-way short-context decoding, not a gain (an earlier "+16%"
  note compared against a different binary/sampling and was wrong). The scheduler runs
  each slot's spec step serially (8 forwards/round) instead of one batched `step_rows`
  forward (4 tokens/round), so at short context the batched plain step wins. The large
  single-slot MTP win (145-149 tok/s vs 95-100, `--parallel 1`) is real but does not
  transfer to 4-way concurrency until draft+verify are **batched across slots** in one
  multi-row forward — i.e. Phase 1A. `STRATA_PARALLEL_MTP` stays opt-in/off by default
  (production behaviour unchanged); the per-slot state plumbing here is the prerequisite
  for that batching. Sampled rejection sampling across slots is also approximate (drafts
  accepted greedily, client samples from returned logits) — a further reason it is not
  on by default.

Next for 1C: batch draft+verify across active slots in one multi-row forward (with
1A), and wire sampled rejection sampling for the parallel path. Until then do not
enable STRATA_PARALLEL_MTP for 4-way serving; for a single busy session prefer
`--parallel 1 --mtp 2/3` (157-172 tok/s measured).
