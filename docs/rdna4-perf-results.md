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

## Linux Phase 1A/2A findings (measured, RX 9070 XT / Qwen4-35B-A3B-UD-Q3_K_XL, rebased base, temp 0)

### 4-way decode is structural ~206 tok/s (overhead-bound, NOT bandwidth-bound)
- `--mtp 0` batched `step_rows` 4-way pure decode (probe1a.py, 4 clients, 256 tok): ~206 tok/s aggregate (52/slot). Inside the plan's 170-210 target. (The earlier "~65" was a prefill-dominated long-prompt probe, TTFT 2.6-4.2s, not pure decode.)
- KPROF (`STRATA_KPROF=1`, 3962.9ms over 104937 launches, 4-way decode): `moe_gemv` (expert WEIGHT reads) is only **12.2%** of kernel time. Cost is distributed: dense projections `gemvn_q8_0` ~24%, delta/SSM (`deltanet_seq`+`conv_silu`) ~13%, hyper-connections (`hc_up_mix`/`hc_write_norm`) ~11%, MoE route+combine+swiglu ~7%, QSA ~5%, `attn_decode` ~2%.
- Row-scaling sub-linear: 1-row decode ~10ms/token vs 4-row batched forward ~19ms -> fixed ~7ms/forward + ~3ms/row. Decode is overhead/distributed-bound; the plan's "expert weight traffic (~481MB/token) dominates decode" premise does NOT hold on this box.
- Single-slot MTP (`--parallel 1 --mtp 1`): 126 tok/s, ~63% acceptance. Serial 4-way MTP (per-slot verify+draft): 91-92 tok/s (2.3x REGRESSION vs 206) — the 8-forwards/round structure is the bottleneck, not acceptance.

### Phase 1A (batched MTP verify) deprioritized — parity-at-best
- `--mtp 0` `step_rows` ALREADY batches all 4 slots into one forward (amortising the fixed ~7ms). Batched MTP verify (4 slots x [t,draft] = 8 rows, ~6.5 accepted tokens at 63%/k=1) plus draft-forward overhead lands ~200-210 tok/s — parity-to-slightly-below the 206 baseline, not the earlier 240-340 estimate.
- MoE expert-collision grouping (1A-2): 4 rows x top-8 = 32 expert slots over 256 experts -> ~30 unique (birthday), so dedup saves ~6% of expert reads = ~0.7% of the forward — inside probe noise (+/-2%). Dedup only pays at >8 rows (8 rows ~11%, 16 rows ~21%), i.e. inside a batched verify (itself on hold).
- Correctness blocker for a rows-based batched verify: Qwen4 `Mixer::Delta` (GDN) layers need per-position snapshot buffers (`nsnap`) for verify rollback, but the rows path gates `save_snap` on `nt>1 && !rows`, so a rows-based batched verify saves NO delta snapshots. Correct impl needs a new multi-slot multi-token forward + multi-slot snapshot extension + per-slot rollback + graph capture — 3-6h with real failure risk. Not worth parity-at-best.
- Kept in `rdna4-perf-1c`: gated MTP-head load fix (`d0eb1035`, `gpu_model.rs:1180` — head now loads under single-GPU multi-slot when k>0; `resolve_flags` keeps k=0 without `STRATA_PARALLEL_MTP`, so default `--parallel N --mtp 0` is byte-identical) and `tools/probe1a.py` (4-way greedy aggregate probe).

### Prefill is already exl3-class (~2500-2750 tok/s) — not broadly the bottleneck
- Prefill rate (probe1a.py, 1 client, fresh cache, `--mtp 0`, server-reported): 32k ~2753 tok/s (TTFT 10.5s), 64k ~2676 (21.5s), 110k/98.7k-actual ~2506 (39.5s). All ABOVE exl3's 1,165-2,800 band. Remarkably FLAT vs depth — QSA sparsifies attention so `attn` grows only 310->359ms/chunk while `qsa_sel` grows 24->256ms.
- Per-kernel prefill breakdown (63k): `attn_prefill_gather` = **21.4%** of kernel time (~30ms/call) — THE hot kernel (QSA KV gather). QSA machinery total ~30% (gather 21.4% + `qsa_score_s` 5.8% + `qsa_select` 3.2%). `deltanet_seq` 7.1%, dense `gemmi_q8_0` ~7.6%, hyper-connections ~6.7%, `moe_combine_seq` 2.0%.
- Per-chunk PF_PROF steady state: `moe_copy` ~255-290ms (~19% of chunk) — suspiciously large for a copy, under timeboxed look (possible cheap win).
- Lever (read-only finding, no change made): matrix-core QSA gather `attn_prefill_gather_wmma` exists (`hip/mod.rs:1226`, gfx12-only, tested to 6e-7 error vs 5e-5 gate) but is opt-in (`STRATA_QSA_GATHER_WMMA=1`) AND gated on `kv_k_mode<=1 && kv_v_mode<=1`. Our `--k q8 --v q4` has `kv_v_mode=2` (q4), which BLOCKS it; `STRATA_QSA_GATHER_WMMA=1` alone does nothing. Unlocking needs `--v q8/q5` (KV change: more VRAM, not bit-identical, affects state-handoff compat) OR extending the WMMA kernel to q4 V. Win size UNQUANTIFIED — sizing in progress (direct scalar-vs-WMMA kernel bench + implied prefill delta + q8-V VRAM fit).

### Phase 2A WMMA QSA-gather sizing (sub-3, read-only; bench `tests/qsa_gather_wmma_bench.rs` @ 04d2cf48 on rdna4-perf-1c)
- **Gather speedup 3.13x in isolation** (per-call, t=4096, 2048 cells/row, G=8; 2 runs agree <0.4%): scalar 30.6-30.7ms vs WMMA 9.8ms at step0/61440; 30.1 vs 9.5 at step0/16384. Output max |diff| 3.2e-7 (gate 1e-4) — WMMA computes the SAME result, not skipping work. Scalar 30.6ms matches the kprof production average 30.16ms/call (120 calls, 63k regime), so the bench shape is representative. Method: one process, two Gpu instances (WMMA on/off via STRATA_QSA_GATHER_WMMA at Gpu::new), identical buffers, 3 warm + 15 timed launches + sync.
- **Implied end-to-end: ~+13-15% prefill tok/s (ceiling +17%), conditional on --v q8/f16 + STRATA_QSA_GATHER_WMMA=1.** Gather is 21.4% of prefill kernel time; 3.13x -> gather share 6.8% -> saves 14.6% of kernel time; kernels ~78% of prefill wall -> ~11.4% wall saving -> x1.13 tok/s. Per-chunk cross-check: gather ~259ms of 1390ms chunk (18.6%) -> 3.13x saves ~176ms/chunk -> +14.5%, minus ~7-9ms/chunk extra V-staging H2D -> net ~+13.5-14%. In tok/s: 2753->~3100 (32k), 2676->~3030 (64k), 2506->~2850 (110k). Total QSA machinery ~30%->~23% of kernel time.
- **q8-V VRAM fit depends on KV placement.** Delta = V row 288->544 B/token/layer = +256 B/token -> 1.28 GiB (1.41 if the 11th recurrent-mask attn layer allocates) across 4 slots @ ctx 131072. (a) GPU-resident KV (no STRATA_KV_HOST): does NOT fit — 544 MiB free at --vram-margin 64, would have to steal from the 10916 MiB expert arena -> prefill regression; dead as a pure config change. (b) Current dev/prod config (STRATA_KV_HOST=all): KV in host RAM, VRAM delta ~0 (a 68 MiB q8 V fits the existing V staging buffer, gpu_model.rs:1928-1934); costs move to host RAM (+1.28-1.41 GiB pinned) + per-chunk staging H2D (+160-184 MiB/chunk at 64k ~ +7-9ms/chunk, ~0.6%, partially offsets, nowhere near cancels).
- **Non-VRAM costs (Ed's call):** breaks bit-identity vs q4-V runs; /v1/state handoff compat (state files carry V rows — both boxes must flip together); q8 V is strictly HIGHER fidelity than q4 (quality up, not down).
- **moe_copy verdict: real cost, structural, NOT a cheap win.** prefill.rs:1454 per-expert-group H2D (g.htod) of non-resident MoE experts via `beside`; 253-262ms/chunk steady (~18.5%), 362-392ms first cold chunk. Arena holds 7262/10240 experts (10916 MiB, ~1.50 MiB/expert); every chunk touches ~all 256 experts/layer -> ~75 non-resident/layer x 40 MoE layers x 1.5 MiB ~ 4.5-5.4 GB/chunk / ~17-21 GB/s pinned H2D ~ 260ms (arithmetic matches). It is the 19.4 GiB model on a 16 GiB card: the ~30% of experts that don't fit re-stream every chunk (residency thrashes). Already overlapped with compute. Mitigations are weight/config decisions (bigger arena = steal from tight KV/scratch; smaller expert quant; fewer slots), not a kernel fix.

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
## Phase 4: prod cutover — `c57a8b56` on both boxes (2026-12-21)

Integrated `rdna4-perf-rebased` @ **`c57a8b56`** = merge of `rdna4-perf-1c` (7 commits, Linux/HIP) + `rdna4-perf-mac` (3 commits, Vulkan); zero code overlap. Pushed to the fork. Both prod boxes cut over from `5ca69863`.

### Build-stamp gotcha — the Mac needed a rebuild from git (matters for every future cutover)

`build.rs` stamps `STRATA_GIT_COMMIT` = `git rev-parse --short=10 HEAD`; **outside a git checkout it is `unknown`**. The state-file header carries that as `build` and **refuses a handoff between different builds** (`written by build 1.8.7+abc, this is 1.8.7+def`; only `STRATA_STATE_ANY_BUILD=1` overrides, and the handoff doc requires the same commit on both ends, docs-only commits included). The first Mac cutover rsync'd the source **without `.git`**, so that binary stamped `1.8.7+unknown` while Linux stamped `1.8.7+c57a8b56ac` — the handoff would have been **refused**. **Fix:** re-clone the fork on the Mac (`git clone --depth 1 --branch rdna4-perf-rebased git@github.com:initialed85/RustingStrata.git`) and rebuild from that real checkout → stamps `1.8.7+c57a8b56ac`. **Rule: never cut over from a `.git`-less rsync; always build from a real checkout at the target commit.** The wrong stamp is self-detecting at start: the new build saw the old `1.8.7+unknown` prompt-cache and moved it to `prompt-cache.build-1.8.7_unknown`, starting empty.

### Cutover state (both boxes, verified up)

| | Linux — RX 9070 XT (HIP) | Mac — M2 Max (Vulkan/MoltenVK) |
|---|---|---|
| Binary | `rustingstrata.c57a8b56`, ~173 MB (unstripped) | `rustingstrata.c57a8b56`, ~35 MB |
| Build stamp | `1.8.7+c57a8b56ac` | `1.8.7+c57a8b56ac` |
| Key flags | `--parallel 4 --mtp 0 --k q8 --v q4 --chunk 4096 --vram-margin 64 --cache-ram 8192` + `STRATA_KV_HOST=all STRATA_KV_GROW_MOE=1` | `--backend vulkan --gpu --ctx 131072 --k q8 --v q4 --parallel 1 --mtp 1 --chunk 4096 --cache-ram 8192` |
| Launcher | `~/Projects/Home/rustingstrata/run-rustingstrata.sh` | `~/rustingstrata-live/run-rustingstrata.sh` |
| Rollback | launcher `.bak-5ca69863-20261221`, or `STRATA_BIN=.../rustingstrata.5ca69863 ./run-rustingstrata.sh` | launcher `.bak-5ca69863-20261221`, or `STRATA_BIN=...` |

Both smoke-tested (2+2 → `4`, `finish: stop`). Mac MTP live: 13/15 drafts accepted (87%), 47.2 tok/s single-slot decode. Mac `vision-encode` (mmproj, `:8089`) intentionally left on `5ca69863` — separate service, no state-handoff impact. **Paired rollback:** if either box rolls back, roll both (state files are only compatible between identical commits + `--k q8 --v q4`).

### Handoff verification — both directions, status 200 (after the stamp fix)

- **Linux → Mac:** `POST /v1/state/prefill` parked `70e9e1f7994df8af` (42 tok, 67.4 MB) → `POST /v1/state/{id}/push {"to":"http://192.168.11.222:8088"}` → **200**; Mac imported in 234 ms (78 MB/s). Mac log: `state file: 3 draft-head buffer(s) zeroed or dropped` — the Linux `--mtp 0` file has no head, the Mac `--mtp 1` zeroed `mtp.x/k/v` (documented-tolerated; output unaffected).
- **Mac → Linux:** prefill parked `22af957a974aa6ba` (36 tok) → push to `http://192.168.11.128:8088` → **200**; Linux imported in 162 ms (83 MB/s). The Mac's `--mtp 1` head buffers were **dropped** on the `--mtp 0` Linux box (lossless for the main model).

KV (`q8`/`q4`), the weights fingerprint (same GGUF on both boxes), and parts all agree; backend HIP↔Vulkan is not checked by design. Both boxes are state-compatible for `/v1/state`.

### Roadmap disposition (final)

Landed in `c57a8b56`: **1B** (Mac deltanet scan fix +11.6% prefill, verify down-expert fusion, bit-identical), **1C** (MTP-under-`--parallel` plumbing, gated behind `STRATA_PARALLEL_MTP`, off by default), **2A** (Linux prefill already exl3-class ~2500-2750; WMMA QSA-gather sized 3.13x isolated → ~+13-15% prefill, gated behind `--v q8`, runtime flip available), **2B** (Mac prefill gap closed). **Retired on measurement:** 1A (4-way decode is overhead-bound, structural ~206 tok/s; batched MTP parity-at-best; collision grouping negligible) and 3 (DFlash2 dominated by MTP at every concurrency). MTP stays a 1× tool: Mac prod `--mtp 1`, Linux prod `--mtp 0 --parallel 4`.
## Regression fix: Linux/HIP sampled-decode gibberish after cutover (2026-12-21, `0216c73b`)

**Symptom.** Post-cutover, Linux prod (`c57a8b56`, HIP, `--parallel 4 --mtp 0`) degenerated to deterministic `TheTheTheThe…` on every *sampled* generation; the Mac (`--parallel 1 --mtp 1`, Vulkan) stayed coherent. A full restart with an empty cache still gibbered → code, not state. Linux was rolled back to `5ca69863` (coherent) pending a fix.

**Bisect.** `git bisect run` over `5ca69863..c57a8b56` (197 commits, prod flags + a repetition classifier) landed on **`11a7e05a`** — the 1c per-slot-MTP / `STRATA_PARALLEL_MTP` commit — as first-bad. The upstream reconciliation merge `74d32029` tested **good**, reversing the initial "upstream regression" read.

**Root cause.** `11a7e05a` restructured the `--parallel` decode plumbing and added a `Runner::Slot(_) => {}` no-op arm to `decode()`'s `feed!()` macro (meant for MTP slots, which step in the match above and never set `feed`). The arm also caught **non-MTP slots with `feed` set** — the plain `--mtp 0` path. Greedy slots (`temp <= 0`) set `ahead` via the arm above, but **sampled** slots (`temp > 0` — the server default, i.e. all normal chat) hit the no-op: `logits` was never refreshed, so `smp.pick(&logits)` re-sampled the same stale logits each step → a repetition loop. Mac's `--parallel 1 --mtp 1` takes the MTP arm and never reaches `feed!()`, hence Linux-only.

**Fix (`0216c73b`).** One `feed!()` arm: a non-MTP sampled/grammar slot refreshes its logits (`Runner::Slot(c) if !c.mtp => logits = r.step(next)?`); the no-op arm is MTP-only. Verified coherent sampled generation on Linux (harness prompt + freeform paragraph, no repetition), `/health` ok, 4 slots. Linux re-cut over to `rustingstrata.0216c73b`; launcher default updated, rollback `STRATA_BIN=…5ca69863`.

**Handoff.** Decode-only fix — KV/state layout unchanged — but `state_file.rs::build_id()` is `version+git_commit` and the `/v1/state` check refuses a differing build, so Linux (`1.8.7+0216c73b74`) ↔ Mac (`1.8.7+c57a8b56ac`) handoff needs the Mac rebuilt at `0216c73b` (or `STRATA_STATE_ANY_BUILD=1`, safe here since the state format is unchanged).
