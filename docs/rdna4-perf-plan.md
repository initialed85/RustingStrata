# RDNA4 / verify-fast roadmap — 2026-12-21

Status: **plan only, not started** (both GPUs are busy serving; edit/bench work waits for
Ed's go-ahead).

- Base commit: `5ca69863` (`vision-on-mac`), the commit both live servers run today.
- Branch: `rdna4-perf` (branched from `vision-on-mac`).
- Why this base: both Linux and macOS hand KV state files between servers, and
  `state_file::Header` carries the build hash, KV types and weight identity. Starting
  from the live commit keeps state handoff working while we iterate; every cutover
  milestone must be built and rolled out to **both** boxes together (same commit, same
  `--k q8 --v q4` flags).
- Primary reference: `https://github.com/parth-thakre/exl3-rdna4-recipes` (cloned at
  `/tmp/exl3-rdna4-recipes` for reference, not part of this repo).

## 1. Objectives and success targets

Raise production decode throughput and long-context prefill on both boxes without
breaking the Linux ↔ macOS KV-state handoff. Targets are estimates to validate, not
guarantees:

| Metric | Current baseline | Target |
|---|---|---|
| Linux decode, 4 concurrent @ ~108k | ~37–42 tok/s each, **~139 tok/s aggregate** | **170–210 tok/s aggregate** |
| Linux decode, 1 session | ~88 tok/s | 100–130 tok/s |
| Linux prefill, average uncached | ~911 tok/s | +20–40% (long context); +10–25% short |
| Linux prefill, cold ~108k | 960–985 tok/s (111 s) | 1,150–1,500 tok/s |
| Mac decode, MTP 1 | ~48–54 tok/s live (46.2 avg) | **60–70 tok/s** |
| Mac prefill, 10–22k | 486–547 tok/s | 550–650 tok/s |
| Mac state prefill, 50–64k | ~232–320 tok/s | +10–25% |

Non-goals for this round:
- Matching exl3's absolute 2.6–2.8k prefill / 158–252 decode numbers. Those use EXL3
  3.65 bpw (17.9 GB body + 20.8 GB n-gram table), **128/256 CPU experts on a Zen 5
  9700X with AVX-512 VBMI**, and DFlash2. Our box is a 6-core Zen 3 5600X (no AVX-512)
  and a 30.9 GB GGUF.
- Format/quantization changes (EXL3 trellis, re-quantizing the model), fixed 50/50 CPU
  expert split, `PINNED=1` arenas, or `k q4` migration unless profiling later proves
  we need it (and then only as a paired migration).

## 2. Environment and constraints

### Linux box (primary inference)

- RX 9070 XT 16 GB, Ryzen 5 5600X (Zen 3, 6 cores, AVX2 only — **no AVX-512/VBMI/VNNI**),
  64 GB RAM.
- Live: `rustingstrata.5ca69863`, `--backend hip --gpu --ctx 131072 --k q8 --v q4
  --parallel 4 --mtp 0 --chunk 4096 --vram-margin 64 --cache-ram 8192`,
  `STRATA_KV_HOST=all`, `STRATA_KV_GROW_MOE=1`.
- Model: `Qwen4-35B-A3B-UD-Q3_K_XL` (30.9 GB, two shards), + `mmproj-F16.gguf` on the
  Mac; Linux points `STRATA_VISION_REMOTE=http://192.168.11.222:8089`.
- Live counters (2026-12-21, process up ~2d18h):
  - VRAM 17,012,092,928 / 17,095,983,104 bytes (99.5%).
  - Prompt 401,997,941 tokens, cached 383,805,986 (95.5%); uncached 18,191,955 over
    19,978.56 prefill-seconds = **910.6 tok/s avg uncached prefill**.
  - Completion 4,707,418 over 83,324.84 decode-seconds = **56.5 tok/s avg per request**.
  - Routed experts: 1,503,721,392 GPU hits vs 18,121,808 CPU misses = **98.8% hit**.
- Calibration (`~/.cache/rusting_strata/strata-Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002-hip.json`):
  best decode **80.9 tok/s**, prefill **1,375.3 tok/s**, chunk 4096, mtp 0.
- Launcher comments at 108k depth: single active session ~88 tok/s; 4 concurrent
  ~37–42 each (~139 aggregate); cold full prefill ~111 s (960–985 tok/s). Live tmux
  log at ~110k: two concurrent sessions ~50–57 tok/s each (~112 aggregate).
- Current pain points:
  - `--parallel 4` **forces `--mtp 0`**, and `--draft-model` is "Not with `--parallel`".
    Production currently has **zero speculative decoding**.
  - 100k prefill ~0.9–1.0k tok/s; chunk 4096 takes ~4 s and stalls concurrent decode
    (tmux log shows aggregate decode dropping to 4–7 tok/s during a chunk).

### Mac box (compactor / state host / vision encoder)

- Apple M2 Max (12 CPU cores, 38 GPU cores), 64 GB unified memory.
- Live: `rustingstrata.5ca69863`, `--backend vulkan --gpu --ctx 131072 --k q8 --v q4
  --parallel 1 --mtp 1 --chunk 4096 --cache-ram 8192`; run script sets
  `STRATA_VK_TILE2=1`, `STRATA_VK_MOE_G=1`, `STRATA_VK_GEMM_MMA=1` (native Metal
  simdgroup GEMM), `STRATA_VK_GEMV_MSL=1`; `STRATA_VK_ATTN_BUDGET=8388608`.
- Live metrics since 18 Dec 19:26:
  - 6,054,316 prompt tokens, 4,693,261 cached (77.5% — state prefills rebuild/copy
    much history); uncached 1,361,055 over 3,083.52 s = **441.4 tok/s avg uncached
    prefill**.
  - 339,511 completion over 7,354.03 s = **46.2 tok/s avg per request**.
  - VRAM 26,605,879,296 / 68,719,476,736 bytes; **0 expert misses** (all 10,496 experts
    on GPU).
- Live tmux scrollback (stdout is `/dev/ttys014` in tmux session `rustingstrata`; fetch
  with `/opt/homebrew/bin/tmux capture-pane -t rustingstrata -p -S -3000`):
  - Decode **48–54 tok/s** on 10–22k prompts with MTP acceptance **73–92%** (lots of
    85–91% on agentic code); 92k context 41.5 tok/s at 63.7% acceptance; 100k 47.0
    tok/s at 84.7%.
  - Prefill **486–547 tok/s** up to ~22k; `state/prefill` with reuse ~320 tok/s at
    50–60k depth, ~232 tok/s at 64k depth; states 500–730 MB.
  - State push to Linux: 45–87 MB/s (`pushed 705.3 MB ... in 8.1 s (86.6 MB/s)`).
- Other logs on the Mac:
  - `~/Library/Logs/rustingstrata.log` — stale 13 Dec run (chunk 2048, 30.8 tok/s).
  - `~/rustingstrata-live/run-rustingstrata.sh` — live flags + per-change measured
    numbers and rollback notes (best running changelog).
  - `~/rustingstrata-live/vision-encoder.log`, `~/rs-perf/` (hundreds of bench/decode
    logs), `~/pp-bench/`, `~/.local/share/rusting_strata/usage.json`.
- In-house reference: MLX 4-bit build of the same model does 59–70 tok/s decode and
  868 tok/s prefill at 4k / 818 at 15k. Mac decode is close; prefill is ~1.6–1.75× away.
- Mac background note: verify-of-2 (MTP 1) costs **1.53× a token**, not ~1.1×; of the
  extra 15 ms, MoE experts are 8.6 ms (two tokens pick up to 16 experts; dedup path
  `MAX_NM=4` runs one row a subgroup), attention 3.4 ms, small kernels 2.3 ms, Q8_0
  2.3 ms (`docs/macos-moltenvk-results.md`, "Where a token goes").

### Shared workflow constraints

- KV handoff: `/v1/state/prefill|list|download|import|push`; format 2 headers include
  KV types, build, weights and buffer roles. Both boxes must run the same commit and
  the same `--k/--v` flags for state transfer. State ~10.15 KB/token (64,439 tokens =
  653.9 MB).
- Images: Mac encodes via `mmproj-F16.gguf`/vision encoder on :8089; Linux refers to it
  remotely (`STRATA_VISION_REMOTE`).
- GPU access: **only when Ed says the GPUs are free** (currently busy). One benchmark
  process per physical machine at a time. Builds are heavy on both boxes; prefer
  CLI/bench binaries and temp state files over restarting live servers.
- Binary rollout convention: build release, copy to
  `~/.local/share/rusting_strata/bin/rustingstrata.<sha>` on both boxes; keep previous
  binary and `run-rustingstrata.sh.bak-*`; record measured numbers + rollback in the
  launcher comments (Mac convention; mirror on Linux).
- Kernel iteration: source overrides exist from `f9866b1f` (`STRATA_KERNEL_FILE`,
  `STRATA_HIP_SRC`, `STRATA_VK_SRC`) so shader/kernel epochs can be A/B'd without
  rebuilding the whole binary. Full release builds for final benchmarks/cutovers.

## 3. Why this order (key facts driving the sequence)

1. **Our MTP head is good on our quant.** Mac live MTP 1 accepts 73–92% (85–91% on
   agentic code) on sampled temp-1 traffic. exl3's DFlash2 acceptance was 54–61% on
   greedy code, and their built-in 3-bit MTP head was weak. So **cheap multi-row verify
   + enabling MTP under `--parallel`** is higher-confidence than DFlash2, and DFlash2
   must be measured against our MTP before promoting it.
2. **Verify cost is the whole MTP bottleneck on both backends.**
   - Mac: verify-of-2 = 1.53× a token; if it drops to ~1.15–1.25×, MTP 1 goes from
     ~+17–26% to ~+40–60% (50 → 60–70 tok/s).
   - Linux: currently uses `gemvn` (CUDA-core int8 GEMV, weights read once for ≤4
     rows) for batched decode; `step_batch` (int8 WMMA GEMM) only kicks in at
     `STRATA_BATCH_MIN` (default 4 dense / **16 for expert models**), so with
     `--parallel 4` we never reach it. exl3's RDNA4 WMMA multi-row GEMV (2–32 rows)
     gave +29% at bsz 1 and +16% at bsz 4 over their previous decode kernels, and is
     what makes a 16-row verify block cheap.
3. **DFlash2 engine plumbing is already mostly in-tree and backend-neutral**:
   `--draft-model` converts a safetensors DFlash checkpoint once to
   `model-dflash-q4_0.gguf`; `dflash.*` weights, selector and dynamic conv are in
   `weights.rs`/`gpu_model.rs` (`DFlashConfig`, target layer taps, `hc targets
   (qwen4exp)`, `dflash2_conv` in CUDA/HIP/Vulkan, `src/raon/dflash.rs` CPU
   reference, `src/inkling2/dspark.rs`). The open questions are Qwen4 DFlash2 config
   compatibility, block-16 verify cost on our backends, acceptance vs our strong MTP,
   and spec state handling (single-slot `MtpHead`, `STRATA_SPEC_SNAP`/parallel gate,
   GDN/QSA state rewind).
4. **Why MTP can't just be turned on in production:** the draft machinery is
   single-sequence (`MtpHead` holds one `pos`, `step_buf`, `saved_x`; docs lines
   182–185), and `--mtp` + `--parallel` is a code restriction. This is Rust work
   (1C), not a flag.
5. **Linux prefill is a different bottleneck** (long-context GDN/QSA/MoE/KV staging,
   not fixed CPU split) and must be **profiled before editing**. `docs/HIP.md` notes
   the chunked delta-rule GDN scan (`gdn_chunk.cu`, `gdn_tc.cuh`, `gdn_wmma12.inc`)
   was measured and not ported; Qwen4 has 30 GDN layers of 40. QSA gather is already
   on (1.85× at 120k). Our 5600X cannot replace exl3's Zen 5 AVX-512 CPU half; do not
   copy that.
6. **Mac prefill is already on its own native path**: `gemm_mma` (simdgroup matrix),
   `STRATA_VK_TILE2`, QSA skip, MSL Q8_0 GEMV. Remaining Mac prefill upside is
   smaller (+10–25%) and mostly MoE/IQ3_S expert and attention kernel efficiency,
   not HIP's GDN scan.
7. **Sequencing constraints:** verify/row efficiency (Phase 1) must land before
   DFlash2 is useful and before macro prefill tuning is finalised (kernels change
   profiles). Phase 2 Linux and Mac tracks are independent and can run in parallel
   on the two machines. DFlash2 conversion/validation is CPU-only and can start
   during Phase 1.

## 4. Phased plan (highest impact first, dependency-respecting)

### Phase 0 — Baseline capture + cheap no-code probes (blocks all edits)

Goal: freeze comparable numbers and run zero-code A/Bs so Phases 1/2 start with
evidence, not assumptions. No repo changes to runtime code.

- 0.1 Capture current prod baselines on both boxes: `/health`, `/metrics`, tmux/log
  samples over a quiet minute, binary sha, exact flags, VRAM, expert hit rate, state
  file sizes/import+push times.
- 0.2 Build a repeatable prompt corpus and runner (add `tools/` script if useful):
  - `agentic-code`: ~12–20k prompt, ~2k greedy/copy-style output (MTP/DFlash
    acceptance; matches real compaction traffic).
  - `long-agent`: ~64k and ~100k prompts with retrieval/continuation.
  - `prose`: short prompt, live sampling (`temp 1.0`, top-p 0.95, top-k 20, min-p
    0.01, presence 1.5), ~2k output.
  - `prefill-only`: cold 4k, 16k, 32k, 64k, 110k.
  - `state-roundtrip`: Mac state/prefill → push → Linux import, and Linux → Mac.
  - Warm-up rule: exclude the first prompt/request from measurements (Mac first
    prompt pays pipeline creation/paging; Linux calibration warns too). Paired runs,
  2 reps, report both numbers.
- 0.3 Linux no-code probes (only when GPU free):
  - `STRATA_BATCH_MIN=2,3,4` vs default on `bench --tg` / server dev port: does our
    existing `step_batch` (int8 WMMA GEMM) beat `step_rows` (GEMV-N) at 2–4 rows on
    RDNA4? (Known slower on RTX 3060; unknown on 9070 XT.)
  - `STRATA_VERIFY_GEMM` thresholds on a solo `--parallel 1 --mtp 1` dev run:
    measure MTP verify cost and acceptance on Linux at all (currently untested in
    production).
  - `--chunk 2048` vs `4096`: throughput vs per-chunk decode stall (interactivity).
  - Record single-session, 2-session, 4-session decode at short and ~108k, and cold
    prefill at 4k/16k/64k/110k.
- 0.4 Mac no-code probes:
  - Reproduce verify-of-2 breakdown / MTP acceptance on the benchmark corpus with
    current kernel flags (`STRATA_VK_*`), confirm decode 10–22k and 100k numbers.
  - Quick try of `STRATA_MTP_ADAPT=0/1` and `--mtp 2` with current verify cost to
    quantify how much verify cost is the limiter (no code changes).
- Acceptance for Phase 0: baseline table appended to a results doc (e.g.
  `docs/rdna4-perf-results.md`) with commands, prompt files/hashes, dates, and
  denominators; probes identify which paths are worth editing.

### Phase 1 — Decode: cheap multi-row verify + batched speculative decode (P0)

This is the biggest needle and has three workstreams that can run concurrently
(disjoint write sets), then integrate.

**1A — HIP small-M int8 WMMA GEMV/GEMM + MoE expert-collision grouping**

- Goal: decode/verify uses matrix cores for 2–16 (up to 32) token rows on scannable
  GGUF types (dense + routed experts), with each weight tile unpacked/staged once
  and shared across rows; collapse rows that route to the same expert so the expert
  is read once per batch (`moe_gemv_q` currently indexes per `(row, top-k expert)`,
  re-reading shared experts).
- Starting points: existing `gemmi_*` int8 WMMA prefill kernels in
  `src/cuda/kernels.cu` + `src/hip/mod.rs`; `gemvn` (≤4 rows); `verify_gemm(nt)` /
  `STRATA_VERIFY_GEMM` in `gpu_model.rs`; `STRATA_BATCH_MIN` `step_rows` vs
  `step_batch` selection in `main.rs`; prefill grouped-expert GEMM.
- Work:
  1. Microbench current `gemvn` vs `gemm` at nt=2/4/8/16 for dense and expert
     shapes, with/without weight reuse, on the Qwen4 GGUF types.
  2. Implement small-M WMMA path (row-tile = 16/32; handle nt<16 partial tiles
     cleanly; per-32-block scales; int8 x quant matches existing decode arithmetic).
  3. Group/collapse repeated experts across rows in MoE decode/verify; write outputs
     back per `(row, top-k slot)`.
  4. Wire selection: use WMMA path for `nt >= 2` when profitable (and for verify);
     keep `gemvn` for nt=1 / unsupported shapes. Keep env rollback switch.
- Acceptance:
  - Microbench: ≥15–30% faster than current `gemvn` at nt=2/4 on RDNA4; nt=8/16
    cost ≤~1.6× single-row for a full verify block; MoE expert-collision test
    (e.g. two/8 rows sharing experts) faster with identical outputs (within the
    same strictness as existing int8 paths; report drift if any).
  - Full `bench`/`generate`: solo nt=1 unchanged/≤1% regression; greedy output
    byte-identical where arithmetic allows (or documented drift like existing
    Apple expert kernels).
  - Files: `src/cuda/kernels.cu`, `src/hip/mod.rs` (+ `src/hip/mod_*` if split).
- Rollback: default-on only after paired A/B; env `STRATA_HIP_SMALLM=0` (name TBD)
  or prior binary.

**1B — Mac/MoltenVK two-token / multi-row expert verify kernel**

- Goal: cut Mac verify-of-2 (currently 1.53× a token) toward ~1.1–1.25× by reading
  each expert once for both tokens (and more rows for future DFlash2 / MTP depth 2),
  in the int8/f32-x `moe_gemv_q` / `moe_gemv_g` path and MSL expert kernels; then
  shave Q8_0/small-kernel verify overhead if still material.
- Starting points: `docs/macos-moltenvk-results.md` "Where a token goes" and "Next
  levers"; `STRATA_VK_MOE_G`, `STRATA_VK_MOE_G_BM` (block-major verify), `MAX_NM=4`,
  `src/vulkan/mod.rs` dispatch, `src/vulkan/spv*` shaders, native MSL kernel
  compilation under `src/vulkan/msl/` (`gemm_mma`, `gemv_q8m`, `hc_down`,
  `hc_upmix`) and its build/harness (see `~/rs-perf/` scripts for the Apple
  workflow).
- Work:
  1. Reproduce verify-of-2 profile and confirm where the 15 ms goes with current
     `ef79301b`/`5ca69863`.
  2. Two-token expert GEMV kernel (gate/up and down, per expert, accumulate both
     tokens' outputs from one weight read; preserve current expert ordering/dedup
     semantics). Extend to N rows if straightforward (2/4/8 rows).
  3. Re-measure verify cost; if experts are fixed but verify is still >1.2×, look at
     attention/Q8_0/small-kernel verify paths; avoid touching numerics that would
     break greedy identity without an explicit drift report.
  4. Keep bit-identical where possible; if drift is unavoidable (f32 x / reordering),
     gate behind env and document drift harness like `STRATA_VK_MOE_G`.
- Acceptance: verify-of-2 ≤1.25× token (from 1.53×); MTP 1 decode ~60–70 tok/s on
  the 10–22k corpus, no regression at 100k; greedy identity or documented drift;
  Mac tests run on Mac GPU only when free.
- Files: Vulkan shaders/MSL + `src/vulkan/mod.rs`, `src/gpu_model.rs` dispatch if
  needed.

**1C — Rust spec core: MTP with `--parallel N` (Linux live unlock)**

- Goal: allow speculative decoding in the 4-slot live server: per-slot MTP state
  (`pos`, `step_buf`, `saved_x`, draft model state) or per-slot spec snapshots;
  batch draft + verify across active slots; preserve state handoff format and
  rollback.
- Starting points: `src/gpu_model.rs` (`MtpHead`, `STRATA_SPEC_SNAP`, `STRATA_MTP_*`,
  adaptive depth), `src/main.rs` (CLI gates `--parallel`/`--mtp`),
  `src/serve.rs` (slot scheduling, `step_rows`/`step_batch`, state export/import),
  `src/state_file.rs`, `docs/macos-moltenvk-results.md` "Why MTP and --parallel do
  not mix".
- Work:
  1. Design per-slot draft/verify state and batching: nt per step = active slots ×
     (draft_len + 1), capped by kernel path; draft length adaptive default 1, later
     configurable. Handle slots joining/leaving mid-step, prefill interleaving, and
     cancellation/rollback of speculatively decoded KV/QSA/GDN state.
  2. State export: decide how MTP saved row / draft buffers are included in slot
     state files; keep format-2 compatibility (build hash already gates it). Test
     Linux→Mac and Mac→Linux state roundtrips with MTP active.
  3. Sampling correctness: greedy byte-identical to `--mtp 0` per slot; temp-1
     rejection sampling preserves the accepted distribution (add/adjust test; if
     implementation does not do proper rejection sampling, fix or gate).
  4. Enable `--mtp 1` with `--parallel 4` in a dev server, measure 4-session decode,
     acceptance, per-slot fairness, and interaction with prefill chunks.
- Acceptance: greedy identical; 4-slot decode +20–40% over no-MTP baseline (with 1A
  kernels; measure both with old/new kernels); no state handoff regression; no crash
  when slots come/go; same-commit cutover works on both boxes.
- Files: `src/gpu_model.rs`, `src/main.rs`, `src/serve.rs`, `src/state_file.rs`,
  tests/tools.

**Phase 1 integration + paired cutover**

- Merge 1A + 1B + 1C on `rdna4-perf`; review/test; run full paired bench on both
  boxes; build release binaries; install `rustingstrata.<sha>` both boxes; paired
  cutover (stop both, update scripts with rollback entries, start both, verify
  health/metrics, state push/import both ways, one agentic chat).
- Soak: compare live metrics/logs over a window; if any regression, roll both back
  to 5ca69863/previous binaries.
- Write results doc section with measured before/after and denominators.

### Phase 2 — Prefill (Linux long-context + Mac MoE/GEMM) — parallel tracks

Profiling can start on whichever GPU frees first, but final tuning waits until
Phase 1 kernels are integrated so profiles reflect the new decode path.

**2A — Linux long-context prefill profile + fixes**

- Goal: find where 100k prefill (~0.9–1.0k tok/s) and short prefill (1,375 tok/s)
  time actually goes, then fix the top item(s).
- Work:
  1. Profile with existing prefill/profile hooks (pf_prof / HIP timing; check
     `STRATA_HIP_PROF`, `STRATA_DS_PROF` style envs) cold prefill at 2–9k, 32k, 64k,
     110k: split MoE expert GEMM, QSA select/gather, GDN scan, attention, KV
     host↔VRAM staging, dense GEMM, sampling/prefill chunking.
  2. Based on profile, in order:
     - Port chunked Gated DeltaNet scan from upstream Strata CUDA
       (`gdn_chunk.cu`, `gdn_tc.cuh`, `gdn_wmma12.inc`; docs/HIP.md says measured
       and not ported) to HIP, if GDN is material for Qwen4's 30/40 layers.
     - QSA/hot-token/attention kernel improvements if QSA dominates; keep/verify
       `STRATA_QSA_GATHER` default (8K) and chunk-path use.
     - Host-KV staging: test `STRATA_HA_NO_STAGE=1` / partial `STRATA_KV_HOST=N`
       and measure copy cost at depth. (`STRATA_KV_HOST=all` is live to free VRAM;
       exl3's unpinned-vs-pinned result is only a hint — Mac is unified memory, Linux
       staging is pinned/PCIe.)
     - Chunk 2048 vs 4096 for interactivity/throughput; consider dynamic prefill
       quantum so decode slots aren't starved for ~4 s per chunk.
     - Only if profile/VRAM says so: test `--k q4 --v q4` on a dev bench; requires
       paired migration + quality check and breaks state compat if flags differ.
  3. Re-profile after each change; document which item gave what.
- Acceptance: profile breakdown recorded; +20–40% long-context prefill (or a clear
  negative result explaining why not), short prefill not regressed, decode stall
  during prefill reduced; paired cutover if defaults change.
- Files: `src/cuda/kernels.cu`, `src/hip/mod.rs`, prefill/model Rust if dispatch
  changes (`src/gpu_model/prefill.rs`, `main.rs`), docs.
- Note: do not move a fixed CPU expert share to the 5600X; AVX2 6 cores cannot
  replicate exl3's Zen 5 AVX-512 split. CPU stays for cold-expert misses.

**2B — Mac prefill / expert kernel improvements**

- Goal: raise Mac prefill (486–547 tok/s @10–22k; ~232–320 @50–64k) toward MLX
  (818–868) where possible; fix expert kernels that run at half dense rate.
- Work:
  1. Profile Mac prefill with `bench` at 4k/16k/64k using current
     `STRATA_VK_GEMM_MMA=1`/`TILE2=1` build (bash history/`~/rs-perf` has scripts):
     split dense GEMM, MoE/expert GEMM, attention, QSA, norms/launch overhead.
  2. Improve IQ3_S/IQ4_XS expert paths: grid lookup once per tile (not per value),
     expert-tiled simdgroup precondition if applicable, extend native MSL
     `gemm_mma` coverage if expert shapes aren't using it, QSA/attention tweaks.
  3. Keep greedy identity/drift policy explicit; avoid breaking build/state
     compatibility with Linux (same commit for handoff).
- Acceptance: +10–25% prefill on Mac corpus with no decode regression; document
  remaining gap to MLX (matrix hardware via native Metal is the known ceiling).
- Runs concurrently with 2A on the other machine (GPU-track mutex per box).
- Files: `src/vulkan/mod.rs`, `src/vulkan/spv*`, `src/vulkan/msl/*`, possibly
  `src/gpu_model.rs`.

### Phase 3 — DFlash2 for Qwen4 (offline experiment; promote only if it beats MTP)

Starts CPU-only during Phase 1/2, GPU tests when both verify paths are cheap.

**3A — Conversion + config compatibility (CPU-only, no GPU)**

- Acquire RadixArk/Qwen4-35B-A3B-Dflash2 safetensors (~790 MB BF16, block size 16)
  into a scratch/models location; use in-tree `--draft-model` conversion to
  `model-dflash-q4_0.gguf` (check all quant/convert options).
- Validate `DFlashConfig` fields against our loader: target layer ids (Qwen4 exp /
  hyper-connection tap requirement), hidden size, vocab, mask token, selector
  rank/codebooks, dynamic conv kernel/group, sliding window, block size, RoPE, etc.
  Use `src/raon/dflash.rs` CPU reference and tests; document any missing op/schema.
- Check state/snapshot compatibility (`STRATA_SPEC_SNAP`, GDN replay needs under
  `src/gpu_model.rs`, `state_file.rs`); draft model should not alter format-2 target
  state, but verify.

**3B — Backend coverage for 16-row verify (only if 3A passes)**

- Check all ops on HIP and Vulkan (dflash2_conv already exists in CUDA/HIP/Vulkan;
  draft attention/selector/conv/MoE batched, QSA/GDN state rollback). Implement GDN
  replay (verify from committed state, record post-projection inputs, replay
  accepted prefix) if block verify would otherwise need costly per-token snapshots
  — portable to both backends and also useful for deeper MTP.

**3C — Acceptance / throughput measurement (GPU)**

- Linux solo `--parallel 1` first: `--draft-model <dflash-gguf>` vs `--mtp 1` vs
  `--mtp 0` on the corpus (temp 1 live sampling AND greedy code/copy/prose);
  record acceptance per draft token, effective tokens/step, verify cost, tok/s,
  drift.
- Mac solo similarly (Vulkan/MSL).
- Gate: promote only if it beats MTP 1 on the live-like temp-1 agentic workload
  and is not much worse on prose; if acceptance < MTP or verify cost too high,
  stop and document.

**3D — If promoted:** integrate with 1C batched parallel verify (capped rows, e.g.
16 total), run full paired bench and cutover; else park with findings.

### Phase 4 — Final tuning, docs, operational wrap

- Recalibrate both boxes if defaults/kernels changed; update run scripts with
  changelog + rollback entries; keep `rustingstrata.<sha>` binaries for rollback.
- Write `docs/rdna4-perf-results.md` (before/after tables with denominators,
  commands, commit shas, per-phase outcomes incl. negative results) and update
  `docs/HIP.md` / `docs/macos-moltenvk-results.md` with the new findings.
- Live soak + final `/metrics` and tmux summary; verify Linux↔Mac state handoff
  both directions and vision remote path still work.
- Push `rdna4-perf` to `fork` remote at milestones.

## 5. Concurrency plan and subagent scheduling

### GPU / machine locks

- **Linux GPU lock**: only one benchmark/build-on-GPU job at a time; production
  server uses the same GPU. Never run dev benchmarks while prod traffic matters
  without Ed's ok. Use CLI bench/generate + temp state dirs where possible.
- **Mac GPU lock**: same rule on the Mac; Mac also hosts the vision encoder.
- **CPU-only lane**: conversion, config checks, Rust unit tests, review, docs can
  run in parallel with GPU jobs on either box (avoid heavy parallel builds while
  live servers are under load; coordinate).

### Subagent roster and write sets

| Subagent | Track / GPU | Scope / write set | Phase |
|---|---|---|---|
| `hip-kernels` | Linux GPU | `src/cuda/kernels.cu`, `src/hip/mod.rs` (small-M WMMA + MoE collision; later GDN scan) | 1A then 2A |
| `mac-kernels` | Mac GPU (ssh) | `src/vulkan/mod.rs`, `src/vulkan/spv*`, `src/vulkan/msl/*` (two-token experts/verify; later prefill expert/MSL) | 1B then 2B |
| `spec-core` | CPU-only (Linux build; no GPU) | `src/gpu_model.rs`, `src/main.rs`, `src/serve.rs`, `src/state_file.rs` (MTP under parallel, spec state, state handoff) | 1C then 3B/3D |
| `dflash-convert` | CPU-only | offline model conversion, `src/weights.rs`/converter/tests for DFlash config (no runtime default changes) | 3A (starts during Phase 1/2) |
| `linux-profiler` | Linux GPU (window) | profiling runs + results doc; read-only code unless dispatched | 2A (can be `hip-kernels` after 1A) |
| `mac-profiler` | Mac GPU (window) | profiling runs + results doc | 2B (can be `mac-kernels` after 1B) |

Use git worktrees/branches per workstream derived from the current `rdna4-perf`
integration point (`rdna4-perf-hip`, `rdna4-perf-mac`, `rdna4-perf-spec`,
`rdna4-perf-dflash`) so agents don't collide; merge into `rdna4-perf` at gates
with tests. Do not let two agents edit `gpu_model.rs`/`main.rs` simultaneously
without explicit merge sequencing.

### Wall-clock schedule (once GPUs are free)

1. **Prep (no GPU):** Phase 0 scripts/corpus, read current docs/logs, prep worktree
   branches; start `dflash-convert` 3A on CPU anytime.
2. **Window 1 — Phase 0 probes + Phase 1 implementation/tests:**
   - Run Linux zero-code probes (`hip-kernels`, short) and Mac zero-code probes
     (`mac-kernels`, short) sequentially per machine, in parallel across machines.
   - Then `hip-kernels` builds/benchmarks 1A on Linux GPU while `mac-kernels`
     builds/benchmarks 1B on Mac GPU; `spec-core` implements/testing 1C on CPU and
     takes brief GPU windows for integration tests when one side is free.
   - `dflash-convert` runs CPU-only throughout.
3. **Window 2 — Phase 1 integration + paired cutover + soak:**
   - Merge 1A/1B/1C, run integrated paired bench (Linux then Mac, one at a time per
     box), cut over both boxes together, soak/verify handoff.
4. **Window 3 — Phase 2 profiling/fixes in parallel:**
   - Linux `linux-profiler`/`hip-kernels` profiles and fixes 2A on Linux GPU;
     Mac `mac-profiler`/`mac-kernels` profiles/fixes 2B on Mac GPU simultaneously.
   - CPU lane (`spec-core`/`dflash-convert`) finishes 3A/3B checks and state/replay
     tests. Merge/cutover as each side is clean (paired if build changes).
5. **Window 4 — Phase 3 DFlash2 GPU test + decision:**
   - Solo Linux test first (needs 1A/1C results), then Mac (needs 1B); if it wins,
     integrate 3D and cut over; else document and stop.
6. **Window 5 — final tuning/soak/docs.**

## 6. Measurement protocol (keep consistent from Phase 0)

- Prompt corpus files checked into `tools/` or referenced by stable path; record
  token counts and hashes. Exclude the first warm-up request per process; pair
  runs back to back on the same build for A/B; repeat 2–3 times and quote both.
- Report every number with the denominator/conditions: path (Linux HIP vs Mac
  Vulkan), model, context depth, concurrency, session state (GLM/output), MTP or
  DFlash acceptance, built binary sha, and whether sampling/greedy.
- Core table per experiment:
  - decode tok/s (solo, 2-slot, 4-slot; per-slot and aggregate), MTP/DFlash
    accepted/total, verify cost ratio;
  - prefill tok/s / TTFT at 4k/16k/64k/110k cold (and state-prefill reuse);
  - expert hit/miss, VRAM, state file size/push/import times, dispatch/wall ms if
    profiled;
  - correctness: greedy byte hash/identical check; temp-1 drift check if kernels
    reorder arithmetic; state roundtrip check.
- Commands: `rustingstrata bench --model ... --gpu --backend {hip,vulkan} --pp ...
  --tg ...`, `generate` (greedy/temp), `calibrate`, and server `/metrics`; record
  env vars and kernel override envs (`STRATA_VK_*`, `STRATA_HIP_*`,
  `STRATA_BATCH_MIN`, `STRATA_VERIFY_GEMM`, `STRATA_MTP_*`) per run.
- Raw logs: keep per-experiment summaries in `docs/rdna4-perf-results.md` (or
  sibling files) and link/copy raw run logs under `docs/` or a temp path noted in
  the results, not as transcript prose.

## 7. Cutover / rollback checklist (both boxes together)

1. Build both boxes from the chosen `rdna4-perf` commit (`cargo build --release`);
   copy binaries to `~/.local/share/rusting_strata/bin/rustingstrata.<sha>`.
2. Confirm unchanged flags for state compatibility: `--ctx 131072 --k q8 --v q4`,
   same model/weights, same state layout version; if any KV type/state-format
   change is intentional, treat as a migration requiring both boxes + fresh state.
3. Stop both servers cleanly; back up current launcher scripts as
   `run-rustingstrata.sh.bak-<oldsha>-<date>`; update launcher comments with
   measured before/after and rollback command (Mac convention; mirror on Linux).
4. Start Linux then Mac (or as workflow expects); verify `/health`, `/metrics`,
   one state prefill → push → import Linux→Mac and Mac→Linux, one agentic chat and
   one image/vision request; watch first few requests.
5. Rollback = restore both binaries/scripts to previous sha (paired), restart both.
6. After soak, record live metrics over several hours; only then mark milestone
   done.

## 8. Open questions / risks

- **DFlash2 acceptance on our GGUF/MTP head is unknown**: Mac MTP accepts 73–92%;
  exl3's DFlash2 saw 54–61% greedy. If DFlash2 cannot beat MTP on live temp-1
  traffic, Phase 3 ends as a documented negative result. Never promote without
  paired acceptance/throughput measurement.
- **Mac verify multi-row benefit** may be limited by MoltenVK/SIMT and the f32-x
  expert path; do the verify-of-2 fix first (highest confidence) and keep DFlash2
  behind it.
- **Linux small-M WMMA** needs careful GGUF K-quant handling (per-sub-block scales,
  mixed UD-Q3_K_XL types) and partial 16-row tiles; `STRATA_BATCH_MIN` probe tells
  us how much is already available for free.
- **Spec state / rollback** for batched MTP/DFlash is subtle with hybrid GDN/QSA
  state and slot handoff; budget real time for replay/snapshot design and tests.
- **State handoff build coupling**: any commit/default change needs paired cutover
  or state compatibility check; don't let Linux run ahead with KV-flag changes.
- **5600X has no AVX-512**: ignore CPU-heavy ideas from exl3 (fixed 50% CPU expert
  split, AVX-512 VBMI) for this box; profiling first will tell us whether host-KV
  staging or GDN/QSA is the prefill limiter.
- **GPU access / production traffic**: wait for Ed's go; schedule benchmark windows
  around live sessions; keep dev servers on spare ports and never kill live slots
  without coordination.
- **Reference clone**: `/tmp/exl3-rdna4-recipes` is transient; cite findings and
  links in docs rather than depending on it.

## 9. Immediate next actions when Ed says go

1. Start `dflash-convert` (CPU-only) on Phase 3A in an isolated worktree; no GPU
   needed while waiting.
2. Once Linux/Mac GPUs are free: run Phase 0 probes per machine
   (`hip-kernels` + `mac-kernels`), capture baselines in results doc; decide
   whether `STRATA_BATCH_MIN` / chunk changes give free wins.
3. Kick off Phase 1A/1B/1C in parallel subagents on isolated worktrees; merge and
   paired-cutover after tests.
