# RDNA4 / verify-fast roadmap — 2026-12-21

Status: **plan only, not started** (both GPUs are busy serving; edit/bench work waits for
Ed's go-ahead).

- Live base (both servers today): `5ca69863` (`vision-on-mac`), untouched while this work is staged.
- **Rebased working base: `rdna4-perf-rebased`**, cut from `rdna4-perf` and merged with
  frozen upstream `origin/main` = `580833b7` (2026-12-21), resolution commit `74d32029`.
  Freeze ref: local branch `upstream-freeze-580833b7`. Local release build passes; feature
  work starts here, not on the stale `5ca69863` stack.
- Why state compatibility still matters: both Linux and macOS hand KV state files
  between servers, and `state_file::Header` carries the build hash, KV types and weight
  identity. Every cutover milestone must be built and rolled out to **both** boxes
  together (same commit, same `--k q8 --v q4` flags). The current 5ca69863 fork stack
  remains the live rollback until a rebased build is green on both boxes.
- Primary reference: `https://github.com/parth-thakre/exl3-rdna4-recipes` (cloned at
  `/tmp/exl3-rdna4-recipes` for reference, not part of this repo).

## 0. Upstream drift and the rebase decision (2026-12-21)

Measured against `origin` (fetch complete):

- Merge-base with mainline: `ca1ec6f6` (`2026-12-11 15:54 +0100`), "Merge PR #364".
- Upstream `origin/main`: `580833b7` (`2026-12-21 01:45 +0100`), "Add Muse Glimmer 1.5
  30B inference, chat and serving". **375 upstream commits** since the merge-base.
- Our fork branch `rdna4-perf` (and its live ancestor `vision-on-mac`): **54 commits**
  since the merge-base (53 feature/perf/docs commits + this plan).
- Local `main` is stale (527 behind `origin/main`); ignore it and work from
  `origin/main`/`fork` refs.
- File overlap: 23 files changed on both sides; `git merge-tree` already reports
  content/binary conflicts in 18 files: `src/backend.rs`, `src/chat.rs`,
  `src/gpu_model.rs`, `src/hip/mod.rs`, `src/main.rs`, `src/serve.rs`,
  `src/testutil.rs`, `src/vulkan/mod.rs`, `src/vulkan/shaders/gemv_q.comp`,
  `src/vulkan/shaders/rms_norm.comp`, and the rebuilt `src/vulkan/spv/*.spv` binaries
  (`attn_prefill_tile`, `gemv_f`, `gemv_q`, `hc_mix`, `moe_route`, `qsa_select`,
  `quant_xq`, `rms_norm`).
- Upstream 134 commits touch our core files (`src/hip/mod.rs`, `src/cuda/kernels.cu`,
  `src/vulkan/mod.rs`, `src/gpu_model.rs`). Growth: `gpu_model.rs` 5764→6377 lines,
  `main.rs` 7903→9331, `serve.rs` 1722→2039, `hip/mod.rs` 3372→3603,
  `cuda/kernels.cu` 8525→9501, `vulkan/mod.rs` 1967→2524, `backend.rs` 911→1090.
- Upstream has independently landed **overlapping features**:
  - DFlash/DFlash2 is now first-class upstream (`DFlashConfig`,
    `convert_safetensors_dflash_to_gguf`, DFlash verify, DSpark, MiniCPM5, Muse Glimmer
    1.5 30B with bundled DFlash2, Qwen4 n-gram batching/DFlash2 draft shortening in
    `fd8db310`). Upstream still disables `--mtp` with `--parallel` (`resolve_flags` note)
    and `--draft-model` is "Not with `--parallel`"; our Phase 1C batched spec decode
    remains a real gap, but must be built against upstream's newer drafter code.
  - AMD/HIP work: #414 HIP QSA prefill gather on gfx12 WMMA (f16/q8 KV, +10–18%, opt-in
    `STRATA_QSA_GATHER_WMMA=1`), q8 KV gather, `gemvn` reading a warp's rows together
    (`facbb04e`), hyper-connection GEMV fusions (`3bf04962`, `29db9b44`, `ffdbb6fe`),
    int8 GEMM prefill writers (`c9bffc0a`), QSA decode select on the whole card
    (`c7c51938`), `qsa_score_s` prefill, `hipHostMalloc` for `STRATA_KV_HOST`,
    MTP head KV kept in VRAM under `STRATA_KV_HOST`, MTP head layer excluded from host
    attention. Some of Phase 1A/2A will shrink after rebase.
  - Vulkan: #548 QSA key-block skip in `attn_prefill.glsl` (our tile-shader skip
    `b2626e1f` is a different kernel and still has no upstream equivalent in
    `attn_prefill_tile.comp`), `--kv-host` flag / `STRATA_KV_HOST` (PR #465), nofp64
    shaders under `src/vulkan/spv/*_nofp64.spv` (different layout from our
    `spv_nofp64/`), fixed 32-lane subgroups for NVK, GPU topk rows, explicit MoE
    handoff, plus big new models (Muse Glimmer, Nano, NemoChonk, DeepSeek host
    prefill).
  - Still fork-only (absent upstream): `/v1/state` handoff and
    `src/gpu_model/state_file.rs` format-2 state files/state prefill/images,
    `src/vision_remote.rs`, the Apple/MSL kernels (`gemm_mma`, `gemv_q8m`, `hc_down`,
    `hc_upmix`), tile2 prefill, and our MTP QSA-cell/frequency-vocab/prof/adaptive
    work.

**Decision: rebase/reconcile onto mainline first (Phase 0.0), before any Phase 0–3
work.** Continuing on the 10-day-old stack would duplicate upstream work and grow the
conflict debt.

Recommended shape (because our 53 commits are a mixed stacked history and upstream
rewrote large parts of the same files):

1. Freeze `origin/main` at `580833b7` for the exercise.
2. Create a fresh integration branch from `580833b7` (e.g. `rdna4-perf-rebased`) and
   replay only the still-needed fork work in clean feature groups, dropping things
   upstream supersedes:
   - **G1 KV state**: format-2 state files (`src/gpu_model/state_file.rs`), `/v1/state`
     API, state prefill (incl. images), `src/vision_remote.rs` + remote vision serve,
     `tools/kv_handoff_demo.py`; re-tessellate against upstream `serve.rs`/gpu_model
     changes and upstream `--kv-host`.
   - **G2 macOS/Vulkan**: MoltenVK/UMA portability, `spv_nofp64` reconciliation with
     upstream `*_nofp64.spv`, Apple MMA/MSL kernels (`gemm_mma`, `gemv_q8m`, `hc_down`,
     `hc_upmix`), tile2/gemm_f_dp2, Apple decode optimizations, tests/docs.
   - **G3 MTP spec**: MTP QSA-cell attention, frequency-pruned draft vocab,
     `STRATA_MTP_PROF`/adaptive depth.
   - **G4 Diff 5ca69863 vs upstream and keep only still-needed fixes**: host-KV
     staging V-prefix fix, VRAM-budget/HC GEMM scratch hold, qwen4 int8 WMMA prefill
     writer/ROWS work not superseded, speed metrics counters, etc. Drop exact
     duplicates (e.g. Vulkan QSA skip if covered by upstream/our tile shader needs,
     old host-KV flag docs, stale docs).
   - **G5**: plan/results docs.
3. Alternative if grouped replay is too slow for the window: merge `origin/main` once
   into a fresh branch off our stack, resolve the 18 conflicts once, build/test; same
   upstream benefits, messier history. Do not rebase all 54 commits one by one unless
   needed.
4. Acceptance for Phase 0.0: resolved branch builds and tests clean; both boxes build
   and run the rebased binary; Mac `gemm_mma`/MSL kernels still active; KV state handoff
   roundtrip works both directions; document which upstream commits superseded each
   dropped fork commit; keep `5ca69863` binaries/rollback ready. Re-baseline all numbers
   after this because upstream changes decode/prefill paths and numeric drift rules.

Likely cost: one focused pass through 18 overlapping conflict files (about a day),
plus rebuilds/tests on both boxes — cheaper than running duplicate DFlash2/HIP/Vulkan
work on the old base.

**Phase 0.0 execution record (done 2026-12-21, local only):**

- Chose the fallback merge shape for speed/safety: `rdna4-perf-rebased` keeps the plan
  commits and fork history, with one `--no-ff` merge of `580833b7` (commit `74d32029`).
  Conflict resolution touched 36 hunks in `src/backend.rs`, `src/chat.rs`,
  `src/gpu_model.rs`, `src/main.rs`, `src/serve.rs`, `src/hip/mod.rs`, `src/testutil.rs`,
  `src/vulkan/mod.rs`, `src/vulkan/shaders/{gemv_q,rms_norm}.comp`, plus 8 rebuilt
  `src/vulkan/spv/*.spv` binaries.
- Key reconciliation decisions:
  - Adopted upstream `SPV_NOFP64` (`*_nofp64.spv`) + 32-lane subgroup support; removed
    fork `src/vulkan/spv_nof64/` and `tools/gen_spirv_nof64.sh`. All 92 shaders compile
    cleanly with `tools/gen_spirv.sh`.
  - Found and fixed an upstream no-fp64 gap: `hc_mix` still carried `OpCapability Float64`
    and was absent from upstream's `SPV_NOFP64`/`gen_spirv.sh` list (the fork had it in
    `spv_nof64/`). Added `hc_mix_nofp64.spv` and the list entry; verified it has no Float64.
  - Dropped fork's opt-in `gemv_q` ROWS specialization in favour of upstream's `SPLIT`
    variant in `gemv_q.comp`; dropped fork `gemvq2_silu_n` in favour of upstream
    `gemvq2_silu(..., xq, nt)` (Vulkan override uses `gemv_g` when `xq == 0`, otherwise
    falls back). Keep fork `hc_read_fused` / MSL fast paths, arena/UMA, Apple kernels,
    tile2/`gemm_mma`/`gemm_f_dp2`.
  - Remote vision adapted onto upstream's `Media`/video path: `server_media_grids` /
    `server_encode_images` serve still images remotely and reject video when remote vision
    is configured; local path keeps upstream video support. State prefill/ImagePlan use
    `Media`; `/v1/state` auth now coexists with upstream `/slots`.
  - State handoff (format 2, `/v1/state`, state prefill/images, remote vision), MTP
    QSA-cell/prof/adaptive/frequency-vocab and fork perf fixes preserved; upstream
    DFlash2/DSpark/Muse Glimmer/Nano/NemoChonk/DeepSeek host prefill/Jinja/RPC and new
    HIP/Vulkan kernel work inherited.
  - `Sched::take` split into `take_on` so scheduler tests stay GPU-free. Known follow-up:
    `state_prefix` still renders via built-in `Template` (no Jinja); if we ever run with
    `--jinja`/`--chat-template`, state handoff prefix rendering needs the Jinja path.
- Local validation (no live changes, no GPU benchmarks):
  - `cargo check --all-targets` (dev, all targets): OK (warnings only).
  - `cargo build --release` in `/home/edward/src/RustingStrata-rebased`: OK, binary
    `target/release/rustingstrata` (165 MB).
  - `cargo test --test backend spirv_is_fresh` OK (42 s); `shared_memory_matches_the_committed_spirv`
    OK; `glsl_tables_are_fresh` OK; `cargo test --bin rustingstrata state_image_tests` 2 passed
    (model-dependent test skipped without `STRATA_MODEL`); `sched_prefill_tests` 2 passed.
  - **Not yet done:** macOS build/check, actual model GPU runs on both boxes, state-handoff
    roundtrip on the new base, re-baselining. Live binaries remain `5ca69863` until then.

## 0.1 Plan / todo sync (pi)

The pi session todo list mirrors this plan: t1 Phase 0.0 (done), t2 Phase 0 (done),
t3 Phase 1C, t4 Phase 1A, t5 Phase 1B, t6 Phase 2A, t7 Phase 2B, t8 Phase 3, t9 Phase 4.
This file remains the source of truth for details; the todos are the resume/progress record.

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

### Phase 0 — Rebased baseline capture + cheap no-code probes (after 0.0)

Goal: on the reconciled `rdna4-perf-rebased` base, freeze comparable numbers and run
zero-code A/Bs so Phases 1/2 start with evidence, not assumptions. No runtime edits.
The measurements below taken on 5ca69863 remain the live baseline/rollback reference,
but every target and probe is re-measured on the rebased build.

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

Rebase note: upstream already landed several HIP decode/prefill improvements (WMMA
QSA gather, `gemvn` warp rows, HC GEMV fusions, QSA whole-card selection) and newer
draft/verify infrastructure (DFlash2, DSpark, multi-row decode attention for verify,
exact sampled top-k verify). Re-measure on the rebased base before writing kernels:
Phase 1A/1C target only the remaining gaps, not the old fork's gaps.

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

> Status (21 Dec, `rdna4-perf-mac`): the dedup premise was measured and ruled out — the verified tokens share ~0.25
> of 16 expert slots (top-8/256), the NT=2 dedup kernel is 15% slower on the current build (register pressure), and
> R/WG/GQ8 tuning sits at its local optimum. What landed instead: the verify down fusion (`moe_down_g` for t ≥ 2,
> bit-identical, decode +1.2%); verify-of-2 is 1.40× a token (the 1.53× figure predates `moe_gemv_g`). Detail:
> `macos-moltenvk-results.md` "Mac perf round".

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
  `src/gpu_model/state_file.rs`, `docs/macos-moltenvk-results.md` "Why MTP and --parallel do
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
- Files: `src/gpu_model.rs`, `src/main.rs`, `src/serve.rs`,
  `src/gpu_model/state_file.rs`, tests/tools.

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
Phase 1 kernels are integrated so profiles reflect the new decode path. Upstream
#414 already added opt-in HIP WMMA QSA gather (`STRATA_QSA_GATHER_WMMA=1`, +10–18% on
gfx12 per its commit message) and Vulkan QSA key-block skip; check those first and
only add what remains after rebase.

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

> Status (21 Dec, `rdna4-perf-mac`): the ~10% regression vs 5ca69863 was the `deltanet` scan (NC/SGS specialization
> constants do not fold under MoltenVK — 629 → 1007 µs on a 2048 prefill); fixed by restoring the hardcoded kernel
> for the defaults and keeping the generalized one for Intel (`deltanet_gen`). Prefill +11.6%, back at the old
> binary's level; the remaining gap to MLX is the matrix-hardware ceiling. Detail: `macos-moltenvk-results.md`.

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

### Phase 3 — DFlash2 for Qwen4 (evaluate upstream support; promote only if it beats MTP)

Re-scoped after drift analysis: upstream now has DFlash/DFlash2 first-class
(`convert_safetensors_dflash_to_gguf`, `DFlashConfig`, DFlash2 verify, DSpark,
MiniCPM5, Muse Glimmer 1.5 30B, and Qwen4 DFlash2 draft shortening `fd8db310`). The old
fork plan to add conversion/plumbing is largely done upstream, so this phase becomes
"test and integrate upstream DFlash2 with the Qwen4 GGUF/our quant on both backends",
plus the still-unique batched-parallel verify work.

**3A — Check upstream DFlash2 coverage for Qwen4 (CPU-only, no GPU)**

- Confirm upstream `--draft-model` accepts RadixArk/Qwen4-35B-A3B-Dflash2 safetensors
  (or its converted GGUF) for `qwen4exp`, including target layer ids/hc taps, selector,
  dynamic conv, sliding window, block size, n-gram/PLE interaction. Inspect
  `gguf.rs::convert_safetensors_dflash_to_gguf`, `DFlashConfig` and `fd8db310`; only
  patch schema/tap gaps if present.
- Download the RadixArk DFlash2 checkpoint (~790 MB BF16, block size 16) to a scratch
  models location; let the built-in conversion produce `model-dflash-q4_0.gguf` (see
  `STRATA_DFLASH_Q4/Q8`, `STRATA_DFLASH_BLOCK`, `STRATA_DFLASH_GATE`).
- Check state/snapshot compatibility (`STRATA_SPEC_SNAP`, GDN replay needs under
  `src/gpu_model.rs`, `src/gpu_model/state_file.rs`); the draft model should not alter
  format-2 target state, but verify.

**3B — Backend coverage for block verify (only if 3A passes)**

- Check ops on HIP and Vulkan (upstream `dflash2_conv`, draft attention/selector/conv/MoE
  batched, QSA/GDN state rollback; upstream multi-row decode attention for speculative
  verify may already cover attention). Implement GDN replay (verify from committed
  state, record post-projection inputs, replay accepted prefix) if block verify would
  otherwise need costly per-token snapshots — portable to both backends and also useful
  for deeper MTP. Mac/MSL 16-row verify only if Phase 1B gains warrant it.

**3C — Acceptance / throughput measurement (GPU)**

- Linux solo `--parallel 1` first: `--draft-model <dflash>` vs `--mtp 1` vs `--mtp 0`
  on the corpus (temp 1 live sampling AND greedy code/copy/prose); record acceptance
  per draft token, effective tokens/step, verify cost, tok/s, drift.
- Mac solo similarly (Vulkan/MSL).
- Gate: promote only if it beats MTP 1 on the live-like temp-1 agentic workload and is
  not much worse on prose; if acceptance < MTP or verify cost too high, stop and
  document. Remember our GGUF MTP head already accepts 73–92% live on Mac.

**3D — If promoted:** integrate with 1C batched parallel verify (capped rows, e.g. 16
 total), run full paired bench and cutover; else park with findings.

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
| `rebase-reconcile` | CPU-only / builds both boxes | fresh branch off `origin/main` 580833b7; replay fork feature groups G1–G5; resolve conflicts; own the rebased base | 0.0 first |
| `hip-kernels` | Linux GPU | `src/cuda/kernels.cu`, `src/hip/mod.rs` (small-M WMMA + MoE collision; later GDN scan) | 1A then 2A |
| `mac-kernels` | Mac GPU (ssh) | `src/vulkan/mod.rs`, `src/vulkan/spv*`, `src/vulkan/msl/*` (two-token experts/verify; later prefill expert/MSL) | 1B then 2B |
| `spec-core` | CPU-only (Linux build; no GPU) | `src/gpu_model.rs`, `src/main.rs`, `src/serve.rs`, `src/gpu_model/state_file.rs` (MTP under parallel, spec state, state handoff) | 1C then 3B/3D |
| `dflash-convert` | CPU-only | offline model conversion, `src/weights.rs`/converter/tests for DFlash config (no runtime default changes) | 3A (starts during Phase 1/2) |
| `linux-profiler` | Linux GPU (window) | profiling runs + results doc; read-only code unless dispatched | 2A (can be `hip-kernels` after 1A) |
| `mac-profiler` | Mac GPU (window) | profiling runs + results doc | 2B (can be `mac-kernels` after 1B) |

Use git worktrees/branches per workstream derived from the current `rdna4-perf`
integration point (`rdna4-perf-hip`, `rdna4-perf-mac`, `rdna4-perf-spec`,
`rdna4-perf-dflash`) so agents don't collide; merge into `rdna4-perf` at gates
with tests. Do not let two agents edit `gpu_model.rs`/`main.rs` simultaneously
without explicit merge sequencing.

### Wall-clock schedule (once GPUs are free)

1. **Prep (no GPU):** Phase 0.0 rebase/reconcile onto `origin/main` 580833b7 first
   (`rebase-reconcile`), then Phase 0 scripts/corpus and worktree branches off the
   rebased base; `dflash-convert`-equivalent 3A checks can run on CPU in parallel
   after the base builds.
2. **Window 1 — Rebased baseline + Phase 0 probes + Phase 1 implementation/tests:**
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
- **Rebase conflict/port risk**: Phase 0.0 touches 18 conflicting files, including
  rebuilt Vulkan SPIR-V binaries and large `gpu_model.rs`/`main.rs`/`serve.rs`
  rewrites upstream; Mac MSL/tile2/gemm_mma and KV state handoff are fork-only and
  must be re-tested against upstream's newer backend. Upstream may keep moving while
  we work: freeze target `580833b7` for the rebase and re-check before final cutover.
- **Reference clone**: `/tmp/exl3-rdna4-recipes` is transient; cite findings and
  links in docs rather than depending on it.

## 9. Immediate next actions when Ed says go

1. ~~Phase 0.0~~ done locally on `rdna4-perf-rebased` (`74d32029`); local Linux release
   build/tests pass. Still to validate on Mac before it becomes the base.
2. Once Linux/Mac GPUs are free: build/validate the rebased base on both boxes
   (`cargo check`/release on Mac; model smoke test + state handoff roundtrip), run
   Phase 0 probes per machine (`hip-kernels` + `mac-kernels`), capture new baselines
   in the results doc; decide whether `STRATA_BATCH_MIN` / chunk changes give free wins.
3. Kick off Phase 1A/1B/1C in parallel subagents on isolated worktrees off the
   rebased base; merge and paired-cutover after tests.

## Phase 1A spec — cross-slot batched verify + MoE expert-collision (the real 4-way MTP win)

Root cause of the 1C regression (measured, `rdna4-perf-1c`): with `--parallel 4`, the
scheduler runs each active slot's `spec_step` **serially** — 4 separate full forwards per
round, each reading the routed expert weights for its own token. The batched plain path
(`step_rows`, nt=4) reads the weights **once** for all 4 rows. Expert weight traffic
(~481 MB/token) dominates decode, so 4 serial reads lose to 1 batched read (~10-15%
aggregate regression; 65.4 vs 54.5-61.4 tok/s).

Two independent levers, both needed for the headline win:

**1A-1 cross-slot batched verify (scheduler + multi-token-per-slot forward).**
Batch the active slots' draft+verify into as few forwards as possible instead of one per
slot:
- Batched draft: the MTP head is one layer with per-slot KV (`MtpHead.kc/vc[ns]`) and now
  per-slot state (`use_slot`). Run the draft for all active slots in one forward (rows =
  slots), reusing the `rows_pass` per-(slot,pos) state indexing.
- Batched verify: one forward over `sum(1 + kept)` candidate rows, each row tagged with
  its (slot, within-slot position) so attention/recurrent state and KV writes resolve per
  slot, and a slot's consecutive candidate tokens see each other's KV (as single-slot
  `verify` does). This is the missing "multiple tokens per slot in one batched forward"
  path: `step_rows` is strictly 1 token/slot; `step_batch`'s consecutive-position rows
  only work for plain dense models (`bt`), not Qwen4's hc/QSA/expert layers.
- Scheduler: when `STRATA_PARALLEL_MTP` and >=2 slots step in a round, gather drafts,
  run one batched verify, dispatch per-row accepted tokens back through `Job::Step`.
- Correctness: greedy must stay byte-identical to `--mtp 0` per slot (extend the
  existing greedy-identity test to 4 slots); sampled rejection sampling per slot over the
  batched logits (replaces the current approximate greedy-accept path).

**1A-2 MoE expert-collision grouping (kernel).** `moe_gemv` (kernels.cu ~1324/1392)
launches grid (row-blocks, k, pair) and reads `ids`-selected expert weights per row, so
two rows routing to the same expert read it twice. Group/collapse rows sharing an expert
so each expert's weights are read once per layer and applied to all its rows (exl3's
"token-collision MoE decode"; the Apple `moe_gemv_g` block-major ordering, commit
`ef79301b`, is the same idea). Helps 4-way `step_rows` today (independent of MTP) and
makes batched verify cheaper. Qwen4: 256 experts, top-8, 4-16 rows => frequent collisions.

**1A-3 (optional) small-M int8 WMMA decode/verify GEMV.** `gemvq_pair` splits nt>4 into
chunks of 4 (`gemvq_part`, weights re-read per chunk). A 2-16 row int8 WMMA path (stage
the weight tile once in LDS, WMMA over rows) would cut DFlash2 (nt=8/16) verify cost and
any batched verify. Only if 1A-1/1A-2 leave verify on the critical path; exl3 measured
+16-29% from this on their baseline.

Acceptance: 4-way greedy decode aggregate > `step_rows` no-MTP (65 tok/s) with MTP on;
greedy byte-identical per slot; DFlash2 (Phase 3) re-testable at nt=8/16; no state-handoff
regression; paired cutover both boxes.

Status: design captured 2026-12-21; implementation is a multi-session kernel+scheduler
project (GPU iteration required). 1C plumbing (`rdna4-perf-1c`) is the prerequisite and
is done/validated.
