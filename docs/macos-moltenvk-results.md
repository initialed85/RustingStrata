# macOS (Apple M2 Max) through MoltenVK: Qwen4-35B-A3B on the Vulkan backend

Spike run, 2026-12-13, on the contributor's two home machines. Not the reference machine; llama.cpp was not run.

## Goal

Use a Mac as a background compactor for the Linux box: the Linux server hands a long conversation's KV cache to
the Mac (exactly, as bytes, not as a re-prefill), the Mac compacts or summarises it, and the Linux box keeps
serving. This spike answers the first questions only: does RustingStrata build and run on macOS through
MoltenVK with the same model file, how fast is it, and which KV setting both machines can share. KV export and
import are not implemented here (see Next steps).

## Setup

| | Linux box (live server) | Mac |
|---|---|---|
| GPU | AMD RX 9070 XT, 16 GB (RDNA4) | Apple M2 Max, 38-core GPU, 64 GB unified memory |
| OS / driver | CachyOS, ROCm (HIP) and Mesa RADV 26.2.6 (Vulkan) | macOS 26.6, MoltenVK 1.4.2 (Homebrew bottle), Vulkan loader 1.4.363 |
| Binary | the box's own build (`5f90abb`), unmodified | this branch (`macos-moltenvk-spike`, on upstream `ca1ec6f`) |
| Model | Qwen4-35B-A3B-UD-Q3_K_XL, 2 shards, 30.9 GB | same files, sha256 identical (below) |

Both shards match by sha256 (`3ecae346…0967` and `419b9385…b4c4`). Shard 1 is the Hugging Face revision
`d49b0dd682`: unsloth re-uploaded it on 7 Dec at the same size with different bytes, so `main` is not the file the
Linux box runs.

## What MoltenVK needs

- **Packages**: `brew install molten-vk vulkan-loader vulkan-tools shaderc` (arm64 Homebrew in `/opt/homebrew`).
  No MoltenVK source build was needed.
- **Environment**: `DYLD_LIBRARY_PATH=/opt/homebrew/lib` (ash loads `libvulkan.dylib` by name) and
  `VK_ICD_FILENAMES=/opt/homebrew/opt/molten-vk/etc/vulkan/icd.d/MoltenVK_icd.json`.
- **SIP gotcha**: macOS strips `DYLD_*` when it runs a protected binary, so `nohup …` and `env VAR=… cmd` lose
  `DYLD_LIBRARY_PATH` and Vulkan init fails with a dlopen error. Export the variables and start the server with
  plain `&`.
- **Portability driver**: the loader lists MoltenVK only when the instance enables
  `VK_KHR_portability_enumeration` with `ENUMERATE_PORTABILITY_KHR`. The device must enable
  `VK_KHR_portability_subset`.
- **No `shaderFloat64`**: Apple GPUs have no f64, and Metal rejects `double`. 11 SPIR-V modules use it (RoPE angles
  in `rope_cs`, `rcp_d`) and get f32 builds, as llama.cpp's Metal backend computes RoPE in f32. Kernel names alias
  SPIR-V files (`swiglu_q` is `quant_xq.spv`), so the aliases need the f32 build too.
- **Subgroups**: Apple GPUs always run 32 lanes in compute, but MoltenVK reports subgroup sizes 4–32 and
  `requiredSubgroupSizeStages = 0`, so a pipeline cannot *require* 32. A fixed 32-lane device is accepted and the
  required-size struct is skipped.
- **Memory types**: every host-visible type is also device-local (unified memory), so host buffers have to accept
  a device-local type.
- **What it does have**: Vulkan 1.3/1.4, int8 / int16 / int64, f16, 8- and 16-bit storage, the Vulkan memory
  model, buffer device addresses, subgroup arithmetic and shuffle, and 32 KB of shared memory. It has no
  cooperative matrix (so the tiled attention / `gemm_f_dp` paths run) and no accelerated int8 dot product.
  `rustingstrata check` passes; the largest pipeline is `gemm_f_dp` at 29,704 of 32,768 bytes.
- **No per-kernel profile**: GPU timestamps are not per dispatch on Apple GPUs, so `STRATA_VK_PROF` reads zero. Use
  `sample <pid>` on the CPU side.

## Changes and their effect

All Mac numbers below are decode with `generate` (k8v4, 8k ctx) unless marked. Every change was checked against the
previous build's greedy output, and none changed it by a byte.

| Commit | Change | Decode before → after |
|---|---|---|
| `43f02d4` | Portability enumeration and subset, optional f64 with the f32 kernels (`tools/gen_spirv_nof64.sh`), fixed 32-lane subgroups | does not start → runs |
| `e1d6cea` | UMA host memory; device buffers ≤ 64 MiB carved from 1 GiB chunks on portability devices (`STRATA_VK_NO_ARENA=1` turns it off) | 3.9 → 11.5 tok/s |
| `4e10f23` | `MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS=0` by default on macOS; `STRATA_VK_COUNT=1` barrier counter | 12.0 → 28.2 tok/s |
| `c826cdc` | Vulkan `host_buf`: each `--parallel` slot's saved state in host-visible memory, as HIP and CUDA do | Mac unchanged (25.5 tok/s in the server); RX 9070 XT Vulkan below |

**Why the arena helps.** `sample` showed half of every token inside `vkQueueSubmit`, in
`MVKDevice::encodeGPUAddressableBuffers`: MoltenVK calls `useResource` for every buffer-device-address buffer on
every dispatch. With thousands of small buffers that cost about 0.25 s a token. Fewer, larger buffers remove most
of it. With argument buffers off (the next change) the arena no longer changes decode (28.0 vs 28.2 tok/s), but it
does not hurt and it still helps if argument buffers are turned back on.

**Why argument buffers matter.** MoltenVK 1.4.2's `MVKCmdPipelineBarrier::encode`, outside a render pass, ends the
current Metal compute encoder at every barrier when it uses Metal argument buffers with a residency set (its default
here): `endCurrentMetalEncoding()` then `setBarrier()`. The next dispatch opens a new encoder and waits on the
barrier, which serialises the GPU. RustingStrata records a barrier after almost every dispatch, so a decode token is
about 1,460 encoder restarts. Without argument buffers, a compute-to-compute memory barrier reaches
`MVKDevice::applyMemoryBarrier`, which only acts for host reads. That is safe because MoltenVK creates every
compute encoder with `MTLDispatchTypeSerial`, which already runs dispatches in order. The setting is read when the
instance is created, so the backend sets it before `Entry::load()` unless the user set it (the same pattern as
`radv_device_coherent_memory`).

**Fewer barriers (tried, no gain).** One decode graph records 1,700 dispatches and 1,456 barriers (plus 2 and 11
outside the graph). A conservative hazard tracker barriered only when a dispatch's push-constant addresses
overlapped an allocation touched since the last barrier. It removed 0 of 1,456: the decode pass is a strict chain
(each kernel reads the previous one's activations), and the independent dispatches already run in `batch()`.
Buffer-scoped barriers would not change MoltenVK's behaviour either: the encoder-ending branch ignores the barrier
type, and without argument buffers buffer barriers on unified memory are no-ops. The tracker was not kept.

**Other knobs tried**: `MVK_CONFIG_USE_MTLHEAP=1`, `STRATA_VK_NO_COND=1` and `STRATA_VK_NO_TQ=1` made no
difference. `STRATA_VK_DP4=1` (the int8 dot-product GEMM) does not fit: `gemmi_dp` needs 40,960 bytes of shared
memory and Apple GPUs allow 32,768.

## Three machines, one KV setting

Server runs with each box's own settings except the backend and KV: `--ctx 131072 --parallel 4 --mtp 0
--chunk 2048`, greedy requests (temperature 0, top-k 1, no penalties) of a docs excerpt plus "summarise in three
bullets", 128 generated tokens, a fresh nonce per run so nothing comes from the prompt cache. Linux columns use the
box's live script and its copy (`run-rustingstrata.sh` / `run-rustingstrata-vulkan.sh`).

| | Linux HIP, `--kv turbo3` (live) | Linux Vulkan, k8v4 | Mac MoltenVK, k8v4 (before `4e10f23`) | Mac MoltenVK, k8v4 |
|---|---:|---:|---:|---:|
| Prefill, 2.3k-token prompt | 1235 tok/s (1564 in an earlier run) | 784 tok/s | 307 tok/s | 315 tok/s |
| Prefill, 9.3k-token prompt | 1689 tok/s | 1135 tok/s | 343 tok/s | 349 tok/s |
| Decode after 2.3k | 90.6 tok/s | 74.3 tok/s | 10.6 tok/s | 25.7 tok/s |
| Decode after 9.3k | 92.9 tok/s | 84.7 tok/s | 10.6 tok/s | 25.0 tok/s |
| Experts resident on the GPU | 7773 / 10240 | 5000 / 10240 | 10240 / 10240 | 10240 / 10240 |
| KV per 131k slot | 500 MB | 1040 MB | 1040 MB | 1040 MB |

`bench` on the Mac (no server, 8k–16k ctx, default chunk 4096) gives higher prefill: 442 tok/s at 2k and 426 at 8k.
The server's `--chunk 2048` and its 4 × 131k KV account for most of the gap.

## Correctness

- **Mac against Linux HIP**: the same 2.3k-token greedy request gives a coherent answer whose first 137 characters
  (about 30 tokens) match the Linux reply, after which the wording drifts. Expected, since the two differ in KV
  format (turbo3 vs q8), kernels (HIP vs Vulkan) and RoPE precision (f64 vs f32).
- **Mac across its own changes**: byte-identical greedy output before and after the arena (128 tokens after a 2.3k
  prompt) and before and after the argument-buffer change (200 tokens), so neither alters numerics.

## KV setting: k8v4 (`--k q8 --v q4`)

The Vulkan backend refuses turbo KV ("not ready on Vulkan yet"), so the live `turbo3` cannot be shared. Every
Vulkan option was weighed:

- **k8v4**: 8-bit K keeps the attention scores, which are the sensitive half, close to f16; 4-bit V costs
  little. It runs at the same speed as q8/q8 on the Mac.
- **q8/q8**: about 30% more KV (85 vs 65 MB per 8k tokens) for little gain.
- **q4/q4**: saves another 30% but quantises K hard.
- **f16**: 2× q8.

The cost against the live turbo3 is KV memory: 1040 vs 500 MB per 131k slot, 4.2 vs 2 GB for four slots. That fits
the Mac easily. On the Linux box, under Vulkan, it sits in VRAM and leaves room for only 5000 resident experts against
7773 under HIP, which is most of the Linux Vulkan decode gap.

## Open questions

- **Mac prefill** is 3–5× slower than Linux and compute-bound in `gemm_f_dp`. MoltenVK exposes no cooperative
  matrix, although Metal has `simdgroup_matrix`, and the int8 GEMM needs more than 32 KB of shared memory. A native
  Metal or `simdgroup_matrix` path, or a 32 KB `gemmi_dp` variant, are the obvious levers.
- **Linux Vulkan residency** (answered in the next section): the KV did go to host RAM; the VRAM went on each
  `--parallel` slot's saved state, which Vulkan had no `host_buf` for. Fixed in `c826cdc`.
- **Exactness of the handoff**: the two machines produce different (but each self-consistent) numerics. A KV
  handoff moves the exact bytes, but the Mac's continuation will not match what the Linux box would have produced
  token for token.
- **Binary versions**: the Linux box runs its own tree (`5f90abb`), the Mac this branch, and their slot files
  differ (next section). A handoff needs the same commit on both.

## Next steps: KV cache export and import

RustingStrata already has llama-server's `POST /slots/{id}?action=save|restore` (admin key, `--slot-save-path`).
The docs say a saved slot is readable "also by another server run of the same model and `--kv`", which is the
natural handoff path, and why both machines need the same `--kv`. To do:

1. Run the same commit on both machines with k8v4.
2. Save a slot on Linux and restore it on the Mac, then compare the next-token logits with a Mac run that
   prefilled the same prompt itself. This tells us whether the slot file is backend-neutral (HIP/RADV against
   MoltenVK block layout, and f64 against f32 RoPE in the stored K).
3. Measure the transfer cost: a 100k-token k8v4 slot is about 0.8 GB, around 13 minutes over the current Wi-Fi
   link (1 MB/s) and seconds over wired gigabit.
4. Wrap it in the compactor flow: Linux exports, the Mac imports and compacts, and the summary goes back.

Importing matters because re-prefilling 100k tokens on the Mac takes about 5 minutes at ~350 tok/s.

Steps 1 and 2 were done in the follow-up below: the restore works across backends.

## Follow-up (same day): MTP, int8 GEMM, host KV on HIP, Vulkan `host_buf`, and a real slot handoff

### MTP on the Mac

`--mtp N` drafts N tokens per step from the model's MTP head. The UD-Q3_K_XL file has one (`info`: `n_nextn: 1`).
Runs: `generate`, k8v4, 1 slot, greedy, 256 tokens. The summarisation prompt is 3.5k tokens of `docs/USAGE.md`
plus "overview and the ten most important flags" (the compactor's kind of job).

| Prompt | `--mtp 0` | `--mtp 1` | `--mtp 2` | `--mtp 3` |
|---|---:|---:|---:|---:|
| Code (an LRU cache module with tests) | 27.1 tok/s | **30.9** (92% of drafts accepted) | 30.9 (69%) | 24.9 (50%) |
| Prose (a short story) | 27.2 | **29.3** (71%) | 25.6 (49%) | 21.0 (35%) |
| Summarise 3.5k tokens | 25.6 | **29.9** (94%) | 28.7 (70%) | 23.4 (51%) |

Greedy output is byte-identical to `--mtp 0` in all nine MTP runs. `--mtp 1` is the setting to use: +8–17%. A
verify step on MoltenVK costs nearly a full step, so deeper drafts lose more to rejections than they gain.

**Why MTP and `--parallel` do not mix.** It is a restriction in the code, not a numerical one, and not just a speed
choice:
- `resolve_flags` (src/main.rs:1590) turns drafts off whenever `--parallel > 1`.
- The draft machinery is single-sequence: `MtpHead` holds one `pos`, `step_buf` and `saved_x` for the model
  (src/gpu_model.rs:594-602).
- The DeltaNet snapshots used to roll back rejected drafts are model-wide (`nsnap`, src/gpu_model.rs:776).
- Batched multi-slot decode (`step_batch`) has no verify path.

Making them work together would need per-slot draft state and a batched verify. With several slots already sharing
a forward, the gain would also be smaller.

### int8 GEMM on Apple: not worth it

`gemmi_dp` (the int8 prefill GEMM without cooperative matrices) double-buffers a 128-position X tile and 64 weight
rows in shared memory:

| Buffer | Bytes |
|---|---:|
| `xq` | 20,480 |
| `wq` | 10,240 (KS = 32 types), or 18,432 (KS = 16 types such as Q3_K, padded rows) |
| scales | 10,240 |
| **Total** | **40,960** (49,152 for KS = 16) |

Halving the X tile fits KS = 32 types in 32 KB but not the padded KS = 16 ones, and the host's tile grid assumes
128 positions, so it is not a small change. More importantly, it would not be faster on this GPU:
- The M2 reports `integerDotProduct4x8BitPackedSignedAccelerated = false`, so MoltenVK emulates each
  `dotPacked4x8EXT` with unpacks and 32-bit integer multiplies. Apple GPUs run those at a fraction of the FMA rate.
- The f32/f16 FMA path (`gemm_f_dp`) is the fast one. Prefill now runs at ~2.9 TFLOP/s (440 tok/s × ~6.6 GFLOP a
  token), about 20% of the M2 Max's peak.
- The lever is the float GEMM: a `simdgroup_matrix` (Metal) path, or better tiling and occupancy of `gemm_f_dp`,
  whose 29.7 KB of shared memory allows one workgroup per core at a time. Not an int8 variant.
- No bf16 either: MoltenVK exposes no `VK_KHR_shader_bfloat16`, and the M2 GPU has no bf16 arithmetic. f16
  (`shaderFloat16 = true`) is the fast reduced-precision path.

### Is a slot file portable between HIP and Vulkan?

By the code, yes, for the same commit and `--kv`:
- **KV rows**: both backends size them with the same `kv_mode_words` (src/cuda/mod.rs:296).
- **q8 row**: hd int8 values, then hd/32 f16 scales: CUDA/HIP `kv_put` at src/cuda/kernels.cu:4822+ (`r = e / hd *
  (hd + hd / 16)`), mirrored by the Vulkan `kv_put` at src/vulkan/shaders/common.glsl:128-170. The same holds for
  the q4 nibbles and scales (`hd / 2 + hd / 16`) and for q2.
- **File contents**: the slot file (`save_slot` → `write_states`, src/gpu_model.rs:3198, 3042) is the raw bytes of
  every attention layer's K and V rows up to the saved position (`kv_bufs`), plus each layer's saved DeltaNet conv
  and recurrent state, the QSA and PLE state, and the MTP head's saved row when loaded (`slot()`,
  src/gpu_model.rs:2875).
- **Header**: a `STRATAPC` header, version 1, and a fingerprint of the model shape plus each KV buffer's bytes per
  row (`prompt_cache_fingerprint`, src/gpu_model.rs:3013). The backend is not part of the fingerprint.

Caveats:
- The fingerprint does not name the KV mode, only row sizes, and q4 and turbo4 rows are the same size
  (`kv_mode_words`: modes 2, 4 and 6 share `n * 9 / 32`). A q4 file would load into a turbo4 cache as garbage
  instead of being refused.
- The format changed without a version bump: Ed's Linux build (`5f90abb`) writes no per-part `ple_prev` pair,
  upstream `ca1ec6f` does, and both say version 1. Files from different commits can be misread rather than
  refused.

HIP runs k8v4 with `STRATA_KV_HOST=all`:
- The KV goes to pinned, device-mapped host memory (src/hip/mod.rs:1210; src/gpu_model.rs:5763).
- The CPU attention path only takes uniform modes 0–2 (src/cuda/mod.rs:1864), so mixed k8v4, like turbo3, runs
  the GPU attention kernels on the host-mapped cache.

### Linux: host KV on HIP, and Vulkan with `host_buf`

Same server settings as the three-column table (131k × 4, `STRATA_KV_HOST=all`, greedy, 128 tokens).

| Linux RX 9070 XT | Experts on GPU | Prefill 2.3k / 9.3k | Decode after 2.3k / 9.3k |
|---|---:|---:|---:|
| HIP, turbo3 (live script, own build) | 7773 | 1235–1564 / 1689 tok/s | 90.6 / 92.9 tok/s |
| HIP, k8v4 (live script + `--k q8 --v q4`, own build) | 7720 | 1616 / 2026 tok/s | 89.2 / 90.1 tok/s |
| Vulkan, k8v4 (own build, no `host_buf`) | 5000 | 784 / 1135 tok/s | 74.3 / 84.7 tok/s |
| Vulkan, k8v4 (this branch with `host_buf`) | 7898 | 1486 / 1997 tok/s | 87.9 / 82.3 tok/s |

HIP with k8v4 in host RAM costs 53 experts and no measurable speed against turbo3. Vulkan's deficit was the
missing `host_buf`: each `--parallel` slot's saved state sat in VRAM. The last row also runs newer upstream code
than the box's build, so not all of its gain is `host_buf`.

### Slot handoff, Linux HIP → Mac MoltenVK

Both machines ran this branch with k8v4, 131k × 4, `--mtp 0`.
- **Linux side**: one greedy request on HIP with host KV (9323-token prompt, 100 tokens), then `POST
  /slots/3?action=save`: 9318 tokens, 223.7 MB, written in 130 ms.
- **Transfer**: the file went to the Mac over the Wi-Fi link in 173 s (1.3 MB/s), sha256 unchanged.
- **Mac side**: a fresh server ran `POST /slots/0?action=restore`, then the same request.

| | Prompt work | Decode | Text matches Linux for |
|---|---|---:|---|
| Linux HIP | 9323 tokens prefilled in 4.8 s | 88.6 tok/s | — |
| Mac, fresh prefill | 9323 tokens in 27.2 s | 25.5 tok/s | 76 characters |
| Mac, restored from the Linux slot | 9318 restored in 69 ms, then 5 prefilled in 0.14 s | 25.5 tok/s | 82 characters |

- **It works across backends**: no header or fingerprint refusal, and the DeltaNet conv and recurrent states come
  across. The restored continuation is coherent and starts like the Linux one; a broken recurrent state would not
  be.
- **It removes the Mac's prefill** for the handed-off part: 27 s becomes 0.2 s.
- **Divergence**: the first divergence is a near-tie in word choice ("(chat, serve, bench" on Linux, "(chat,
  generate, serve, bench" on the Mac). The restored state is Linux's prefill, but every token after it runs the
  Mac's kernels, so the Mac's continuation is coherent and close but not Linux's token for token. That matches
  "exact KV handoff, not bit-identical continuation".

## Phase 4 (same day): the Linux box on this branch, the f16 GEMM, and MTP on copy-heavy output

### The Linux box now runs this branch with k8v4

- **Ed's patches**: the box's old build (`5f90abb`) was upstream from 159 commits earlier plus four cache commits
  of Ed's own, none of them upstream:
  - diagnostics naming the parked states a request passed over;
  - taking the first rows of a parked state that a shorter prompt repeats;
  - refusing to clip a state that carries recurrent state;
  - an import fix.

  Only the diagnostics commit is kept on this branch. A review found that the partial-reuse commit installs the
  parked state's DeltaNet conv/recurrent state, MTP hidden state and PLE/QSA rings whole while labelling them as
  the state at a shorter position, which would continue from the wrong state on a hybrid model. The "refuse to
  clip" commit (and its import fix) switched that path off again for every model with recurrent state, so the
  three together behaved exactly like upstream on Ed's models. All three were dropped (13 Dec), leaving upstream's
  full-match-only reuse. Partial-prefix reuse on a hybrid needs recurrent-state snapshots at the reuse points.
- **Tests**:
  - Linux: 348 of 350 lib tests pass. The other two passed once the GPU was free; they had failed only because
    the live server held the VRAM.
  - Mac: 337 of 342 pass. The 5 failures are macOS environment issues (the `/private` tmp symlink, sandbox and git
    mounts, one CPU projection test).
- **Build and binaries**: built in place in `~/src/RustingStrata` (branch `macos-moltenvk-spike`; Ed's
  `clip-parked-prefix` branch and its stash are untouched). The old binary is kept as
  `~/.local/share/rusting_strata/bin/rustingstrata.5f90abb`.
- **Script**: `run-rustingstrata.sh` changes `--kv turbo3` to `--k q8 --v q4`, with a dated note in its header
  (backup: `run-rustingstrata.sh.bak-20261213`, byte-identical to the old one). `STRATA_KV_HOST=all`, 131k × 4 and
  everything else are unchanged.
- **Warm-start cache**: the turbo3 file (`~/.cache/rustingstrata/prompt-cache`, 1.1 GB) was moved aside to
  `prompt-cache.turbo3-5f90abb`. The new server builds a fresh one.
- **After the restart**: 7680 of 10240 experts on the GPU. The first requests decode slowly while the expert cache
  warms (72, then 83, then 90 tok/s after 2.3k tokens). The third run gave prefill 1473 / 1846 tok/s and decode
  90.0 / 78.1 tok/s (2.3k / 9.3k), with coherent output.

Rollback, two commands:

```sh
cd ~/Projects/Home/rustingstrata && cp -p run-rustingstrata.sh.bak-20261213 run-rustingstrata.sh && mv ~/.cache/rustingstrata/prompt-cache ~/.cache/rustingstrata/prompt-cache.k8v4 && mv ~/.cache/rustingstrata/prompt-cache.turbo3-5f90abb ~/.cache/rustingstrata/prompt-cache
# then Ctrl-C the server in tmux pane 0:0.2 and start the old binary there:
STRATA_BIN=~/.local/share/rusting_strata/bin/rustingstrata.5f90abb ./run-rustingstrata.sh
```

### f16 prefill GEMM on Apple: capped by MoltenVK

A throwaway profiler (submit and wait after every dispatch, graphs off) split one 2048-token prefill chunk as
follows:

| Kernel | Share of time | Calls |
|---|---:|---:|
| `gemm_f_dp` (the float GEMM) | 61% | 602 |
| `norm_gate` (with the batched DeltaNet work queued before it) | 17% | 42 |
| `attn_prefill_tile` | 10% | 10 |
| everything else | ~12% | |

Without cooperative matrices, `gemm_f_dp` has each invocation unpack f16 pairs from shared memory and FMA them in
f32. That is 12 shared-memory reads and 12 unpacks for every 64 FMAs.
- **Tried**: skipping subgroups whose 32 positions lie past a part-full expert tile (as the cooperative path
  already does). Output was byte-identical and the speed unchanged (434 / 418 vs 437 / 427 tok/s at 2k / 8k), so
  the wasted FMAs were not the cost, and the change was not kept.
- **f16 maths**: f16 FMAs run at the f32 rate on the M2, so f16 arithmetic would mainly save the unpacks.
- **What would help**: Apple's matrix hardware path (`simdgroup_matrix`, 8×8 tiles per simdgroup), which MoltenVK
  does not expose through SPIR-V: no `VK_KHR_cooperative_matrix`. A real prefill gain needs a native Metal kernel
  or MoltenVK support for cooperative matrices, not more tuning of this one.

### MTP on copy-heavy output

`generate`, k8v4, 1 slot, greedy, 400 tokens. The prompts give a 112-line Rust file to:
- rewrite with one rename;
- produce a unified diff that adds doc comments;
- echo back as a `write_file` tool call in JSON.

The diff and JSON prompts end with the start of the expected answer, because `generate` otherwise stopped at
once.

| Prompt | `--mtp 0` | `--mtp 1` | `--mtp 2` | `--mtp 3` | `--mtp 4` |
|---|---:|---:|---:|---:|---:|
| Rewrite with one change | 26.2 tok/s | 31.2 (99% accepted) | **31.3** (81%) | 26.4 (62%) | 21.2 (48%) |
| Unified diff | 26.1 | **30.9** (98%) | 30.5 (78%) | 24.8 (56%) | 19.9 (43%) |
| Tool-call JSON echoing the file | 25.7 | 31.0 (99.5%) | **31.8** (85%) | 27.2 (65%) | 21.7 (50%) |

Greedy output is identical at every depth.
- Even when the first draft is accepted 99% of the time, the head's second draft is accepted only 70–85% of the
  time and the third about 50%. The head runs once per drafted token and errors compound, so `--mtp 2` only ties
  `--mtp 1`, even on copy-heavy text.
- With the prose results above (`--mtp 2` −13% against `--mtp 1`), `--mtp 2` is not harmful on agentic, copy-heavy
  output, but it is no better, and it is worse on prose.
- **Recommendation for the Mac**: `--mtp 1`.

**Adaptive depth.** Strata already adapts (`STRATA_MTP_ADAPT`, on by default; `adaptive_draft_len`,
src/gpu_model.rs:619). But it only backs off: with the model fully on the GPU it drops to depth 1 once acceptance
has collapsed (at most 2 hits in the last 12 steps and none in the last 6), and it never drafts deeper than
`--mtp`. A graded rule (depth N when the last 12 steps all hit, 2 when most did, else 1) is about ten lines in that
function plus a test. The numbers above say it would gain little with this head on this GPU, because depth 2 does
not beat depth 1 even at full acceptance.

## Apple decode kernels (branch `vk-apple-decode`), step 1: mat-vec

The M2 decode profile (docs/metal-backend-feasibility.md on branch `metal-backend-feasibility`, section 9) put a
35.5 ms token at 22.5 ms of GPU mat-vec (Q8_0 10.2, MoE experts 7.5, Q6_K output 3.8, F32/BF16 1.0), 11.9 ms of small
latency-bound kernels and ~1 ms of host. This branch rewrites the hot kernels in the existing GLSL, chosen at run
time for Apple GPUs (Vulkan vendor 0x106b). `STRATA_VK_APPLE=0` forces the original kernels, `=1` forces the Apple
ones on any device; other Vulkan devices are unchanged.

What changed so far:

- **`gemv_g`** (new): llama.cpp ggml-metal's GEMV work mapping in GLSL for Q8_0, Q6_K and Q4_K with f32 x. Q8_0 splits
  each row of 1024+ columns over 4 subgroups and sums them through shared memory, so short, wide matrices
  (hc `down_inject`, 260 × 8192) fill the GPU; narrow rows (hc `up`, 256 columns) take 8 rows a workgroup instead.
  `STRATA_VK_GEMV_G=0` keeps `gemv_q`, or `=Q6_K,Q4_K` limits it to those types; `STRATA_VK_G_KS=1|4` forces the
  Q8_0 split.
- **`swiglu_q`** also writes its f32 output on Apple GPUs (it only wrote the int8 copy, which `gemv_g` does not read).
  No numeric change.
- **`gemv_q` with several rows a subgroup** (`STRATA_VK_GEMV_ROWS=2|4|8`): bit-identical to one row (same per-lane
  values and summing order, hashes match), but 11% slower in a real decode on the M2, so it stays opt-in.
- **Profiling hooks**: `STRATA_VK_COUNT=1` prints dispatches per kernel label at each waited submit (use with
  `STRATA_NO_GRAPH=1` for per-token counts); `STRATA_VK_SKIP=label,..` records no dispatch for those kernels (timing
  only, the text goes wrong); `STRATA_VK_DUP=label,..` records them twice. `examples/vk_decode_bench.rs` times this
  model's decode mat-vec shapes with a CPU check and an output hash.

Measured on the M2 Max (`generate`, k8v4, 1 slot, greedy, 200 tokens; ± ~1 tok/s run to run):

| | Original kernels (`STRATA_VK_APPLE=0`) | This branch |
|---|---:|---:|
| Decode, 17-token prompt, `--mtp 0` | 27.8 tok/s | 32.3–33.4 tok/s (+17–20%) |
| Decode, 3.5k-token prompt, `--mtp 0` | 25.3 tok/s | 30.4 tok/s (+20%) |
| Decode, `--mtp 1` (80% of drafts accepted) | 29.3 tok/s | 38.3 tok/s (+31%) |
| Prefill, 3.5k tokens | 432–434 tok/s | 433–435 tok/s (unchanged) |

Per class (skip A/B): the Q6_K output went from 3.8 to 2.9 ms (316 GB/s in isolation against 110). Q8_0 is about 10.9
ms either way: in isolation `gemv_g` reaches 200–250 GB/s on this model's 25 MB matrices against 150–200 for
`gemv_q`, but most of the 392 Q8_0 dispatches a token are small (1–2 MB), where both are latency-bound. The MoE
expert kernels (7.5 ms) are not rewritten yet.

Correctness: greedy output stays coherent (short prompts, a 3.5k-token summary, `--mtp 1`, and the server), but it is
not byte-identical to the original kernels. `gemv_g` sums f32 x, not int8 x, and in another order, so it cannot keep
the cross-backend bitwise contract. That is why it is Apple-only. The kernels match a CPU reference to a relative
error of 2–4e-7, against 1e-2 for the int8-x `gemv_q`.

## Prefill profile and the QSA tile skip (branch `prefill-perf`, 16 Dec)

The question: where does a long prefill go on the M2 Max, and what can be done without a native Metal backend. The setup
was the live server's: `5f8600f`, k8v4, `--chunk 2048`, `STRATA_VK_ATTN_BUDGET=8388608`. The runs used `bench --pp ...
--tg 4 --reps 1` over a real text file (docs and sources), one process, nothing else on the GPU.

### Where the time goes

| Prompt | Prefill, baseline | Time to first token | Prefill with attention skipped (`STRATA_VK_SKIP=attn_prefill_tile`) |
|---:|---:|---:|---:|
| 4k | 368 tok/s | 11 s | 441 tok/s |
| 16k | 318 tok/s | 52 s | |
| 32k | 252 tok/s | 130 s | 465 tok/s |
| 64k | 172 tok/s | 380 s | (~465) |

- **Everything except attention** runs at a flat ~450-465 tok/s whatever the depth: GEMMs (`gemm_f_dp`, 61% of a
  short chunk per the earlier profile), DeltaNet, MoE routing. That is the ceiling for any attention fix.
- **Prefill attention** (`attn_prefill_tile`, 10 of the 40 layers) is 46% of a 32k prefill and ~63% of a 64k one.
- **Host and sync are negligible**: `sample` of a 64k prefill has the main thread 99.9% in `vkWaitForFences`. The MoE
  router's readback (one wait per layer per chunk) is ~1,300 waits for 64k, about a second in total.
- **Why attention is expensive here**: Qwen4-35B-A3B has QSA. Past ~2k tokens each query sees only its `idx_top_k`
  2048 selected cells, as a block mask (1 bit per 4 keys). `attn_prefill_tile` honoured the mask per key, but it still
  loaded and dequantised every K/V tile of the whole prefix into shared memory and checked every key's bit. At depth
  that is almost all of its work, and it grows with depth squared.

### The fix: skip tiles nobody sees (`attn_prefill_tile.comp`)

Before loading a tile, the workgroup ORs the mask words of its `bq` queries. When none of the tile's blocks is set,
it skips the tile whole: no load, no barrier. Each task would have skipped each of those keys anyway, so the arithmetic
is unchanged. The greedy 30k-token generation is **byte-identical** to the old kernel's.

| Prompt | Baseline | Tile skip | Gain | Time to first token |
|---:|---:|---:|---:|---|
| 4k | 368 tok/s | 394 tok/s | +7% | 11.1 s → 10.4 s |
| 16k | 318 tok/s | 332 tok/s | +4% | 51.5 s → 49.3 s |
| 32k | 252 tok/s | 296 tok/s | +17% | 130 s → 111 s |
| 64k | 172 tok/s | 259 tok/s | +50% | 380 s → 253 s |
| 30k `generate` (real prompt) | 259 tok/s | 297 tok/s | +15% | |

The gain grows with depth as the mask gets sparser. The rest of the 64k gap to ~460 tok/s is the tiles some query of
the workgroup does see, plus the per-key bit checks inside them.

Other devices that take the tiled path (no cooperative matrices) get the same skip, and their numbers do not change
either. Devices with cooperative matrices use other kernels and are not affected.

### Tried: `attn_prefill_tile2` (opt-in experiment, `STRATA_VK_TILE2=1`)

This is the same tiling with a different inner loop. A subgroup takes several keys per step, and a reduce-scatter
leaves lane L with key L's score: about 1 shuffle per key instead of a 5-shuffle `subgroupAdd`, and one exp per key
instead of two on every lane. P·V broadcasts each probability with one shuffle, and K/V load as `uvec2` (4 × f16).

| Keys per step (`GK`) | 16k prefill | 30k `generate` | Output |
|---|---:|---:|---|
| old kernel | 318 tok/s | 259 tok/s | reference |
| 32 | 291 (284 with group skip) | 284 | coherent |
| 16 | 356 | 345 | **garbage** ("## Assistant:" repeated) |
| 8 | 379 | 335 | **garbage** |
| 4 | 287 | | |

GK = 32 spills registers: 32 partial scores per lane at 1024 threads. GK = 8 / 16 are fast but break real prompts,
and the cause is not found:
- `tests/vulkan_tile2.rs` matches `attn_prefill_tile` and decode attention to ~1e-6 (rel L2). It covers f16 / q8 /
  q4 / k8v4, head dims 128 and 256, 2048-query chunks at depth 6000 with budget slicing, 300 queries at depth 40000,
  and QSA masks.
- In the model, a debug mode that ran both kernels on every call's real inputs found ≤ 1.1e-6 everywhere (150 calls,
  no non-finite values, no out-of-bounds writes in a 4 MB guard band either side).
- Yet any run whose `out` takes tile2's values garbles. That includes tile2 into a scratch buffer then copied into
  `out`, and full GPU syncs around the attention. With the old kernel's values in `out` and tile2 into the scratch,
  the output is correct.

With the tile skip in both kernels, tile2 at GK = 32 is slower than the old kernel (281 vs 296 tok/s at 32k), so it
stays off. It is kept as an experiment because the GK = 8 inner loop halved attention time at 16k before the skip.
Finding the GK = 8 problem is the next attention lever.

`STRATA_VK_SPV_DIR=<dir>` loads `<dir>/<kernel>.spv` instead of the built-in module, so a shader variant can be tried
without a rebuild.

### Not changed, worth trying

- **`--chunk 4096`**, measured with the tile skip: 4k 394 → 439 tok/s, 32k 296 → 321 tok/s (+8-11%). The expert GEMM
  tiles hold 128 positions, and at chunk 2048 an expert averages ~64, so its weights are decoded for half-empty tiles.
  The live server's 2048 is presumably for interleaving `--parallel` slots, and a bigger chunk doubles the prefill
  scratch (611 MB at 2048), so this is a trade-off for Ed. 64k at 4096 was not measured.
- **The attention budget**: with the skip, a slice at depth does much less work, so `STRATA_VK_ATTN_BUDGET=8388608`
  (chosen when a cold prefill lost the Metal device at ~33k with the full sweep) now leaves more headroom than it did.
  Raising it was not tried, since a device loss is the failure mode.
- **The GEMM**: once attention is fixed, ~450-465 tok/s is the ceiling. The earlier note still stands: `gemm_f_dp`
  runs at ~35% of FMA peak. A register-blocked SIMT tile (8×8 outputs per thread, vec4 shared loads) is the non-Metal
  route, but it was not attempted here. (Done in round 2, below: another layout, not bigger blocks.)

## Round 2 (16 Dec): tile2 is not broken, and a faster f16 GEMM

Same setup as above, except `--chunk 4096` (the live server's setting since 3905bae) and every `bench` run starting
with a 1k warm-up prompt (the first prompt of a process pays for pipeline creation and paging the weights in).
`bench --pp 1024,4096,16384,32768,65536 --tg 4 --reps 1 --prompt-file <docs + README>`, one process at a time.

| Prompt | 3905bae | `gemm_f_dp2` (78705c8, default) | + `STRATA_VK_TILE2=1` (GK 8) | + tile2 GK 16 | tile2 GK 8 with `gemm_f_dp` |
|---:|---:|---:|---:|---:|---:|
| 4k | 444 tok/s | 494 (+11%) | **554 (+25%)** | 547 | 492 |
| 16k | 364 | 396 (+9%) | **496 (+36%)** | 462 | 444 |
| 32k | 320 | 345 (+8%) | **459 (+43%)** | 421 | 417 |
| 64k | 276 | 296 (+7%) | **413 (+50%)** | 373 | 379 |

Time to first token at 64k: 237 s (3905bae), 221 s (`gemm_f_dp2`), 159 s (both). The live server runs 8887870
(`gemm_f_dp2`, tile2 off) since 16 Dec 15:42.

### tile2: the "garbage" does not reproduce

`attn_prefill_tile2` at GK 8 and 16 was logged above as turning real prompts into garbage. With the committed
source it does not, in anything tried:
- `generate` (greedy) at 3.8k, 15k and 29k tokens, `--chunk` 1024, 2048 and 4096: coherent answers that agree with
  the old kernel's for the first several words, then word differently ("explains which backend to use" for "explains
  how to choose between Vulkan and HIP").
- `serve --parallel 4` (the live settings) with three concurrent 24-29k-token chats: all coherent; the first is
  word for word the old kernel's answer.
- GK 32 differs from the old kernel in the same way (it was the "coherent" control).

To tell rounding from a bug, `score` teacher-forced 256 tokens of real text after a 16,000-token prompt and compared
each run's argmax and top-5 log-probabilities with the old kernel's:

| Kernel | Argmax agreement | Mean \|Δ log p\| of the top token | Max |
|---|---:|---:|---:|
| `attn_prefill_tile` again | 256 / 256 | 0 | 0 |
| tile2 GK 8 | 249 / 256 | 0.018 | 0.22 |
| tile2 GK 16 | 253 / 256 | 0.018 | 0.19 |
| tile2 GK 32 | 252 / 256 | 0.018 | 0.26 |
| `attn_prefill_tile` with its 8-term score sum in reverse order | 247 / 256 | 0.021 | 0.38 |

The old kernel is deterministic, and reversing the order of 8 f32 additions in it moves the model as far as tile2
does. A 1e-6 change in attention output reaches the logits this strongly because expert routing is a hard top-8
choice: a near-tie flips and the token takes other experts. So tile2's drift is ordinary f32 reordering, and the
earlier garbage was probably an intermediate version of the shader (for instance one whose softmax sum counted
duplicate lanes when GK < 32) rather than the committed one. It cannot be proven now.

What this means for "byte-identical": no kernel that sums in another order can be, so tile2 will never pass that
test against `attn_prefill_tile`. It passes the next best one (as close to the old kernel as the old kernel is to a
trivially reordered copy of itself). GK 8 is now the default step (fastest; GK 16 is slower at every depth), but
tile2 stays opt-in, and turning it on in the live server is Ed's call: `export STRATA_VK_TILE2=1` in
`run-rustingstrata.sh`.

### GEMM: where the non-attention floor goes

`STRATA_VK_PROF` timestamps are useless here (MoltenVK stamps every dispatch in an encoder with the same time), so
each kernel class was costed by running it twice (`STRATA_VK_DUP`, outputs unchanged) in a 4k prefill:

| Kernel class (`gemm_f_dp`) | ms per token | MACs per token | Achieved |
|---|---:|---:|---:|
| all GEMMs | 1.36 (61% of 2.25) | 2.9 G | 4.3 TFLOP/s |
| Q8_0 (shared experts, attention / DeltaNet projections, hyper-connections) | 0.67 | 1.75 G | 5.2 TFLOP/s |
| IQ3_S experts | 0.33 | 0.40 G | 2.5 TFLOP/s |
| Q4_K experts | 0.20 | 0.41 G | 4.2 TFLOP/s |
| IQ4_XS experts | 0.15 | 0.27 G | 3.7 TFLOP/s |
| BF16 | ~0 | 0.04 G | |
| attention (4k) | 0.40 | | |
| DeltaNet | 0.31 | | |

The M2 Max's FP32 peak is about 13.6 TFLOP/s (38 cores × 128 lanes × 2 × 1.4 GHz). A dense Q8_0 2048 × 2048 GEMM
at 4096 positions (`tests/vulkan_gemm2.rs`, `--ignored`) runs at 5.6 TFLOP/s whatever the weight type, so the cost
is the inner loop (shared-memory reads, unpacks, FMAs), not the dequantization. The expert GEMMs do worse because
their tiles are part full and IQ3_S decodes slowly.

`gemm_f_dp2` keeps every output's arithmetic and changes only the layout: an invocation owns 4 consecutive
positions × 8 consecutive weight rows, and the shared tiles are k-pair major, so it reads two runs of adjacent words
instead of 12 scattered ones. Outputs are equal bit for bit (test), and the 29k-token greedy generation is
byte-identical to 3905bae's. 5.6 → 6.2 TFLOP/s on the dense test, +7-11% on prefill.

Tried and dropped (TFLOP/s on the same test):

| Variant | Q8_0 2048² | Why |
|---|---:|---|
| `gemm_f_dp` | 5.6 | baseline |
| 128 × 128 tile, 8 × 8 outputs an invocation | 3.9 | registers: occupancy collapses |
| 8 positions × 4 rows, tiles declared `uvec4` | 3.7 | MoltenVK's component writes / vector reads of shared `uvec4` are slow |
| same, scalar `uint` tiles | 6.0 | |
| **4 positions × 8 rows, scalar tiles (`gemm_f_dp2`)** | **6.2** | |
| same, k loop unrolled | 6.0 | |
| f32 shared tiles (no unpacks), K steps of 32 | 4.1 | shared bandwidth doubles |
| `gemm_f_dp2` with K steps of 32 (13 KB of tiles, room for two workgroups a core) | 6.2 | no gain: shared memory is not what limits occupancy |

### GEMM headroom

- **SIMT through MoltenVK**: ~45% of peak now. A well-blocked SIMT GEMM on Apple GPUs gets 70-80%, but every
  variant with more registers per invocation lost occupancy here, and halving the shared tiles gained nothing.
  Perhaps another 1.2-1.3× on the GEMMs with more work (double-buffered tiles, f16 products where the numerics
  allow, which would end bit-identity), worth ~+10% on prefill. Not attempted.
- **The real lever is the matrix hardware** (`simdgroup_matrix`), which MoltenVK does not expose (no
  `VK_KHR_cooperative_matrix` in 1.4.2). Ed's MLX build of the same model (`qwen4-35b-a3b-oq4e-mtp`, 4-bit, Metal)
  is the in-house reference. Through `omlx serve` (4-bit MLX weights, so not the same quant; first request
  excluded as warm-up) it prefills 868 tok/s at 4k and 818 at 15k: 1.76× / 2.1× this backend with `gemm_f_dp2`,
  1.6× with tile2 as well. That gap is roughly what the matrix hardware is worth here; closing it needs a native
  Metal GEMM or MoltenVK support for cooperative matrices.
- **Expert tiles**: IQ3_S experts run at half the dense rate. Larger chunks fill the tiles better (`--chunk 4096`
  already does), and a cheaper IQ3_S decode path (grid lookups once per tile, not per value) would help them.

## Decode round (branch `decode-perf`, 16 Dec)

Goal: faster single-stream decode for the Mac's background compaction summaries (10-12k generated tokens after a
long prompt), without changing greedy output. Baseline is the live build 8887870 (`STRATA_VK_TILE2=1`, k8v4,
`--parallel 1 --mtp 1`).

### Benchmark

`generate`, a 24,642-token prompt (corpus text plus "write a detailed summary", Qwen chat template), 2000 greedy
tokens, `--ctx 32768 --chunk 4096`. Each run waited for the GPU to be idle (the live server shares it) and was
checked for live-server activity during the run. The output of every row below is byte-identical to the baseline's
(2000 tokens; `--mtp 1` output equals `--mtp 0` output).

| Build | `--mtp 0` | `--mtp 1` (accepted) |
|---|---:|---:|
| 8887870 (live) | 29.7, 30.6 tok/s | 35.9, 35.9 tok/s (91.2%) |
| `decode-perf` 29a3cb3 (dispatch fusions) | 32.1 tok/s | 37.5 tok/s |
| `decode-perf` 81b9fcb (+ swiglu_q2, moe_route, qsa_select) | 33.1, 34.5 tok/s (+11-13%) | 37.9 tok/s (+6%) |

Two runs where two are given (the second pair back to back). One more 81b9fcb `--mtp 1` run gave 31.8 tok/s with its
prefill also a quarter slow (300 against 405-470 tok/s): something else was on the GPU, and the rerun is the row.
A 10k-token summary goes from about 4.6 min to 4.4 min with `--mtp 1` (4.8-5.0 min with `--mtp 0`). MTP still wins,
by less than before (+10% over `--mtp 0`, from +17-21%), because a verify of two costs 1.5 tokens.

For reference, Ed's MLX build of the same model (4-bit, MTP, omlx) decoded at 59-70 tok/s on this Mac in its logs.

### Where a token goes

Skip A/B (`STRATA_VK_SKIP`, the decode-profile method of section 9 of metal-backend-feasibility.md) on the fused build,
3k-token prompt, median over 120 tokens. A token of one is a `--mtp 0` step; a verify of two is the `--mtp 1` verify
(`STRATA_MTP_ADAPT=0`, so every step drafts one).

| Class | 1 token | verify of 2 |
|---|---:|---:|
| whole step | 29.4 ms | 44.9 ms |
| `gemv_g` Q8_0 (362 dispatches) | 8.3 | 10.6 |
| MoE experts (`moe_gemv_q` gate/up, down) | 7.3 | 15.9 |
| attention + QSA (10 layers) | 3.5 | 6.9 |
| Q6_K output | 2.1 | |
| DeltaNet | 1.2 | 2.3 |
| `moe_route` (40 single-workgroup dispatches) | 1.0 | |
| rms_norm, hc_mix, hc_write, swiglu_q (≈400 dispatches) | 1.1 | 3.4 |
| everything skipped (host + MoltenVK floor) | 0.44 | 0.45 |

- The host is not the problem: `step_prof` puts 99.7% of a step in the GPU wait, and a step with every dispatch
  skipped takes 0.44 ms.
- After the fusions the small kernels cost little (≈2-5 µs each). The time is in a few kernel classes.
- **MTP**: a verify of two tokens costs 1.53× a token, not ~1.1×, and the draft head adds 5-8 ms a step (one MoE
  layer plus the vocabulary head, a submit of its own). Of the verify's extra 15 ms, 8.6 is the experts (two tokens
  pick up to 16 experts, and `moe_gemv_q`'s dedup path, `MAX_NM` 4, runs one row a subgroup), 3.4 attention, 2.3
  the small kernels and 2.3 Q8_0.
- Decode attention is latency-bound: at 2048+ positions it is 64 workgroups (2 KV heads × 32 splits, 8 query heads a
  workgroup) for ~2k QSA cells, ~300 µs a layer. The one-head kernel (`STRATA_ATT_GQA_MIN` above the context) is slower.

### What changed (all the same arithmetic, on by default on Apple, `STRATA_VK_HC_FUSE=0` turns the fusions off)

1538 → 1005 dispatches a decode token:
- `rms_norm_streams`: the 4 hyper-connection stream norms in one dispatch (gamma by row, push constant `wm`).
- `gemvq2_silu_n`: `hc_silu` as the epilogue of the hc down/inject `gemv_g`, for any token count.
- `hc_mix_q`: `hc_mix` quantizes its 256 values in the same workgroup (quant_xq's `quant_x` call).
- Two float matrices of a `gemvq2` in one `gemv_f` dispatch (router + shared gate, QSA projections).
- `batch_overlaps()` is false on Apple: MoltenVK's serial encoders never overlapped a batch, so the HIP pairings apply
  (qkv + gate in one `gemv_g`; both SwiGLUs in one `swiglu_q` dispatch via the new Vulkan `swiglu_q2`).
Two serial loops removed:
- `moe_route`: the top-k over 256 experts with the whole workgroup (exact ranks, the softmax sum in topk's order).
- `qsa_select`: the radix-select bin found by a workgroup scan instead of one invocation walking 255 bins.

### Tried and dropped

- `hc_write` fused into the stream norms (one dispatch fewer per hc read): output changes from the first token, with
  explicit fma, forced non-contraction and a per-element factor alike. Not understood; not kept.
- An IQ3_S fast path in `qw_sb` (one coalesced word load a lane plus shuffles, as Q3_K / IQ3_XXS have): identical
  output but 0.8 ms a token slower; the shuffles cost more than the byte loads saved.
- The one-head decode attention at every position (`STRATA_ATT_GQA_MIN=100000000`): 1 ms a token slower.

### Cutover

Not done. The state files carry the build (`state_file::Header::build`), and both servers (Mac and Linux, both
8887870 today) refuse states from another commit unless `STRATA_STATE_ANY_BUILD=1`. Cutting the Mac over alone would
break the Linux ↔ Mac slot handoffs the compactor depends on. Either run the same `decode-perf` commit on the Linux
box (its HIP path is unchanged by this branch: the Vulkan changes and one default-false trait method), or set
`STRATA_STATE_ANY_BUILD=1` on both (the state layout is unchanged).

### Next levers

1. **MoE experts** (7.3 ms a token, 15.9 ms a verify of two): ggml-style mat-vec for IQ3_S / IQ4_XS / Q4_K with f32 x,
   as `gemv_g` did for the dense types. Not bit-identical (f32 x, other sum order), so opt-in with a drift report. The
   verify of two is where MTP's gain goes; a two-token path that reads each expert once and keeps both tokens'
   sums in registers would help even within the int8 kernels.
2. **Decode attention** (3.5 / 6.9 ms): more parallelism for ~2k QSA cells (more splits, or a split per cell block)
   changes the merge order, so opt-in.
3. **Q8_0 dense** (8.3 ms, ≈225 GB/s): most of the 362 dispatches are 1-2 MB matrices, latency-bound.

## Expert kernels round (branch `expert-kernels`, 17 Dec)

`STRATA_VK_MOE_G=1` (Apple, off by default): the decode expert GEMVs of IQ3_S / IQ4_XS / Q4_K as `moe_gemv_g`, gemv_g's
approach (f32 x, ggml-metal's mapping), and one token's down experts plus their combine as one dispatch (`moe_down_g`,
the same result as `moe_gemv_g` + `moe_combine`). Against the CPU in f32 the new kernels are within 1e-6 (rel L2); the
int8-x `moe_gemv_q` is at 3.5e-3, so the drift below is mostly the old kernel's rounding of x.

Decode, 24,642-token prompt, 2000 greedy tokens, M2 Max, paired runs (tok/s):

| | 38afa93 | 0b09914 + `STRATA_VK_MOE_G=1` |
|---|---:|---:|
| `--mtp 0` | 33.1, 33.9 | 38.3, 37.3 (+13%) |
| `--mtp 1` | 37.1, 37.4 (91.2%) | 46.5, 47.5 (91.8%, +26%) |

Step medians at 3k (dup A/B): a token 29.2 -> 25.8 ms, a verify of two 45.8 -> 34.8 ms; the experts 6.6 -> ~2.6 ms a token.
Greedy `--mtp 1` output equals `--mtp 0` output (each slot reads its own expert in a verify; sharing an expert's slots
in one workgroup, `STRATA_VK_MOE_G_DEDUP=1`, was slower: 39.6 ms).

Drift, teacher-forced 256 tokens after a 16k prompt, against 38afa93:

| | top-1 agree | mean / max top-1 \|dlogp\| | top-5 KL |
|---|---:|---:|---:|
| 38afa93 again | 256/256 | 0 / 0 | 0 |
| 38afa93, super-block sums reversed (control) | 252/256 | 0.011 / 0.108 | 0.041 |
| `STRATA_VK_MOE_G=1` (twice, identical) | 249/256 | 0.013 / 0.206 | 0.054 |

`STRATA_VK_ATT_SPLITS=64 / 128` (decode attention over more workgroups, 9fd6a58): no gain at 25k (`--mtp 0` 35.8 / 36.7,
`--mtp 1` 46.1 / 46.2 tok/s), so it stays off. Live (17 Dec, Ed): both boxes on 9fd6a58, the Mac with `STRATA_VK_MOE_G=1`.
Next: Q8_0 dense GEMVs (~6 ms a token, 362 dispatches) and decode attention (~3 ms at 3k).

## Mac perf round (branch `rdna4-perf-mac`, 21 Dec): the deltanet spv regression + the verify down fusion

Phase 1B/2B of the rdna4-perf roadmap on the rebased base, M2 Max, the live env flags
(`STRATA_VK_TILE2=1 STRATA_VK_MOE_G=1 STRATA_VK_GEMM_MMA=1 STRATA_VK_GEMV_MSL=1 STRATA_VK_ATTN_BUDGET=8388608`).
Bench: `bench --ctx 131072 --k q8 --v q4 --chunk 4096 --cache-ram 8192 --mtp 0/1 --pp 512,2048,8192 --tg 64 --reps 2`;
paired A/Bs interleaved (base / new / base / new / …) so drift and thermals cancel.

### Phase 2B: the ~10% prefill regression was one kernel — `deltanet` (fixed, +11.6%)

The rebased Mac prefill sat ~10% behind the old 5ca69863 binary (pp2048: 563 vs 629). `STRATA_PF_PROF=1` per-part
timing put all of it in the `delta` part (the 30 deltanet layers), and a SKIP A/B put all of that in the scan kernel:

| pp2048, µs (one 2048-token chunk, all 40 layers) | old 5ca69863 | rebased | rebased + fix |
|---|---:|---:|---:|
| `delta` part total | 1305 | 1684 | 1302 |
| — the scan kernel alone (`SKIP=deltanet` delta) | 629 | 1007 | 626 |
| everything else (pre/attn_proj/attn/post/moe/…) | 2053 | 2103 | 2102 |

9f7d1327 (Intel Arc) generalised `deltanet.comp` with `NC`/`SGS` specialization constants — Intel needs NC=2/SGS=16 to
avoid a SIMD32 register spill — but MoltenVK does not fold specialization constants: the MSL keeps them as runtime
values and the per-lane chunk loop stops unrolling at compile time. Same semantics at the defaults (NC=4/SGS=32),
60% slower codegen (+378 µs on a 2048-token prefill). Verified with `STRATA_VK_SPV_DIR`: the 5ca69863 `deltanet.spv`
in the new binary restores the 629 µs scan exactly.

Fix: two modules. `deltanet` — the defaults' module — goes back to the hardcoded source 5ca69863 shipped (recompiled
with the current glslc; byte-differs from the old spv only in id numbering), and `deltanet_gen` — the generalised
source, unchanged — serves every non-default `(nc, sgs)` (Intel Arc) through `delta_kernel`. Prefill, paired A/B
(pp2048, tg128, mtp 1, three pairs): 563.2 / 563.2 / 563.5 → 628.9 / 628.5 / 629.3 tok/s, **+11.6%**, at the old
binary's level (629–650); pp8192 545 → 606, pp512 353 → 443 (noisy both ways). The other prefill suspects were
cleared: `TILE2=0` −8%, `GEMM_MMA=0` −12% — both kernels are wins, and `rms_norm`/`gemm_mma`/tile2 sources are
unchanged or faster.

### Phase 1B: two-token expert dedup is a dead end on this model; the verify win was the down fusion

The 1.53× verify-of-2 figure predates `moe_gemv_g`. Current shape (`STRATA_MTP_PROF=1`, tg256, pp2048): draft
2.8 ms, verify-of-2 34.4 ms — **1.40×** the 24.5 ms single-token step — rollback 0. Why reading each expert once
for both tokens cannot be the headline win here:

- The two verified tokens pick top-8 of 256 experts each; at anything near uniform routing they share ~0.25 of the
  16 slots, so dedup saves only those reads — a few percent of the expert time.
- The NT=2 dedup path (`STRATA_VK_MOE_G_DEDUP=1`) doubles the per-lane `yl` registers; re-measured on the current
  build it is still clearly slower: mtp 1 decode 50.9 → 43.0 tok/s (tg64, pp2048).
- Block-major ordering (ef79301b) already gives a shared expert's slots consecutive row blocks, so the L1 reuse a
  fused kernel would add is largely there.
- The tuning space is exhausted: `STRATA_VK_MOE_G_R` per type (IQ3_S/IQ4_XS/Q4_K), `STRATA_VK_MOE_G_WG` and
  `STRATA_VK_GQ8` (the Q8_0 `gemv_q8m` shape) all sit at their defaults' local optimum (12 configs, mtp 0, tg32:
  every deviation ≤ −1.5%, most −10 to −20%).

What did land: `moe_down_g` — the fused down GEMV + per-token combine — was gated to `t == 1`, but the kernel already
takes the token from `grid.y` (`tk`: per-token slots, router weights and output row). Dropping the gate fuses the
verify step's down experts too: 40 `moe_combine` dispatches and the `ye` round-trip a layer disappear. The result is
the same arithmetic the kernel documents (`moe_gemv_g` + `moe_combine` order), and empirically so: greedy `--mtp 1
--temp 0` output is byte-identical to the pre-fix build at 160, 512 and ~3.5k prompt tokens (multi-chunk prefill).
Paired A/B (tg128, pp2048, mtp 1, three pairs): 52.0 / 51.9 / 52.1 → 52.6 / 52.6 / 52.8 tok/s, **+1.2%** — small,
consistent, every pair favouring the fix; mtp 0 decode unchanged (40.3 → 40.6, noise), as it must be: the fusion
only touches t ≥ 2.

### Greedy identity

Base (the pre-fix build of this branch) vs fixed, `generate --mtp 1 --temp 0`, live flags: byte-identical generated
text at 160 tokens (81.8% draft acceptance on a prose prompt), 512 tokens, and a ~3.5k-token prompt. The deltanet
restoration is the old source verbatim; the down fusion matches the documented `moe_gemv_g` + `moe_combine` order.
No state-layout change (format 2 untouched; the change is Vulkan-dispatch only).
