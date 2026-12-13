# Native Metal backend (`--backend metal`): feasibility

Spike, 2026-12-13, on an Apple M3 Max (30-core GPU, 36 GB). This is investigation, not an implementation. It builds on
[macos-moltenvk-results.md](macos-moltenvk-results.md) (M2 Max through MoltenVK), and the microbenchmark is in
[`spike/metal-bench/`](../spike/metal-bench/) with its output in
[`results-m3max.txt`](../spike/metal-bench/results-m3max.txt).

## Headline

A native Metal backend is feasible. It fits Strata's backend seam with no change to model code, and it can write KV
rows that are byte-identical to the HIP/CUDA format. On this M3 Max, ggml-style Metal kernels ran:

- **Q4_K mat-vec at 294 GB/s**, which is 98% of the 300 GB/s spec and **2.8× Strata's Vulkan `gemv`** (106 GB/s through
  MoltenVK).
- **Q4_K mat-mat at 8.4 TFLOP/s** (`simdgroup_matrix`), 1.5× Strata's `gemm_dense` through MoltenVK (5.4 TFLOP/s).

Estimated whole-model speed, with Metal kernels ported from Strata's GLSL plus ggml-metal GEMMs:

| | Today, M2 Max via MoltenVK | Metal estimate, M2 Max | Metal estimate, M3 Max (30c) |
|---|---:|---:|---:|
| Decode (`--mtp 0`) | 25–28 tok/s | 65–80 tok/s | 55–70 tok/s |
| Prefill | 350–440 tok/s | 800–1200 tok/s | 700–1000 tok/s |

**Follow-up result ([section 7](#7-the-cheaper-test-better-mat-vec-in-the-existing-vulkan-shaders-follow-up-same-day)).**

- **Activations are not the gap.** A float-activation version of Strata's Vulkan mat-vec wins nothing.
- **The work mapping is.** A GLSL port of ggml's Q4_K work mapping runs through MoltenVK at native Metal speed (2.5–2.8×
  today's kernel). Rewriting the mat-vec shaders would cost 1–2 weeks, but it only accounts for about 5 of the M2's
  36–39 ms a token: +15–25% decode.
- **The rest of the M2's token time is unexplained.** That leaves 23–26 ms, and the decode estimate above assumes a
  Metal backend removes most of it. Profile an M2 token before committing to Metal.
- **Upkeep**: [section 8](#8-what-maintaining-a-metal-backend-involves).

**Measured M2 decode profile ([section 9](#9-where-an-m2-decode-token-goes-measured-same-day)).**

- **The 35.5 ms M2 token is 97% GPU time**: 22.5 ms of mat-vec, plus 11.9 ms of about 1,150 small,
  latency-bound kernels (norms, elementwise, routing).
- **Host and MoltenVK add only about 1 ms.**
- **Most of the decode gain is available in GLSL.** Fixing the mat-vec layouts and fusing the small kernels gives
  about 54 tok/s.
- **A Metal host with hand-written hot kernels (SPIRV-Cross hybrid) reaches about 61 tok/s**, and full Metal about 66.
  That revises the Metal decode estimate below to about 60–66 on the M2.
- **Where B/C really pay off: prefill (2–3×), startup and memory.**

Effort: an MVP that decodes only would take about 3–4 weeks. Reaching parity (prefill, MoE, MTP, tests) would take
about 8–12 weeks for one person. The largest ongoing cost is maintenance: Strata would have a fourth set of kernels.

## The model, from the GGUF header (not the shard names)

I read both shards' headers at the pinned revision `d49b0dd682` with HTTP range requests (shard 1 sha256
`3ecae346…`, shard 2 `419b9385…`). "UD-Q3_K_XL" is a mix, and none of its tensors is actually Q3_K:

| Part | Type | Size |
|---|---|---:|
| Routed experts gate/up, 24 layers / 16 layers / layer 40 | IQ3_S / IQ4_XS / Q4_K | 5.3 / 4.3 / 0.3 GiB |
| Routed experts down (all 41 layers) | Q4_K | 5.8 GiB |
| DeltaNet `attn_qkv_gate`, `ssm_out`; attention q/k/v/o; hyper-connections; shared experts | Q8_0 (layer 40 Q4_K) | 1.7 GiB |
| `output.weight` | Q6_K | 0.39 GiB |
| `token_embd` | IQ4_NL | 0.27 GiB |
| Router `ffn_gate_inp` (F32), QSA indexer and PLE projections (BF16), norms | F32 / BF16 | 0.16 GiB |
| **Shard 2: `per_layer_token_embd` (the n-gram / "engram" PLE table), 160,003,584 × 128** | IQ4_NL | **10.7 GiB** |

Architecture `qwen4exp`: 41 layers (30 Gated DeltaNet and 11 full attention, one every 4th layer, with QSA sparse
attention on the compressed layers), hidden size 2048, 4 hyper-connection streams, 256 experts (8 used) of FFN size
512 plus one shared expert, one MTP layer, and the PLE n-gram embedding on layer 1.

So the kernels that matter are mat-vec and mat-mat for **IQ3_S, IQ4_XS, Q4_K, Q8_0, Q6_K and IQ4_NL**, plus BF16/F32
mat-vec.

### The disk-streamed part, and the resident working set

Ed's correction is right. Shard 2 (11.5 GB) is entirely the PLE n-gram table. Strata never uploads it: the CPU reads it
one row at a time from the mmap (`Model::ple`, src/model.rs:531). It applies `MADV_RANDOM` to it when the model does not
fit in RAM (`weights::random_access`), and it preloads it only with `STRATA_PRELOAD_PLE=1` (src/gguf.rs:953). Each token
reads 16 rows of 72 bytes, so only the pages that tokens hit come into the page cache, and those pages can be evicted.

- **Bytes read per decoded token**: about 2.3 GiB of dense weights (every Q8_0 matrix, the hyper-connections, the
  router, the shared experts and `output`), plus 0.48 GiB of routed experts (8 of 256 in each layer), plus the DeltaNet
  state (≈63 MB read and the same again written) and the KV. That is about **3.1 GB a token**.
- **Resident set for a GPU run**: shard 1, about 18 GiB of weights, plus the KV (65 MB per 8k tokens of k8v4; 4.2 GB
  for 4 × 131k), plus 1–2 GB of scratch, plus whichever PLE pages have been touched.

**Why I did not run the full model on this Mac.** It would fit a quiet 36 GB machine. This one is not quiet: at the
time, a 16 GB Virtualization VM was running, the compressor held 16.5 GiB of physical memory, and free memory was
about 70 MB (`vm_stat`). The MoltenVK backend copies the weights into its own allocations, so a run would take another
18 GiB of anonymous memory. That would push other sessions into swap. I did not download the model; only the 64 MB of
headers is in `~/models/rustingstrata/hdr/`. To get the M3 baseline when the VM is off, see
[Follow-ups](#follow-ups-to-run-later).

**What this means for Metal.** Unified memory changes how weights should be held:

- Today the Vulkan backend copies each weight into a device allocation (`htod` through staging). On a Mac the bytes
  then live twice: once in the page cache of the mmapped file (evictable, but loaded first) and once as the anonymous
  copy.
- Metal can wrap the mmapped GGUF directly: `newBufferWithBytesNoCopy` over page-aligned ranges, with
  `StorageModeShared`. This is what ggml-metal does by default (`ggml-metal-device.m`, the `is_shared` path). The weights
  then exist once, as file-backed pages. Startup needs no upload; the cost is a page fault on first touch.
- Residency replaces copying. A buffer has to be resident while the GPU uses it (`useResource`, or better an
  `MTLResidencySet`, macOS 15+). Resident memory counts against `recommendedMaxWorkingSetSize`, which is 28.1 GiB on this
  36 GB machine (≈75% of RAM; `iogpu.wired_limit_mb` raises it). The 18 GiB of weights fit. Unlike CUDA's managed
  memory, Metal has no GPU-side demand paging. A model larger than the working set therefore still needs Strata's CPU
  expert path (`cpu_moe` and the mailbox) for cold experts, or residency managed for each group of experts.
- The PLE table needs nothing from the GPU. It stays a CPU mmap exactly as today. `MADV_RANDOM` is the same value (1) on
  Darwin.
- Three host-side gaps exist on macOS today, whatever the backend:
  - `memory::total_ram` and `available_ram` return `None` (Linux and Windows only), so `fits_ram()` is always false.
    The page-cache policy therefore runs its "does not fit" branch even on a 64 GB Mac.
  - `madvise` 20/21 (`MADV_COLD`/`MADV_PAGEOUT`) are Linux numbers. On Darwin they fail with `EINVAL`, harmlessly.
  - Fix: `sysctl hw.memsize` plus `host_statistics64`. Either way the fix is worth doing.

## 1. Kernel inventory and the ggml-metal map

The Vulkan backend is 2,061 lines of Rust (`src/vulkan/mod.rs`) and 85 GLSL files (4,501 lines). The quant formats
are not one kernel per type: `deq.glsl` decodes every GGUF type, chosen by specialization constants (`wspec`: ggml type
id, super-block bytes, IQ table address). Metal function constants (`MTLFunctionConstantValues`) are the direct
equivalent, so one MSL `deq` header can do the same job.

The table lists the backend ops that `gpu_model` calls for qwen4exp (call counts from `src/gpu_model*.rs`) and the
Vulkan kernel behind each. The ggml-metal column refers to the current llama.cpp `ggml/src/ggml-metal/kernels/*.metal`
(MIT).

| Strata op → Vulkan kernel | Role in this model | ggml-metal equivalent | Port effort |
|---|---|---|---|
| `gemv`/`gemvq`/`gemvq2`/`gemv_rows_n` → `gemv_q` (q8 x, int8 dot), `gemv_f` (F32/BF16) | Decode: every dense matrix | `kernel_mul_mv_{q4_K,q6_K,q8_0,iq3_s,iq4_xs,iq4_nl,bf16,f32}_f32` (float x) | Low. See numerics below |
| `moe_gemv` → `moe_gemv_q`/`moe_gemv_f`; `moe_down_combine` | Decode: 8 experts gate/up, then down + combine | `kernel_mul_mv_id_*` (gate/up); down + combine is Strata-specific (mailbox slots, CPU experts) | Medium |
| `gemm_dense`/`gemm`/`gemm_grouped` → `gemm_f_dp` (f16, no coopmat), `gemmi*` (int8) | Prefill: dense and per-expert tile lists (`GEMM_BM` 128) | `kernel_mul_mm_*` / `kernel_mul_mm_id_*` (`simdgroup_matrix` 64×32 tiles; `map0` routing) | Medium: ggml's dequant + MMA core, Strata's tile lists |
| `dequant` | Some fallbacks | `kernel_get_rows_*`, dequantize.h | Low |
| `quant_xq`, `swiglu_q`, `rms_norm_q` (fused q8 of x) | Feeding the int8 gemv | none (ggml mul_mv reads f32 x) | Low (drop or keep, see numerics) |
| `attn_decode_q` / `attn_rows` → `attn_decode` + `attn_merge` | Decode over the q8/q4 KV, split-K | `kernel_flash_attn_ext_vec_*` (q8_0/q4_0 KV) | Medium: **Strata's KV row layout differs from ggml's blocks** (values then scales, not 34-byte blocks) |
| `attn_prefill_m(_at)`/`attn_prefill_gather` → `attn_prefill_{64,128,256,tile,dp}` | Prefill attention (hd 256), QSA-masked | `kernel_flash_attn_ext_*` (`simdgroup_matrix`) | Medium–high (KV layout, QSA mask, hd 256 within 32 KB) |
| `kv_store`, `rms_norm_rope_kv`, `rms_norm_rope_qk(_rows)` | K/V rows into the cache (fused norm + RoPE + quantise) | `kernel_set_rows_*`, `kernel_rope_multi` | Low. **Strata-specific layout**, verified byte-exact below |
| `rope_neox`/`rope_mrope` | RoPE, sections [11,11,10,0] | `kernel_rope_neox`, `kernel_rope_multi` | Low (f32 angles, as the MoltenVK `spv_nof64` build already does) |
| `rms_norm`, `l2_norm`, `norm_gate(_q/_sig)`, `add`, `swiglu` | Norms, gated norm, residual | `kernel_rms_norm(_mul_add)`, `kernel_l2_norm`, `kernel_swiglu`, binbcast | Low |
| `deltanet`/`deltanet_strided`/`deltanet_rows` → `deltanet` | Gated DeltaNet scan (decode, prefill, batched slots, MTP snapshots) | `kernel_gated_delta_net` | Low–medium: port Strata's (state f32 `[v head][dv][dk]`, snapshots every `SNAP_STRIDE`) rather than adopt ggml's layout |
| `conv_silu`/`conv_silu_rows`/`conv_seq` → `conv_silu`, `conv_seq`, `conv_state` | DeltaNet short conv (k 4) and its state | `kernel_ssm_conv_f32_f32(_batched)` | Low |
| `ssm_gates` | softplus/sigmoid gates | (inline in ggml) | Trivial |
| `router_topk`, `moe_route`, `moe_combine(_seq)`, `moe_prefetch` | Routing, expert slot table, host mailbox for CPU experts | `kernel_argsort`/`top_k`, `mul_mm_id_map0` | Medium. **Strata-specific** (expert placement, mailbox) |
| `hc_mix(_q)`, `hc_write(_norm)`, `hc_silu`, `rms_norm_streams` | qwen4exp hyper-connections | none | Low (elementwise and reductions) |
| `ple_gate`, `ple_conv` | PLE block (the GPU half; the table rows come from the CPU) | none | Low |
| `qsa_pool`, `qsa_select` → `qsa_pool`, `qsa_score`, `qsa_select`; `attn_sel` | QSA sparse-attention indexer and selected-row attention | `kernel_lightning_indexer` (similar idea) | Medium. **Strata-specific** |
| `hadamard` | Only for Hadamard-rotated GGUFs (`config::Hadamard`), not this file | `kernel_fwht` | Defer |
| `argmax_rows`, `topk_rows` | Greedy and top-k sampling | `kernel_argmax`, `kernel_argsort` | Trivial |
| `lora_rows` | Only with LoRA | — | Defer |
| turbo KV (`tq.glsl`, `kv_turbo.rs`) | `--kv turbo*`, which the live HIP server uses | none | **Vulkan refuses it already.** The hd 128 prefill needs 64,000 B of shared memory, over Apple's 32 KB. Defer, and hand off in k8v4 |

Summary: of about 40 kernels, ggml-metal has a close equivalent for the 15 or so heavy ones (mat-vec, MoE mat-vec, GEMM
and MoE GEMM for all six quant types, flash attention, DeltaNet, conv, RoPE, norms). About 15 are small
qwen4exp/Strata-specific kernels (hyper-connections, PLE, QSA, gates, slot routing) that port mechanically from GLSL.
Five need real design work: attention over Strata's KV layout (decode and prefill), MoE down + combine with the CPU
mailbox, the GEMM tile lists, QSA selection, and turbo KV (deferred).

**Porting GLSL to MSL is mostly mechanical:**

| GLSL | MSL |
|---|---|
| `buffer_reference` pointers | `device T*` fields in the argument struct |
| push constants | `setBytes` |
| `constant_id` | `[[function_constant]]` |
| `subgroup*` | `simd_*` |
| `shared` | `threadgroup` |
| `barrier()` | `threadgroup_barrier` |

The IEEE helpers (`fdiv`, `sqrt_`, `expf_`, `f2h`) port unchanged; the microbenchmark ports `fdiv` and `f2h`.

**Numerics choice for mat-vec.** Strata's `gemv_q` quantizes x to int8 and uses packed int8 dot products, the CUDA
numerics that `tests/kernels.rs` compares bit for bit across backends. Apple GPUs have no int8 dot, and MoltenVK emulates
it. Section 7 found that this emulation is *not* what makes the gemv slow: the work mapping is.

Two options:

- **ggml's float-x mat-vec**: fastest, but it changes the numerics, so the cross-backend bit-identity tests would need
  a tolerance for Metal.
- **Strata's q8-x semantics in float arithmetic**: int8 × int4/int8 products summed over a block stay below 2^24, so
  f32 FMAs reproduce the integer dot exactly.

I recommend the second as the default. It keeps `tests/kernels.rs` meaningful. Since the op is bandwidth-bound it should
cost little, but I did not measure that; it is the first thing Phase 1 should check.

## 2. Host side

**The seam.** `trait Backend` in `src/backend.rs` has about 150 methods, most with default bodies that bail out with
"not implemented". Every op takes `u64` device addresses, and a `Buf` is an address plus an `Arc` owner, so model code
never sees backend types. `backend::open` matches `"cuda" | "vulkan" | "hip"`. A Metal backend is a new
`src/metal/mod.rs` implementing `Backend` (mirroring `Vk`), one more match arm, and `#[cfg(target_os = "macos")]`.

**Device addresses map directly.** Metal 3 gives every `MTLBuffer` a `gpuAddress`. A kernel can take a constant
struct of `device T*` fields set from those addresses through `setBytes`, which is the pattern the spike's kernels use
(`MvArgs`/`MmArgs`/`KvArgs`). It works, and it matches Vulkan's push constants holding buffer device addresses.

Buffers reached only through such pointers must be resident:

- In the spike: `useResource` once per encoder.
- In the backend: one `MTLResidencySet` holding every allocation, attached to the queue, as ggml-metal does with a
  keep-alive thread.
- This removes the cost that made MoltenVK slow, where `encodeGPUAddressableBuffers` called `useResource` on every
  buffer at every dispatch.

**Buffer model on unified memory.** All allocations are `StorageModeShared`:

- `htod`, `dtoh` and `dtod` become `memcpy` on `contents()` (after a wait, or with a blit for ordering), and staging
  rings disappear.
- `alloc_host`, `host_buf` and `host_mailbox` are the same kind of allocation, so the mailbox the CPU-expert path polls
  is just shared memory.
- `pin_host` is a no-op, or better, it means wrapping weights without copying (see above).
- `mem_info` reports `recommendedMaxWorkingSetSize - currentAllocatedSize`.
- **Expert offload changes meaning**: on a 64 GB Mac all 10,240 experts are already resident under MoltenVK. With
  no-copy weights, "VRAM slots" are simply the resident working set, and the CPU path is needed only past it.

**Command encoding and barriers.** `MTLDispatchTypeSerial` (the default) runs dispatches in order with their writes
visible, so the backend needs no barriers at all. That is exactly the MoltenVK finding, without the encoder restarts.
`batch()` maps to a concurrent encoder with `memoryBarrierWithScope:buffers` between dependent groups (ggml-metal uses
`MTLDispatchTypeConcurrent`).

`graph()` (record once, replay) can begin as re-encoding every time:

- Encoding 1,700 dispatches, each with its own pipeline and argument bytes, costs **130 µs of CPU** (measured).
- A commit-and-wait round trip costs 137 µs.
- Indirect command buffers can come later if profiling says so.

`beside`/`htod_side` can use a second `MTLCommandQueue` with `MTLSharedEvent` for the mark/wait pairs.

**Building MSL.** Compile at runtime, as the CUDA backend does with NVRTC:

- `newLibraryWithSource` with `MTLMathMode::Safe` and function constants; Metal caches compiled shaders on disk.
- Measured cost: this spike's 400 lines compiled in 542 ms cold and 1 ms warm.
- A prebuilt `.metallib` needs the `metal` compiler, which ships with Xcode (or the downloadable Metal toolchain), not
  the Command Line Tools. This Mac has only the CLT, so `xcrun metal` is missing, which settles the build-time option
  for many contributors.
- Embed the `.metal` sources with `include_str!`, as the SPIR-V is embedded today.

**Crate choice.** Use `objc2-metal` (0.3.2), which this spike uses:

- It is generated from Apple's headers and covers Metal 3 and Metal 4, including the `MTL4*` command buffers and
  residency sets.
- It is maintained as part of the objc2 project.
- `metal` (metal-rs, 0.33) is officially deprecated in favour of `objc2-metal` by its maintainers (gfx-rs).
- Most calls are `unsafe`. A thin wrapper like the spike's `Gpu`/`B` hides that.

## 3. Performance ceiling

### Measured on this M3 Max (`spike/metal-bench`, random-weight Q4_K at real shapes)

The Metal kernels are ggml-metal's `kernel_mul_mv_q4_K_f32` and `kernel_mul_mm` (Q4_K dequant, `simdgroup_matrix`),
adapted to take a pointer struct and an expert-id indirection. Correctness was checked against Strata's CPU
`quant::dequant_row`. Times are GPU timestamps; Vulkan times are wall clock around a sync.

| Op (shape) | Metal (native) | Strata Vulkan on MoltenVK | Ratio |
|---|---:|---:|---:|
| Q4_K mat-vec, 131072 × 2048 (blk.40 `ffn_gate_exps` as one matrix, 144 MiB) | 513 µs, **294 GB/s** | 1418 µs, 106 GB/s (`quant_xq` + `gemv_q`) | 2.8× |
| MoE mat-vec gate/up, 8 × [512 × 2048] | 16.6 µs, 284 GB/s | — | |
| MoE mat-vec down, 8 × [2048 × 512] | 21.9 µs, 215 GB/s | — | |
| Q4_K mat-mat, 8192 × 2048 × 512 positions | 2.06 ms, **8.4 TFLOP/s** | 3.16 ms, 5.4 TFLOP/s (`gemm_f_dp`) | 1.5× |
| Grouped (MoE prefill) 256 × [512 × 2048] × 64 positions | 4.06 ms, 8.5 TFLOP/s | — | |

| Peak / overhead probe | M3 Max |
|---|---:|
| Streaming read (1 GiB) | 288 GB/s (spec 300) |
| `simdgroup_matrix` f16 FMA from registers | 9.4 TFLOP/s |
| `simdgroup_matrix` bf16 FMA from registers | 9.5 TFLOP/s |
| A dependent dispatch in one serial encoder (tiny kernel) | ≤ 2.0 µs (1,700 = 3.4 ms) |
| Command buffer commit + wait | 137 µs |

Correctness:
- Mat-vec matches the CPU dequant to a relative error of 4e-7.
- Mat-mat matches to 9e-4, because x is rounded to f16, as `gemm_f_dp` does too.
- Strata's Vulkan `gemm_dense` output equals the Metal `mm_q4k` output exactly (max error 0).
- Strata's `gemv` differs by 2% of the output's scale, as expected from its int8 x.

What this says:
- **Decode on Metal is bandwidth-bound and gets close to peak.** The MoltenVK `gemv` reaches about a third of it,
  which matches 25–28 tok/s on the M2 (about 80 GB/s of a 400 GB/s part).
- **Prefill's dense GEMM is not the main gap.** MoltenVK's `gemm_f_dp` already reaches 5.4 TFLOP/s here, so the
  M2's 20%-of-peak prefill comes mostly from elsewhere. Likely causes:
  - Experts get about 64 positions each per 2048-token chunk, but Strata's tiles are 128 (`GEMM_BM`), so half of every
    expert tile is wasted. ggml's are 32.
  - The serial DeltaNet scan over T tokens.
  - Attention.
  - The dispatch and encoder overheads.
  Native `simdgroup_matrix` adds 1.5× on top.

### Whole-model estimate

**Decode.**
- The traffic is about 3.1 GB a token (from the tensor table above). At the measured 290 GB/s that is 10.9 ms on the
  M3 Max.
- Small expert matrices run below peak (215–285 GB/s), adding about 15%.
- About 1,700 dependent dispatches add up to 3.4 ms at worst; fusion and a concurrent encoder recover part of that.
- **M3 Max (30c): 15–17 ms, so 55–70 tok/s.**
- **M2 Max (400 GB/s, about 360 achievable): 65–80 tok/s.**
- `--mtp 1` adds 10–15%, as it did on MoltenVK.
- For comparison, the Linux RX 9070 XT does 88–93 tok/s on HIP.

**Prefill.**
- The matmuls are about 5.7 GFLOP a token, and the doc's whole-forward figure is ~6.6 GFLOP.
- At the measured 8.4 TFLOP/s, the GEMMs alone would allow 1,470 tok/s on the M3 Max.
- DeltaNet, attention, routing and small ops typically cost 30–50%.
- **M3 Max: 700–1,000 tok/s.**
- **M2 Max (38 cores against 30 at similar clocks, so about 1.25× the compute): 800–1,200 tok/s.**
- That is 2–3× today's 350–440.

These estimates sit in the range llama.cpp's Metal backend is commonly reported to reach on similar A3B MoE models
(Qwen3-30B-A3B Q4_K_M) on M2/M3 Max. They are not measured on this model.

## 4. M3 vs M2

Measured here: `name` Apple M3 Max, `architecture` applegpu_g15s, families Apple7/8/9, Metal3 and Metal4, 32,768 B
threadgroup memory, 1024 threads per threadgroup, unified memory, 28.1 GiB recommended working set.

| | M2 Max (Ed's, 38c) | M3 Max (this one, 30c) | What it changes |
|---|---|---|---|
| GPU family | Apple8 | Apple9 | Nothing the spike's kernels use. Both have `simdgroup_matrix` (Apple7+), simd shuffles and reductions, and `gpuAddress` (Metal 3) |
| Threadgroup memory | 32 KB | 32 KB (queried) | The same limit that rules out `gemmi_dp` and turbo prefill under MoltenVK. ggml's 64×32 GEMM tile uses 6 KB, its flash attention fits |
| Dynamic caching | No: registers and threadgroup memory are allocated for the worst case at launch | Yes: allocated as used | **Occupancy is less sensitive to register pressure on M3.** A register-heavy kernel (8 f32 accumulator tiles per simdgroup) that runs well here can lose occupancy on M2. Tune on M2 |
| bf16 | MSL `bfloat` compiles on Apple6+ (ggml-metal enables it there); no evidence of fast bf16 ALUs | bf16 MMA 9.5 TFLOP/s ≈ f16 | Irrelevant for this model (67 MB of BF16 tensors). f16 is the reduced-precision type everywhere |
| Integer dot product | none | none | Same on both: float-x or float-emulated int8 mat-vec |
| ALU issue | | FP32, FP16 and integer can issue concurrently (Apple's M3 claim) | Dequant-heavy kernels (IQ3_S grids) may be relatively faster on M3 |
| Bandwidth | 400 GB/s | 300 GB/s (288–294 measured) | Decode scales with it: the M2 Max should decode about 1.2–1.3× faster than this M3 Max |
| FP16 compute | ~1.25× this M3 (38 vs 30 cores, ~1.4 GHz) | 9.4 TFLOP/s measured | Prefill: the M2 Max is ahead too |
| Tensor API (`mul_mm_tensor`, Metal 4 `matmul2d`) | No | No (Metal4 family, but not Apple10) | ggml enables it only on M5/A19. Out of scope |

What an M3 result tells us about the M2:
- **It does show** that the approach works: the pointer struct, residency, runtime compile, and byte-exact KV. It also
  shows the kernel-level efficiency of bandwidth-bound mat-vec, which depends little on occupancy.
- **It does not show** the M2's absolute numbers, or how GEMM and attention kernels behave there without dynamic
  caching. Those need the follow-up run on the M2.

## 5. KV and slot compatibility

**Confirmed for KV rows.** The spike ports Strata's q8 K / q4 V writer (`kv_put` in common.glsl; CUDA `kv_put`) to MSL
(`kv_put_q8q4`) and compares it, byte for byte, with a CPU reference of the CUDA rule. The rule is: an IEEE f32 divide
by `amax/127` (or `amax/7`), `roundf`, the nibble `q+8`, and the scale as f16, rounded to nearest even. The test covers
65,536 rows × hd 256, at mixed magnitudes and with exact ties:

| Compile mode | Divide | K bytes differing | V bytes differing |
|---|---|---:|---:|
| `MTLMathMode::Safe` | ported `fdiv` | 0 / 17,825,792 | 0 / 9,437,184 |
| `MTLMathMode::Safe` | plain `/` | 0 | 0 |
| `MTLMathMode::Fast` | ported `fdiv` | 0 | 0 |
| `MTLMathMode::Fast` | plain `/` | 20 | 42 |

So given the same input, a Metal backend writes the same KV bytes as HIP/CUDA. Two rules make that hold: compile with
safe math or keep the GLSL `fdiv` helper (as Vulkan already does for its own reasons), and port `f2h` rather than rely
on `half(x)`. The row layout and `kv_mode_words` are shared code, so the sizes match by construction.

**Slot files.** `save_slot`/`write_states` write raw KV rows plus the DeltaNet conv state and recurrent state, the QSA
and PLE rings and the MTP row, all plain f32/f16 buffers. The HIP → MoltenVK handoff already restores across backends
([macos-moltenvk-results.md](macos-moltenvk-results.md)).

A Metal backend keeps that property if its kernels keep Strata's buffer layouts:
- DeltaNet state is f32 `[v head][dv][dk]`, with snapshots every `SNAP_STRIDE` tokens.
- Conv state is `[channel][tap]`.

That argues for porting `deltanet.comp` rather than adopting `kernel_gated_delta_net`'s layout. Otherwise
`save_slot`/`restore` would need a transpose.

Caveats from the earlier spike still hold: the fingerprint names row sizes, not the KV mode, and the format version is
not bumped. Also, the continuation after a restore is coherent but not token-for-token what the Linux box would produce,
since every later token runs the Mac's kernels.

## 6. Effort and plan

Sizes assume one person who knows Strata, porting with AI help. Most of the work is translating 30-plus GLSL kernels and
proving parity, not new design.

| Phase | Contents | Size | Exit test |
|---|---|---|---|
| 0. Scaffold | `src/metal/` on `objc2-metal`; device, shared `Buf` (`gpuAddress` + owner), residency set; `run(name, constants, grid, args)` like `Vk::run`; pipeline cache; runtime MSL compile; `backend::open("metal")`; `preflight`; macOS `memory.rs` | 3–5 days | `rustingstrata check --backend metal` |
| 1. Decode MVP | `deq` for all six quant types + BF16/F32 with IQ tables; `gemv_q`/`moe_gemv_q` (exact q8-x semantics, float FMAs); `moe_route`/`moe_down_combine`/`moe_combine`; norms, RoPE (mrope), `kv_store`; `attn_decode` + `attn_merge` on Strata's KV; `deltanet`, `conv_silu`, `ssm_gates`, `norm_gate`, `hc_*`, `ple_*`, `qsa_*`, `attn_sel`, `argmax`. Prefill can fall back to step-by-step decode | 2–3 weeks | Greedy `generate` matches MoltenVK's for 256 tokens; `tests/kernels.rs` passes on metal; ≥55 tok/s on the M2 |
| 2. Prefill | `gemm`/`gemm_dense`/`gemm_grouped` on ggml's `mul_mm`/`mul_mm_id` core with Strata's tile lists (consider 64- or 32-position expert tiles); `attn_prefill*` with `simdgroup_matrix` on Strata's KV and QSA masks; `conv_seq`/`conv_state`; `deltanet_strided` snapshots | 2–3 weeks | ≥2.5× MoltenVK prefill on the M2; byte-identical slot save after prefill vs decode-only |
| 3. Memory / MoE / offload | No-copy mmap weights (`newBufferWithBytesNoCopy`, page-aligned ranges in `GpuModel::load_part`); the working-set budget instead of VRAM; the CPU-expert mailbox for models past the working set; second queue + `MTLSharedEvent` for `beside`; concurrent encoder for `batch` | 1–2 weeks | 35B-A3B loads on a 36 GB Mac without a second copy; a model larger than RAM still runs |
| 4. MTP and `--parallel` | MTP head (same kernels), `verify_rows`, `step_batch`/`deltanet_rows`, snapshot rollback | 3–5 days | `--mtp 1` matches `--mtp 0` greedy output; 4 parallel slots |
| 5. Parity and hardening | HIP ↔ Metal slot handoff test (both directions); cross-backend kernel tests; fusion where dispatch count dominates; M2 occupancy pass; Instruments/Metal System Trace profiling notes (no per-dispatch timestamps on Apple GPUs, as under MoltenVK); docs | 1–2 weeks | Handoff round trip; speeds in BENCHMARKS.md |

**Total: about 8–12 weeks to parity, with a usable decode-only backend after 3–4.**

### Risks

1. **Maintenance.** A fourth backend has to track every new op. Upstream adds kernels with each model, and there are
   85 GLSL files already. Mitigation: implement only what Apple-relevant models need, and leave the rest bailing out
   with "not implemented", as Vulkan does for turbo.
2. **Numerics and the test contract.** Cross-backend tests compare bit for bit. ggml's float-x kernels would break them,
   so mat-vec should keep Strata's int8 semantics, emulated exactly in f32. The spike did not measure what that costs on
   Apple.
3. **Dispatch-bound decode.** At up to ~2 µs a dependent dispatch, 1,700 dispatches cost as much as 30% of a token. The
   decode ceiling depends on fusing ops (norm + quantise + gemv, gate/up/SwiGLU) and on concurrent encoding.
4. **M2 behaviour without dynamic caching.** GEMM and attention kernels tuned on M3 may lose occupancy on M2. All tuning
   should be validated there.
5. **Memory on 36 GB Macs.** 18 GiB of weights against a 28 GiB working set fits only with no-copy weights and a
   reasonably idle machine. With copied weights (today's MoltenVK path) the pressure doubles.
6. **Turbo KV.** It cannot be shared: Apple's 32 KB limit hits the turbo prefill just as it does under MoltenVK. The
   handoff therefore stays k8v4. HIP runs k8v4 at the same speed as turbo3 (measured earlier), so this costs 2× KV memory
   on Linux, not speed.
7. **Toolchain.** Runtime compile avoids needing Xcode, but a first run compiles the whole kernel set (expect a few
   seconds; Metal caches it afterwards). `objc2-metal` is 0.x, so expect API churn on upgrades.
8. **The decode estimate rests on an unmeasured assumption.** The mat-vec gap can be closed in the existing GLSL.
   [Section 7](#7-the-cheaper-test-better-mat-vec-in-the-existing-vulkan-shaders-follow-up-same-day) shows a
   ggml-style Q4_K shader through MoltenVK runs at native Metal speed. That leaves 23–26 ms of each M2 token
   unexplained. Profile an M2 token before Phase 1; if that time is in Strata's kernels rather than in MoltenVK, a Metal
   backend alone will not reach the headline decode numbers.

## 7. The cheaper test: better mat-vec in the existing Vulkan shaders (follow-up, same day)

Question: how much of the MoltenVK decode gap could a change to Strata's GLSL win back, before anyone commits to
Metal? I tested three Vulkan mat-vec variants through MoltenVK against native Metal on this M3 Max. The weights are
synthetic, at the real tensor sizes; the harness is `metal-bench --matvec`, and the output is in
`spike/metal-bench/results-m3max-matvec-mode{0,1,2}.txt`. The two new shaders sit behind `STRATA_VK_GEMV_F` in
`Vk::gemvq`, and the default path is unchanged:

- **mode 0**: today's `gemv_q`. It quantizes x to int8 with `quant_xq`, then takes one subgroup per row, each lane
  holding 8 values of every super-block, with int8 dot products.
- **mode 1**: `gemv_qf.comp`. The same kernel and the same weight decode (`qw_sb`), but x is read as f32. There is no
  `quant_xq` and no int8 dot.
- **mode 2**: `gemv_q4k_g.comp`, for Q4_K only. ggml-metal's Q4_K mat-vec mapping ported to GLSL: 2 rows a subgroup,
  each lane covering 32 values of a super-block, 4 super-blocks in flight, f32 x.

GB/s, with % of the 300 GB/s spec (the streaming-read probe reads 271–292, so a few kernels show above 100% of it):

| Tensor (real size) | Bytes a token | Vulkan mode 0 (int8 x, today) | Vulkan mode 1 (f32 x) | Vulkan mode 2 (ggml mapping) | Native Metal (ggml kernels) |
|---|---:|---:|---:|---:|---:|
| IQ3_S expert gate/up, 131072 × 2048 | 0.17 GB | 85 (28%) | 81 (27%) | — | 249 (83%) |
| IQ4_XS expert gate/up, 131072 × 2048 | 0.14 GB | 100 (33%) | 104 (35%) | — | 295 (98%) |
| Q4_K expert down, 524288 × 512 | 0.19 GB | 101 (34%) | 71 (24%) | **255 (85%)** | 255 (85%) |
| Q4_K, 131072 × 2048 | | 106 (35%) | 83 (28%) | **297 (99%)** | 303 (100%) |
| Q8_0 dense, 49152 × 2048 | 1.86 GB | 225 (75%) | 219 (73%) | — | 269–314 (90–100%) |
| Q6_K output, 65536 × 2048 | 0.42 GB | 145 (48%) | 122 (41%) | — | not ported |
| F32 router (`gemv_f`, unchanged) | 0.09 GB | 290 (97%) | 288 | 284 | not ported |

Every variant matches Strata's CPU dequant: the f32-x kernels to a relative error of 3e-7, and `gemv_q` to 1e-2
because x is rounded to int8.

What it shows:

- **Float activations win nothing.** Mode 1 is equal or slower on every type. The int8 dot product, emulated on Apple
  GPUs, is not the bottleneck. That corrects what I wrote earlier in this doc.
- **The work mapping is the bottleneck, and fixing it in GLSL recovers all of it.** The ggml-style Q4_K shader runs
  through MoltenVK at **the same speed as native Metal** (255 and 297 GB/s, 2.5–2.8× today's `gemv_q`). So SPIR-V
  through MoltenVK is not what is slow. Today's kernel does a full scale/header decode on every lane for only 8 values,
  in one row a subgroup. Q8_0, whose decode is two loads, already gets 75% on the same mapping.
- **Not yet tried**: the same rewrite for IQ3_S, IQ4_XS, Q6_K and Q8_0, plus `moe_gemv_q`, the kernel the routed
  experts actually go through in decode, which shares `qw_sb`. Q4_K suggests each can reach 85–100%.

### Bit-exactness

Strata's tests compare backends bit for bit: `tests/kernels.rs` asserts "differs from the first backend" for gemv and
MoE gemv, and a GEMM test does the same. Today `gemv_q` agrees with CUDA and HIP because every backend runs the same
int8 dot products and the same order of float sums: each lane's sequential `fma` over super-blocks, then a
`subgroupShuffleXor` tree.

- **Mode 1 breaks that contract.** x is not rounded to int8, so the result is a different, and more accurate, number.
- **The ggml mapping breaks it even if it reads int8 x.** The integer dots stay exact, but the float sums run in a
  different order, so the last bits differ.
- **A contract-keeping fast kernel looks possible but is unproven.** Keep each lane owning the same 8 values of each
  super-block, summed in the same order, so the result is unchanged. Take the speed from elsewhere: several rows a
  subgroup, sharing the x loads, and a header loaded once and shuffled, as the `full` Q3_K/Q6_K paths already do.

Does it matter?

- **Not for the handoff**: the KV bytes do not depend on it, and Mac continuations already diverge from Linux after
  about 30 tokens.
- **Not much for Ed's fork**: the f32-x result is more accurate.
- **It does matter upstream.** Bitwise agreement across backends is how this project catches kernel bugs, and the
  roadmap requires greedy output to stay unchanged by default.

A float or remapped kernel should therefore come as an Apple-only option with a tolerance in the tests, the way `hip` is
already exempt in the `conv_seq` check, or as the contract-keeping version above.

### What it implies for whole-model decode

Mat-vec time a token on the M3 Max, from the table above:

- **Today's `gemv_q` rates**: about 17 ms (8.3 of it Q8_0, 2.9 Q6_K, 2.0 Q4_K, 3.5 IQ, 0.6 float).
- **With every quant type at the ggml-mapping rates**: about 10.5 ms, which is what native Metal measures too.
- **Saving**: about 7 ms a token on the M3, or roughly 5 ms on the M2 (a third more bandwidth).

Today the M2 decodes at 25.5–28 tok/s, which is 36–39 ms a token. Its mat-vec share, scaled from the M3, is about
13 ms, so **about 23–26 ms of each M2 token is not mat-vec bandwidth**. It might be:

- dispatches and barriers (measured through MoltenVK at 2.6–4.5 µs a dispatch here, about 5 ms for 1,700);
- the MoE path through `moe_gemv_q`;
- attention, the DeltaNet state traffic;
- the per-token host sync and sampling, the PLE row reads on the CPU.

So:

- **GLSL mat-vec rewrite alone** (all quant types, plus `moe_gemv_q`): M2 about 31–34 ms a token, so **29–33 tok/s
  (+15–25%)**. M3 Max about the same tok/s, since its lower bandwidth is offset by the larger relative saving.
  That costs 1–2 weeks of shader work, needs no new backend, and also serves the roadmap item "Vulkan as fast as CUDA".
- **The 65–80 tok/s Metal estimate** in the headline assumes the other 23–26 ms shrink to about 5. This test cannot
  confirm that. Whether those milliseconds are specific to MoltenVK (which a Metal backend removes) or specific to
  Strata's kernels (which Metal does not fix by itself) is the deciding question.

**The next step**: profile one M2 decode token. Use `xcrun xctrace record --template 'Metal System Trace'`, which sees
MoltenVK's Metal encoders, alongside `sample <pid>`. That splits GPU time from CPU sync before anyone commits to Phase
1. Both commands are in Follow-ups.

## 8. What maintaining a Metal backend involves

**How fast upstream moves.** The repository history starts on 2026-10-06. In about ten weeks it has:

| | Commits | Of which, last 30 days |
|---|---:|---:|
| All | 2,004 | |
| Touching `src/vulkan/shaders` | 128 | 37 (2,403 lines added over 59 files) |
| Touching `src/cuda/kernels.cu` | 265 | 157 |
| Touching `src/hip` | 136 | |
| Touching `src/backend.rs` | 139 | 114 trait-method lines added or changed |

New GLSL files: 45 in the initial Vulkan port (16–17 Oct), then 42 more from 30 Oct to 1 Dec, about 7 a week, almost
all for new models (Inkling 2, Hy4, Gemma 4, DeepSeek, vision, ...) or new features (QSA, PLE, MTP, turbo KV). The
roadmap says new architectures come first.

**What each model or feature would cost on a fourth backend.**

- **New model architecture** (new attention or routing variant, new norms): typically 3–10 new kernels.
  - Ported by hand from GLSL: about 1–2 days for the easy ones and 1–2 weeks for an attention or GEMM variant.
  - Upstream will not do that work. A Metal backend fails loudly ("not implemented") on models it has not caught up
    with, as the Vulkan backend does for turbo KV.
- **Kernel changes that keep numerics**: shapes, fused variants, bug fixes. 30–40 shader commits a month land, and
  each needs at least a look; some need the same edit in MSL.
- **New backend-trait methods**: 114 lines changed in 30 days. Most have defaults that bail out, so nothing breaks at
  compile time, but the feature does not work on Metal until someone implements it.

**One way to cut that cost.** Reuse Vulkan's kernels, as HIP reuses CUDA's.

- Translate each `.comp` to MSL at build time with SPIRV-Cross (`spirv-cross --msl`, the translator inside MoltenVK).
  Buffer device addresses become `device T*`, and push constants become a constant buffer.
- Hand-write MSL only for the hot kernels: mat-vec, GEMM, attention.
- New GLSL kernels then arrive on Metal for free.
- Fit with this test's result: MoltenVK's translation runs a good kernel at native speed.

The cost of that route: a SPIRV-Cross step in the build, and generated MSL that is hard to debug.

**Apple toolchain and OS churn.**

- **Metal itself is stable and backward compatible.** Metal 3 APIs from 2022 still work on macOS 26.
- **New features are opt-in**: Metal 4's `MTL4*` command buffers and argument tables, residency sets (macOS 15+), and
  the tensor API (M5+).
- **What does churn:**
  - The shader compiler ships with the OS. A macOS update can change codegen and kernel speed, so re-benchmark after
    major updates.
  - `objc2-metal` is 0.x, so expect API changes when upgrading.
  - A prebuilt `.metallib` needs the full Xcode or the separate Metal toolchain, which is why the spike compiles at
    runtime (as HIP uses hiprtc and CUDA uses NVRTC). That also avoids a toolchain version matrix.
- **The OS floor**: about macOS 14 for MSL 3.1 (`bfloat`); macOS 15 if residency sets are required.

**Test hardware.**

- At least one Apple8 machine (M1 or M2, with no dynamic caching) and one Apple9+ machine (M3 or M4), because kernel
  occupancy behaves differently on each.
- Ideally 64 GB or more, to run the 35B models without memory pressure.
- A CUDA or HIP box for the cross-backend parity tests and slot handoffs.
- **CI**: upstream CI only builds ("run the tests before a pull request"), and GitHub's hosted macOS runners are VMs
  with no usable GPU for this. A `macos-latest` build job is cheap; GPU tests stay manual, on the contributor's Macs, as
  they do for every backend today.

**Would upstream take it?** Plausibly, yes:

- **It is on the roadmap.** `ROADMAP.md`, under Backends: "Apple Silicon: a Metal backend for M-series Macs with unified
  memory".
- **Precedent for a contributor-added backend.**
  - HIP was added by an outside contributor (Hannes Klas, `a266046`, 2026-11-16: "ROCm backend for the same kernels").
    Its doc still says "experimental, brought up on one card".
  - That contributor wrote about 80 of the 136 HIP commits since; the original author wrote 27.
  - Read this as: a backend is welcome, the person who brings it keeps maintaining it, and "experimental" with one
    tested machine is an accepted starting state.
- **Other contributor-friendly signals.** `THANKS.md` credits contributors' fixes, and the README invites pull requests.
- **Their bars**:
  - greedy output unchanged by default;
  - agreement with llama.cpp in `tools/parity.py` before shipping;
  - the cross-backend kernel tests, which argues for the contract-keeping mat-vec above, or an explicit Apple exemption
    agreed up front.
- **Practical advice.** Open an issue first that proposes the shape: native host backend, SPIRV-Cross kernels plus
  hand-written hot paths, and Apple-only numerics behind an option. A small first PR could be the scaffold plus the
  `memory.rs` fix for macOS. The MoltenVK portability changes on this branch are a natural earlier PR.

## 9. Where an M2 decode token goes (measured, same day)

Setup: Ed's M2 Max (38-core, 64 GB) running this branch (`fefb04d`), MoltenVK with
`MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS=0`. The workload is `generate` with k8v4, one slot, `--mtp 0`, greedy, a
17-token prompt and 200 generated tokens. All 10,240 experts were on the GPU, so the CPU-expert path did nothing
("experts on the CPU: 0.0%"). Baseline: **28.2 tok/s, 35.5 ms a token**. Raw numbers are in
[`results-m2max-decode-profile.txt`](../spike/metal-bench/results-m2max-decode-profile.txt).

Three methods, which agree with each other:

1. **Metal System Trace** (`xctrace`, headless).
   - Each token is one 34.3–35.1 ms compute command buffer (the recorded decode graph), plus three tiny ones (13, 5 and
     6 µs) and a host gap of about 1.6 ms.
   - **The GPU is busy 94–97% of the time.** The token is GPU-bound.
   - The CPU samples during decode: about 1 ms a token in `vkQueueSubmit` (MoltenVK re-encoding the 1,700 recorded
     dispatches), about 0.1 ms in the PLE n-gram table lookups, and little else.
2. **Dispatch counts** (`STRATA_VK_COUNT`, new per-kernel labels): **1,700 dispatches and 1,469 barriers a token.**
   That is 392 Q8_0 mat-vecs, 366 `rms_norm`, 243 `quant_xq`, 242 hyper-connection ops, 102 `gemv_f`, 80 `swiglu_q`,
   80 MoE expert kernels, 40 `moe_route`, 90 DeltaNet, 60 attention/QSA, and 5 others.
3. **Skip-dispatch A/B** (`STRATA_VK_SKIP`, new). Matching dispatches are not recorded; their outputs go stale, but the
   timing holds. The tok/s gained is the class's GPU time, including its share of dispatch-to-dispatch latency.
   - Duplicate-dispatch A/B (`STRATA_VK_DUP`) agreed on the small classes. It under-reads the mat-vecs, because a second
     read of the same weights can hit the system-level cache.
   - The classes add up: 22.5 + 11.9 + 0.3 = 34.7 of 35.5 ms. The 0.8 ms left over matches the MoltenVK encode time
     seen in the CPU samples.

| Where | ms a token | Share | Notes |
|---|---:|---:|---|
| **GPU mat-vec** | **22.5** | 63% | |
| Q8_0 dense (`gemv_q`, 392 dispatches) | 10.2 | 29% | 1.86 GB, so **182 GB/s** in the model (46% of 400) |
| MoE experts (`moe_gemv_q` IQ3_S/IQ4_XS gate/up, `moe_down_combine` Q4_K) | 7.5 | 21% | 0.51 GB, so **68 GB/s** (17%) |
| Q6_K output | 3.8 | 11% | 0.42 GB, so 109 GB/s |
| `gemv_f` (F32 router, BF16 QSA indexer and PLE) | 1.0 | 3% | |
| **GPU, everything else** | **11.9** | 33% | about 1,150 small dispatches |
| norms / elementwise (`rms_norm`, `quant_xq`, `swiglu_q`, `hc_mix`/`hc_silu`/`hc_write`) | 7.4 | 21% | 850 dispatches, **8.7 µs each**. Each reduction runs as 1–4 workgroups on a 38-core GPU, so latency, not bytes, sets the time |
| MoE routing (`moe_route`) | 1.4 | 4% | 40 single-workgroup dispatches |
| DeltaNet (`deltanet`, `conv_silu`, `norm_gate`) | 0.8 | 2% | |
| Attention + QSA + RoPE | 0.1 | <1% | context under 250 tokens here; it grows with context (earlier runs: −3% from 2.3k to 9.3k) |
| other (argmax, PLE block, interactions) | 2.2 | 6% | |
| **Host** | **~1.1** | 3% | the loop alone is 0.32 ms (`skip all`: 3,150 tok/s); MoltenVK's per-token re-encode is about 0.8–1 ms; PLE lookups ≈ 0.1 ms; sampling is on the GPU (`argmax_rows`); the expert mailbox is idle |

Gaps between dispatches cannot be separated from kernel time with this method, but they can be bounded. A dependent
tiny dispatch costs 2.6 µs on native Metal on this M2 and about 3.6 µs through MoltenVK (from `metal-bench`). So about
4–6 ms of the 34 GPU ms is dispatch latency, spread over all classes and concentrated in the small ones. Any route
pays that unless it cuts the dispatch count (fusion) or overlaps independent dispatches.

**Side findings:**
- MoltenVK translates every SPIR-V module to MSL at each launch. That is about **6 s of pipeline compiles** before the
  first token, plus about 2.5 s copying weights into device memory.
- The float-activation `gemv_qf` that was harmless on the M3 is **3–5× slower than `gemv_q` on the M2** (26–115 GB/s).
  That confirms section 4: an M3 kernel result does not transfer to the M2.
- On the M2, the GLSL port of ggml's Q4_K layout runs at 173–309 GB/s against 195–368 for native Metal, so about
  0.85–0.9× native, against 88–100 for today's `gemv_q`. M2 `metal-bench` outputs are in
  [`results-m2max*.txt`](../spike/metal-bench/).

### What each route would buy on the M2

The breakdown settles the question. **The token is GPU-kernel time; host and MoltenVK overhead is about 1 ms.** So the
decode gains come from kernels, wherever they are written. Estimates per token:

| Route | Mat-vec | Small kernels | Host | Token | tok/s |
|---|---:|---:|---:|---:|---:|
| Today | 22.5 | 11.9 | 1.1 | 35.5 | 28 |
| **A**: ggml layout for every quant type and the MoE kernels, in GLSL | 12.4 | 11.9 | 1.1 | 25.4 | **39** |
| **A+**: A, plus fused, wider norm/elementwise kernels in GLSL (half the dispatches, multi-workgroup reductions) | 12.4 | ~5 | 1.1 | ~18.5 | **~54** |
| **B**: SPIRV-Cross hybrid (native Metal host, translated GLSL, hand-written MSL mat-vec/GEMM/attention), with A+'s fused GLSL | 10.8 | ~5 | 0.5 | ~16.3 | **~61** |
| **C**: full Metal (everything hand-written, concurrent dispatch where independent) | 10.8 | ~4 | 0.4 | ~15.2 | **~66** |

How the rows are built:

- **Mat-vec targets.** Each quant type's bytes a token at its measured M2 rate:
  - Native Metal: Q8_0 at about 330 GB/s (the in-model matrices are smaller than the bench's 102 MB);
    IQ3_S/IQ4_XS/Q4_K expert rates from `metal-bench`, plus routing overhead, so about 2.8 ms for the experts; Q6_K at
    about 300 GB/s.
  - GLSL: native × 1.15, the measured Q4_K ratio.
  - Only Q4_K has been ported to GLSL so far; IQ3_S (grid table), IQ4_XS, Q6_K and Q8_0 in the same layout are
    extrapolation.
- **Small kernels.** Fusing them (rms_norm + quant_xq, the hyper-connection read/mix/write chain, swiglu + quant) and
  running reductions across more workgroups is ordinary shader work. It is available in GLSL (A+), and B inherits it as
  translated code. C gains a bit more from native dispatch (2.6 against 3.6 µs) and concurrent encoders.
- **What B adds**:
  - Translated kernels perform as today, since MoltenVK already runs SPIRV-Cross output.
  - Native mat-vec at about 1.15× the GLSL speed.
  - About 0.6 ms of MoltenVK encode removed.
  - **`simdgroup_matrix` prefill (2–3×)**, which no Vulkan route can reach on Apple because MoltenVK exposes no
    cooperative matrices.
  - Seconds off startup, from Metal's shader cache and no-copy weights.

**What this means:**

1. **Decode: most of the gain is available without a new backend.** A+ takes the M2 from 28 to about 54 tok/s. It is
   1–2 weeks of shader work for the quant layouts and about another week for the fused small kernels. It helps every
   Vulkan user, and it serves upstream's "Vulkan as fast as CUDA" roadmap item.
2. **B/C add only 15–25% more decode** on top of A+, for 2–3 months of work. Their real case is prefill (2–3×),
   startup, and memory (no second copy of the weights). For a compactor that restores a slot and then generates, decode
   matters more than prefill. For re-prefilling long prompts, B's GEMM is the lever.
3. **The headline Metal decode estimate is revised** from 65–80 to **about 60–66 tok/s** on the M2. The measured
   small-kernel time (12 ms, mostly latency-bound norms) was larger than section 3 assumed.

## Follow-ups to run later

**M2 Max data point** (done on 13 Dec, see `results-m2max*.txt` and section 9; to rerun when the M2 is free, on `edwardbeech@192.168.137.111`; needs `brew install molten-vk
vulkan-loader` already there). The run takes about 30 s and needs about 2.5 GB:

```bash
cd ~/RustingStrata && git fetch && git checkout metal-backend-feasibility
cd spike/metal-bench && cargo build --release
export DYLD_LIBRARY_PATH=/opt/homebrew/lib VK_ICD_FILENAMES=/opt/homebrew/opt/molten-vk/etc/vulkan/icd.d/MoltenVK_icd.json
./target/release/metal-bench | tee results-m2max.txt
```

What to compare against this Mac:
- Mat-vec GB/s against 400.
- `peak_mma_f16` and `mm_q4k` TFLOP/s (the occupancy question).
- Whether `peak_mma_bf16` compiles and how fast it runs.
- Dispatch overhead.
- That KV parity is still 0 bytes.

**M2 mat-vec variants** (done, section 9; the cheaper test; same checkout, after the build above, about 1 minute):

```bash
for m in 0 1 2; do STRATA_VK_GEMV_F=$m ./target/release/metal-bench --matvec | tee results-m2max-matvec-mode$m.txt; done
```

**M2 decode profile** (done, section 9, with `xctrace` headless plus `STRATA_VK_SKIP` A/B; the deciding measurement from section 7). Run the MoltenVK server as in macos-moltenvk-results.md,
one greedy request, and while it decodes:

```bash
sample $(pgrep -n rustingstrata) 10 -file decode-sample.txt
xcrun xctrace record --template 'Metal System Trace' --attach $(pgrep -n rustingstrata) --time-limit 10s --output decode.trace
```

`xctrace` needs Xcode; without it, `sample` alone still splits CPU time (vkQueueSubmit/encode, mailbox polling,
sampling) from waiting on the GPU.

**M3 Max full-model baseline through MoltenVK** (only with the 16 GB VM stopped and ~25 GB free). Download the pinned
files (sha256 `3ecae346a732f093669d01389afa4f2c3a2cf5cc0642a4fc58e4cc2733050967` and
`419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`):

```bash
mkdir -p ~/models/rustingstrata && cd ~/models/rustingstrata
for i in 1 2; do curl -LO "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/d49b0dd682/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-0000$i-of-00002.gguf"; done
shasum -a 256 *.gguf
export DYLD_LIBRARY_PATH=/opt/homebrew/lib VK_ICD_FILENAMES=/opt/homebrew/opt/molten-vk/etc/vulkan/icd.d/MoltenVK_icd.json
rustingstrata bench --gpu --backend vulkan --k q8 --v q4 --ctx 8192 --model Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf
```

Then check `vm_stat` for swap-outs during the run. If it swaps, the number does not mean anything.
