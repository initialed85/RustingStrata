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
- **Linux Vulkan residency**: `STRATA_KV_HOST=all` did not keep the k8v4 KV out of VRAM there ("8455 MB for weights
  and state"). Worth checking why before Linux Vulkan is used in service.
- **Exactness of the handoff**: the two machines produce different (but each self-consistent) numerics. A KV
  handoff moves the exact bytes, but the Mac's continuation will not match what the Linux box would have produced
  token for token.
- **Binary versions**: the Linux box runs its own tree (`5f90abb`), the Mac this branch. Any handoff needs one
  KV/slot file format on both, so both should run the same commit.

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
