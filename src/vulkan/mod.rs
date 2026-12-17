//! Vulkan backend on a dynamically loaded libvulkan (`ash`). Every buffer has its own allocation and a device
//! address, so `Buf` addresses are real pointers that kernels take as push constants. Ops are recorded into an open
//! command buffer, which a host copy or `sync` submits and waits for. Every op ends with a full compute and transfer
//! barrier, which also orders it before the work of later submissions.

use crate::backend::{BATCHED, ATT_SPLITS, ATT_SPLITS_1, Backend, Buf, GpuTensor, SAME_X};
use crate::quant::GgmlType;
use anyhow::{Context, anyhow, ensure};
use ash::vk;
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, MutexGuard};

pub mod preflight;
pub mod spv_smem;

/// Host-visible buffer that host copies go through, in chunks of this size.
const STAGING: usize = 64 << 20;
/// Staged copies are submitted once this many bytes are queued: a submit per expert matrix costs more than the copy.
const SUBMIT_BYTES: usize = 4 << 20;

/// SPIR-V of every kernel, from `tools/gen_spirv.sh`.
/// Spike (MoltenVK): the kernels that use double, rebuilt in f32 by tools/gen_spirv_nof64.sh, for devices without shaderFloat64.
const SPV_NOF64: &[(&str, &[u8])] = &[
    ("attn_merge", include_bytes!("spv_nof64/attn_merge.spv")),
    ("vit_rope", include_bytes!("spv_nof64/vit_rope.spv")),
    ("ink_clip", include_bytes!("spv_nof64/ink_clip.spv")),
    ("kv_store", include_bytes!("spv_nof64/kv_store.spv")),
    ("norm_gate", include_bytes!("spv_nof64/norm_gate.spv")),
    ("quant_q8", include_bytes!("spv_nof64/quant_q8.spv")),
    ("quant_xq", include_bytes!("spv_nof64/quant_xq.spv")),
    ("qsa_pool", include_bytes!("spv_nof64/qsa_pool.spv")),
    ("hc_mix", include_bytes!("spv_nof64/hc_mix.spv")),
    ("rms_norm", include_bytes!("spv_nof64/rms_norm.spv")),
    ("rope_neox", include_bytes!("spv_nof64/rope_neox.spv")),
    ("situ_q", include_bytes!("spv_nof64/situ_q.spv")),
    ("swiglu_q", include_bytes!("spv_nof64/quant_xq.spv")),
];

/// Native Metal kernels (Apple GPUs through MoltenVK): MSL source that MoltenVK compiles in place of SPIR-V
/// (kMVKMagicNumberMSLSourceCode), with the workgroup size set by vkSetWorkgroupSizeMVK since there is no SPIR-V to
/// read it from. The entry point is `main0`; push constants are buffer 0, as SPIRV-Cross lays them out for our SPIR-V.
const MSL: &[(&str, &str, [u32; 3])] = &[
    ("gemm_mma", include_str!("msl/gemm_mma.metal"), [128, 1, 1]),
    ("gemv_q8m", include_str!("msl/gemv_q8m.metal"), [128, 1, 1]),
    ("hc_down", include_str!("msl/hc_down.metal"), [256, 1, 1]),
    ("hc_upmix", include_str!("msl/hc_upmix.metal"), [512, 1, 1]),
];

/// MoltenVK's vkSetWorkgroupSizeMVK, from the libMoltenVK image the Vulkan loader has already loaded (the loader does
/// not dispatch it: its first argument is a shader module, not a dispatchable handle).
#[cfg(target_os = "macos")]
fn mvk_set_workgroup_size() -> Option<unsafe extern "C" fn(u64, u32, u32, u32)> {
    use std::ffi::{c_char, c_void, CStr};
    unsafe extern "C" {
        fn _dyld_image_count() -> u32;
        fn _dyld_get_image_name(i: u32) -> *const c_char;
        fn dlopen(path: *const c_char, mode: i32) -> *mut c_void;
        fn dlsym(h: *mut c_void, sym: *const c_char) -> *mut c_void;
    }
    static F: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let f = *F.get_or_init(|| unsafe {
        for i in 0.._dyld_image_count() {
            let n = _dyld_get_image_name(i);
            if n.is_null() || !CStr::from_ptr(n).to_bytes().ends_with(b"libMoltenVK.dylib") { continue; }
            let h = dlopen(n, 0x1 | 0x10);  // RTLD_LAZY | RTLD_NOLOAD
            if h.is_null() { continue; }
            let s = dlsym(h, c"vkSetWorkgroupSizeMVK".as_ptr());
            if !s.is_null() { return Some(s as usize); }
        }
        None
    });
    f.map(|a| unsafe { std::mem::transmute::<usize, unsafe extern "C" fn(u64, u32, u32, u32)>(a) })
}
#[cfg(not(target_os = "macos"))]
fn mvk_set_workgroup_size() -> Option<unsafe extern "C" fn(u64, u32, u32, u32)> { None }

const SPV: &[(&str, &[u8])] = &[
    ("add", include_bytes!("spv/add.spv")),
    ("argmax_rows", include_bytes!("spv/argmax_rows.spv")),
    ("attn_decode", include_bytes!("spv/attn_decode.spv")),
    ("attn_decode_llama", include_bytes!("spv/attn_decode_llama.spv")),
    ("attn_merge", include_bytes!("spv/attn_merge.spv")),
    ("attn_prefill_64", include_bytes!("spv/attn_prefill_64.spv")),
    ("attn_prefill_dp", include_bytes!("spv/attn_prefill_dp.spv")),
    ("attn_prefill_llama", include_bytes!("spv/attn_prefill_llama.spv")),
    ("attn_prefill_tile", include_bytes!("spv/attn_prefill_tile.spv")),
    ("attn_prefill_tile2", include_bytes!("spv/attn_prefill_tile2.spv")),
    ("attn_prefill_128", include_bytes!("spv/attn_prefill_128.spv")),
    ("attn_prefill_256", include_bytes!("spv/attn_prefill_256.spv")),
    ("conv_silu", include_bytes!("spv/conv_silu.spv")),
    ("conv_seq", include_bytes!("spv/conv_seq.spv")),
    ("conv_state", include_bytes!("spv/conv_state.spv")),
    ("deltanet", include_bytes!("spv/deltanet.spv")),
    ("dequant", include_bytes!("spv/dequant.spv")),
    ("dflash2_conv", include_bytes!("spv/dflash2_conv.spv")),
    ("gemm_f", include_bytes!("spv/gemm_f.spv")),
    ("gemm_f_dp", include_bytes!("spv/gemm_f_dp.spv")),
    ("gemm_f_dp2", include_bytes!("spv/gemm_f_dp2.spv")),
    ("gemm_fs", include_bytes!("spv/gemm_fs.spv")),
    ("gemmi", include_bytes!("spv/gemmi.spv")),
    ("gemmi_16", include_bytes!("spv/gemmi_16.spv")),
    ("gemmi_dp", include_bytes!("spv/gemmi_dp.spv")),
    ("gemmi_s", include_bytes!("spv/gemmi_s.spv")),
    ("gemm_red", include_bytes!("spv/gemm_red.spv")),
    ("gemmi_s_16", include_bytes!("spv/gemmi_s_16.spv")),
    ("gemmi_s2", include_bytes!("spv/gemmi_s2.spv")),
    ("gemmi_s2_16", include_bytes!("spv/gemmi_s2_16.spv")),
    ("gemv_f", include_bytes!("spv/gemv_f.spv")),
    ("gemv_q", include_bytes!("spv/gemv_q.spv")),
    ("gemv_g", include_bytes!("spv/gemv_g.spv")),
    ("hadamard", include_bytes!("spv/hadamard.spv")),
    ("hc_mix", include_bytes!("spv/hc_mix.spv")),
    ("hc_silu", include_bytes!("spv/hc_silu.spv")),
    ("hc_write", include_bytes!("spv/hc_write.spv")),
    ("ink_attn", include_bytes!("spv/ink_attn.spv")),
    ("ink_attn_merge", include_bytes!("spv/ink_attn_merge.spv")),
    ("ink_attn_prefill", include_bytes!("spv/ink_attn_prefill.spv")),
    ("attn_sel", include_bytes!("spv/attn_sel.spv")),
    ("vit_attn", include_bytes!("spv/vit_attn.spv")),
    ("vit_attn_cm", include_bytes!("spv/vit_attn_cm.spv")),
    ("vit_norm", include_bytes!("spv/vit_norm.spv")),
    ("vit_bias", include_bytes!("spv/vit_bias.spv")),
    ("vit_rope", include_bytes!("spv/vit_rope.spv")),
    ("ink_clip", include_bytes!("spv/ink_clip.spv")),
    ("ink_conv", include_bytes!("spv/ink_conv.spv")),
    ("ink_conv_batch", include_bytes!("spv/ink_conv_batch.spv")),
    ("ink_ctrl_gate", include_bytes!("spv/ink_ctrl_gate.spv")),
    ("ink_ctrl_out", include_bytes!("spv/ink_ctrl_out.spv")),
    ("ink_ffn_sum", include_bytes!("spv/ink_ffn_sum.spv")),
    ("ink_mix", include_bytes!("spv/ink_mix.spv")),
    ("ink_route", include_bytes!("spv/ink_route.spv")),
    ("kv_store", include_bytes!("spv/kv_store.spv")),
    ("l2_norm", include_bytes!("spv/l2_norm.spv")),
    ("moe_combine", include_bytes!("spv/moe_combine.spv")),
    ("moe_down_combine", include_bytes!("spv/moe_down_combine.spv")),
    ("moe_combine_seq", include_bytes!("spv/moe_combine_seq.spv")),
    ("moe_gemv_f", include_bytes!("spv/moe_gemv_f.spv")),
    ("moe_gemv_q", include_bytes!("spv/moe_gemv_q.spv")),
    ("moe_gemv_g", include_bytes!("spv/moe_gemv_g.spv")),
    ("moe_down_g", include_bytes!("spv/moe_down_g.spv")),
    ("moe_route", include_bytes!("spv/moe_route.spv")),
    ("norm_gate", include_bytes!("spv/norm_gate.spv")),
    ("ple_conv", include_bytes!("spv/ple_conv.spv")),
    ("ple_gate", include_bytes!("spv/ple_gate.spv")),
    ("quant_q8", include_bytes!("spv/quant_q8.spv")),
    ("quant_xq", include_bytes!("spv/quant_xq.spv")),
    ("qsa_pool", include_bytes!("spv/qsa_pool.spv")),
    ("qsa_score", include_bytes!("spv/qsa_score.spv")),
    ("qsa_select", include_bytes!("spv/qsa_select.spv")),
    ("rms_norm", include_bytes!("spv/rms_norm.spv")),
    ("rope_neox", include_bytes!("spv/rope_neox.spv")),
    ("router_topk", include_bytes!("spv/router_topk.spv")),
    ("ssm_gates", include_bytes!("spv/ssm_gates.spv")),
    ("situ", include_bytes!("spv/situ.spv")),
    ("situ_q", include_bytes!("spv/situ_q.spv")),
    ("softcap", include_bytes!("spv/softcap.spv")),
    ("swiglu", include_bytes!("spv/swiglu.spv")),
    ("swiglu_clamp", include_bytes!("spv/swiglu_clamp.spv")),
    // quant_xq under another name, so that it gets no barrier inside a batch: its output is read after the batch.
    ("swiglu_q", include_bytes!("spv/quant_xq.spv")),
];

/// The device, a scratch buffer of XQ bytes for x quantized by `quant_xq` when an op does that itself, the IQ lookup
/// tables (`iq_tables`), the growable q8 rows for `gemmi` prefill, a fixed q8 buffer for `<= TMAX` graphed forwards,
/// the split-K slices of batched-decode GEMMs (`SPLIT_SCR` bytes, made at first use), and the split partials of decode
/// attention at more than ATT_SPLITS splits (`att_splits`; bytes, made at first use).
pub struct Vk(Arc<Inner>, Buf, Buf, Mutex<(Buf, Option<[u64; 4]>)>, Mutex<(Buf, Option<[u64; 4]>)>, std::sync::OnceLock<Buf>, std::sync::OnceLock<(Buf, usize)>);

/// Split-K scratch of a batched GEMM: ks * nd * rows floats, ks chosen so ks * workgroups <= SPLIT_WG (so it fits:
/// rows <= 64 g0 and nd <= 64 g1). 224, 448 and 896 measured alike at 16 rows; 448 was best at 64.
const SPLIT_WG: usize = 448;
const SPLIT_SCR: usize = SPLIT_WG * 64 * 64 * 4;

/// The IQ lookup tables in one buffer, and the `tables.glsl` that names each at its offset from the buffer's address
/// (spec constants 3 and 4). As GLSL const arrays the tables went to per-thread local memory on NVIDIA, which made
/// IQ2_XS expert GEMVs about 200 times slower than on CUDA.
pub fn iq_tables() -> (Vec<u8>, String) {
    use crate::quant::tables::*;
    let (mut b, mut g) = (Vec::new(), String::from("\
// Generated by vulkan::iq_tables via tests/backend.rs glsl_tables_are_fresh (STRATA_WRITE_TABLES=1).
layout(constant_id = 3) const uint TAB_LO = 0;
layout(constant_id = 4) const uint TAB_HI = 0;
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer Tab64 { uint64_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Tab32 { uint v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer TabI { int v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer TabF { float v[]; };
#define TAB (uint64_t(TAB_LO) | uint64_t(TAB_HI) << 32)
"));
    let mut add = |name: &str, ty: &str, v: Vec<u8>| { g += &format!("#define {name} {ty}(TAB + {}ul).v\n", b.len()); b.extend(v) };
    let le64 = |v: &[u64]| v.iter().flat_map(|x| x.to_le_bytes()).collect();
    let le32 = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect();
    add("iq2xs_grid", "Tab64", le64(&IQ2XS_GRID));
    add("iq2xxs_grid", "Tab64", le64(&IQ2XXS_GRID));
    add("iq2s_grid", "Tab64", le64(&IQ2S_GRID));
    add("iq1s_grid", "Tab64", le64(&IQ1S_GRID));
    add("iq3xxs_grid", "Tab32", le32(&IQ3XXS_GRID));
    add("iq3s_grid", "Tab32", le32(&IQ3S_GRID));
    add("ksigns_iq2xs", "Tab32", le32(&KSIGNS_IQ2XS.map(u32::from)));
    add("kvalues_iq4nl", "TabI", KVALUES_IQ4NL.iter().flat_map(|&x| i32::from(x).to_le_bytes()).collect());
    add("tq_lut", "TabF", crate::quant::TQ_LUT.iter().flatten().flat_map(|x| x.to_le_bytes()).collect());
    (b, g)
}

/// Memory types to allocate from, in order of preference (`Inner::buffer`). Flags: 1 device-local, 2 host-visible,
/// 4 host-coherent, 8 host-cached.
const DEVICE: &[vk::MemoryPropertyFlags] = &[vk::MemoryPropertyFlags::from_raw(1)];
/// Host memory: cached if possible, as CUDA's pinned memory (host reads of uncached memory are slow).
const HOST: &[vk::MemoryPropertyFlags] = &[vk::MemoryPropertyFlags::from_raw(0xe), vk::MemoryPropertyFlags::from_raw(6)];
/// Device memory the host maps through the PCIe BAR, for the CPU expert mailbox. A kernel polling host memory for the
/// worker's answer can keep reading a stale copy (in L2 on NVIDIA) for hundreds of milliseconds, even with an acquire
/// load; device memory written through the BAR is seen at once. Host reads of it are uncached and slow.
const BAR: &[vk::MemoryPropertyFlags] = &[vk::MemoryPropertyFlags::from_raw(7), vk::MemoryPropertyFlags::from_raw(0xe),
    vk::MemoryPropertyFlags::from_raw(6)];
/// `BAR` with VK_AMD_device_coherent_memory: AMD's GPU caches device memory without seeing host writes through the
/// BAR (and holds its own writes from the host), so the mailbox is memory the GPU does not cache (flags 0x40, 0x80).
const BAR_AMD: &[vk::MemoryPropertyFlags] = &[vk::MemoryPropertyFlags::from_raw(0xc7), vk::MemoryPropertyFlags::from_raw(0xc6),
    vk::MemoryPropertyFlags::from_raw(7), vk::MemoryPropertyFlags::from_raw(0xe), vk::MemoryPropertyFlags::from_raw(6)];

/// How long a waiting submit polls its fence before it sleeps in the driver.
const SPIN: std::time::Duration = std::time::Duration::from_micros(300);
/// How long the host waits for a submission before it tells MoE combines still waiting for the CPU worker to give up
/// (err[2], see `Inner::submit`).
const GIVE_UP: std::time::Duration = std::time::Duration::from_secs(1);

/// Bytes of the quantized-x scratch buffer.
const XQ: usize = 4 << 20;

struct Inner {
    _entry: ash::Entry,
    instance: ash::Instance,
    pd: vk::PhysicalDevice,
    dev: ash::Device,
    queue: vk::Queue,
    /// A transfer-only queue (copy engines) for the copies inside `beside`, unless STRATA_VK_NO_TQ; its family and
    /// the compute family, which every buffer is shared between.
    tq: Option<vk::Queue>,
    qfs: [u32; 2],
    /// Timeline semaphores signalled by each compute submit (`State::cval`) and transfer submit (`State::tval`).
    csem: vk::Semaphore,
    tsem: vk::Semaphore,
    mem: vk::PhysicalDeviceMemoryProperties,
    budget: bool,
    /// Device-local bytes freed in the last second: RADV's budget counts them as used until the kernel releases them
    /// (up to half a second later, measured on gfx1201), so `mem_info` adds them back, as the HIP backend does.
    freed: crate::hip::RecentFrees,
    /// `--vram-margin` in bytes (`Backend::set_vram_margin`): device-local VRAM `alloc` keeps free. 0: no floor.
    margin: std::sync::atomic::AtomicUsize,
    /// Integrated GPU (APU sharing unified system LPDDR memory between device and host heaps).
    igpu: bool,
    /// AMD RDNA3 / RDNA3.5 (gfx11xx) or iGPU whose small L2 cache hurts from next-layer MoE prefetch.
    gfx11: bool,
    /// The device runs fixed 64-lane subgroups, split into logical 32-lane warps.
    wave64: bool,
    /// Spike (MoltenVK): small device buffers come from 1 GiB chunks (`Vk::sub`), because MoltenVK makes every
    /// buffer-device-address buffer resident (useResource) on every dispatch, so thousands of buffers cost ~0.25 s a token.
    arena_on: bool,
    arena: Mutex<Option<(Arc<Mem>, vk::Buffer, usize)>>,
    /// No shaderFloat64 (Apple GPUs via MoltenVK): the SPV_NOF64 kernels run instead.
    no_f64: bool,
    /// Apple GPU (MoltenVK): the decode kernel variants tuned for it (`apple_kernels`). STRATA_VK_APPLE=0 forces the
    /// original kernels, =1 the Apple ones on any device.
    apple: bool,
    /// The driver can require a 32-lane subgroup; MoltenVK cannot, but Apple GPUs always run 32 in compute.
    sg_req: bool,
    /// Use double-precision quantizer reciprocals (`RCP_D`, spec constant 13) on AMD devices even in wave32.
    rcp_d: bool,
    /// Decode attention never switches to its long-context kernel (attn_decode_gqa): the AMD proprietary driver gives
    /// NaN from it on Vega. AMD devices off RADV, unless STRATA_ATT_GQA_MIN is set.
    gqa1: bool,
    /// VK_KHR_cooperative_matrix with the 16 x 16 x 16 f16 / f32 shape is enabled (`gemm_f`, `attn_prefill`).
    coop: bool,
    /// Without cooperative matrices: run the tiled `attn_prefill_tile` (one KV-head tile shared by 32 query/head tasks)
    /// when the device allows it. STRATA_VK_DP_OLD=1 keeps the older per-query `attn_prefill_dp`.
    dp_tile: bool,
    /// Int8 cooperative matrix K-dimension (`32` for NVIDIA `16x16x32`, `16` for AMD RDNA3/3.5 `16x16x16`, `0` = off).
    coop_i8: u32,
    /// Without int8 cooperative matrices, GEMMs of quantized weights run as gemmi_dp (int8 dot products), else as
    /// gemm_f_dp (`gemm_raw`): false without hardware int8 dot products, except on RADV.
    dp4: bool,
    /// VK_AMD_device_coherent_memory is enabled (the mailbox uses `BAR_AMD`).
    amd_coherent: bool,
    /// An AMD GPU without it: the CPU expert mailbox cannot work (the GPU caches it), so a timeout names the fix.
    amd_plain: bool,
    /// VK_EXT_conditional_rendering, unless STRATA_VK_NO_COND or its self-test failed: a MoE combine whose wait for
    /// the CPU worker gave up skips the rest of the submission (`skip_rest`), and the host finishes the forward.
    cr: Option<ash::ext::conditional_rendering::Device>,
    /// Specialization constant 0 of kernels that quantize x: llama.cpp q8_K numerics (`--llama-numerics`).
    llama: u32,
    /// Specialization constants 15 and 16 of every kernel: independent K and V cache modes
    /// (0 = f16, 1 = q8, 2 = q4, 3 = q2, 4 = turbo4, 5 = turbo3, 6 = turbo2).
    kv_k_mode: u32,
    kv_v_mode: u32,
    /// `maxComputeSharedMemorySize` of the device (or STRATA_VK_SMEM_LIMIT, a test hook): no pipeline may need more
    /// `Workgroup` bytes than this (`Vk::pipeline`), or the driver accepts it and faults at dispatch (Xid 13 on Volta).
    smem_limit: u32,
    /// Nanoseconds per GPU timestamp tick (`VkPhysicalDeviceLimits::timestampPeriod`).
    ts_period: f32,
    /// STRATA_VK_STATS: print the driver's statistics (registers, ...) of each pipeline as it is created.
    stats: bool,
    /// The one pipeline layout: a 128-byte push constant range (the Vulkan minimum), no descriptor sets.
    layout: vk::PipelineLayout,
    st: Mutex<State>,
}

struct State {
    /// Command buffers for ops outside graphs, recycled after each wait.
    pool: vk::CommandPool,
    spare: Vec<vk::CommandBuffer>,
    /// Submitted since the last wait.
    used: Vec<vk::CommandBuffer>,
    /// Closed command buffers and graph replays queued in execution order for the next `submit`.
    queued: Vec<vk::CommandBuffer>,
    /// The open command buffer.
    cur: Option<vk::CommandBuffer>,
    /// The command buffer with conditional rendering on (`cond_on`), ended before the buffer is.
    cond: Option<vk::CommandBuffer>,
    /// Conditional rendering failed the self-test in `Vk::new`: not used.
    no_cond: bool,
    /// Set by `skip_rest` when a non-fast-path MoE combine (`mb != 0`) uses conditional rendering.
    need_cond: bool,
    /// A MoE combine gave up waiting for the CPU worker since the last `stalled` (see `Backend::stalled`).
    stalled: bool,
    /// Work was submitted since the last wait.
    busy: bool,
    /// Graph command buffers, kept for the backend's life.
    gpool: vk::CommandPool,
    graphs: HashMap<u64, vk::CommandBuffer>,
    /// The graph being recorded; ops go there instead of `cur`.
    rec: Option<vk::CommandBuffer>,
    /// Inside `batch`: dispatches get no barrier after them (except quant_xq, read by the GEMV after it). quant_xq
    /// output has one scratch buffer, so at most one GEMV in a batch may quantize its own input.
    batch: bool,
    /// Inside `beside` (with a transfer queue): staged copies go to `tcur` on the transfer queue, after the compute
    /// submit `bwait` (the work before `beside`).
    beside: bool,
    tpool: vk::CommandPool,
    tcur: Option<vk::CommandBuffer>,
    tspare: Vec<vk::CommandBuffer>,
    tused: Vec<vk::CommandBuffer>,
    /// Bytes copied in `tcur`, from `staging` at `tstart` on.
    tbytes: usize,
    tstart: usize,
    /// Submitted transfer command buffers that may still read `staging`: (start, end, `tsem` value when done). The
    /// copies inside `beside` use `staging` as a ring, waiting only for these; `cstaged`: a compute-queue copy reads
    /// it too (until the next wait).
    tring: std::collections::VecDeque<(usize, usize, u64)>,
    cstaged: bool,
    /// Last values signalled on `csem` and `tsem`; `bwait` as above; the next compute submit waits for `tsem` to
    /// reach `twait` (0: no wait).
    cval: u64,
    tval: u64,
    bwait: u64,
    twait: u64,
    /// `tval` after the last `beside`: the compute submit after the next `beside` waits for it.
    tlag: u64,
    pipes: HashMap<(&'static str, Vec<u32>), vk::Pipeline>,
    fence: vk::Fence,
    staging: (vk::Buffer, vk::DeviceMemory),
    /// Mapped `staging` (a pointer kept as an integer so the state is `Send`).
    map: usize,
    /// Bytes of `staging` that queued host-to-device copies still read; freed by the next wait.
    staged: usize,
    /// `open_cb` calls; `copied` holds its value after the last staged copy and the staged bytes in `cur` not yet
    /// submitted, so `htod` knows when `cur` holds nothing but its own copies.
    ops: usize,
    copied: (usize, usize),
    /// Live buffers by start address: (buffer, bytes).
    bufs: BTreeMap<u64, (vk::Buffer, usize)>,
    /// Host-mapped words: the error that `moe_combine` sets when it gives up waiting for the CPU worker, then the
    /// polls the combines spent waiting since the last wait here (see mb_wait.glsl). Buffer, memory, host pointer,
    /// device address.
    err: (vk::Buffer, vk::DeviceMemory, usize, u64),
    /// STRATA_VK_PROF: timestamps before and after each dispatch outside graphs (its own time, without the copies and
    /// waits before it), names in order, and per-name totals (ns, calls)
    /// printed on drop.
    prof: Option<(vk::QueryPool, Vec<&'static str>, HashMap<&'static str, (u64, usize)>)>,
    /// The prefill position last read from a `step` buffer, and that buffer's address. A host copy into the buffer
    /// clears it, so a chunk reads it once, not once per layer.
    step_pos: Option<(u64, usize)>,
}

/// Owner of one `Buf`: the buffer and its memory, freed on drop.
struct Mem { vk: Arc<Inner>, buf: vk::Buffer, mem: vk::DeviceMemory, addr: u64, device_bytes: usize }

impl Drop for Mem {
    fn drop(&mut self) {
        let mut st = self.vk.st();
        let _ = self.vk.flush(&mut st); // queued work may still use the buffer
        st.bufs.remove(&self.addr);
        // Host buffers are mapped in `buf` (`device_bytes` 0): unmapping precedes the free.
        if self.device_bytes == 0 { unsafe { self.vk.dev.unmap_memory(self.mem) }; }
        unsafe { self.vk.dev.destroy_buffer(self.buf, None); self.vk.dev.free_memory(self.mem, None) }
        self.vk.freed.note(self.device_bytes);
    }
}

impl Drop for Inner {
    fn drop(&mut self) {
        let st = self.st.get_mut().unwrap_or_else(|e| e.into_inner());
        if let Some((_, _, tot)) = &st.prof {
            let scale = self.ts_period as f64;
            let mut v: Vec<_> = tot.iter().collect(); v.sort_by_key(|x| std::cmp::Reverse(x.1.0));
            let all: f64 = v.iter().filter(|(k, _)| **k != "_barrier_gap").map(|x| x.1.0 as f64 * scale).sum();
            eprintln!("vulkan prof (timestampPeriod = {:.2} ns, active kernel sum = {:.2} ms):", self.ts_period, all / 1e6);
            for (n, (ticks, c)) in v {
                let ns = *ticks as f64 * scale;
                eprintln!("prof {n:24} {:9.2} ms {:5.1}% {c:7} calls {:8.2} us", ns / 1e6, ns * 100.0 / all.max(1.0), ns / 1e3 / (*c).max(1) as f64);
            }
        }
        unsafe {
            let _ = self.dev.device_wait_idle();
            self.dev.destroy_buffer(st.staging.0, None);
            self.dev.free_memory(st.staging.1, None);
            self.dev.destroy_buffer(st.err.0, None);
            self.dev.free_memory(st.err.1, None);
            if let Some((qp, ..)) = &st.prof { self.dev.destroy_query_pool(*qp, None) }
            self.dev.destroy_fence(st.fence, None);
            self.dev.destroy_command_pool(st.pool, None);
            self.dev.destroy_command_pool(st.gpool, None);
            self.dev.destroy_command_pool(st.tpool, None);
            self.dev.destroy_semaphore(self.csem, None);
            self.dev.destroy_semaphore(self.tsem, None);
            for &p in st.pipes.values() { self.dev.destroy_pipeline(p, None) }
            self.dev.destroy_pipeline_layout(self.layout, None);
            self.dev.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

/// Why `pd` cannot run the kernels, if it cannot.
fn unusable(instance: &ash::Instance, pd: vk::PhysicalDevice) -> Option<String> {
    let mut sg = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
    let mut p11 = vk::PhysicalDeviceVulkan11Properties::default();
    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut sg).push_next(&mut p11);
    unsafe { instance.get_physical_device_properties2(pd, &mut p2) };
    let p = p2.properties;
    if p.device_type == vk::PhysicalDeviceType::CPU { return Some("a CPU device".into()); }
    if p.api_version < vk::API_VERSION_1_3 { return Some("Vulkan 1.3 is needed".into()); }
    if !((sg.min_subgroup_size..=sg.max_subgroup_size).contains(&32) && sg.required_subgroup_size_stages.contains(vk::ShaderStageFlags::COMPUTE))
        && !(sg.min_subgroup_size == 64 && sg.max_subgroup_size == 64 && p11.subgroup_size == 64)
        && !(sg.max_subgroup_size == 32 && p11.subgroup_size == 32) {
        return Some(format!("subgroup size 32 or fixed size 64 is needed (it has {}-{})", sg.min_subgroup_size, sg.max_subgroup_size));
    }
    let ops = vk::SubgroupFeatureFlags::ARITHMETIC | vk::SubgroupFeatureFlags::SHUFFLE;
    if !p11.subgroup_supported_operations.contains(ops) || !p11.subgroup_supported_stages.contains(vk::ShaderStageFlags::COMPUTE) {
        return Some("subgroup arithmetic and shuffle in compute shaders are needed".into());
    }
    let (mut f11, mut f12, mut f13) = Default::default();
    let mut f = features(&mut f11, &mut f12, &mut f13);
    unsafe { instance.get_physical_device_features2(pd, &mut f) };
    let (int16, int64) = (f.features.shader_int16, f.features.shader_int64);
    let missing: Vec<_> = [
        ("shaderInt16", int16), ("shaderInt64", int64), ("storageBuffer16BitAccess", f11.storage_buffer16_bit_access),
        ("bufferDeviceAddress", f12.buffer_device_address), ("storageBuffer8BitAccess", f12.storage_buffer8_bit_access),
        ("shaderInt8", f12.shader_int8), ("shaderFloat16", f12.shader_float16), ("vulkanMemoryModel", f12.vulkan_memory_model),
        ("vulkanMemoryModelDeviceScope", f12.vulkan_memory_model_device_scope),
        ("subgroupSizeControl", f13.subgroup_size_control), ("computeFullSubgroups", f13.compute_full_subgroups),
        ("shaderIntegerDotProduct", f13.shader_integer_dot_product),
    ].into_iter().filter(|f| f.1 == vk::FALSE).map(|f| f.0).collect();
    (!missing.is_empty()).then(|| format!("missing {}", missing.join(", ")))
}

/// Feature chain for querying (all false) or enabling (filled by the caller).
fn features<'a>(f11: &'a mut vk::PhysicalDeviceVulkan11Features<'static>, f12: &'a mut vk::PhysicalDeviceVulkan12Features<'static>,
                f13: &'a mut vk::PhysicalDeviceVulkan13Features<'static>) -> vk::PhysicalDeviceFeatures2<'a> {
    vk::PhysicalDeviceFeatures2::default().push_next(f11).push_next(f12).push_next(f13)
}

impl Vk {
    /// The usable GPU with index `device` (`backend::device_order`). Fails with "Vulkan init" (and the reasons) when there is none.
    pub fn new(device: usize) -> anyhow::Result<Vk> {
        let (kv_k_mode, kv_v_mode) = (crate::cuda::kv_k_mode(), crate::cuda::kv_v_mode());
        // ponytail: Vulkan turbo gave wrong text on Qwen3-4B (RTX 3060) and its hd 128 prefill needs 64000 B of shared
        // memory; refused until fixed, `STRATA_VK_TURBO=1` opens it for tests.
        ensure!((kv_k_mode < 4 && kv_v_mode < 4) || std::env::var_os("STRATA_VK_TURBO").is_some(),
            "--kv turbo* is not ready on Vulkan yet; use the CUDA backend or --kv q8/q4");
        ensure!(!(crate::cuda::kv_mode() > 0 && crate::cuda::llama_numerics()), "--kv q8/q4/turbo* does not combine with --llama-numerics (its attention reads f16 KV)");
        // RADV hides VK_AMD_device_coherent_memory on RDNA4 (RX 9000) unless this driconf option is set, and without
        // it the GPU caches the CPU expert mailbox: MoE combines miss the worker's answer and wait until they give up.
        // Mesa reads the option from the environment when the device is created; other drivers ignore it.
        if std::env::var_os("radv_device_coherent_memory").is_none() { unsafe { std::env::set_var("radv_device_coherent_memory", "true") } }
        // MoltenVK with Metal argument buffers (its default) ends the Metal compute encoder at every
        // vkCmdPipelineBarrier, ~1500 a decode token here; without them a compute-to-compute memory barrier is a no-op
        // (its compute encoders are MTLDispatchTypeSerial, which already orders dispatches). M2 Max decode 12 -> 28 tok/s,
        // identical output. MoltenVK reads it at instance creation; an explicit setting wins.
        #[cfg(target_os = "macos")]
        if std::env::var_os("MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS").is_none() { unsafe { std::env::set_var("MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS", "0") } }
        let entry = unsafe { ash::Entry::load() }.context("Vulkan init")?;
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        // macOS (MoltenVK) is a portability driver: the loader lists it only with VK_KHR_portability_enumeration.
        let portability = unsafe { entry.enumerate_instance_extension_properties(None) }.unwrap_or_default().iter()
            .any(|e| e.extension_name_as_c_str() == Ok(ash::khr::portability_enumeration::NAME));
        let iexts = if portability { vec![ash::khr::portability_enumeration::NAME.as_ptr()] } else { vec![] };
        let iflags = if portability { vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR } else { vk::InstanceCreateFlags::empty() };
        let instance = unsafe { entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app)
            .enabled_extension_names(&iexts).flags(iflags), None) }
            .context("Vulkan init")?;
        let mut usable = vec![];
        let mut why = vec![];
        for pd in unsafe { instance.enumerate_physical_devices() }.unwrap_or_default() {
            let p = unsafe { instance.get_physical_device_properties(pd) };
            let name = p.device_name_as_c_str().map_or("?".into(), |s| s.to_string_lossy().into_owned());
            match unusable(&instance, pd) { None => usable.push((pd, name, p.device_type)), Some(w) => why.push(format!("{name}: {w}")) }
        }
        // Discrete GPUs first (stable), so device 0 is the dedicated card, not an integrated GPU that comes first in the driver's list.
        usable.sort_by_key(|u| match u.2 { vk::PhysicalDeviceType::DISCRETE_GPU => 0, vk::PhysicalDeviceType::INTEGRATED_GPU => 1, _ => 2 });
        let usable: Vec<_> = usable.into_iter().map(|u| (u.0, u.1)).collect();
        // `device` counts as CUDA does where CUDA knows the cards, so that an index is the same card on both backends:
        // CUDA puts the fastest card first and Vulkan does not, so device 1 of a run that fell back from CUDA to
        // Vulkan for that device only was the card device 0 already ran on.
        let ids: Vec<_> = usable.iter().map(|u| {
            let mut id = vk::PhysicalDeviceIDProperties::default();
            unsafe { instance.get_physical_device_properties2(u.0, &mut vk::PhysicalDeviceProperties2::default().push_next(&mut id)) };
            id.device_uuid
        }).collect();
        let pick = crate::backend::device_order(&crate::cuda::device_uuids(), &ids).get(device).copied().flatten();
        let Some((pd, name)) = pick.map(|i| usable[i].clone()) else {
            unsafe { instance.destroy_instance(None) };
            return Err(anyhow!("no usable Vulkan device {device} ({} usable; {})", usable.len(), why.join("; "))).context("Vulkan init");
        };
        crate::say!("vulkan device {device}: {name}");
        // ponytail: the instance leaks if device setup below fails; it is a one-time startup error.
        let mut sg = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
        unsafe { instance.get_physical_device_properties2(pd, &mut vk::PhysicalDeviceProperties2::default().push_next(&mut sg)) };
        let wave64 = sg.min_subgroup_size == 64;
        let qf = unsafe { instance.get_physical_device_queue_family_properties(pd) }.iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE)).context("no compute queue")? as u32;
        let dexts = unsafe { instance.enumerate_device_extension_properties(pd) }?;
        let has = |n: &std::ffi::CStr| dexts.iter().any(|e| e.extension_name_as_c_str() == Ok(n));
        let budget = has(ash::ext::memory_budget::NAME);
        let mut exts = if budget { vec![ash::ext::memory_budget::NAME.as_ptr()] } else { vec![] };
        // 16 x 16 x 16 f16 products summed in f32 and 16 x 16 x 32 int8 ones summed in int32, per subgroup: the
        // mma.sync shapes of the CUDA kernels.
        // AMD RDNA has the f16 shape but int8 only as 16 x 16 x 16, so its gemmi runs without them.
        let cm = ash::khr::cooperative_matrix::Instance::new(&entry, &instance);
        let props = if has(ash::khr::cooperative_matrix::NAME) { unsafe { cm.get_physical_device_cooperative_matrix_properties(pd) }
            .unwrap_or_default() } else { vec![] };
        let shape = |k, ab, cr| props.iter().any(|c| (c.m_size, c.n_size, c.k_size) == (16, 16, k) && c.scope == vk::ScopeKHR::SUBGROUP
            && c.a_type == ab && c.b_type == ab && c.c_type == cr && c.result_type == cr);
        let coop = !wave64 && shape(16, vk::ComponentTypeKHR::FLOAT16, vk::ComponentTypeKHR::FLOAT32)
            && std::env::var_os("STRATA_VK_NO_COOP").is_none();  // STRATA_VK_NO_COOP: run the kernels for devices without them
        let coop_i8 = if !coop || std::env::var_os("STRATA_VK_NO_COOP_I8").is_some() { 0 }
            else if shape(32, vk::ComponentTypeKHR::SINT8, vk::ComponentTypeKHR::SINT32) { 32 }
            else if shape(16, vk::ComponentTypeKHR::SINT8, vk::ComponentTypeKHR::SINT32) { 16 }
            else { 0 };
        // Without int8 cooperative matrices the int8 GEMM (gemmi_dp) sums with dotPacked4x8EXT. A device without a
        // 4 x int8 dot instruction (Vega 10 / gfx900: it came with gfx906) has the driver emulate it. The AMD
        // proprietary driver does that so slowly that its float GEMM is 11x faster there (issue #133: prefill 30 vs
        // 340 tok/s on a Vega 56), so gemm_raw takes gemm_f_dp, as llama.cpp does. RADV keeps gemmi_dp there, as before
        // 1.4.2: since gemm_f_dp became the default, a Vega 64 hangs in long agentic runs (issue #148). STRATA_VK_DP4=0
        // or 1 overrides the choice.
        let mut idp = vk::PhysicalDeviceShaderIntegerDotProductProperties::default();
        let mut drv = vk::PhysicalDeviceDriverProperties::default();
        unsafe { instance.get_physical_device_properties2(pd, &mut vk::PhysicalDeviceProperties2::default().push_next(&mut idp).push_next(&mut drv)) };
        let dp4 = match std::env::var("STRATA_VK_DP4").ok().as_deref() {
            Some("0") => false,
            Some(_) => true,
            None => idp.integer_dot_product4x8_bit_packed_signed_accelerated != 0 || drv.driver_id == vk::DriverId::MESA_RADV,
        };
        // The tiled fallback needs a 1024-thread workgroup and 32 KB of shared memory (see attn_prefill_tile.comp).
        let dev_props = unsafe { instance.get_physical_device_properties(pd) };
        let limits = dev_props.limits;
        let igpu = dev_props.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU;
        let name_up = name.to_ascii_uppercase();
        let gfx11 = dev_props.vendor_id == 0x1002 && (igpu || (coop && coop_i8 != 32)
            || ["GFX11", "STRIX", "PHOENIX", "KRACKAN", "NAVI3", "RADEON 8", "RADEON 7", "RX 7"]
                .iter().any(|k| name_up.contains(k)));
        let dp_tile = !coop && limits.max_compute_work_group_invocations >= 1024 && limits.max_compute_shared_memory_size >= 32 << 10
            && std::env::var_os("STRATA_VK_DP_OLD").is_none();
        if coop { exts.push(ash::khr::cooperative_matrix::NAME.as_ptr()) }
        // A portability (MoltenVK) device must have VK_KHR_portability_subset enabled when it lists it.
        let portability = has(ash::khr::portability_subset::NAME);
        if portability { exts.push(ash::khr::portability_subset::NAME.as_ptr()) }
        let arena_on = (portability || std::env::var_os("STRATA_VK_ARENA").is_some()) && std::env::var_os("STRATA_VK_NO_ARENA").is_none();
        let mut fdc = vk::PhysicalDeviceCoherentMemoryFeaturesAMD::default();
        let amd_coherent = has(ash::amd::device_coherent_memory::NAME) && {
            unsafe { instance.get_physical_device_features2(pd, &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut fdc)) };
            fdc.device_coherent_memory == vk::TRUE
        };
        if amd_coherent { exts.push(ash::amd::device_coherent_memory::NAME.as_ptr()) }
        let amd_plain = !amd_coherent && unsafe { instance.get_physical_device_properties(pd) }.vendor_id == 0x1002;
        if amd_plain { crate::say!("warning: this AMD GPU has no VK_AMD_device_coherent_memory; experts on the CPU will make decode slow (the GPU \
            does not see the CPU worker's answers in time)"); }
        let mut fcr = vk::PhysicalDeviceConditionalRenderingFeaturesEXT::default();
        let cond = has(ash::ext::conditional_rendering::NAME) && std::env::var_os("STRATA_VK_NO_COND").is_none() && {
            unsafe { instance.get_physical_device_features2(pd, &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut fcr)) };
            fcr.conditional_rendering == vk::TRUE
        };
        if cond { exts.push(ash::ext::conditional_rendering::NAME.as_ptr()) }
        let mut fcr = vk::PhysicalDeviceConditionalRenderingFeaturesEXT::default().conditional_rendering(true);
        let stats = std::env::var_os("STRATA_VK_STATS").is_some() && has(ash::khr::pipeline_executable_properties::NAME);
        if stats { exts.push(ash::khr::pipeline_executable_properties::NAME.as_ptr()) }
        let mut fstats = vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default().pipeline_executable_info(true);
        let mut fcoop = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
        let mut f11 = vk::PhysicalDeviceVulkan11Features::default().storage_buffer16_bit_access(true);
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default().buffer_device_address(true)
            .storage_buffer8_bit_access(true).timeline_semaphore(true).shader_int8(true).shader_float16(true).vulkan_memory_model(true).vulkan_memory_model_device_scope(true);
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default().subgroup_size_control(true).compute_full_subgroups(true)
            .shader_integer_dot_product(true);
        let mut f = features(&mut f11, &mut f12, &mut f13);
        f.features.shader_int16 = vk::TRUE;
        f.features.shader_int64 = vk::TRUE;
        let mut fq = vk::PhysicalDeviceFeatures2::default();
        unsafe { instance.get_physical_device_features2(pd, &mut fq) };
        let no_f64 = fq.features.shader_float64 == vk::FALSE;
        if no_f64 { crate::say!("vulkan: no shaderFloat64; f32 RoPE / reciprocal kernels (spike)"); }
        let sg_req = sg.required_subgroup_size_stages.contains(vk::ShaderStageFlags::COMPUTE);
        f.features.shader_float64 = if no_f64 { vk::FALSE } else { vk::TRUE };
        if coop { f = f.push_next(&mut fcoop) }
        if stats { f = f.push_next(&mut fstats) }
        if amd_coherent { f = f.push_next(&mut fdc) }
        if cond { f = f.push_next(&mut fcr) }
        let prio = [1.0];
        let tf = unsafe { instance.get_physical_device_queue_family_properties(pd) }.iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::TRANSFER) && !q.queue_flags.intersects(vk::QueueFlags::COMPUTE | vk::QueueFlags::GRAPHICS))
            .filter(|_| std::env::var_os("STRATA_VK_NO_TQ").is_none()).map(|i| i as u32);
        // STRATA_VK_PRIORITY=low|medium|high: the compute queue's global priority, so a desktop on the same GPU stays
        // smooth (low). Without the driver extension it is ignored with a warning.
        let gp = std::env::var("STRATA_VK_PRIORITY").ok().and_then(|v| match v.as_str() {
            "low" => Some(vk::QueueGlobalPriorityKHR::LOW),
            "medium" => Some(vk::QueueGlobalPriorityKHR::MEDIUM),
            "high" => Some(vk::QueueGlobalPriorityKHR::HIGH),
            _ => { crate::say!("warning: STRATA_VK_PRIORITY={v} is not low, medium or high; ignored"); None }
        });
        let gp_ext = [ash::khr::global_priority::NAME, ash::ext::global_priority::NAME].into_iter().find(|n| has(n));
        if gp.is_some() && gp_ext.is_none() { crate::say!("warning: this driver has no queue priorities; STRATA_VK_PRIORITY ignored"); }
        let gp = gp.filter(|_| gp_ext.is_some());
        let mut gpi = vk::DeviceQueueGlobalPriorityCreateInfoKHR::default().global_priority(gp.unwrap_or(vk::QueueGlobalPriorityKHR::MEDIUM));
        let mut qi: Vec<_> = [qf].into_iter().chain(tf).map(|f| vk::DeviceQueueCreateInfo::default().queue_family_index(f).queue_priorities(&prio)).collect();
        let base_exts = exts.len();
        if let (Some(_), Some(n)) = (gp, gp_ext) { qi[0] = qi[0].push_next(&mut gpi); exts.push(n.as_ptr()); }
        let mut dev = unsafe { instance.create_device(pd, &vk::DeviceCreateInfo::default().queue_create_infos(&qi)
            .enabled_extension_names(&exts).push_next(&mut f), None) };
        if gp.is_some() && dev.is_err() {
            // High priority may need privileges (VK_ERROR_NOT_PERMITTED): the default queue then.
            crate::say!("warning: the driver refused STRATA_VK_PRIORITY ({:?}); default priority", dev.as_ref().err().unwrap());
            qi[0] = vk::DeviceQueueCreateInfo::default().queue_family_index(qf).queue_priorities(&prio);
            exts.truncate(base_exts);
            dev = unsafe { instance.create_device(pd, &vk::DeviceCreateInfo::default().queue_create_infos(&qi)
                .enabled_extension_names(&exts).push_next(&mut f), None) };
        }
        let dev = dev.with_context(|| format!("create device {name}"))?;
        let queue = unsafe { dev.get_device_queue(qf, 0) };
        let tq = tf.map(|f| unsafe { dev.get_device_queue(f, 0) });
        let tpool = unsafe { dev.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(tf.unwrap_or(qf)), None) }?;
        let mut sti = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let csem = unsafe { dev.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut sti), None) }?;
        let tsem = unsafe { dev.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut sti), None) }?;
        let mem = unsafe { instance.get_physical_device_memory_properties(pd) };
        // Workgroup shared memory of a pipeline may not exceed this. Volta has 48 KB: gemmi_dp's KS = 16
        // specialization needs exactly 49152 (the 49168-byte request of the pre-fix gemmi_dp crossed it and lost the
        // device with Xid 13). STRATA_VK_SMEM_LIMIT pretends the device reports another value, so a test can exercise
        // the refusal without a doctored shader.
        let mut smem_limit = unsafe { instance.get_physical_device_properties(pd) }.limits.max_compute_shared_memory_size;
        // The AMD proprietary driver on Windows reports 32768 on RDNA3/4 cards (cooperative matrices) and on GCN (Vega,
        // issue #133), which really have 64 KB (issue #20; vulkaninfo agrees with the driver, Linux RADV reports 65536).
        // No kernel needs more than 49152.
        let mut drv = vk::PhysicalDeviceDriverProperties::default();
        unsafe { instance.get_physical_device_properties2(pd, &mut vk::PhysicalDeviceProperties2::default().push_next(&mut drv)) };
        if drv.driver_id == vk::DriverId::AMD_PROPRIETARY && smem_limit == 32768 { smem_limit = 49152; }
        if let Ok(v) = std::env::var("STRATA_VK_SMEM_LIMIT") { smem_limit = v.parse().context("STRATA_VK_SMEM_LIMIT")?; }
        let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(qf);
        let pool = unsafe { dev.create_command_pool(&pool_info, None) }?;
        let gpool = unsafe { dev.create_command_pool(&pool_info, None) }?;
        let fence = unsafe { dev.create_fence(&vk::FenceCreateInfo::default(), None) }?;
        let pc = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(128)];
        let layout = unsafe { dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pc), None) }?;
        let st = State { pool, spare: vec![], used: vec![], queued: vec![], cur: None, cond: None, no_cond: false, need_cond: false, stalled: false, busy: false, gpool, graphs: HashMap::new(), rec: None, batch: false, beside: false, tpool, tcur: None,
            tspare: vec![], tused: vec![], tbytes: 0, tstart: 0, tring: Default::default(), cstaged: false, cval: 0, tval: 0, bwait: 0, twait: 0, tlag: 0,
            pipes: HashMap::new(), fence, staging: Default::default(), map: 0, staged: 0, ops: 0, copied: (0, 0), bufs: BTreeMap::new(), err: Default::default(),
            prof: if std::env::var_os("STRATA_VK_PROF").is_some() { Some((unsafe { dev.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(65536), None) }?, vec![], HashMap::new())) } else { None }, step_pos: None };
        let cr = cond.then(|| ash::ext::conditional_rendering::Device::new(&instance, &dev));
        let ts_period = limits.timestamp_period;
        let rcp_d = dev_props.vendor_id == 0x1002;
        let apple = match std::env::var("STRATA_VK_APPLE").ok().as_deref() {
            Some("0") => false,
            Some("1") => true,
            _ => dev_props.vendor_id == 0x106b,
        };
        let gqa1 = rcp_d && drv.driver_id != vk::DriverId::MESA_RADV && std::env::var_os("STRATA_ATT_GQA_MIN").is_none();
        let inner = Inner { _entry: entry, instance, pd, dev, queue, tq, qfs: [qf, tf.unwrap_or(qf)], csem, tsem, mem, budget, freed: Default::default(), margin: Default::default(), igpu, gfx11, wave64, arena_on, arena: Mutex::new(None), no_f64, apple, sg_req, rcp_d, gqa1, coop, dp_tile, coop_i8, dp4, amd_coherent, amd_plain, cr, llama: crate::cuda::llama_numerics() as u32, kv_k_mode, kv_v_mode, smem_limit, ts_period, stats, layout, st: Mutex::new(st) };
        let staging = inner.buffer(STAGING, HOST)?;
        let map = unsafe { inner.dev.map_memory(staging.1, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) };
        let mut st = inner.st();
        st.staging = staging;
        st.map = map? as usize;
        // In mailbox memory: the GPU must see the host's give-up word (err[2]) at once, as it sees the worker's answers.
        let (b, m) = inner.buffer(12, if inner.amd_coherent { BAR_AMD } else { BAR })?;
        let p = unsafe { inner.dev.map_memory(m, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }?;
        unsafe { (p as *mut [u32; 3]).write_volatile([0, 0, 0]) };
        st.err = (b, m, p as usize, unsafe { inner.dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(b)) });
        drop(st);
        let mut v = Vk(
            Arc::new(inner),
            Buf::new(0, 0, ()),
            Buf::new(0, 0, ()),
            Mutex::new((Buf::new(0, 0, ()), None)),
            Mutex::new((Buf::new(0, 0, ()), None)),
            Default::default(),
            Default::default(),
        );
        v.1 = v.buf(XQ, DEVICE)?.0;
        v.4.lock().unwrap().0 = v.alloc(1 << 20)?;
        let t = iq_tables().0;
        v.2 = v.alloc(t.len())?;
        v.htod(&t, &v.2, 0)?;
        if v.0.cr.is_some() && !v.cond_test()? {
            v.0.st().no_cond = true;
            crate::say!("note: Vulkan conditional rendering failed its self-test; a CPU expert worker that is slow on \
                a layer will be an error");
        }
        // One line with what the device has, so a pasted bug report shows it.
        let mut drv = vk::PhysicalDeviceDriverProperties::default();
        unsafe { v.0.instance.get_physical_device_properties2(v.0.pd, &mut vk::PhysicalDeviceProperties2::default().push_next(&mut drv)) };
        let s = |c: &[std::ffi::c_char]| unsafe { std::ffi::CStr::from_ptr(c.as_ptr()) }.to_string_lossy().into_owned();
        let yn = |b: bool| if b { "yes" } else { "no" };
        let amd = if v.0.amd_plain || v.0.amd_coherent { format!(", device-coherent memory {}", yn(v.0.amd_coherent)) } else { String::new() };
        let i8_s = match v.0.coop_i8 { 32 => "yes (16x16x32)", 16 => "yes (16x16x16)", _ => "no" };
        let igpu_s = if v.0.igpu { ", iGPU unified" } else { "" };
        crate::detail!("vulkan: {name} ({} {}){amd}{igpu_s}, cooperative matrix f16 {} int8 {i8_s}, int8 dot product {}, conditional rendering {}, maxComputeSharedMemorySize {}",
            s(&drv.driver_name), s(&drv.driver_info), yn(v.0.coop), yn(v.0.dp4), yn(v.0.cr.is_some() && !v.0.st().no_cond), v.0.smem_limit);
        if !v.0.coop { crate::detail!("vulkan: prefill attention: {} (no cooperative matrices)", if v.0.dp_tile { "tiled" } else { "per-query" }); }
        Ok(v)
    }

    /// Whether conditional rendering skips dispatches after a nonzero error word and runs them after a zero one.
    fn cond_test(&self) -> anyhow::Result<bool> {
        let (mk, p) = self.buf(16, HOST)?;
        let p = p.cast::<f32>();
        unsafe { p.write_volatile(1.0) };
        let (one, err) = (mk.addr(), self.0.st().err.3);
        self.add(err, one, 1)?;  // err = bits of 1.0, nonzero
        self.0.skip_rest(&mut self.0.st())?;
        self.add(one + 4, one, 1)?;
        self.sync()?;
        let stalled = self.stalled();
        let skipped = unsafe { p.add(1).read_volatile() } == 0.0 && stalled;
        self.0.skip_rest(&mut self.0.st())?;
        self.add(one + 8, one, 1)?;
        self.sync()?;
        Ok(skipped && unsafe { p.add(2).read_volatile() } == 1.0 && !self.stalled())
    }
}

impl Inner {
    fn st(&self) -> MutexGuard<'_, State> { self.st.lock().unwrap_or_else(|e| e.into_inner()) }

    /// A buffer usable by kernels (device address) and copies, of at least `bytes`, in the first memory of `wants`
    /// (`DEVICE`, `HOST` or `BAR`) there is.
    fn buffer(&self, bytes: usize, wants: &[vk::MemoryPropertyFlags]) -> anyhow::Result<(vk::Buffer, vk::DeviceMemory)> {
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
            | if self.cr.is_some() { vk::BufferUsageFlags::CONDITIONAL_RENDERING_EXT } else { vk::BufferUsageFlags::empty() };
        let size = bytes.max(1).next_multiple_of(4) as u64;
        let mut bi = vk::BufferCreateInfo::default().size(size).usage(usage);
        if self.tq.is_some() { bi = bi.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(&self.qfs); }
        let buf = unsafe { self.dev.create_buffer(&bi, None) }?;
        let req = unsafe { self.dev.get_buffer_memory_requirements(buf) };
        // Memory the GPU does not cache (AMD flags 0xc0) only when asked for: it would be slow for anything else.
        // Unified memory (Apple via MoltenVK): every host-visible type is also device-local, so a host buffer takes one.
        let uma = (0..self.mem.memory_type_count as usize).map(|i| self.mem.memory_types[i].property_flags)
            .filter(|f| f.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)).all(|f| f.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL));
        let ok = |f: vk::MemoryPropertyFlags, want| f.contains(want) && (f & vk::MemoryPropertyFlags::from_raw(0xc0) & !want).is_empty()
            && (uma || !f.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL) || want.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL));
        // On an iGPU, device-local and GTT heaps live in the same LPDDR: fall back to HOST if DEVICE heap is full.
        let candidates: Vec<vk::MemoryPropertyFlags> = if wants == DEVICE && self.igpu {
            wants.iter().chain(HOST.iter()).copied().collect()
        } else {
            wants.to_vec()
        };
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut last_err = anyhow::anyhow!("no matching memory type for {bytes} bytes");
        let mut mem_ok = None;
        'outer: for want in candidates {
            for i in 0..self.mem.memory_type_count {
                if req.memory_type_bits & (1 << i) != 0 && ok(self.mem.memory_types[i as usize].property_flags, want) {
                    match unsafe {
                        self.dev.allocate_memory(
                            &vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(i).push_next(&mut flags),
                            None,
                        )
                    } {
                        Ok(m) => { mem_ok = Some(m); break 'outer; }
                        Err(e) => last_err = anyhow::Error::from(e).context(format!("allocate {bytes} bytes")),
                    }
                }
            }
        }
        let mem = match mem_ok { Some(m) => m, None => { unsafe { self.dev.destroy_buffer(buf, None) }; return Err(last_err); } };
        unsafe { self.dev.bind_buffer_memory(buf, mem, 0) }?;
        Ok((buf, mem))
    }

    /// Where ops record: the graph being recorded, else the open command buffer.
    fn cb(&self, st: &mut State) -> anyhow::Result<vk::CommandBuffer> {
        match st.rec { Some(c) => Ok(c), None => self.open_cb(st) }
    }

    /// The open command buffer, begun if needed.
    fn open_cb(&self, st: &mut State) -> anyhow::Result<vk::CommandBuffer> {
        st.ops += 1;
        if let Some(c) = st.cur { return Ok(c); }
        let c = match st.spare.pop() { Some(c) => c, None => unsafe { self.dev.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default().command_pool(st.pool).command_buffer_count(1)) }?[0] };
        unsafe { self.dev.begin_command_buffer(c, &vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)) }?;
        st.cur = Some(c);
        if st.need_cond { self.cond_on(st, c); }
        Ok(c)
    }

    /// Orders everything recorded so far before what follows (`HOST`: also before host reads).
    fn barrier(&self, cb: vk::CommandBuffer, host: bool) {
        VK_BARRIERS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let all = vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER;
        let (dst, dst_access) = if host { (vk::PipelineStageFlags::HOST, vk::AccessFlags::HOST_READ) } else {
            (all, vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE)
        };
        let m = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(dst_access);
        unsafe { self.dev.cmd_pipeline_barrier(cb, all, dst, vk::DependencyFlags::empty(), &[m], &[], &[]) }
    }

    /// After a MoE combine that may give up waiting for the CPU worker: the dispatches `cb` records next run only
    /// while the error word is 0, so nothing after a combine that gave up runs until the host has seen it (no-op
    /// without conditional rendering). Every compute command buffer starts this way too, for the submissions after.
    fn skip_rest(&self, st: &mut State) -> anyhow::Result<()> {
        st.need_cond = true;
        let cb = self.cb(st)?;
        self.end_cond(st, cb);
        self.cond_on(st, cb);
        Ok(())
    }

    fn cond_on(&self, st: &mut State, cb: vk::CommandBuffer) {
        let Some(cr) = self.cr.as_ref().filter(|_| !st.no_cond) else { return };
        let m = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::CONDITIONAL_RENDERING_READ_EXT);
        unsafe {
            self.dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::CONDITIONAL_RENDERING_EXT,
                vk::DependencyFlags::empty(), &[m], &[], &[]);
            (cr.fp().cmd_begin_conditional_rendering_ext)(cb, &vk::ConditionalRenderingBeginInfoEXT::default().buffer(st.err.0)
                .flags(vk::ConditionalRenderingFlagsEXT::INVERTED));
        }
        st.cond = Some(cb);
    }

    /// End conditional rendering in `cb` if it is on there (before ending `cb`).
    fn end_cond(&self, st: &mut State, cb: vk::CommandBuffer) {
        if st.cond == Some(cb) {
            unsafe { (self.cr.as_ref().unwrap().fp().cmd_end_conditional_rendering_ext)(cb) };
            st.cond = None;
        }
    }

    /// Close `st.cur` if open and append it (plus `graph` if given) to `st.queued` in order.
    fn enqueue_cb(&self, st: &mut State, graph: Option<vk::CommandBuffer>) -> anyhow::Result<()> {
        if let Some(c) = st.cur.take() {
            st.copied.1 = 0;
            self.end_cond(st, c);
            unsafe { self.dev.end_command_buffer(c) }?;
            st.used.push(c);
            st.queued.push(c);
        }
        st.queued.extend(graph);
        Ok(())
    }

    /// Submit the open command buffer, then `graph`; with `wait`, wait for all submitted work.
    fn submit(&self, st: &mut State, graph: Option<vk::CommandBuffer>, wait: bool) -> anyhow::Result<()> {
        if wait && std::env::var_os("STRATA_VK_COUNT").is_some() {
            use std::sync::atomic::Ordering::Relaxed;
            let (b, d) = (VK_BARRIERS.swap(0, Relaxed), VK_DISPATCHES.swap(0, Relaxed));
            if b + d > 0 { eprintln!("vk-count: recorded {d} dispatches, {b} barriers since the last wait"); }
            let mut k = VK_KCOUNT.lock().unwrap();
            if d > 0 && !k.is_empty() {
                let mut v: Vec<_> = k.drain().collect();
                v.sort_by(|a, b| b.1.cmp(&a.1));
                eprintln!("vk-kcount: {}", v.iter().map(|(n, c)| format!("{n}={c}")).collect::<Vec<_>>().join(" "));
            }
        }
        self.enqueue_cb(st, graph)?;
        let cbs = std::mem::take(&mut st.queued);
        if cbs.is_empty() && !(wait && st.busy) { return Ok(()); }
        let fence = if wait { st.fence } else { vk::Fence::null() };
        st.cval += 1;
        let (wv, sv, ws, ss, wst) = ([st.twait], [st.cval], [self.tsem], [self.csem], [vk::PipelineStageFlags::ALL_COMMANDS]);
        let n = (st.twait > 0) as usize;
        let mut tl = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wv[..n]).signal_semaphore_values(&sv);
        let si = vk::SubmitInfo::default().command_buffers(&cbs).wait_semaphores(&ws[..n]).wait_dst_stage_mask(&wst[..n])
            .signal_semaphores(&ss).push_next(&mut tl);
        unsafe { self.dev.queue_submit(self.queue, &[si], fence) }?;
        st.twait = 0;
        st.busy = true;
        if wait {
            // A fence also covers every earlier submission on the queue; the transfer queue's copies are waited too.
            // A MoE combine waiting for the CPU worker gives up after SPINS polls, but a poll can be slow enough (RADV)
            // for that to outlast the driver's job timeout (amdgpu: 10 s, then the device is lost). So after GIVE_UP
            // the host raises err[2] and a waiting combine gives up within 256 polls. Without conditional rendering
            // giving up is an error, so only near the timeout.
            let e = st.err.2 as *mut u32;
            let give_up = if self.cr.is_some() && !st.no_cond { GIVE_UP } else { 8 * GIVE_UP };
            let t0 = std::time::Instant::now();
            // A short round trip (a matvec of one token) ends before a sleeping thread would wake: poll first.
            while t0.elapsed() < SPIN && !unsafe { self.dev.get_fence_status(st.fence) }? { std::hint::spin_loop(); }
            loop {
                match unsafe { self.dev.wait_for_fences(&[st.fence], true, 20_000_000) } {
                    Err(vk::Result::TIMEOUT) => if t0.elapsed() >= give_up && !e.is_null() { unsafe { e.add(2).write_volatile(1) } },
                    r => break r?,
                }
            }
            if !e.is_null() { unsafe { e.add(2).write_volatile(0) } }
            unsafe {
                self.dev.reset_fences(&[st.fence])?;
                self.dev.reset_command_pool(st.pool, vk::CommandPoolResetFlags::empty())?;
                if st.tval > 0 {
                    self.dev.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&[self.tsem]).values(&[st.tval]), u64::MAX)?;
                    self.dev.reset_command_pool(st.tpool, vk::CommandPoolResetFlags::empty())?;
                    let t = std::mem::take(&mut st.tused);
                    st.tspare.extend(t);
                }
                st.tring.clear();
                st.cstaged = false;
            }
            if let Some((qp, names, tot)) = &mut st.prof { if !names.is_empty() {
                let mut t = vec![0u64; 2 * names.len()];
                unsafe { self.dev.get_query_pool_results(*qp, 0, &mut t, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT) }?;
                for (i, n) in names.drain(..).enumerate() {
                    let e = tot.entry(n).or_default();
                    e.0 += t[2 * i + 1].saturating_sub(t[2 * i]);
                    e.1 += 1;
                    if i > 0 && t[2 * i] >= t[2 * i - 1] {
                        let g = tot.entry("_barrier_gap").or_default();
                        g.0 += t[2 * i] - t[2 * i - 1];
                        g.1 += 1;
                    }
                }
            } }
            let used = std::mem::take(&mut st.used);
            st.spare.extend(used);
            st.busy = false;
            st.need_cond = false;
            st.staged = 0;
            if !e.is_null() { unsafe { e.add(1).write_volatile(0) }; }
            if !e.is_null() && unsafe { e.read_volatile() } != 0 {
                unsafe { e.write_volatile(0) };
                if self.cr.is_some() && !st.no_cond { st.stalled = true; return Ok(()); }
                anyhow::ensure!(!self.amd_plain, "moe_combine: the CPU expert worker did not answer in time. This AMD GPU \
                    has no VK_AMD_device_coherent_memory, which the CPU expert path needs; RADV hides it on RDNA4 \
                    (RX 9000) unless you set radv_device_coherent_memory=true in the environment");
                // Without conditional rendering the rest of the submission would run on a half-done layer.
                anyhow::bail!("moe_combine: the CPU expert worker did not answer in time, and without Vulkan conditional \
                    rendering the forward cannot resume");
            }
        }
        Ok(())
    }

    /// Submit and wait for everything queued.
    fn flush(&self, st: &mut State) -> anyhow::Result<()> {
        ensure!(st.rec.is_none(), "a host copy or sync while recording a graph");
        self.tsubmit(st)?;
        self.submit(st, None, true)
    }

    /// Submit the open transfer command buffer, after compute submit `bwait`.
    fn tsubmit(&self, st: &mut State) -> anyhow::Result<()> {
        let (Some(c), Some(q)) = (st.tcur.take(), self.tq) else { return Ok(()) };
        unsafe { self.dev.end_command_buffer(c) }?;
        st.tused.push(c);
        st.tval += 1;
        let (a, b, v) = (st.tstart, st.staged, st.tval);
        st.tring.push_back((a, b, v));
        st.tbytes = 0;
        let (wv, sv, ws, ss, wst) = ([st.bwait], [st.tval], [self.csem], [self.tsem], [vk::PipelineStageFlags::TRANSFER]);
        let mut tl = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wv).signal_semaphore_values(&sv);
        let cs = [c];
        let si = vk::SubmitInfo::default().command_buffers(&cs).wait_semaphores(&ws).wait_dst_stage_mask(&wst)
            .signal_semaphores(&ss).push_next(&mut tl);
        unsafe { self.dev.queue_submit(q, &[si], vk::Fence::null()) }?;
        st.busy = true;
        Ok(())
    }

    /// Wait for the transfer submits that read `staging` bytes `at .. at + n`.
    fn ring_wait(&self, st: &mut State, at: usize, n: usize) -> anyhow::Result<()> {
        if let Some(v) = st.tring.iter().filter(|r| r.0 < at + n && at < r.1).map(|r| r.2).max() {
            unsafe { self.dev.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&[self.tsem]).values(&[v]), u64::MAX) }?;
            st.tring.retain(|r| r.2 > v);
        }
        Ok(())
    }

    /// The open transfer command buffer, begun if needed.
    fn topen(&self, st: &mut State) -> anyhow::Result<vk::CommandBuffer> {
        if let Some(c) = st.tcur { return Ok(c); }
        st.tstart = st.staged;
        let c = match st.tspare.pop() { Some(c) => c, None => unsafe { self.dev.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default().command_pool(st.tpool).command_buffer_count(1)) }?[0] };
        unsafe { self.dev.begin_command_buffer(c, &vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)) }?;
        st.tcur = Some(c);
        Ok(c)
    }

    /// The pipeline of kernel `name` with specialization constants `spec` (ids 0, 1, ...), created on first use.
    fn pipeline(&self, st: &mut State, name: &'static str, spec: &[u32]) -> anyhow::Result<vk::Pipeline> {
        if let Some(&p) = st.pipes.get(&(name, spec.to_vec())) { return Ok(p); }
        if let Some(&(_, src, wg)) = MSL.iter().find(|m| m.0 == name) {
            // Kernel development: STRATA_VK_MSL_DIR=<dir> takes <dir>/<name>.metal instead of the built-in source.
            let over = std::env::var_os("STRATA_VK_MSL_DIR").and_then(|d| std::fs::read_to_string(std::path::Path::new(&d).join(format!("{name}.metal"))).ok());
            let wg = match name {
                "gemm_mma" => [gemm_mma_shape().2 as u32, 1, 1],
                "gemv_q8m" => [32 * spec[8], 1, 1],  // NSG simdgroups
                _ => wg,
            };
            return self.pipeline_msl(st, name, spec, over.as_deref().unwrap_or(src), wg);
        }
        let code = (if self.no_f64 { SPV_NOF64.iter().find(|s| s.0 == name) } else { None }).or_else(|| SPV.iter().find(|s| s.0 == name)).with_context(|| format!("no Vulkan kernel {name}"))?.1;
        // One choke point for Workgroup shared memory: the driver creates such a pipeline and faults at dispatch.
        spv_smem::check_shared_memory(name, spec, self.kv_k_mode, self.kv_v_mode, self.smem_limit)?;
        // Kernel development: STRATA_VK_SPV_DIR=<dir> takes <dir>/<name>.spv instead of the built-in module when it exists.
        let over = std::env::var_os("STRATA_VK_SPV_DIR").and_then(|d| std::fs::read(std::path::Path::new(&d).join(format!("{name}.spv"))).ok());
        let code: &[u8] = over.as_deref().unwrap_or(code);
        let words = ash::util::read_spv(&mut std::io::Cursor::new(code))?;
        let m = unsafe { self.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None) }?;
        let n = spec.len() as u32;
        let entries: Vec<_> = (0..n).map(|i| vk::SpecializationMapEntry::default().constant_id(i).offset(4 * i).size(4))
            .chain([vk::SpecializationMapEntry::default().constant_id(15).offset(4 * n).size(4),
                    vk::SpecializationMapEntry::default().constant_id(16).offset(4 * n + 4).size(4),
                    vk::SpecializationMapEntry::default().constant_id(14).offset(4 * n + 8).size(4),
                    vk::SpecializationMapEntry::default().constant_id(13).offset(4 * n + 12).size(4)]).collect();
        let data: Vec<u8> = spec.iter().chain([&self.kv_k_mode, &self.kv_v_mode, &(self.wave64 as u32), &(self.rcp_d as u32)]).flat_map(|v| v.to_le_bytes()).collect();
        let si = vk::SpecializationInfo::default().map_entries(&entries).data(&data);
        let mut sub = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(32);
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(m).name(c"main").specialization_info(&si);
        let stage = if self.wave64 { stage } else if !self.sg_req { stage.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS) }
            else { stage.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS).push_next(&mut sub) };
        let r = unsafe { self.dev.create_compute_pipelines(vk::PipelineCache::null(),
            &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(self.layout)
                .flags(if self.stats { vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR } else { vk::PipelineCreateFlags::empty() })], None) };
        unsafe { self.dev.destroy_shader_module(m, None) };
        let p = r.map_err(|e| e.1).with_context(|| format!("create pipeline {name}"))?[0];
        if self.stats {
            let pe = ash::khr::pipeline_executable_properties::Device::new(&self.instance, &self.dev);
            let s = unsafe { pe.get_pipeline_executable_statistics(&vk::PipelineExecutableInfoKHR::default().pipeline(p)) }?;
            let v = s.iter().map(|s| format!("{} {}", s.name_as_c_str().map_or("?".into(), |n| n.to_string_lossy()), unsafe {
                match s.format { vk::PipelineExecutableStatisticFormatKHR::INT64 => s.value.i64.to_string(),
                    vk::PipelineExecutableStatisticFormatKHR::FLOAT64 => s.value.f64.to_string(), _ => s.value.u64.to_string() } }));
            eprintln!("vk stats {name} {spec:?}: {}", v.collect::<Vec<_>>().join(", "));
        }
        st.pipes.insert((name, spec.to_vec()), p);
        Ok(p)
    }
}

impl Inner {
    /// A pipeline from MSL source (`MSL`); the same layout, push constants and specialization constants (as Metal
    /// function constants) as the SPIR-V kernels.
    fn pipeline_msl(&self, st: &mut State, name: &'static str, spec: &[u32], src: &str, wg: [u32; 3]) -> anyhow::Result<vk::Pipeline> {
        use ash::vk::Handle;
        let set_wg = mvk_set_workgroup_size().with_context(|| format!("{name}: MSL kernels need MoltenVK (vkSetWorkgroupSizeMVK)"))?;
        let mut bytes = 0x19960412u32.to_le_bytes().to_vec();  // kMVKMagicNumberMSLSourceCode
        bytes.extend(src.as_bytes());
        bytes.resize((bytes.len() + 1).next_multiple_of(4), 0);  // NUL-terminated, whole words
        let words: Vec<u32> = bytes.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let m = unsafe { self.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None) }?;
        unsafe { set_wg(m.as_raw(), wg[0], wg[1], wg[2]) };
        let n = spec.len() as u32;
        let entries: Vec<_> = (0..n).map(|i| vk::SpecializationMapEntry::default().constant_id(i).offset(4 * i).size(4)).collect();
        let data: Vec<u8> = spec.iter().flat_map(|v| v.to_le_bytes()).collect();
        let si = vk::SpecializationInfo::default().map_entries(&entries).data(&data);
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(m).name(c"main0").specialization_info(&si);
        let r = unsafe { self.dev.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(self.layout)], None) };
        unsafe { self.dev.destroy_shader_module(m, None) };
        let p = r.map_err(|e| e.1).with_context(|| format!("create pipeline {name} (MSL)"))?[0];
        st.pipes.insert((name, spec.to_vec()), p);
        Ok(p)
    }
}

impl Vk {
    /// `step[0]` on the host, cached until a host copy writes that step buffer. Prefill reads it once per chunk to
    /// choose how much attention work one submit may hold.
    fn step_pos(&self, step: u64) -> anyhow::Result<usize> {
        let st = self.0.st();
        if let Some((a, p)) = st.step_pos { if a == step { return Ok(p); } }
        drop(st);
        let mut b = [0u8; 4];
        self.dtoh(&Buf::new(step, 4, ()), 0, &mut b)?;
        let p = i32::from_le_bytes(b).max(0) as usize;
        self.0.st().step_pos = Some((step, p));
        Ok(p)
    }
}

/// A push constant argument: pointers are u64, the rest 32-bit, each at its natural alignment (std430).
/// Spike: vkCmdPipelineBarrier / vkCmdDispatch calls recorded (STRATA_VK_COUNT=1 prints them at each waited submit).
pub(crate) static VK_BARRIERS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
pub(crate) static VK_DISPATCHES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Spike: dispatches recorded per kernel label since the last waited submit (printed with STRATA_VK_COUNT=1).
pub(crate) static VK_KCOUNT: std::sync::LazyLock<Mutex<std::collections::HashMap<String, usize>>> = std::sync::LazyLock::new(|| Mutex::new(Default::default()));

/// Spike (decode profile): a kernel's label, its name plus the weight type for the weight kernels ("gemv_q:Q4_K").
fn klabel(name: &str, spec: &[u32]) -> String {
    let weight = matches!(name, "gemv_q" | "gemv_g" | "gemv_qf" | "gemv_f" | "moe_gemv_q" | "moe_gemv_g" | "moe_down_g" | "moe_gemv_f" | "moe_down_combine" | "dequant" | "gemm_f" | "gemm_f_dp" | "gemm_f_dp2" | "gemm_mma" | "gemmi_dp");
    match spec.get(1).and_then(|&id| GgmlType::from_u32(id).ok()) {
        Some(t) if weight => format!("{name}:{}", t.name()),
        _ => name.to_string(),
    }
}

/// Spike (decode profile): STRATA_VK_DUP=label,label,... records each matching dispatch twice (with a barrier between),
/// so the tok/s lost measures what that kernel class costs a token. "all" matches every dispatch.
fn dup_labels() -> &'static Option<Vec<String>> {
    static D: std::sync::OnceLock<Option<Vec<String>>> = std::sync::OnceLock::new();
    D.get_or_init(|| std::env::var("STRATA_VK_DUP").ok().filter(|v| !v.is_empty()).map(|v| v.split(',').map(String::from).collect()))
}

/// Spike (decode profile): STRATA_VK_SKIP=label,... records no dispatch for matching kernels (their outputs go stale,
/// so the text changes), so the tok/s gained measures their cost without the cache reuse a duplicate gets.
/// "!label,..." skips everything except those.
fn skip_labels() -> &'static Option<Vec<String>> {
    static D: std::sync::OnceLock<Option<Vec<String>>> = std::sync::OnceLock::new();
    D.get_or_init(|| std::env::var("STRATA_VK_SKIP").ok().filter(|v| !v.is_empty()).map(|v| v.split(',').map(String::from).collect()))
}

/// Whether `l` matches a STRATA_VK_DUP / STRATA_VK_SKIP list: "all", an exact label, or a bare kernel name; a list
/// whose first entry starts with '!' matches everything except its entries.
fn label_in(list: &[String], l: &str) -> bool {
    let m = |x: &str| x == "all" || x == l || (!x.contains(':') && l.split(':').next() == Some(x));
    match list.first().and_then(|f| f.strip_prefix('!')) {
        Some(first) => !(m(first) || list[1..].iter().any(|x| m(x))),
        None => list.iter().any(|x| m(x)),
    }
}

trait Arg { fn put(&self, v: &mut Vec<u8>); }
impl Arg for u64 { fn put(&self, v: &mut Vec<u8>) { v.resize(v.len().next_multiple_of(8), 0); v.extend(self.to_le_bytes()) } }
impl Arg for f64 { fn put(&self, v: &mut Vec<u8>) { v.resize(v.len().next_multiple_of(8), 0); v.extend(self.to_le_bytes()) } }
impl Arg for u32 { fn put(&self, v: &mut Vec<u8>) { v.extend(self.to_le_bytes()) } }
impl Arg for i32 { fn put(&self, v: &mut Vec<u8>) { v.extend(self.to_le_bytes()) } }
impl Arg for f32 { fn put(&self, v: &mut Vec<u8>) { v.extend(self.to_le_bytes()) } }

impl Vk {
    /// As the CUDA one: both kernels run, the step decides which one works, then attn_merge combines the splits (and
    /// writes out quantized into xq when not null).
    fn attn(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, part: u64, step: u64, nh: usize, nkv: usize, hd: usize, scale: f32, gq_min: i32, nt: usize, xq: u64, sel: u64, sst: usize, sink: u64, win: usize, kvt: u64, splits: usize) -> anyhow::Result<()> {
        ensure!([64, 128, 256, 512].contains(&hd), "attention head_dim {hd} unsupported (64, 128, 256 or 512)");
        if self.0.llama != 0 {
            let pz = (nh * splits * (hd + 2)) as u32;  // one head per workgroup, merged as the attn_decode splits (empty ones weigh 0)
            self.run("attn_decode_llama", &[0, hd as u32], [nh * nt, ATT_SPLITS_1, 1], &[&q, &kc, &vc, &part, &step, &sel, &(sst as u32), &(nh as u32), &(nkv as u32), &scale, &pz, &(nt as u32), &(win as i32)])?;
            return self.run("attn_merge", &[], [nh, 1, nt], &[&part, &qg, &out, &step, &(hd as u32), &(ATT_SPLITS as u32), &(ATT_SPLITS_1 as u32), &i32::MAX, &0u64, &sink]);
        }
        // gqa1: the one-head-per-block kernel at every position, the one tested clean on that driver.
        let gq_min = if self.0.gqa1 { i32::MAX } else { gq_min };
        // More splits (att_splits): decode tokens (nt <= 4, the caller's splits, no per-row caches) into the backend's own
        // partials buffer, sized at first use for 4 tokens of this model.
        let (splits, part) = match att_splits(self.0.apple) {
            n if n > splits && splits == ATT_SPLITS && nt <= 4 && kvt == 0 && gq_min != i32::MAX => {
                let need = 4 * nh * n * (hd + 2) * 4;
                let (b, cap) = self.6.get_or_init(|| (self.alloc(need).expect("attention partials"), need));
                if nt * nh * n * (hd + 2) * 4 <= *cap { (n, b.addr()) } else { (splits, part) }
            }
            _ => (splits, part),
        };
        let (per, pz) = ((hd / 32) as u32, (nh * splits * (hd + 2)) as u32);  // splits: of attn_decode_gqa
        let g = [8, 4, 2, 1].into_iter().find(|&g| (nh / nkv) % g == 0 && g * hd <= 2048).unwrap();
        let args: [&dyn Arg; 15] = [&q, &kc, &vc, &part, &step, &sel, &(sst as u32), &(nh as u32), &(nkv as u32), &scale, &gq_min, &pz, &(nt as u32), &(win as i32), &kvt];
        // gq_min i32::MAX or 0 fixes the regime, so the dispatch that would exit at once is skipped.
        let wide = (nt >= 2) as u32;
        if gq_min != 0 { self.run("attn_decode", &[0, per, 1, 0, wide], [nh * nt, ATT_SPLITS_1, 1], &args)?; }
        if gq_min != i32::MAX { self.run("attn_decode", &[0, per, g as u32, 1, wide], [nh / g * nt, splits, 1], &args)?; }
        self.run("attn_merge", &[], [nh, 1, nt], &[&part, &qg, &out, &step, &(hd as u32), &(splits as u32), &(ATT_SPLITS_1 as u32), &gq_min, &xq, &sink])
    }
    /// rms_norm with rope and (kc, or kvt with v) the K/V store; see rms_norm.comp.
    fn rope_rows(&self, x: u64, x_stride: usize, w: u64, out: u64, n: usize, rows: usize, eps: f32, per: usize, n_rot: usize, step: u64, base: f32, v: u64, kc: u64, vc: u64, kvt: u64) -> anyhow::Result<()> {
        if kc != 0 || (kvt != 0 && v != 0) {
            let turbo = self.0.kv_k_mode >= 4 || self.0.kv_v_mode >= 4;
            ensure!(!turbo || n % 128 == 0, "turbo KV cache: head_dim {n} is not a multiple of 128");
        }
        let ts = (base as f64).powf(-2.0 / n_rot as f64);
        self.run("rms_norm", &[self.0.llama], [rows, 1, 1], &[&x, &w, &out, &0u64, &(x_stride as u32), &(n as u32), &(n as u32), &eps, &step, &ts, &(per as u32), &(n_rot as u32), &0u64, &v, &kc, &vc, &kvt, &0u32])
    }
    /// Record kernel `name` over `groups` workgroups with push constants `args`.
    fn run(&self, name: &'static str, spec: &[u32], groups: [usize; 3], args: &[&dyn Arg]) -> anyhow::Result<()> {
        let mut pc = Vec::with_capacity(128);
        for a in args { a.put(&mut pc) }
        // gemv_g on Q8_0 as gemv_q8m (STRATA_VK_GEMV_MSL=1): the same push constants, a work shape chosen per matrix.
        let q8m;
        let (name, spec, groups) = if name == "gemv_g" && spec.get(1) == Some(&8) && gemv_msl() {
            let u = |o: usize| u32::from_le_bytes(pc[o..o + 4].try_into().unwrap()) as usize;
            let (tot, cols) = (u(52) + u(56), u(60));
            let (r, nsg, ks) = gemv_q8m_shape(tot, cols);
            q8m = [&spec[..6], &[0, r as u32, nsg as u32, ks as u32]].concat();
            ("gemv_q8m", &q8m[..], [tot.div_ceil(if ks != 0 { r } else { r * nsg }), 1, 1])
        } else { (name, spec, groups) };
        assert!(pc.len() <= 128, "{name}: {} bytes of push constants", pc.len());
        let mut st = self.0.st();
        let p = self.0.pipeline(&mut st, name, spec)?;
        let cb = self.0.cb(&mut st)?;
        let d = &self.0.dev;
        if MSL.iter().any(|m| m.0 == name) {
            // MoltenVK makes the device-address buffers resident (useResources) for an encoder when it binds a pipeline
            // whose SPIR-V declares PhysicalStorageBufferAddresses; it cannot tell that of MSL source, whose pointers
            // would then read zeros and drop writes. A one-workgroup dispatch of add with n = 0 (no memory touched)
            // first, in the same encoder, does it.
            let pa = self.0.pipeline(&mut st, "add", &[])?;
            let mut z = Vec::with_capacity(20);
            for a in [&0u64 as &dyn Arg, &0u64, &0u32] { a.put(&mut z) }
            unsafe {
                d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pa);
                d.cmd_push_constants(cb, self.0.layout, vk::ShaderStageFlags::COMPUTE, 0, &z);
                d.cmd_dispatch(cb, 1, 1, 1);
            }
        }
        unsafe {
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p);
            d.cmd_push_constants(cb, self.0.layout, vk::ShaderStageFlags::COMPUTE, 0, &pc);
            if st.rec.is_none() { if let Some((qp, names, _)) = &mut st.prof { if names.len() < 32767 {
                if names.is_empty() { d.cmd_reset_query_pool(cb, *qp, 0, 65536); }
                d.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, *qp, 2 * names.len() as u32); } } }
            let skip = skip_labels().as_ref().is_some_and(|sl| label_in(sl, &klabel(name, spec)));
            if !skip { d.cmd_dispatch(cb, groups[0] as u32, groups[1] as u32, groups[2] as u32); }
            VK_DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if std::env::var_os("STRATA_VK_COUNT").is_some() || dup_labels().is_some() {
                let l = klabel(name, spec);
                if let Some(dl) = dup_labels() {
                    if label_in(dl, &l) {
                        self.0.barrier(cb, false);
                        d.cmd_dispatch(cb, groups[0] as u32, groups[1] as u32, groups[2] as u32);
                    }
                }
                if std::env::var_os("STRATA_VK_COUNT").is_some() {
                    // STRATA_VK_COUNT=shape: gemv_g labels carry the matrix shape (rows + rows2 x cols).
                    let l = if name == "gemv_g" && std::env::var("STRATA_VK_COUNT").as_deref() == Ok("shape") && pc.len() >= 64 {
                        let u = |o: usize| u32::from_le_bytes(pc[o..o + 4].try_into().unwrap());
                        format!("{l}:{}+{}x{}:nt{}", u(52), u(56), u(60), spec.get(5).copied().unwrap_or(0))
                    } else { l };
                    *VK_KCOUNT.lock().unwrap().entry(l).or_default() += 1;
                }
            }
        }
        if !st.batch || name == "quant_xq" { self.0.barrier(cb, false); }
        if st.rec.is_none() { if let Some((qp, names, _)) = &mut st.prof { if names.len() < 32767 {
            let label = match (name, spec.get(1).copied()) {
                ("gemv_q", Some(11)) => "gemv_q:Q3_K",
                ("gemv_q", Some(13)) => "gemv_q:Q5_K",
                ("gemv_q", Some(14)) => "gemv_q:Q6_K",
                ("gemv_q", Some(8)) => "gemv_q:Q8_0",
                ("gemv_q", Some(18)) => "gemv_q:IQ3_XXS",
                ("moe_gemv_q", Some(18)) => "moe_gemv_q:IQ3_XXS",
                ("moe_gemv_q", Some(11)) => "moe_gemv_q:Q3_K",
                ("moe_down_combine", Some(18)) => "moe_down_combine:IQ3_XXS",
                ("moe_down_combine", Some(11)) => "moe_down_combine:Q3_K",
                _ => name,
            };
            unsafe { d.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, *qp, 2 * names.len() as u32 + 1) }; names.push(label); } } }
        Ok(())
    }

    /// Spike (MoltenVK): a zeroed device buffer of up to 64 MiB carved from the current 1 GiB chunk (bump allocated;
    /// a chunk is freed when its last sub-buffer is dropped). `None` when off or too big.
    fn sub(&self, bytes: usize) -> anyhow::Result<Option<Buf>> {
        const CHUNK: usize = 1 << 30;
        const MAX: usize = 64 << 20;
        if !self.0.arena_on || bytes > MAX { return Ok(None); }
        let size = bytes.max(1).next_multiple_of(256);
        let mut a = self.0.arena.lock().unwrap();
        if a.as_ref().is_none_or(|c| c.2 + size > CHUNK) {
            let (buf, mem) = self.0.buffer(CHUNK, DEVICE)?;
            let addr = unsafe { self.0.dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf)) };
            self.0.st().bufs.insert(addr, (buf, CHUNK));
            *a = Some((Arc::new(Mem { vk: self.0.clone(), buf, mem, addr, device_bytes: CHUNK }), buf, 0));
        }
        let c = a.as_mut().unwrap();
        let off = c.2;
        c.2 += size;
        let (owner, buf) = (c.0.clone(), c.1);
        drop(a);
        let mut st = self.0.st();
        let cb = self.0.open_cb(&mut st)?;
        unsafe { self.0.dev.cmd_fill_buffer(cb, buf, off as u64, size as u64, 0) };
        self.0.barrier(cb, false);
        drop(st);
        let addr = owner.addr + off as u64;
        Ok(Some(Buf::new(addr, bytes, owner)))
    }

    /// A zeroed buffer of `bytes` in memory `wants`; unless `DEVICE`, mapped, with its host pointer.
    fn buf(&self, bytes: usize, wants: &[vk::MemoryPropertyFlags]) -> anyhow::Result<(Buf, *mut u8)> {
        if wants == DEVICE && let Some(b) = self.sub(bytes)? { return Ok((b, std::ptr::null_mut())); }
        let (buf, mem) = self.0.buffer(bytes, wants)?;
        let host = wants != DEVICE;
        let addr = unsafe { self.0.dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf)) };
        let owner = Mem { vk: self.0.clone(), buf, mem, addr, device_bytes: if host { 0 } else { bytes } };
        let mut st = self.0.st();
        st.bufs.insert(addr, (buf, bytes));
        let mut ptr = std::ptr::null_mut();
        if host {
            ptr = unsafe { self.0.dev.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }?.cast::<u8>();
            unsafe { ptr.write_bytes(0, bytes) };
        } else {
            // Outside any graph being recorded: zeroing is done once, now.
            let cb = self.0.open_cb(&mut st)?;
            unsafe { self.0.dev.cmd_fill_buffer(cb, buf, 0, vk::WHOLE_SIZE, 0) };
            self.0.barrier(cb, false);
        }
        drop(st);
        Ok((Buf::new(addr, bytes, owner), ptr))
    }
}

impl State {
    /// The buffer holding `bytes` from device address `addr`, and the offset of `addr` in it.
    fn find(&self, addr: u64, bytes: usize) -> anyhow::Result<(vk::Buffer, u64)> {
        let (&a, &(b, len)) = self.bufs.range(..=addr).next_back().with_context(|| format!("{addr:#x} is not a device buffer"))?;
        ensure!(addr - a + bytes as u64 <= len as u64, "{bytes} bytes at {addr:#x} pass the end of its buffer");
        Ok((b, addr - a))
    }
}

/// Without cooperative matrices, `gemm_raw` takes gemm_f_dp2 instead of gemm_f_dp: on Apple GPUs by default (same
/// results bit for bit, 11% faster on the M2 Max), elsewhere only with STRATA_VK_GEMM2=1; STRATA_VK_GEMM2=0 turns it
/// off. Read per call, like STRATA_VK_TILE2, so a test can compare the two in one process.
/// The bit-exact decode fusions of the hyper-connection ops (rms_norm_streams in one dispatch, hc_silu in the down GEMV,
/// quant_xq in hc_mix): on by default, STRATA_VK_HC_FUSE=0 turns them off (A/B and bisecting).
fn hc_fuse() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("STRATA_VK_HC_FUSE").ok().as_deref() != Some("0"))
}

/// Apple GPUs, opt-in: STRATA_VK_MOE_G=1 runs the decode expert GEMVs of IQ3_S, IQ4_XS and Q4_K (gate/up and down, up to 4
/// tokens) through moe_gemv_g, with f32 x and ggml-metal's mapping, in place of moe_gemv_q / moe_down_combine. Not
/// bit-identical: x is not rounded to int8 and the sums run in another order. STRATA_VK_MOE_G_WG (64, 128 or 256) sets
/// its workgroup size. One token's down experts and their combine run as one dispatch (moe_down_g, the same result as
/// moe_gemv_g + moe_combine) when no expert is on the CPU; STRATA_VK_MOE_G_FUSE=0 keeps the two.
/// moe_gemv_g in a verify: block-major workgroup order (STRATA_VK_MOE_G_BM=0 turns it off).
fn moe_g_bm() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("STRATA_VK_MOE_G_BM").ok().as_deref() != Some("0"))
}

fn moe_g() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("STRATA_VK_MOE_G").ok().as_deref() == Some("1"))
}

/// Apple GPUs, opt-in: STRATA_VK_ATT_SPLITS=64 (or 128, up to 256) splits a decode token's attention positions over
/// that many workgroups a KV head in place of ATT_SPLITS (32): at ~2k QSA cells the 64 workgroups of 32 splits leave
/// most of the GPU idle. The split partials go to a buffer of the backend's own. Not bit-identical: attn_merge adds
/// more, shorter partial sums.
fn att_splits(apple: bool) -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let n = *N.get_or_init(|| std::env::var("STRATA_VK_ATT_SPLITS").ok().and_then(|v| v.parse().ok()).filter(|&n: &usize| (ATT_SPLITS..=256).contains(&n)).unwrap_or(ATT_SPLITS));
    if apple { n } else { ATT_SPLITS }
}

fn moe_g_fuse() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("STRATA_VK_MOE_G_FUSE").ok().as_deref() != Some("0"))
}

/// Apple GPUs through MoltenVK, opt-in: STRATA_VK_GEMM_MMA=1 runs the f16 prefill GEMM as gemm_mma (native Metal,
/// simdgroup matrices; see msl/gemm_mma.metal) for the weight types it decodes, in place of gemm_f_dp2. The same f16
/// inputs, the sums in another order: not bit-identical. Read per call, like STRATA_VK_GEMM2.
fn gemm_mma(apple: bool, ty: GgmlType) -> bool {
    apple && cfg!(target_os = "macos") && std::env::var("STRATA_VK_GEMM_MMA").ok().as_deref() == Some("1")
        && matches!(ty, GgmlType::Q8_0 | GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::IQ3XXS | GgmlType::IQ3S | GgmlType::IQ4XS | GgmlType::BF16)
}

/// (BN, MP, NT): weight rows, positions and invocations a gemm_mma workgroup. STRATA_VK_MMA_BN / _MP / _NT override
/// them for kernel development, with a STRATA_VK_MSL_DIR source built for the same values.
fn gemm_mma_shape() -> (usize, usize, usize) {
    let e = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    static S: std::sync::OnceLock<(usize, usize, usize)> = std::sync::OnceLock::new();
    *S.get_or_init(|| (e("STRATA_VK_MMA_BN", 64), e("STRATA_VK_MMA_MP", 64), e("STRATA_VK_MMA_NT", 128)))
}

/// Apple GPUs, opt-in: STRATA_VK_HC_MSL=1 runs a hyper-connection read (stream norms, down / inject GEMVs, up GEMV,
/// mix and its quantization: 4 dispatches) as hc_down + hc_upmix (msl/). Read per call, like STRATA_VK_GEMV_MSL.
/// Rows a hc_down workgroup (its R): each workgroup reads the whole stack for the norm, so more rows a workgroup
/// means less of that. STRATA_VK_HC_R overrides it for kernel development (with a STRATA_VK_MSL_DIR source built for it).
fn hc_down_r() -> usize {
    static R: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *R.get_or_init(|| std::env::var("STRATA_VK_HC_R").ok().and_then(|v| v.parse().ok()).filter(|r| (1..=8).contains(r)).unwrap_or(4))
}

fn hc_msl() -> bool {
    cfg!(target_os = "macos") && std::env::var("STRATA_VK_HC_MSL").ok().as_deref() == Some("1")
}

/// Apple GPUs, opt-in: STRATA_VK_GEMV_MSL=1 runs the f32-x Q8_0 decode GEMVs (gemv_g) as gemv_q8m (msl/gemv_q8m.metal).
/// Read per call (decode records its dispatches once, into graphs), so a test can compare the two in one process.
fn gemv_msl() -> bool {
    cfg!(target_os = "macos") && std::env::var("STRATA_VK_GEMV_MSL").ok().as_deref() == Some("1")
}

/// gemv_q8m's work shape (R rows a workgroup or simdgroup, NSG simdgroups, KS: the simdgroups split each row's blocks)
/// for a Q8_0 matrix of `rows` x `cols` (both matrices of a pair). STRATA_VK_GQ8=R,NSG,KS overrides (tuning).
fn gemv_q8m_shape(rows: usize, cols: usize) -> (usize, usize, usize) {
    static O: std::sync::OnceLock<Option<(usize, usize, usize)>> = std::sync::OnceLock::new();
    let o = O.get_or_init(|| {
        let v: Vec<usize> = std::env::var("STRATA_VK_GQ8").ok()?.split(',').filter_map(|x| x.parse().ok()).collect();
        (v.len() == 3 && (1..=8).contains(&v[0]) && (1..=8).contains(&v[1])).then(|| (v[0], v[1], v[2]))
    });
    if let Some(o) = *o { return o }
    // M2 Max, weights streamed from DRAM (tests/vulkan_gemv_speed.rs): 2 rows x 8 simdgroups splitting the row from
    // 1024 columns (12288 x 2048: 99.6 -> ~88 us, 2048 x 4096: 33.4 -> 29.6), one row a simdgroup at 512 (2048 x 512),
    // 2 rows a simdgroup at 256 (hc up, 8192 x 256: 13.5 -> 11.4).
    let _ = rows;
    if cols >= 1024 { (2, 8, 1) } else if cols >= 512 { (1, 4, 0) } else { (2, 4, 0) }
}

fn gemm2(apple: bool) -> bool {
    match std::env::var("STRATA_VK_GEMM2").ok().as_deref() { Some("1") => true, Some("0") => false, _ => apple }
}

/// An op the Vulkan backend does not have yet.

impl Vk {
    /// Specialization constants of the weight kernels (deq.glsl): llama numerics, the ggml type id, the bytes per
    /// 256-element super-block and the IQ tables' address (low, high).
    fn wspec(&self, ty: GgmlType) -> [u32; 5] {
        let id = (0..256).find(|&i| GgmlType::from_u32(i).is_ok_and(|t| t == ty)).unwrap();
        let t = self.2.addr();
        [self.0.llama, id, (ty.block_bytes() * 256 / ty.block_elems()) as u32, t as u32, (t >> 32) as u32]
    }
}

impl Vk {
    fn q8_mutex(&self, n_x: usize, cols: usize) -> &Mutex<(Buf, Option<[u64; 4]>)> {
        let need = n_x * (cols + cols / 8 + cols / 4);
        if n_x <= crate::cpu_worker::TMAX && need <= (1 << 20) { &self.4 } else { &self.3 }
    }

    /// Quantize `x` for the int8 GEMM, unless the cache already holds the same rows; `None` when `ty` or `cols`
    /// selects the f16 path. Shared by `gemm_raw` and `prequant_gemm_x`.
    fn q8_x(&self, q8: &mut (Buf, Option<[u64; 4]>), ty: GgmlType, cols: usize, n_x: usize, x: u64, x_stride: usize) -> anyhow::Result<Option<u64>> {
        if !crate::cuda::Gpu::mmq(ty) || !cols.is_multiple_of(128) { return Ok(None); }
        let key = Some([x, x_stride as u64, n_x as u64, cols as u64]);
        if q8.1 == key { return Ok(Some(q8.0.addr())); }
        let need = n_x * (cols + cols / 8 + cols / 4);
        if q8.0.len() < need { q8.0 = self.alloc(need)?; }  // dropping the old buffer waits for work that uses it
        let xq = q8.0.addr();
        self.run("quant_q8", &[self.0.llama], [n_x, 1, 1], &[&x, &xq, &(x_stride as u32), &(cols as u32)])?;
        q8.1 = key;
        Ok(Some(xq))
    }

    /// `gemm` over a tile list, or (tiles = 0) the dense matrix `wd` over positions 0 .. nd; as `gemm_raw` in
    /// src/cuda/mod.rs, with the same choice of f16 or int8 products (`Gpu::mmq`).
    fn gemm_raw(&self, ty: GgmlType, rows: usize, cols: usize, tiles: u64, n_tiles: usize, wd: u64, nd: usize, x: u64, x_stride: usize, n_x: usize, xrow: u64, y: u64, y_stride: usize, act: i32, w_scale: f32) -> anyhow::Result<()> {
        // Partial super-blocks (Q2_0's 640 columns, BF16's 320) are fine: K steps are 64 deep.
        ensure!(cols % 64 == 0, "{} matrix with {cols} columns: GEMM needs a multiple of 64", ty.name());
        if n_tiles == 0 { return Ok(()); }
        let (spec, grid, nk) = (self.wspec(ty), [rows.div_ceil(64), n_tiles, 1], (cols / 64) as u32);
        let (same, batched, act) = (act & SAME_X != 0, act & BATCHED != 0, act & 3);
        let mut q8 = self.q8_mutex(n_x, cols).lock().unwrap();
        let key = Some([x, x_stride as u64, n_x as u64, cols as u64]);  // as on CUDA
        let reuse = same && q8.1 == key;
        // A gemm inside a batch cannot quantize x (the quantize and the gemm would not be ordered): when the cached
        // q8 rows are not x's (or, without SAME_X, may not be), use the f16 kernel (as on CUDA).
        let int8 = crate::cuda::Gpu::mmq(ty) && cols.is_multiple_of(128);
        let f = !int8 || (!reuse && self.0.st().batch) || (self.0.coop_i8 == 0 && !self.0.dp4);
        // A dense GEMM of few workgroups runs as gemm_fs/gemmi_s (cooperative matrices only), 32 positions a
        // workgroup (as on CUDA).
        let sm = tiles == 0 && grid[0] * grid[1] < 112 && if f { self.0.coop } else { self.0.coop_i8 != 0 };
        let grid = if sm { [grid[0], nd.div_ceil(32), 1] } else { grid };
        let tail = [&(rows as u32) as &dyn Arg, &nk, &act, &w_scale];
        // gemmi loads q8 rows 16 bytes at a time: their stride (cols * 11 / 8) is aligned only for cols % 128 == 0.
        if f {
            if !same { q8.1 = None; }
            let args: [&dyn Arg; 12] = [&tiles, &wd, &x, &xrow, &y, &(nd as u32), &(x_stride as u32), &(y_stride as u32), tail[0], tail[1], tail[2], tail[3]];
            // gemm_f_dp2 (Apple GPUs, STRATA_VK_GEMM2): the same products, bit for bit, in a layout that reads shared memory
            // in runs (see its header and `gemm2`).
            if !self.0.coop && gemm_mma(self.0.apple, ty) {
                let (bn, mp, _) = gemm_mma_shape();
                return self.run("gemm_mma", &spec, [rows.div_ceil(bn), grid[1] * (128 / mp), 1], &args);
            }
            if !self.0.coop && gemm2(self.0.apple) {
                return self.run("gemm_f_dp2", &spec, grid, &args);
            }
            self.run(if !self.0.coop { "gemm_f_dp" } else if sm { "gemm_fs" } else { "gemm_f" }, &spec, grid, &args)?;
            // Tile lists: gemm_f skips the tiles of at most 32 positions, which gemm_fs takes (as gemms_* on CUDA).
            if self.0.coop && tiles != 0 { self.run("gemm_fs", &spec, grid, &args)?; }
            return Ok(());
        }
        // Only SAME_X promises that x still holds what was quantized (as on CUDA).
        if !same { q8.1 = None; }
        let xq = self.q8_x(&mut q8, ty, cols, n_x, x, x_stride)?.expect("int8 GEMM without a quantized x");
        // A step of a batch of requests (at most 64 rows of x): gemmi_s, K split over ks workgroups so that the few
        // weight-row tiles fill the device, each slice into the scratch, then gemm_red sums them (as gemmd on CUDA).
        if batched && tiles == 0 && xrow == 0 && nd <= 64 && self.0.coop_i8 != 0 && !self.0.st().batch {
            // More than 32 positions: gemmi_s2, one tile of 64, so each weight is decoded once.
            let s2 = nd > 32;
            let g = [rows.div_ceil(64), nd.div_ceil(if s2 { 64 } else { 32 }), 1];
            let ks = (SPLIT_WG / (g[0] * g[1])).clamp(1, 8).min(nk as usize / 4).max(1);
            let (sk, scr) = if ks > 1 { (ks, self.5.get_or_init(|| self.alloc(SPLIT_SCR).expect("split-K scratch")).addr()) } else { (1, y) };
            let (ys, a) = if ks > 1 { (rows, 0) } else { (y_stride, act) };
            let args: [&dyn Arg; 11] = [&tiles, &wd, &xq, &xrow, &scr, &(nd as u32), &(ys as u32), tail[0], tail[1], &a, tail[3]];
            self.run(match (s2, self.0.coop_i8 == 32) { (false, true) => "gemmi_s", (false, false) => "gemmi_s_16", (true, true) => "gemmi_s2", (true, false) => "gemmi_s2_16" }, &spec, [g[0], g[1], sk], &args)?;
            if ks > 1 {
                self.run("gemm_red", &[], [(rows * nd).div_ceil(256), 1, 1],
                    &[&scr, &y, &(rows as u32), &(nd as u32), &(y_stride as u32), &(ks as u32), &act])?;
            }
            return Ok(());
        }
        let args: [&dyn Arg; 11] = [&tiles, &wd, &xq, &xrow, &y, &(nd as u32), &(y_stride as u32), tail[0], tail[1], tail[2], tail[3]];
        let (gk, gks) = match self.0.coop_i8 { 32 => ("gemmi", "gemmi_s"), 16 => ("gemmi_16", "gemmi_s_16"), _ => ("gemmi_dp", "gemmi_dp") };
        self.run(if self.0.coop_i8 == 0 { "gemmi_dp" } else if sm { gks } else { gk }, &spec, grid, &args)?;
        if self.0.coop_i8 != 0 && tiles != 0 { self.run(gks, &spec, grid, &args)?; }
        Ok(())
    }
}

impl Vk {
    /// Apple GPUs: `gemv_g` (ggml-metal's mapping, f32 x) for the types it has, when the caller passed x. Rows a
    /// workgroup. STRATA_VK_GEMV_G=0 keeps gemv_q.
    fn gemv_g_rows(&self, ty: GgmlType, cols: usize, nt: usize, x: u64) -> Option<usize> {
        static SEL: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
        let sel = SEL.get_or_init(|| std::env::var("STRATA_VK_GEMV_G").ok());  // "0" off; else a list of type names
        if !self.0.apple || x == 0 || nt > 4 || cols % 256 != 0 || sel.as_deref() == Some("0") { return None }
        if let Some(l) = sel { if !l.split(',').any(|n| n == ty.name()) { return None } }
        match ty { GgmlType::Q8_0 => Some(if self.gemv_g_ks(cols) == 4 { 2 } else { 8 }), GgmlType::Q6K | GgmlType::Q4K => Some(8), _ => None }
    }

    /// gemv_g's Q8_0 K split (constant 6): 4 subgroups a row for wide rows, 1 for narrow (hc_*_up: 256 columns, 8
    /// blocks a row). STRATA_VK_G_KS overrides.
    fn gemv_g_ks(&self, cols: usize) -> u32 {
        if let Some(k) = std::env::var("STRATA_VK_G_KS").ok().and_then(|v| v.parse().ok()).filter(|k| *k == 1 || *k == 4) { return k }
        if cols >= 1024 { 4 } else { 1 }
    }

    /// Rows a subgroup in gemv_q (its specialization constant 6). Apple GPUs gain from several rows sharing the x
    /// loads; the result is bit-identical for any value. STRATA_VK_GEMV_ROWS overrides (1 = the original kernel).
    fn gemv_rows_sg(&self, rows: usize) -> u32 {
        if let Some(r) = std::env::var("STRATA_VK_GEMV_ROWS").ok().and_then(|v| v.parse::<u32>().ok()).filter(|r| (1..=8).contains(r)) { return r }
        if !self.0.apple { return 1 }
        let _ = rows;
        1  // measured in a real decode on the M2: ROWS 4/2 ran 11% slower than 1, so it stays opt-in
    }
}

/// GEMV column count: a multiple of 32 and of the type's block (a partial last super-block is read by the lanes
/// inside it). llama numerics take one x scale per 256 values, so they need whole super-blocks.
fn gemv_cols(llama: u32, ty: GgmlType, cols: usize) -> anyhow::Result<u32> {
    let b = if llama != 0 { 256 } else { ty.block_elems().max(32) };
    ensure!(cols % b == 0, "{} tensor with {cols} columns: GEMV needs a multiple of {b}", ty.name());
    Ok(cols as u32)
}

#[allow(unused_variables)]
impl Backend for Vk {
    fn name(&self) -> &'static str { "vulkan" }
    // The int8 GEMM runs only with int8 cooperative matrices or dot products (`gemm_raw`); tests pick the reference by it.
    fn mmq(&self, ty: GgmlType) -> bool { (self.0.coop_i8 != 0 || self.0.dp4) && crate::cuda::Gpu::mmq(ty) }
    fn device(&self) -> String {
        let p = unsafe { self.0.instance.get_physical_device_properties(self.0.pd) };
        p.device_name_as_c_str().map_or(String::new(), |s| s.to_string_lossy().into_owned())
    }
    fn share(&self) -> anyhow::Result<Box<dyn Backend>> {
        let v = Vk(
            self.0.clone(),
            self.1.clone(),
            self.2.clone(),
            Mutex::new((Buf::new(0, 0, ()), None)),
            Mutex::new((Buf::new(0, 0, ()), None)),
            Default::default(),
            Default::default(),
        );
        v.4.lock().unwrap().0 = v.alloc(1 << 20)?;
        Ok(Box::new(v))
    }

    /// Refuses, past the `--vram-margin` floor, before the driver would hand out the VRAM the desktop needs, as the HIP
    /// backend does. `mem_info` counts what other processes hold when the driver has `VK_EXT_memory_budget`. Not on an
    /// iGPU, whose device-local allocations fall back to host memory, and not under 1 MiB (short-lived scratch).
    fn alloc(&self, bytes: usize) -> anyhow::Result<Buf> {
        let margin = self.0.margin.load(std::sync::atomic::Ordering::Relaxed);
        if margin > 0 && bytes >= 1 << 20 && !self.0.igpu {
            let (free, _) = self.mem_info()?;
            crate::backend::check_margin(bytes, free, margin)?;
        }
        Ok(self.buf(bytes, DEVICE)?.0)
    }

    fn set_vram_margin(&self, bytes: usize) { self.0.margin.store(bytes, std::sync::atomic::Ordering::Relaxed) }

    /// `STRATA_KV_HOST` on Vulkan: the K/V cache in host-visible memory (GTT on a discrete AMD card), which the
    /// GPU kernels read over PCIe, so the VRAM it would take is free for experts. There is no CPU decode attention
    /// here (`attn_host` keeps the default): decode runs the usual GPU kernels on the host-backed buffers, which
    /// costs PCIe reads per attended row — little for sparse-attention layers, the whole cache for dense ones.
    /// Unlike `alloc` this takes no margin check: host memory is not VRAM.
    fn alloc_host(&self, bytes: usize) -> anyhow::Result<Buf> { Ok(self.buf(bytes, HOST)?.0) }

    /// The saved state of each `--parallel` slot in host-visible memory (GTT on a discrete card), as HIP and CUDA
    /// keep it in pinned host memory: without it four 131k slots took ~4 GB of VRAM from the experts.
    fn host_buf(&self, bytes: usize) -> anyhow::Result<Option<Buf>> { Ok(Some(self.buf(bytes, HOST)?.0)) }

    fn htod(&self, src: &[u8], dst: &Buf, off: usize) -> anyhow::Result<()> {
        ensure!(off + src.len() <= dst.len(), "htod: {} bytes at {off} into {}", src.len(), dst.len());
        let mut st = self.0.st();
        if st.step_pos.is_some_and(|(a, _)| dst.addr() + off as u64 == a) { st.step_pos = None; }
        // A small copy goes inline into the open command buffer, with no staging round trip and no wait: the next
        // submit (a graph replay or a flush) carries it.
        if !src.is_empty() && src.len() <= 65536 && src.len() % 4 == 0 && st.rec.is_none() {
            let (b, o) = st.find(dst.addr() + off as u64, src.len())?;
            if o % 4 == 0 {
                let cb = self.0.open_cb(&mut st)?;
                self.0.barrier(cb, false);
                unsafe { self.0.dev.cmd_update_buffer(cb, b, o, src) };
                self.0.barrier(cb, false);
                return Ok(());
            }
        }
        // Larger copies fill `staging` front to back and wait only when it is full, so a run of uploads (experts
        // streamed in prefill) overlaps each copy on the GPU with the host filling the next.
        ensure!(st.rec.is_none(), "a host copy while recording a graph");
        if st.beside {
            for (i, c) in src.chunks(STAGING).enumerate() {
                if st.staged + c.len() > STAGING {
                    // Wrap to the start of the ring, past the copies of the open command buffer.
                    if st.cstaged { self.0.flush(&mut st)?; } else { self.0.tsubmit(&mut st)?; st.staged = 0; }
                }
                let at = st.staged;
                self.0.ring_wait(&mut st, at, c.len())?;
                let (b, o) = st.find(dst.addr() + (off + i * STAGING) as u64, c.len())?;
                unsafe { std::ptr::copy_nonoverlapping(c.as_ptr(), (st.map + at) as *mut u8, c.len()) };
                let cb = self.0.topen(&mut st)?;
                let r = vk::BufferCopy::default().src_offset(at as u64).dst_offset(o).size(c.len() as u64);
                unsafe { self.0.dev.cmd_copy_buffer(cb, st.staging.0, b, &[r]) };
                st.staged = (at + c.len()).next_multiple_of(256);
                st.tbytes += c.len();
                if st.tbytes >= SUBMIT_BYTES { self.0.tsubmit(&mut st)?; }
            }
            return Ok(());
        }
        for (i, c) in src.chunks(STAGING).enumerate() {
            if st.staged + c.len() > STAGING { self.0.flush(&mut st)?; }
            // Submit the work recorded so far first, so the GPU runs it while the host fills staging.
            if st.cur.is_some() && st.ops != st.copied.0 { self.0.submit(&mut st, None, false)?; }
            let (b, o) = st.find(dst.addr() + (off + i * STAGING) as u64, c.len())?;
            let at = st.staged;
            self.0.ring_wait(&mut st, at, c.len())?;
            unsafe { std::ptr::copy_nonoverlapping(c.as_ptr(), (st.map + at) as *mut u8, c.len()) };
            let cb = self.0.open_cb(&mut st)?;
            let r = vk::BufferCopy::default().src_offset(at as u64).dst_offset(o).size(c.len() as u64);
            unsafe { self.0.dev.cmd_copy_buffer(cb, st.staging.0, b, &[r]) };
            // Inside `batch` the copy may overlap the dispatches after it; the batch ends with a barrier.
            if !st.batch { self.0.barrier(cb, false); }
            st.staged = (at + c.len()).next_multiple_of(256);
            st.cstaged = true;
            st.copied = (st.ops, st.copied.1 + c.len());
            if st.copied.1 >= SUBMIT_BYTES { self.0.submit(&mut st, None, false)?; }
        }
        Ok(())
    }

    fn dtoh(&self, src: &Buf, off: usize, dst: &mut [u8]) -> anyhow::Result<()> {
        ensure!(off + dst.len() <= src.len(), "dtoh: {} bytes at {off} from {}", dst.len(), src.len());
        let mut st = self.0.st();
        for (i, c) in dst.chunks_mut(STAGING).enumerate() {
            let (b, o) = st.find(src.addr() + (off + i * STAGING) as u64, c.len())?;
            self.0.ring_wait(&mut st, 0, c.len())?;  // transfer-queue copies may still read staging
            let cb = self.0.cb(&mut st)?;
            let r = vk::BufferCopy::default().src_offset(o).size(c.len() as u64);
            unsafe { self.0.dev.cmd_copy_buffer(cb, b, st.staging.0, &[r]) };
            self.0.barrier(cb, true);
            self.0.flush(&mut st)?;
            unsafe { std::ptr::copy_nonoverlapping(st.map as *const u8, c.as_mut_ptr(), c.len()) };
        }
        Ok(())
    }

    fn dtod(&self, src: &Buf, src_off: usize, dst: &Buf, dst_off: usize, bytes: usize) -> anyhow::Result<()> {
        ensure!(src_off + bytes <= src.len() && dst_off + bytes <= dst.len(), "dtod: {bytes} bytes out of range");
        if bytes == 0 { return Ok(()); }
        let mut st = self.0.st();
        let (s, so) = st.find(src.addr() + src_off as u64, bytes)?;
        let (d, d_o) = st.find(dst.addr() + dst_off as u64, bytes)?;
        let cb = self.0.cb(&mut st)?;
        unsafe { self.0.dev.cmd_copy_buffer(cb, s, d, &[vk::BufferCopy::default().src_offset(so).dst_offset(d_o).size(bytes as u64)]) };
        if !st.batch { self.0.barrier(cb, false); }
        Ok(())
    }

    fn memset(&self, dst: &Buf) -> anyhow::Result<()> {
        // Only `dst`'s own bytes: it may be a slice of a larger buffer (the prefill slab at the top of the expert
        // arena under --chunk dynamic), and filling the whole buffer wiped the resident experts.
        let len = dst.len();
        if len == 0 { return Ok(()); }
        let tail = len % 4;
        {
            let mut st = self.0.st();
            let (b, o) = st.find(dst.addr(), len)?;
            ensure!(o % 4 == 0, "memset: offset {o} is not 4-byte aligned");
            if len >= 4 {
                let cb = self.0.cb(&mut st)?;
                unsafe { self.0.dev.cmd_fill_buffer(cb, b, o, (len - tail) as u64, 0) };
                self.0.barrier(cb, false);
            }
        }
        if tail > 0 { self.htod(&[0u8; 3][..tail], dst, len - tail)?; }
        Ok(())
    }

    /// Free from `VK_EXT_memory_budget` when the driver has it, else the heap size less this backend's buffers.
    /// On an iGPU (e.g. AMD Radeon 890M), `Inner::buffer` falls back from the small BIOS DEVICE_LOCAL carveout to the
    /// unified HOST (GTT) heap, so sum all unique DEVICE+HOST heaps and cap `free` by available host RAM to avoid OOM.
    fn mem_info(&self) -> anyhow::Result<(usize, usize)> {
        let m = &self.0.mem;
        let heaps = if self.0.igpu {
            igpu_heaps(m)
        } else {
            let h = (0..m.memory_heap_count as usize).find(|&h| m.memory_heaps[h].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
                .context("no device-local heap")?;
            vec![h]
        };
        anyhow::ensure!(!heaps.is_empty(), "no device-local heap");
        let total: usize = heaps.iter().map(|&h| m.memory_heaps[h].size as usize).fold(0usize, usize::saturating_add);
        let free = if !self.0.budget {
            total.saturating_sub(self.0.st().bufs.values().map(|b| b.1).sum())
        } else {
            let mut b = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
            let mut p = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut b);
            unsafe { self.0.instance.get_physical_device_memory_properties2(self.0.pd, &mut p) };
            let _ = p;
            heaps.iter().map(|&h| b.heap_budget[h].saturating_sub(b.heap_usage[h]) as usize).fold(0usize, usize::saturating_add)
                .saturating_add(if crate::backend::margin_floor() { self.0.freed.sum_at(std::time::Instant::now()) } else { 0 })
        };
        let free = if self.0.igpu {
            let capped = crate::memory::available_ram().map_or(free, |avail| free.min(avail as usize));
            capped.min(total)
        } else {
            free.min(total)
        };
        Ok((free, total))
    }

    fn sync(&self) -> anyhow::Result<()> { self.0.flush(&mut self.0.st()) }

    /// Apple GPUs go through MoltenVK, which runs every compute encoder serially (MTLDispatchTypeSerial): a batch's dispatches do not overlap there,
    /// the callers then pair what they would have overlapped (qkv and gate in one GEMV), one dispatch fewer, the same
    /// results. STRATA_VK_HC_FUSE=0 keeps the overlapping form.
    fn batch_overlaps(&self) -> bool { !(self.0.apple && hc_fuse()) }

    /// A reusable command buffer per key, submitted without waiting. `STRATA_NO_GRAPH` runs `f` every time instead.
    fn batch(&self, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> {
        self.0.st().batch = true;
        let r = f();
        let mut st = self.0.st();
        st.batch = false;
        let cb = self.0.cb(&mut st)?;
        self.0.barrier(cb, false);
        r
    }
    fn beside_overlaps(&self) -> bool { self.0.tq.is_some() }
    fn stalled(&self) -> bool { std::mem::take(&mut self.0.st().stalled) }
    /// With a transfer queue: the work so far is submitted, the copies of `f` go to the transfer queue after it, and
    /// `f`'s dispatches are submitted without waiting for them; the compute submit after the next `beside` waits for them.
    fn beside_active(&self) -> bool { self.0.tq.is_some() && self.0.st().beside }

    fn beside(&self, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> {
        if self.0.tq.is_none() { return f(); }
        let prev = {
            let mut st = self.0.st();
            ensure!(st.rec.is_none() && !st.batch, "beside inside a graph or batch");
            self.0.submit(&mut st, None, false)?;
            st.bwait = st.cval;
            std::mem::replace(&mut st.beside, true)
        };
        struct Off<'a>(&'a Inner, bool);
        impl Drop for Off<'_> {
            fn drop(&mut self) { self.0.st().beside = self.1; }
        }
        let r = {
            let _off = Off(&self.0, prev);
            f()
        };
        let mut st = self.0.st();
        self.0.tsubmit(&mut st)?;
        self.0.submit(&mut st, None, false)?;
        let tv = st.tval;
        st.twait = std::mem::replace(&mut st.tlag, tv);
        r
    }
    fn kick(&self) -> anyhow::Result<()> {
        let mut st = self.0.st();
        if st.rec.is_some() || st.batch || st.beside { return Ok(()); }
        self.0.submit(&mut st, None, false)
    }
    fn beside_join(&self) -> anyhow::Result<()> {
        if self.0.tq.is_none() { return Ok(()); }
        let mut st = self.0.st();
        st.twait = st.tval;
        st.tlag = 0;
        Ok(())
    }
    fn graph(&self, key: u64, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> {
        let mut st = self.0.st();
        if let Some(&g) = st.graphs.get(&key) { return self.0.enqueue_cb(&mut st, Some(g)); }
        if std::env::var_os("STRATA_NO_GRAPH").is_some() { drop(st); return f(); }
        let c = unsafe { self.0.dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(st.gpool)
            .command_buffer_count(1)) }?[0];
        unsafe { self.0.dev.begin_command_buffer(c, &vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::SIMULTANEOUS_USE)) }?;
        st.rec = Some(c);
        if st.need_cond { self.0.cond_on(&mut st, c); }
        drop(st);
        let r = f();
        let mut st = self.0.st();
        st.rec = None;
        self.0.end_cond(&mut st, c);
        unsafe { self.0.dev.end_command_buffer(c) }?;
        if let Err(e) = r { unsafe { self.0.dev.free_command_buffers(st.gpool, &[c]) }; return Err(e); }
        st.graphs.insert(key, c);
        self.0.enqueue_cb(&mut st, Some(c))
    }
    fn graph_drop(&self, key: u64) -> anyhow::Result<()> {
        let mut st = self.0.st();
        let Some(c) = st.graphs.remove(&key) else { return Ok(()) };
        // The buffer may still be queued or running.
        self.0.flush(&mut st)?;
        unsafe { self.0.dev.free_command_buffers(st.gpool, &[c]) };
        Ok(())
    }
    fn graph_clear(&self) -> anyhow::Result<()> {
        let mut st = self.0.st();
        if st.graphs.is_empty() { return Ok(()) }
        self.0.flush(&mut st)?;
        let cs: Vec<_> = st.graphs.drain().map(|(_, c)| c).collect();
        unsafe { self.0.dev.free_command_buffers(st.gpool, &cs) };
        Ok(())
    }

    fn moe_mailbox_optional(&self) -> bool { true }
    fn verify_rows(&self) -> usize { crate::cpu_worker::TMAX }

    /// Device memory mapped through the BAR (`BAR`, or `BAR_AMD`).
    fn host_mailbox(&self, words: usize) -> anyhow::Result<(Buf, *mut u32)> {
        let (b, p) = self.buf(4 * words.max(1), if self.0.amd_coherent { BAR_AMD } else { BAR })?;
        Ok((b, p.cast()))
    }
    fn preflight(&self, types: &[GgmlType], verbose: bool) -> anyhow::Result<()> { Vk::preflight(self, types, verbose) }
    fn kv_words(&self, n: usize, hd: usize) -> usize {
        crate::cuda::kv_mode_words(self.0.kv_k_mode, n, hd)
    }
    fn kv_words_v(&self, n: usize, hd: usize) -> usize {
        crate::cuda::kv_mode_words(self.0.kv_v_mode, n, hd)
    }
    fn kv_modes(&self) -> (u32, u32) { (self.0.kv_k_mode, self.0.kv_v_mode) }

    fn gemm(&self, ty: GgmlType, rows: usize, cols: usize, tiles: u64, n_tiles: usize, x: u64, x_stride: usize, n_x: usize, xrow: u64, y: u64, y_stride: usize, act: i32) -> anyhow::Result<()> {
        self.gemm_raw(ty, rows, cols, tiles, n_tiles, 0, 0, x, x_stride, n_x, xrow, y, y_stride, act, 1.0f32)
    }
    fn gemm_dense(&self, w: &GpuTensor, n: usize, x: u64, x_stride: usize, y: u64, y_stride: usize, act: i32) -> anyhow::Result<()> {
        self.gemm_raw(w.ty, w.rows, w.cols, 0, n.div_ceil(128), w.ptr, n, x, x_stride, n, 0, y, y_stride, act, w.scale)
    }
    fn int8_gemm(&self, ty: GgmlType) -> bool { Vk::mmq(self, ty) }

    fn prequant_gemm_x(&self, w: &GpuTensor, n: usize, x: u64, x_stride: usize) -> anyhow::Result<()> {
        let mut q8 = self.q8_mutex(n, w.cols).lock().unwrap();
        self.q8_x(&mut q8, w.ty, w.cols, n, x, x_stride)?;
        Ok(())
    }
    fn gemv(&self, w: &GpuTensor, x: u64, y: u64) -> anyhow::Result<()> { self.gemvq(w, x, 0, 0, y, 0, 1) }
    fn gemvn(&self, w: &GpuTensor, x: u64, x_stride: usize, y: u64, y_stride: usize, nt: usize) -> anyhow::Result<()> {
        self.gemvq(w, x, x_stride, 0, y, y_stride, nt)
    }
    fn gemvq(&self, w: &GpuTensor, x: u64, x_stride: usize, xq: u64, y: u64, y_stride: usize, nt: usize) -> anyhow::Result<()> {
        ensure!((1..=crate::cpu_worker::TMAX).contains(&nt), "gemvn: {nt} inputs (1 to {})", crate::cpu_worker::TMAX);
        let (nc, spec) = (gemv_cols(self.0.llama, w.ty, w.cols)?, [&self.wspec(w.ty)[..], &[nt as u32]].concat());
        if w.ty.float_x() {
            // Rows per workgroup as CUDA gemv_cfg: 8 for tall matrices, else 1 (hc_attn_up 10240 x 320).
            let wpb = if w.rows >= 4096 { 8 } else { 1 };
            let spec = [&spec[..], &[32 * wpb as u32]].concat();
            return self.run("gemv_f", &spec, [w.rows.div_ceil(wpb), 1, 1], &[&w.ptr, &x, &y, &(x_stride as u32), &(y_stride as u32), &nc, &(w.rows as u32), &w.scale, &0u64, &0u64, &0u32, &0f32]);
        }
        if let Some(rpw) = self.gemv_g_rows(w.ty, w.cols, nt, x) {
            let spec = [&spec[..], &[self.gemv_g_ks(w.cols)]].concat();
            return self.run("gemv_g", &spec, [w.rows.div_ceil(rpw), 1, 1], &[&w.ptr, &x, &y, &0u64, &0u64, &0u64, &(y_stride as u32), &(w.rows as u32), &0u32, &nc, &w.scale, &1.0f32, &(x_stride as u32), &0f32]);
        }
        let xq = if xq != 0 { xq } else {
            ensure!(nt * w.cols * 9 / 8 <= XQ, "gemv: {nt} x {} inputs do not fit the quantized-x buffer", w.cols);
            self.quant_xq(x, x_stride, w.cols, nt, self.1.addr())?;
            self.1.addr()
        };
        let r = self.gemv_rows_sg(w.rows);
        let spec = [&spec[..], &[r]].concat();
        self.run("gemv_q", &spec, [w.rows.div_ceil(8 * r as usize), 1, 1], &[&w.ptr, &xq, &y, &0u64, &0u64, &0u64, &(y_stride as u32), &(w.rows as u32), &0u32, &nc, &w.scale, &1.0f32])
    }
    fn gemvq2(&self, a: &GpuTensor, b: &GpuTensor, x: u64, x_stride: usize, xq: u64, ya: u64, yb: u64, nt: usize) -> anyhow::Result<()> {
        if hc_fuse() && a.ty == b.ty && a.cols == b.cols && a.ty.float_x() && (1..=crate::cpu_worker::TMAX).contains(&nt) {
            // Both float matrices in one gemv_f dispatch (the router and the shared expert's gate, QSA's two projections).
            let (nc, spec) = (gemv_cols(self.0.llama, a.ty, a.cols)?, [&self.wspec(a.ty)[..], &[nt as u32]].concat());
            let wpb = if a.rows >= 4096 { 8 } else { 1 };
            let spec = [&spec[..], &[32 * wpb as u32]].concat();
            return self.run("gemv_f", &spec, [(a.rows + b.rows).div_ceil(wpb), 1, 1],
                &[&a.ptr, &x, &ya, &(x_stride as u32), &(a.rows as u32), &nc, &(a.rows as u32), &a.scale, &b.ptr, &yb, &(b.rows as u32), &b.scale]);
        }
        if a.ty != b.ty || a.cols != b.cols || a.ty.float_x() {
            self.gemvq(a, x, x_stride, xq, ya, a.rows, nt)?;
            return self.gemvq(b, x, x_stride, xq, yb, b.rows, nt);
        }
        ensure!((1..=crate::cpu_worker::TMAX).contains(&nt), "gemvq2: {nt} inputs (1 to {})", crate::cpu_worker::TMAX);
        let (nc, spec) = (gemv_cols(self.0.llama, a.ty, a.cols)?, [&self.wspec(a.ty)[..], &[nt as u32]].concat());
        if let Some(rpw) = self.gemv_g_rows(a.ty, a.cols, nt, x) {
            let spec = [&spec[..], &[self.gemv_g_ks(a.cols)]].concat();
            return self.run("gemv_g", &spec, [(a.rows + b.rows).div_ceil(rpw), 1, 1],
                &[&a.ptr, &x, &ya, &b.ptr, &yb, &0u64, &(a.rows as u32), &(a.rows as u32), &(b.rows as u32), &nc, &a.scale, &b.scale, &(x_stride as u32), &0f32]);
        }
        let xq = if xq != 0 { xq } else {
            ensure!(nt * a.cols * 9 / 8 <= XQ, "gemvq2: {nt} x {} inputs do not fit the quantized-x buffer", a.cols);
            self.quant_xq(x, x_stride, a.cols, nt, self.1.addr())?;
            self.1.addr()
        };
        let r = self.gemv_rows_sg(a.rows + b.rows);
        let spec = [&spec[..], &[r]].concat();
        self.run("gemv_q", &spec, [(a.rows + b.rows).div_ceil(8 * r as usize), 1, 1],
            &[&a.ptr, &xq, &ya, &b.ptr, &yb, &0u64, &(a.rows as u32), &(a.rows as u32), &(b.rows as u32), &nc, &a.scale, &b.scale])
    }
    fn gemvq2_silu_n(&self, a: &GpuTensor, b: &GpuTensor, x: u64, x_stride: usize, ya: u64, yb: u64, nt: usize, sc: f32) -> anyhow::Result<bool> {
        if !hc_fuse() || a.ty != b.ty || a.cols != b.cols || sc == 0.0 || !(1..=crate::cpu_worker::TMAX).contains(&nt) { return Ok(false) }
        let Some(rpw) = self.gemv_g_rows(a.ty, a.cols, nt, x) else { return Ok(false) };
        let (nc, spec) = (gemv_cols(self.0.llama, a.ty, a.cols)?, [&self.wspec(a.ty)[..], &[nt as u32], &[self.gemv_g_ks(a.cols)]].concat());
        self.run("gemv_g", &spec, [(a.rows + b.rows).div_ceil(rpw), 1, 1],
            &[&a.ptr, &x, &ya, &b.ptr, &yb, &0u64, &(a.rows as u32), &(a.rows as u32), &(b.rows as u32), &nc, &a.scale, &b.scale, &(x_stride as u32), &sc])?;
        Ok(true)
    }
    fn supports_gemv_rows(&self) -> bool { true }
    fn gemv_rows(&self, w: &GpuTensor, x: u64, ids: u64, n_rows: usize, y: u64) -> anyhow::Result<()> {
        self.gemv_rows_n(w, x, w.cols, 0, ids, n_rows, y, 1)
    }
    fn gemv_rows_n(&self, w: &GpuTensor, x: u64, x_stride: usize, xq: u64, ids: u64, n_rows: usize, y: u64, nt: usize) -> anyhow::Result<()> {
        ensure!(!w.ty.float_x(), "gemv_rows: float weights unsupported");
        ensure!((1..=crate::cpu_worker::TMAX).contains(&nt), "gemv_rows_n: {nt} inputs (1 to {})", crate::cpu_worker::TMAX);
        let (nc, spec) = (gemv_cols(self.0.llama, w.ty, w.cols)?, [&self.wspec(w.ty)[..], &[nt as u32]].concat());
        if let Some(rpw) = self.gemv_g_rows(w.ty, w.cols, nt, x) {
            let spec = [&spec[..], &[self.gemv_g_ks(w.cols)]].concat();
            return self.run("gemv_g", &spec, [n_rows.div_ceil(rpw), 1, 1], &[&w.ptr, &x, &y, &0u64, &0u64, &ids, &(n_rows as u32), &(n_rows as u32), &0u32, &nc, &w.scale, &1.0f32, &(x_stride as u32), &0f32]);
        }
        let xq = if xq != 0 { xq } else {
            ensure!(nt * w.cols * 9 / 8 <= XQ, "gemv_rows: {nt} x {} do not fit quantized-x buffer", w.cols);
            self.quant_xq(x, x_stride, w.cols, nt, self.1.addr())?;
            self.1.addr()
        };
        let r = self.gemv_rows_sg(n_rows);
        let spec = [&spec[..], &[r]].concat();
        self.run("gemv_q", &spec, [n_rows.div_ceil(8 * r as usize), 1, 1], &[&w.ptr, &xq, &y, &0u64, &0u64, &ids, &(n_rows as u32), &(n_rows as u32), &0u32, &nc, &w.scale, &1.0f32])
    }
    fn moe_gemv(&self, ty: GgmlType, rows: usize, cols: usize, w: u64, stride: usize, ids: u64, k: usize, x: u64, x_stride: usize, xg: usize, y: u64, pair: Option<(i64, i64)>, xq: u64) -> anyhow::Result<()> {
        self.moe_gemv_nm(ty, rows, cols, w, stride, ids, k, x, x_stride, xg, y, pair, xq, k / xg.max(1))
    }
    fn dequant(&self, w: &GpuTensor, rows: usize, out: u64) -> anyhow::Result<()> {
        self.run("dequant", &self.wspec(w.ty), [rows, 1, 1], &[&w.ptr, &out, &gemv_cols(0, w.ty, w.cols)?, &w.scale])
    }
    fn quant_xq(&self, x: u64, x_stride: usize, n: usize, nt: usize, out: u64) -> anyhow::Result<()> {
        self.run("quant_xq", &[self.0.llama], [n.div_ceil(256), nt, 1], &[&x, &out, &0u64, &(x_stride as u32), &(n as u32), &0u64, &0u64, &0u64, &0u64, &0u64, &0u32, &0u32, &0u32])
    }
    // The SwiGLU computed while quantizing x for the GEMV: one dispatch fewer (on CUDA a separate quantization lost).
    fn swiglu_q(&self, g: u64, u: u64, n: usize, rows: usize, xq: u64) -> anyhow::Result<u64> {
        self.run("swiglu_q", &[self.0.llama], [n.div_ceil(256), rows, 1], &[&g, &xq, &u, &(n as u32), &(n as u32), &(if self.0.apple { g } else { 0u64 }), &0u64, &0u64, &0u64, &0u64, &0u32, &0u32, &0u32])?;
        Ok(xq)
    }
    /// Both SwiGLUs (the routed experts' and the shared expert's) in one dispatch, workgroup z picking the set: each
    /// value quantized as swiglu_q does.
    fn swiglu_q2(&self, a: (u64, u64, usize, usize, u64), b: (u64, u64, usize, usize, u64)) -> anyhow::Result<bool> {
        if !hc_fuse() || a.4 == 0 || b.4 == 0 { return Ok(false) }
        let (oa, ob) = if self.0.apple { (a.0, b.0) } else { (0, 0) };
        self.run("swiglu_q", &[self.0.llama], [a.2.max(b.2).div_ceil(256), a.3.max(b.3), 2], &[&a.0, &a.4, &a.1, &(a.2 as u32), &(a.2 as u32), &oa,
            &b.0, &b.4, &b.1, &ob, &(b.2 as u32), &(a.3 as u32), &(b.3 as u32)])?;
        Ok(true)
    }
    fn rms_norm(&self, x: u64, x_stride: usize, w: u64, out: u64, out_stride: usize, n: usize, rows: usize, eps: f32) -> anyhow::Result<()> {
        self.rms_norm_q(x, x_stride, w, out, out_stride, n, rows, eps, 0, 0)
    }
    fn rms_norm_q(&self, x: u64, x_stride: usize, w: u64, out: u64, out_stride: usize, n: usize, rows: usize, eps: f32, xq: u64, res: u64) -> anyhow::Result<()> {
        self.run("rms_norm", &[self.0.llama], [rows, 1, 1], &[&x, &w, &out, &xq, &(x_stride as u32), &(out_stride as u32), &(n as u32), &eps, &0u64, &0f64, &0u32, &0u32, &res, &0u64, &0u64, &0u64, &0u64, &0u32])
    }
    /// All streams in one dispatch (a row per stream and token, gamma by stream): the same per-row arithmetic as one
    /// rms_norm per stream, 1 dispatch for hc. STRATA_VK_HC_FUSE=0 keeps one per stream.
    fn rms_norm_streams(&self, x: u64, w: u64, out: u64, n: usize, hc: usize, nt: usize, eps: f32) -> anyhow::Result<()> {
        if !hc_fuse() {
            for s in 0..hc {
                let o = 4 * (s * n) as u64;
                self.rms_norm(x + o, hc * n, w + o, out + o, hc * n, n, nt, eps)?;
            }
            return Ok(());
        }
        self.run("rms_norm", &[self.0.llama], [hc * nt, 1, 1], &[&x, &w, &out, &0u64, &(n as u32), &(n as u32), &(n as u32), &eps, &0u64, &0f64, &0u32, &0u32, &0u64, &0u64, &0u64, &0u64, &0u64, &(hc as u32)])
    }
    fn rms_norm_rope(&self, x: u64, x_stride: usize, w: u64, out: u64, n: usize, rows: usize, eps: f32, per: usize, n_rot: usize, step: u64, base: f32) -> anyhow::Result<()> {
        self.rms_norm_rope_kv(x, x_stride, w, out, n, rows, eps, per, n_rot, step, base, 0, 0, 0)
    }
    fn rms_norm_rope_kv(&self, x: u64, x_stride: usize, w: u64, out: u64, n: usize, rows: usize, eps: f32, per: usize, n_rot: usize, step: u64, base: f32, v: u64, kc: u64, vc: u64) -> anyhow::Result<()> {
        self.rope_rows(x, x_stride, w, out, n, rows, eps, per, n_rot, step, base, v, kc, vc, 0)
    }
    fn kv_rows(&self) -> bool { self.0.llama == 0 }  // attn_decode_llama has no kvt
    fn rms_norm_rope_qk_rows(&self, q: u64, q_stride: usize, qw: u64, qo: u64, nh: usize, k: u64, kw: u64, ko: u64, nkv: usize, hd: usize, eps: f32, n_rot: usize,
                             step: u64, base: f32, v: u64, kvt: u64, nt: usize) -> anyhow::Result<()> {
        self.rope_rows(q, q_stride, qw, qo, hd, nt * nh, eps, nh, n_rot, step, base, 0, 0, 0, kvt)?;
        self.rope_rows(k, hd, kw, ko, hd, nt * nkv, eps, nkv, n_rot, step, base, v, 0, 0, kvt)
    }
    fn attn_rows(&self, q: u64, qg: u64, out: u64, part: u64, step: u64, nh: usize, nkv: usize, hd: usize, scale: f32, nt: usize, sink: u64, win: usize, kvt: u64, splits: usize) -> anyhow::Result<()> {
        self.attn(q, 0, 0, qg, out, part, step, nh, nkv, hd, scale, 0, nt, 0, 0, 0, sink, win, kvt, splits)
    }
    fn argmax_rows(&self, x: u64, n: usize, rows: usize, out: u64) -> anyhow::Result<()> {
        // One workgroup per row reads 1 MB (a 248320-token vocabulary) in ~25 us; 64 per row share it. The partials go
        // to the quantized-x scratch buffer, which no op reads before writing it.
        ensure!(rows * 64 * 8 <= XQ, "argmax_rows: {rows} rows");
        let part = self.1.addr();
        self.run("argmax_rows", &[0, 0], [64, rows, 1], &[&x, &part, &out, &(n as u32)])?;
        self.run("argmax_rows", &[0, 1], [rows, 1, 1], &[&x, &part, &out, &(n as u32)])
    }
    fn l2_norm(&self, x: u64, n: usize, per: usize, stride: usize, rows: usize, eps: f32) -> anyhow::Result<()> {
        self.run("l2_norm", &[], [rows, 1, 1], &[&x, &(n as u32), &(per as u32), &(stride as u32), &eps])
    }
    fn rope_pairs(&self, x: u64, stride: usize, heads: usize, per: usize, n_rot: usize, step: u64, base: f32, lo: usize, hi: usize) -> anyhow::Result<()> {
        let ts = (base as f64).powf(-2.0 / n_rot as f64);
        self.run("rope_neox", &[], [heads / per, 1, 1], &[&x, &step, &ts, &(stride as u32), &(per as u32), &(n_rot as u32), &(lo as u32), &(hi as u32)])
    }
    fn add(&self, x: u64, y: u64, n: usize) -> anyhow::Result<()> { self.run("add", &[], [n.div_ceil(256), 1, 1], &[&x, &y, &(n as u32)]) }
    fn swiglu(&self, g: u64, u: u64, n: usize) -> anyhow::Result<()> { self.run("swiglu", &[], [n.div_ceil(256), 1, 1], &[&g, &u, &(n as u32)]) }
    fn swiglu_clamp(&self, g: u64, u: u64, n: usize, lim: f32) -> anyhow::Result<()> { self.run("swiglu_clamp", &[], [n.div_ceil(256), 1, 1], &[&g, &u, &(n as u32), &lim]) }
    fn situ(&self, y: u64, n: usize, rows: usize, scale: u64, beta: f32, lb: f32) -> anyhow::Result<()> {
        self.run("situ", &[], [(n * rows).div_ceil(256), 1, 1], &[&y, &scale, &(n as u32), &(rows as u32), &beta, &lb])
    }
    fn situ_q(&self, y: u64, n: usize, rows: usize, s: u64, beta: f32, lb: f32, xq: u64) -> anyhow::Result<()> {
        ensure!(n % 32 == 0, "situ_q: n ({n}) must be a multiple of 32");
        self.run("situ_q", &[self.0.llama], [n.div_ceil(256), rows, 1], &[&y, &xq, &s, &(n as u32), &beta, &lb])
    }
    fn softcap(&self, x: u64, n: usize, cap: f32) -> anyhow::Result<()> {
        self.run("softcap", &[], [n.div_ceil(256), 1, 1], &[&x, &(n as u32), &cap])
    }
    fn ink_mix_n(&self, blocks: u64, nb: usize, cur: u64, q: u64, nq: usize, out: u64, n: usize, nt: usize) -> anyhow::Result<()> {
        self.run("ink_mix", &[], [nq, nt, 1], &[&blocks, &cur, &q, &out, &(nb as u32), &(n as u32), &(nt as u32)])
    }
    fn ink_ctrl_n(&self, down: u64, gain: u64, forget: u64, cur: u64, nins: usize, msg: u64, gate: u64, out: u64, n: usize, rank: usize, count: usize, nt: usize) -> anyhow::Result<()> {
        self.run("ink_ctrl_gate", &[], [rank, count, nt], &[&down, &cur, &msg, &gate, &(nins as u32), &(n as u32), &(rank as u32), &(nt as u32)])?;
        self.run("ink_ctrl_out", &[], [n.div_ceil(256), count, nt], &[&gain, &forget, &gate, &cur, &msg, &out, &(nins as u32), &(n as u32), &(rank as u32), &(nt as u32)])
    }
    fn ink_conv(&self, cur: u64, w: u64, taps: u64, hist: u64, out: u64, n: usize, n_conv: usize, per: usize) -> anyhow::Result<()> {
        self.run("ink_conv", &[], [n.div_ceil(256), 1, 1], &[&cur, &w, &taps, &hist, &out, &(n as u32), &(n_conv as u32), &(per as u32)])
    }
    fn ink_conv_batch(&self, cur: u64, w: u64, taps: u64, hist: u64, out: u64, n: usize, n_conv: usize, per: usize, nt: usize) -> anyhow::Result<()> {
        ensure!(cur != out, "ink_conv_batch: out must not alias cur");
        ensure!(n_conv <= 8, "ink_conv_batch: n_conv={n_conv} > 8");
        self.run("ink_conv_batch", &[], [n.div_ceil(256), nt, 1], &[&cur, &w, &taps, &hist, &out, &(n as u32), &(n_conv as u32), &(per as u32), &(nt as u32), &0u32])?;
        self.run("ink_conv_batch", &[], [n.div_ceil(256), 1, 1], &[&cur, &w, &taps, &hist, &out, &(n as u32), &(n_conv as u32), &(per as u32), &(nt as u32), &1u32])
    }
    fn ink_clip_n(
        &self, x: u64, scale: u64, w: usize, rows: usize, nt: usize,
        thr: f32, eps: f32, mul: f32,
        dst: u64, dst_at0: usize, dst_ring: usize,
        pos0: usize, log_alpha: f32, log_floor: f32,
    ) -> anyhow::Result<()> {
        ensure!(w <= 128, "ink_clip_n: w={w} > 128");
        let quant = |m: u32| m > 0;
        ensure!(!(quant(self.0.kv_k_mode) || quant(self.0.kv_v_mode)) || dst == 0 || w % 32 == 0, "ink_clip_n: quantized KV requires w % 32 == 0 (got {w})");
        let ring = if dst != 0 { dst_ring.max(1) } else { 1 };
        let fl = if log_alpha == 0.0 && log_floor == 0.0 { 1.0 } else { log_floor };
        self.run("ink_clip", &[], [rows, nt, 1], &[
            &x, &scale, &dst, &0u64, &(w as u32), &thr, &eps, &mul,
            &(dst_at0 as u32), &(ring as u32), &(pos0 as u32), &log_alpha, &fl, &0u32,
        ])
    }
    fn ink_clip_pos(
        &self, x: u64, scale: u64, w: usize, rows: usize, nt: usize,
        thr: f32, eps: f32, mul: f32,
        dst: u64, dst_ring: usize,
        pos_ptr: u64, log_alpha: f32, log_floor: f32,
    ) -> anyhow::Result<()> {
        ensure!(w <= 128, "ink_clip_pos: w={w} > 128");
        ensure!(!(self.0.kv_k_mode > 0 || self.0.kv_v_mode > 0) || dst == 0 || w % 32 == 0, "ink_clip_pos: quantized KV requires w % 32 == 0 (got {w})");
        let ring = if dst != 0 { dst_ring.max(1) } else { 1 };
        let fl = if log_alpha == 0.0 && log_floor == 0.0 { 1.0 } else { log_floor };
        self.run("ink_clip", &[], [rows, nt, 1], &[
            &x, &scale, &dst, &pos_ptr, &(w as u32), &thr, &eps, &mul,
            &0u32, &(ring as u32), &0u32, &log_alpha, &fl, &0u32,
        ])
    }
    fn ink_clip_n_v(
        &self, x: u64, scale: u64, w: usize, rows: usize, nt: usize,
        thr: f32, eps: f32, mul: f32,
        dst: u64, dst_at0: usize, dst_ring: usize,
        pos0: usize, log_alpha: f32, log_floor: f32,
    ) -> anyhow::Result<()> {
        ensure!(w <= 128, "ink_clip_n: w={w} > 128");
        let quant = self.0.kv_k_mode > 0 || self.0.kv_v_mode > 0;
        ensure!(!quant || dst == 0 || w % 32 == 0, "ink_clip_n: quantized KV requires w % 32 == 0 (got {w})");
        let ring = if dst != 0 { dst_ring.max(1) } else { 1 };
        let fl = if log_alpha == 0.0 && log_floor == 0.0 { 1.0 } else { log_floor };
        self.run("ink_clip", &[], [rows, nt, 1], &[
            &x, &scale, &dst, &0u64, &(w as u32), &thr, &eps, &mul,
            &(dst_at0 as u32), &(ring as u32), &(pos0 as u32), &log_alpha, &fl, &1u32,
        ])
    }
    fn ink_clip_pos_v(
        &self, x: u64, scale: u64, w: usize, rows: usize, nt: usize,
        thr: f32, eps: f32, mul: f32,
        dst: u64, dst_ring: usize,
        pos_ptr: u64, log_alpha: f32, log_floor: f32,
    ) -> anyhow::Result<()> {
        ensure!(w <= 128, "ink_clip_pos: w={w} > 128");
        let quant = self.0.kv_k_mode > 0 || self.0.kv_v_mode > 0;
        ensure!(!quant || dst == 0 || w % 32 == 0, "ink_clip_pos: quantized KV requires w % 32 == 0 (got {w})");
        let ring = if dst != 0 { dst_ring.max(1) } else { 1 };
        let fl = if log_alpha == 0.0 && log_floor == 0.0 { 1.0 } else { log_floor };
        self.run("ink_clip", &[], [rows, nt, 1], &[
            &x, &scale, &dst, &pos_ptr, &(w as u32), &thr, &eps, &mul,
            &0u32, &(ring as u32), &0u32, &log_alpha, &fl, &1u32,
        ])
    }
    fn ink_attn(&self, q: u64, r: u64, sink: u64, gate: u64, k: u64, v: u64, bias: u64, sc: u64, out: u64, rows: usize, at: usize, nh: usize, nkv: usize, hd: usize, nr: usize, ext: usize) -> anyhow::Result<()> {
        let chunks = rows.div_ceil(64);
        self.run("ink_attn", &[], [nh, chunks, 1], &[&q, &r, &sink, &k, &v, &bias, &sc, &0u64, &(rows as u32), &(at as u32), &1u32, &(nh as u32), &(nkv as u32), &(hd as u32), &(nr as u32), &(ext as u32)])?;
        self.run("ink_attn_merge", &[], [nh, 1, 1], &[&sc, &gate, &out, &(chunks as u32), &(hd as u32)])
    }
    fn ink_attn_pos(&self, q: u64, r: u64, sink: u64, gate: u64, k: u64, v: u64, bias: u64, sc: u64, out: u64, max_rows: usize, ring: usize, pos_ptr: u64, nh: usize, nkv: usize, hd: usize, nr: usize, ext: usize) -> anyhow::Result<()> {
        let chunks = max_rows.div_ceil(64);
        self.run("ink_attn", &[], [nh, chunks, 1], &[&q, &r, &sink, &k, &v, &bias, &sc, &pos_ptr, &0u32, &0u32, &(ring.max(1) as u32), &(nh as u32), &(nkv as u32), &(hd as u32), &(nr as u32), &(ext as u32)])?;
        self.run("ink_attn_merge", &[], [nh, 1, 1], &[&sc, &gate, &out, &(chunks as u32), &(hd as u32)])
    }
    fn ink_attn_prefill(
        &self, q: u64, r: u64, sink: u64, gate: u64, kc: u64, vc: u64, kc_new: u64, vc_new: u64, bias: u64, out: u64,
        pos: usize, nt: usize, nh: usize, nkv: usize, hd: usize, nr: usize, ext: usize, ring: usize, win: usize,
    ) -> anyhow::Result<()> {
        ensure!(hd > 0 && hd <= 128 && hd % 32 == 0, "ink_attn_prefill: unsupported hd={hd}");
        // A full layer (no kc_new) costs nt * (pos + nt) query-key pairs and grows past amdgpu's job timeout at a deep
        // context (#338). Cut it into query slices, each its own submit, the way attn_prefill_m does; every query is
        // independent, so the output is the same. kc_new reads rows relative to pos, so SWA chunks stay whole (their
        // window bounds them anyway). STRATA_VK_ATTN_BUDGET overrides the pairs per slice, 0 turns slicing off.
        let budget = std::env::var("STRATA_VK_ATTN_BUDGET").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1 << 25);
        let per_slice = if budget == 0 || kc_new != 0 { nt } else { (budget / pos.saturating_add(nt).max(1)).max(1).min(nt) };
        let sliced = per_slice < nt;
        for t0 in (0..nt.max(1)).step_by(per_slice.max(1)) {
            let n = per_slice.min(nt - t0);
            let f = |base: u64, w: usize| base + (4 * t0 * w) as u64;
            self.run("ink_attn_prefill", &[0, (hd / 32) as u32], [n.div_ceil(4), nh, 1], &[
                &f(q, nh * hd), &f(r, nh * nr), &f(sink, nh), &f(gate, nh * hd), &kc, &vc, &kc_new, &vc_new, &bias, &f(out, nh * hd),
                &((pos + t0) as u32), &(n as u32), &(nh as u32), &(nkv as u32), &(nr as u32), &(ext as u32), &(ring.max(1) as u32), &(win as u32),
            ])?;
            if sliced {
                let mut st = self.0.st();
                self.0.submit(&mut st, None, false)?;
            }
        }
        Ok(())
    }
    fn attn_sel(&self, q: u64, kc: u64, vc: u64, idx: u64, cnt: u64, out: u64, nt: usize, nh: usize, nkv: usize, hd: usize, ns: usize, scale: f32) -> anyhow::Result<()> {
        let per = nh / nkv.max(1);
        ensure!(hd % 32 == 0 && hd <= 256 && nkv > 0 && nh % nkv == 0 && (1..=8).contains(&per), "attn_sel: unsupported shape nh={nh} nkv={nkv} hd={hd}");
        self.run("attn_sel", &[0, hd as u32, per as u32, (32 * per) as u32], [nt, nkv, 1], &[&q, &kc, &vc, &idx, &cnt, &out, &(nh as u32), &(nkv as u32), &(ns as u32), &scale])
    }
    fn vit_norm(&self, x: u64, out: u64, w: u64, b: u64, rows: usize, n: usize, eps: f32) -> anyhow::Result<()> {
        self.run("vit_norm", &[], [rows, 1, 1], &[&x, &out, &w, &b, &(n as u32), &eps])
    }
    fn vit_bias(&self, y: u64, stride: usize, bias: u64, rows: usize, cols: usize, act: i32) -> anyhow::Result<()> {
        self.run("vit_bias", &[], [cols.div_ceil(256), rows, 1], &[&y, &bias, &(stride as u32), &(cols as u32), &act])
    }
    fn vit_rope(&self, x: u64, n: usize, nh: usize, hd: usize, m: usize, mx: usize, base: f32) -> anyhow::Result<()> {
        let ts = base.powf(-2.0 / (hd / 2) as f32);
        self.run("vit_rope", &[], [n, 1, 1], &[&x, &(nh as u32), &(hd as u32), &(m as u32), &(mx as u32), &ts])
    }
    fn vit_attn(&self, q: u64, k: u64, v: u64, out: u64, n: usize, nh: usize, hd: usize, scale: f32) -> anyhow::Result<()> {
        ensure!(hd > 0 && hd <= 128, "vit_attn: head dim {hd} not supported");
        // Cooperative matrices: the head padded to 80 (STRATA_VIT_SCALAR=1 keeps the scalar kernel).
        if self.0.coop && hd <= 80 && hd % 8 == 0 && std::env::var_os("STRATA_VIT_SCALAR").is_none() {
            return self.run("vit_attn_cm", &[], [n.div_ceil(64), nh, 1], &[&q, &k, &v, &out, &(n as u32), &(nh as u32), &(hd as u32), &scale]);
        }
        self.run("vit_attn", &[0, hd as u32], [n.div_ceil(32), nh, 1], &[&q, &k, &v, &out, &(n as u32), &(nh as u32), &scale])
    }
    fn ink_ffn_sum_n(&self, acc: u64, d: u64, wts: u64, ne: usize, n: usize, nt: usize, cpu: u64) -> anyhow::Result<()> {
        self.run("ink_ffn_sum", &[], [n.div_ceil(256), nt, 1], &[&acc, &d, &wts, &cpu, &(ne as u32), &(n as u32)])
    }
    fn ink_route(&self, logits: u64, bias: u64, ids: u64, wts: u64, gu_sc: u64, dn_sc: u64, gsc_out: u64, n_expert: usize, k: usize, exp_scale: f32, rows: usize) -> anyhow::Result<()> {
        ensure!(n_expert <= 512 && k <= 32, "ink_route: n_expert={n_expert} k={k}");
        self.run("ink_route", &[], [rows, 1, 1], &[&logits, &bias, &ids, &wts, &gu_sc, &dn_sc, &gsc_out, &(n_expert as u32), &(k as u32), &exp_scale])
    }
    fn hadamard(&self, x: u64, u: u64, s: u64, perm: u64, out: u64, n: usize, block: usize, rows: usize) -> anyhow::Result<()> {
        // A block is one workgroup of at most 128 invocations (what every Vulkan device takes) and 16 KB of shared floats.
        ensure!((2..=4096).contains(&block), "prism.hadamard.block_size {block}: 2 to 4096 on Vulkan");
        self.run("hadamard", &[self.0.llama, block as u32, block.min(128) as u32], [n / block, rows, 1], &[&x, &u, &s, &perm, &out, &(n as u32), &(1.0 / (block as f32).sqrt())])
    }
    fn ssm_gates(&self, beta: u64, g: u64, dt_bias: u64, a: u64, n: usize, nv: usize) -> anyhow::Result<()> {
        self.run("ssm_gates", &[], [n.div_ceil(256), 1, 1], &[&beta, &g, &dt_bias, &a, &(n as u32), &(nv as u32)])
    }
    fn conv_silu(&self, qkv: u64, state: u64, w: u64, y: u64, ch: usize, kw: usize, nn: usize, eps: f32) -> anyhow::Result<()> {
        self.run("conv_silu", &[], [ch.div_ceil(128), 1, 1], &[&qkv, &state, &w, &y, &(ch as u32), &(kw as u32), &(nn as u32), &eps, &0u64])
    }
    fn conv_silu_rows(&self, qkv: u64, tab: u64, states: &[u64], w: u64, y: u64, ch: usize, kw: usize, eps: f32) -> anyhow::Result<()> {
        self.run("conv_silu", &[], [ch.div_ceil(128), states.len(), 1], &[&qkv, &0u64, &w, &y, &(ch as u32), &(kw as u32), &0u32, &eps, &tab])
    }
    fn deltanet_rows(&self, y: u64, tab: u64, states: &[u64], beta: u64, g: u64, o: u64, nk: usize, nv: usize, interleave: bool, dk: usize, dv: usize, scale: f32, ych: usize) -> anyhow::Result<()> {
        let rows = 512 / dk.max(1);
        ensure!(matches!(dk, 32 | 64 | 128 | 256) && dv % rows == 0, "deltanet: head dims {dk}/{dv} unsupported");
        self.run("deltanet", &[], [nv, dv.div_ceil(8 * rows), states.len()], &[&y, &0u64, &beta, &g, &o, &0u64, &0u64, &0u64, &tab, &(nk as u32), &(nv as u32),
            &(interleave as u32), &(dk as u32), &(dv as u32), &scale, &1u32, &(ych as u32), &0u32])
    }
    fn deltanet(&self, y: u64, s: u64, beta: u64, g: u64, dt_bias: u64, a: u64, o: u64, nk: usize, nv: usize, interleave: bool, dk: usize, dv: usize, scale: f32, t: usize, ych: usize, snap: u64, nsnap: usize) -> anyhow::Result<()> {
        self.deltanet_strided(y, s, beta, g, dt_bias, a, o, nk, nv, interleave, dk, dv, scale, t, ych, snap, nsnap, 1)
    }
    fn delta_snap_stride(&self) -> usize { crate::gpu_model::SNAP_STRIDE }
    fn deltanet_strided(&self, y: u64, s: u64, beta: u64, g: u64, dt_bias: u64, a: u64, o: u64, nk: usize, nv: usize, interleave: bool, dk: usize, dv: usize, scale: f32, t: usize, ych: usize, snap: u64, nsnap: usize, snap_stride: usize) -> anyhow::Result<()> {
        let rows = 512 / dk.max(1);  // state rows per subgroup
        ensure!(matches!(dk, 32 | 64 | 128 | 256) && dv % rows == 0, "deltanet: head dims {dk}/{dv} unsupported");
        let spec: &[u32] = if snap_stride > 1 { &[0, snap_stride as u32] } else { &[] };
        self.run("deltanet", spec, [nv, dv.div_ceil(8 * rows), 1], &[&y, &s, &beta, &g, &o, &snap, &dt_bias, &a, &0u64, &(nk as u32), &(nv as u32),
            &(interleave as u32), &(dk as u32), &(dv as u32), &scale, &(t as u32), &(ych as u32), &(nsnap as u32)])
    }
    fn conv_seq(&self, qkv: u64, state: u64, w: u64, y: u64, ch: usize, kw: usize, t: usize, snap: u64, nsnap: usize) -> anyhow::Result<()> {
        self.run("conv_seq", &[], [(t * ch).div_ceil(256), 1, 1], &[&qkv, &state, &w, &y, &(ch as u32), &(kw as u32), &(t as u32)])?;
        self.run("conv_state", &[], [ch.div_ceil(256), 1, 1], &[&qkv, &state, &snap, &(ch as u32), &(kw as u32), &(t as u32), &(nsnap as u32)])
    }
    fn dflash2_conv(&self, x: u64, dyn_w: u64, base: u64, out: u64, h: usize, gs: usize, k: usize, t: usize, part: usize) -> anyhow::Result<()> {
        self.run("dflash2_conv", &[], [h.div_ceil(256), t, 1], &[&x, &dyn_w, &base, &out, &(h as u32), &(gs as u32), &(k as u32), &(t as u32), &(part as u32)])
    }
    fn attn_prefill_m(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, step: u64, t: usize, nh: usize, nkv: usize, hd: usize, scale: f32, qm: u64, mw: usize, sink: u64, win: usize) -> anyhow::Result<()> {
        let name = match hd { 64 => "attn_prefill_64", 128 => "attn_prefill_128", 256 => "attn_prefill_256",
            _ => anyhow::bail!("attention prefill: head_dim {hd} unsupported (64, 128 or 256)") };
        if t == 0 { return Ok(()); }
        // A chunk's prefill attention is t * (pos + t) query-key pairs, which can grow past amdgpu's 10 s job timeout
        // at a long context. Cut it into query slices, each its own submit, so no one job runs that long. The budget
        // is query-key pairs per slice; STRATA_VK_ATTN_BUDGET overrides it (0 turns slicing off). 2^30 does not split
        // the reported chunk 4096 at position 131072, so the default is 2^28: about 0.45 s on the 3060, and about
        // 3.5 s at the 8x slower AMD pace the report implies. That is the cooperative-matrix kernel. Without
        // cooperative matrices (tiled, dp, llama numerics) a pair costs about 8x more: measured 13 ns on the 3060
        // (attn_prefill_tile, Flash-Next, q8 KV), so 2^28 did not split chunk 4096 below position 61440 while one
        // job there already ran 2.5 s on the 3060 and past 10 s on RDNA2 (#42). Their default is 2^25, 0.44 s on
        // the 3060.
        // ponytail: fixed budgets from one card; time the first slice and adapt if a slower device still resets.
        let pos = self.step_pos(step)?;
        let default = if self.0.coop && self.0.llama == 0 { 1 << 28 } else { 1 << 25 };
        let budget = std::env::var("STRATA_VK_ATTN_BUDGET").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(default);
        let per_slice = if budget == 0 { t } else { (budget / pos.saturating_add(t).max(1)).max(1).min(t) };
        let sliced = per_slice < t;
        let run = |q_off: usize, n: usize| -> anyhow::Result<()> {
            let q = q + (4 * nh * hd) as u64 * q_off as u64;
            let out = out + (4 * nh * hd) as u64 * q_off as u64;
            let qg = if qg != 0 { qg + (4 * nh * 2 * hd) as u64 * q_off as u64 } else { 0 };
            if self.0.llama != 0 {
                return self.run("attn_prefill_llama", &[0, hd as u32], [n, nh, 1], &[&q, &kc, &vc, &qg, &out, &step, &(n as u32), &(nh as u32), &(nkv as u32), &scale, &qm, &(mw as u32), &(q_off as u32), &sink, &(win as i32)]);
            }
            if !self.0.coop {
                if self.0.dp_tile {
                    // One workgroup: 32 (query, head) tasks of one KV head, sharing a 32 KB K/V tile. hper query heads
                    // per KV head, bq queries each; h groups when there are more than 32 heads per KV head.
                    let g = nh / nkv;
                    let hper = g.min(32);
                    let bq = 32 / hper;
                    let hgroups = g.div_ceil(hper);
                    // Experiment, opt-in: STRATA_VK_TILE2=1 runs attn_prefill_tile2, the same tiling with 8 keys per
                    // subgroup step (a reduce-scatter instead of a subgroupAdd per key, one exp per key). Head dims 128 /
                    // 256 and non-turbo KV only. Not the default: see docs/macos-moltenvk-results.md (prefill section).
                    let tile2 = std::env::var("STRATA_VK_TILE2").ok().as_deref() == Some("1")
                        && matches!(hd, 128 | 256) && self.0.kv_k_mode < 4 && self.0.kv_v_mode < 4 && self.0.llama == 0;
                    return self.run(if tile2 { "attn_prefill_tile2" } else { "attn_prefill_tile" }, &[0, hd as u32], [n.div_ceil(bq), nkv * hgroups, 1],
                        &[&q, &kc, &vc, &qg, &out, &step, &(n as u32), &(nh as u32), &(nkv as u32), &scale, &qm, &(mw as u32),
                          &(bq as u32), &(hper as u32), &(hgroups as u32), &(q_off as u32), &sink, &(win as i32)]);
                }
                return self.run("attn_prefill_dp", &[0, (hd / 32) as u32], [n.div_ceil(4), nh, 1], &[&q, &kc, &vc, &qg, &out, &step, &(n as u32), &(nh as u32), &(nkv as u32), &scale, &qm, &(mw as u32), &(q_off as u32), &sink, &(win as i32)]);
            }
            self.run(name, &[], [n.div_ceil(64), nh, 1], &[&q, &kc, &vc, &qg, &out, &step, &(n as u32), &(nh as u32), &(nkv as u32), &scale, &qm, &(mw as u32), &(q_off as u32), &sink, &(win as i32)])
        };
        for q_off in (0..t).step_by(per_slice) {
            run(q_off, per_slice.min(t - q_off))?;
            if sliced {
                let mut st = self.0.st();
                self.0.submit(&mut st, None, false)?;
            }
        }
        Ok(())
    }
    fn moe_combine_seq(&self, x: u64, ye: u64, wts: u64, inv: u64, k: usize, sh: u64, sg: u64, n: usize, t: usize) -> anyhow::Result<()> {
        self.run("moe_combine_seq", &[], [(t * n).div_ceil(256), 1, 1], &[&x, &ye, &wts, &inv, &sh, &sg, &(k as u32), &(n as u32), &(t as u32)])
    }
    fn norm_gate(&self, o: u64, w: u64, z: u64, n: usize, heads: usize, eps: f32) -> anyhow::Result<()> {
        self.run("norm_gate", &[], [heads, 1, 1], &[&o, &w, &z, &(n as u32), &eps, &0u64, &0u32])
    }
    fn norm_gate_q(&self, o: u64, w: u64, z: u64, n: usize, heads: usize, eps: f32, xq: u64) -> anyhow::Result<u64> {
        // llama numerics take one scale per 256 values, more than a head.
        if self.0.llama != 0 || n % 32 != 0 { self.norm_gate(o, w, z, n, heads, eps)?; return Ok(0); }
        self.run("norm_gate", &[], [heads, 1, 1], &[&o, &w, &z, &(n as u32), &eps, &xq, &0u32])?;
        Ok(xq)
    }
    fn norm_gate_sig(&self, o: u64, w: u64, z: u64, n: usize, heads: usize, eps: f32, xq: u64) -> anyhow::Result<u64> {
        let xq = if self.0.llama != 0 || n % 32 != 0 { 0 } else { xq };
        self.run("norm_gate", &[], [heads, 1, 1], &[&o, &w, &z, &(n as u32), &eps, &xq, &1u32])?;
        Ok(xq)
    }
    fn hc_silu(&self, x: u64, sc: f32, n: usize) -> anyhow::Result<()> { self.run("hc_silu", &[], [n.div_ceil(256), 1, 1], &[&x, &sc, &(n as u32)]) }
    fn hc_mix(&self, xn: u64, g: u64, out: u64, n: usize, hc: usize, nt: usize) -> anyhow::Result<()> {
        self.run("hc_mix", &[self.0.llama], [n.div_ceil(256), nt, 1], &[&xn, &g, &out, &(n as u32), &(hc as u32), &0u64])
    }
    /// hc_mix with quant_xq's work for each 256 values in the same workgroup: one dispatch, the same results.
    fn hc_mix_q(&self, xn: u64, g: u64, out: u64, n: usize, hc: usize, nt: usize, xq: u64) -> anyhow::Result<()> {
        if !hc_fuse() || hc >= 256 {
            self.hc_mix(xn, g, out, n, hc, nt)?;
            if xq != 0 { self.quant_xq(out, n, n, nt, xq)?; }
            return Ok(());
        }
        self.run("hc_mix", &[self.0.llama], [n.div_ceil(256), nt, 1], &[&xn, &g, &out, &(n as u32), &(hc as u32), &xq])
    }
    fn hc_read_fused(&self, r: u64, pre: Option<(u64, bool)>, norm: &GpuTensor, down: &GpuTensor, inj: &GpuTensor, up: &GpuTensor, xn: u64, lo: u64,
                     injo: u64, hg: u64, h: u64, hq: u64, cnt: u64, n: usize, hc: usize, nt: usize, eps: f32) -> anyhow::Result<bool> {
        let d = hc * n;
        let q8 = |w: &GpuTensor| w.ty == GgmlType::Q8_0;
        if !hc_msl() || self.0.llama != 0 || hc != 4 || nt == 0 || nt > 4 || n % 256 != 0 || !q8(down) || !q8(inj) || !q8(up)
            || down.cols != d || inj.cols != d || up.rows != d || up.cols > 256 || up.cols % 32 != 0 || up.cols != down.rows { return Ok(false) }
        let (rows, rows2) = (down.rows, inj.rows);
        // The new inj goes to hg (free here) until hc_upmix's last workgroup copies it over the old one.
        let (out, clear) = pre.unwrap_or((0, false));
        self.run("hc_down", &[], [(rows + rows2).div_ceil(hc_down_r()), nt, 1], &[&r, &norm.ptr, &xn, &down.ptr, &inj.ptr, &lo, &hg, &out, &injo, &(rows as u32), &(rows2 as u32),
            &(n as u32), &(hc as u32), &down.scale, &inj.scale, &(1.0 / hc as f32), &eps])?;
        self.run("hc_upmix", &[], [n / 32, nt, 1], &[&lo, &up.ptr, &xn, &h, &hq, &r, &out, &injo, &hg, &cnt, &(n as u32), &(hc as u32), &(up.cols as u32),
            &(nt as u32), &up.scale, &(clear as u32)])?;
        Ok(true)
    }
    fn hc_write(&self, r: u64, out: u64, inj: u64, n: usize, hc: usize, nt: usize, clear: bool) -> anyhow::Result<()> {
        self.run("hc_write", &[], [n.div_ceil(256), nt, 1], &[&r, &out, &inj, &(n as u32), &(hc as u32), &(clear as u32)])
    }
    fn ple_gate(&self, key: u64, query: u64, value: u64, gated: u64, n: usize, hc: usize, nt: usize) -> anyhow::Result<()> {
        self.run("ple_gate", &[], [hc, nt, 1], &[&key, &query, &value, &gated, &(n as u32)])
    }
    fn ple_conv(&self, r: u64, gated: u64, norm: u64, kw: u64, ring: u64, step: u64, d: usize, nt: usize) -> anyhow::Result<()> {
        self.run("ple_conv", &[], [d.div_ceil(256), 1, 1], &[&r, &gated, &norm, &kw, &ring, &step, &(d as u32), &(nt as u32)])
    }
    fn kv_store(&self, k: u64, v: u64, kc: u64, vc: u64, n: usize, t: usize, step: u64, hd: usize) -> anyhow::Result<()> {
        // q8/q4: each subgroup quantizes one 32-value block of one row.
        ensure!((self.0.kv_k_mode == 0 && self.0.kv_v_mode == 0) || (hd % 32 == 0 && n % hd == 0), "quantized KV cache: head_dim {hd} is not a multiple of 32");
        let turbo = self.0.kv_k_mode >= 4 || self.0.kv_v_mode >= 4;
        ensure!(!turbo || hd % 128 == 0, "turbo KV cache: head_dim {hd} is not a multiple of 128");
        self.run("kv_store", &[], [(n * t).div_ceil(256), 1, 1], &[&k, &v, &kc, &vc, &step, &(n as u32), &((n * t) as u32), &(hd as u32)])
    }
    fn attn_decode_gq(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, part: u64, step: u64, nh: usize, nkv: usize, hd: usize, scale: f32, gq_min: i32, nt: usize, sink: u64, win: usize) -> anyhow::Result<()> {
        self.attn(q, kc, vc, qg, out, part, step, nh, nkv, hd, scale, gq_min, nt, 0, 0, 0, sink, win, 0, ATT_SPLITS)
    }
    fn attn_decode_q(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, part: u64, step: u64, nh: usize, nkv: usize, hd: usize, scale: f32, gq_min: i32, nt: usize, xq: u64, sel: u64, sst: usize, sink: u64, win: usize) -> anyhow::Result<u64> {
        let xq = if self.0.llama != 0 { 0 } else { xq };
        self.attn(q, kc, vc, qg, out, part, step, nh, nkv, hd, scale, gq_min, nt, xq, sel, sst, sink, win, 0, ATT_SPLITS)?;
        Ok(xq)
    }
    fn qsa_pool(&self, ik: u64, ring: u64, pool: u64, w: u64, step: u64, t: usize, n_rot: usize, base: f32, eps: f32, off: usize) -> anyhow::Result<()> {
        ensure!(off == 0, "vulkan: QSA under a sliding K/V window is not implemented");
        let ts = (base as f64).powf(-2.0 / n_rot as f64);
        self.run("qsa_pool", &[], [t / 4 + 1, 1, 1], &[&ik, &ring, &pool, &w, &step, &ts, &(t as u32), &(n_rot as u32), &eps])
    }
    fn qsa_select(&self, q: u64, pool: u64, score: u64, sel: u64, mask: u64, step: u64, r0: usize, rows: usize, nbs: usize, top: usize, sst: usize, mw: usize, _win: usize) -> anyhow::Result<()> {
        // `_win` (a sliding K/V window) is always 0 here: a QSA model on Vulkan opens none (`kv_reserve`).
        self.run("qsa_score", &[], [64, rows.div_ceil(8), 1], &[&q, &pool, &score, &step, &(r0 as i32), &(rows as u32), &(nbs as u32), &(top as u32)])?;
        self.run("qsa_select", &[], [rows, 1, 1], &[&score, &sel, &mask, &step, &(r0 as i32), &(nbs as u32), &(top as u32), &(sst as u32), &(mw as u32)])
    }
    fn router_topk(&self, p: u64, n: usize, k: usize, extra_scale: f32, ids: u64, wts: u64, t: usize, sigmoid: bool) -> anyhow::Result<()> {
        ensure!(n <= 512 && k <= 32, "router_topk: {n} experts, top {k}");
        self.run("router_topk", &[], [t, 1, 1], &[&p, &ids, &wts, &(n as u32), &(k as u32), &extra_scale, &(sigmoid as u32)])
    }
    fn moe_route(&self, p: u64, n: usize, k: usize, extra_scale: f32, table: u64, ids: u64, wts: u64, slots: u64, wh: u64, h: u64, mb: u64, nh: usize, h_off: usize, step: u64, t: usize, pid: u64, sigmoid: bool, hid: u64, hmin: i32) -> anyhow::Result<()> {
        let _ = (hid, hmin);
        debug_assert_eq!(pid, 0, "the Vulkan backend has no next-layer prefetch");
        ensure!(n <= 512 && k <= 32, "moe_route: {n} experts, top {k}");
        self.run("moe_route", &[], [1, 1, 1], &[&p, &table, &ids, &wts, &slots, &wh, &h, &mb, &step, &(n as u32), &(k as u32), &extra_scale, &(nh as u32), &(h_off as u32), &(t as u32), &(sigmoid as u32)])
    }
    fn moe_prefetch_supported(&self) -> bool { !self.0.gfx11 && !self.0.igpu }
    fn moe_combine(&self, x: u64, ye: u64, w: u64, k: usize, sh: u64, sg: u64, mb: u64, y_off: usize, step: u64, slots: u64, n: usize, t: usize) -> anyhow::Result<()> {
        let err = self.0.st().err.3;
        self.run("moe_combine", &[], [n.div_ceil(256), t, 1], &[&x, &ye, &w, &sh, &sg, &mb, &step, &slots, &err, &(k as u32), &(y_off as u32), &(n as u32)])?;
        if mb != 0 { self.0.skip_rest(&mut self.0.st())?; }
        Ok(())
    }
    fn moe_down_combine(&self, ty: GgmlType, rows: usize, cols: usize, w: u64, stride: usize, slots: u64, k: usize, h: u64, ye: u64, xq: u64,
                        x: u64, wh: u64, sh: u64, sg: u64, mb: u64, y_off: usize, step: u64, t: usize) -> anyhow::Result<()> {
        if let Some((spec, rps)) = self.moe_g_spec(ty, cols, 1, h).filter(|_| t == 1 && mb == 0 && k <= 32 && moe_g_fuse()) {
            // moe_down_g: k subgroups a workgroup (constant 7), one per slot.
            let spec = [&spec[..7], &[32 * k as u32], &spec[8..]].concat();
            return self.run("moe_down_g", &spec, [rows.div_ceil(rps), t, 1], &[&w, &slots, &h, &x, &wh, &sh, &sg, &(stride as u64),
                &(rows as u32), &(cols as u32), &(k as u32)]);
        }
        if t > 1 || xq == 0 || cols % 256 != 0 || k > 32 || self.moe_g_spec(ty, cols, t, h).is_some() {  // t > 1 deduplicates shared experts across tokens in moe_gemv
            self.moe_gemv_nm(ty, rows, cols, w, stride, slots, t * k, h, cols, 1, ye, None, xq, t)?;
            return self.moe_combine(x, ye, wh, k, sh, sg, mb, y_off, step, slots, rows, t);
        }
        // Rows per workgroup as moe_gemv's rows per subgroup: each subgroup takes a slot.
        let (rpw, err) = ((2048 / cols).clamp(1, 8), self.0.st().err.3);
        self.run("moe_down_combine", &self.wspec(ty), [rows.div_ceil(rpw), t, 1], &[&w, &slots, &xq, &(stride as u64), &x, &wh, &sh, &sg, &mb, &step,
            &err, &(rows as u32), &((cols / 256) as u32), &((t * k) as u32), &(k as u32), &(y_off as u32), &(rpw as u32)])?;
        if mb != 0 { self.0.skip_rest(&mut self.0.st())?; }
        Ok(())
    }
}

impl Vk {
    /// moe_gemv_g's specialization constants (5 NT, 6 QS, 7 workgroup size, 8 R) and rows a subgroup, when it takes this
    /// expert GEMV (`moe_g`): `ntok` tokens (slots of one expert a workgroup takes), x in f32.
    fn moe_g_spec(&self, ty: GgmlType, cols: usize, ntok: usize, x: u64) -> Option<(Vec<u32>, usize)> {
        if !self.0.apple || !moe_g() || x == 0 || cols % 256 != 0 || ntok > 4 { return None }
        // Every slot reads its own expert, also in a verify of two: on the M2 Max a step of two took 34.8 ms that way and
        // 39.6 ms with the slots of an expert shared in one workgroup (NT 2, STRATA_VK_MOE_G_DEDUP=1), which costs
        // registers the single-token path does not pay. One token's sums are then the same in a verify as in a step.
        static DEDUP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let ntok = if *DEDUP.get_or_init(|| std::env::var("STRATA_VK_MOE_G_DEDUP").ok().as_deref() == Some("1")) { ntok } else { 1 };
        // Rows a subgroup, measured on the M2 Max (3k context, step medians): one token 4 / 2 / 2 (IQ3_S / IQ4_XS / Q4_K),
        // the verify of two 8 / 4 / 4 (39.1 ms a step against 40.5).
        let r = match (ty, ntok > 1) {
            (GgmlType::IQ3S, false) => 4, (GgmlType::IQ4XS | GgmlType::Q4K, false) => 2,
            (GgmlType::IQ3S, true) => 8, (GgmlType::IQ4XS | GgmlType::Q4K, true) => 4, _ => return None,
        };
        // STRATA_VK_MOE_G_R=<IQ3_S>,<IQ4_XS>,<Q4_K>: rows a subgroup (1 to 8), for tuning.
        static RS: std::sync::OnceLock<Option<Vec<usize>>> = std::sync::OnceLock::new();
        let rs = RS.get_or_init(|| std::env::var("STRATA_VK_MOE_G_R").ok().map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect()));
        let r = match (rs, ty) {
            (Some(v), GgmlType::IQ3S) if v.len() == 3 => v[0], (Some(v), GgmlType::IQ4XS) if v.len() == 3 => v[1], (Some(v), GgmlType::Q4K) if v.len() == 3 => v[2], _ => r,
        }.clamp(1, 8);
        let nb = cols / 256;
        let qs = if ty != GgmlType::Q4K || nb >= 4 { 4 } else if nb >= 2 { 2 } else { 1 };
        let nt = match ntok { 0 | 1 => 1, 2 => 2, _ => 4 };
        static WG: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        let wg = *WG.get_or_init(|| std::env::var("STRATA_VK_MOE_G_WG").ok().and_then(|v| v.parse().ok()).filter(|w| [32, 64, 128, 256].contains(w)).unwrap_or(64));
        let g = if ty == GgmlType::Q4K { 4 / qs } else { 1 };
        Some(([&self.wspec(ty)[..], &[nt, qs as u32, wg, r as u32, 0]].concat(), r * g))
    }

    fn moe_gemv_nm(&self, ty: GgmlType, rows: usize, cols: usize, w: u64, stride: usize, ids: u64, k: usize, x: u64, x_stride: usize, xg: usize, y: u64, pair: Option<(i64, i64)>, xq: u64, max_dup: usize) -> anyhow::Result<()> {
        ensure!(xg > 0 && k % xg == 0, "moe_gemv: {k} slots in groups of {xg}");
        let (nc, ws, ntok) = (gemv_cols(self.0.llama, ty, cols)?, self.wspec(ty), k / xg);
        let (w2, y2) = pair.unwrap_or((0, 0));
        if let Some((mut spec, rps)) = self.moe_g_spec(ty, cols, max_dup.max(1), x) {
            let z = if pair.is_some() { 2 } else { 1 };
            let nblk = rows.div_ceil(rps * spec[7] as usize / 32);
            // A verify (several tokens' slots): block-major workgroups (constant 9), so the slots that share an expert
            // read each of its row blocks back to back (moe_gemv_g.comp). One token keeps the slot-major order.
            let grid = if ntok > 1 && moe_g_bm() { spec[9] = 1; [nblk * k, 1, z] } else { [nblk, k, z] };
            return self.run("moe_gemv_g", &spec, grid, &[&w, &ids, &x, &y, &(stride as u64), &(w2 as u64), &(y2 as u64),
                &(rows as u32), &(cols as u32), &(x_stride as u32), &(xg as u32), &(k as u32)]);
        }
        if ty.float_x() {
            let z = if pair.is_some() { 2 } else { 1 };
            return self.run("moe_gemv_f", &ws, [rows, k, z], &[&w, &ids, &x, &y, &(stride as u64), &(w2 as u64), &(y2 as u64),
                &(x_stride as u32), &(rows as u32), &nc, &(xg as u32)]);
        }
        let xq = if xq != 0 { xq } else {
            ensure!(ntok * cols * 9 / 8 <= XQ, "moe_gemv: {ntok} x {cols} inputs do not fit the quantized-x buffer");
            self.quant_xq(x, x_stride, cols, ntok, self.1.addr())?;
            self.1.addr()
        };
        let max_nm = match max_dup.min(17) {
            0 | 1 => 1u32,
            2..=4 => 4,
            5..=8 => 8,
            _ => 17,
        };
        let spec = [&ws[..], &[max_nm]].concat();
        let rpw = if max_nm > 1 { 1 } else { (4096 / cols).max(1) };
        let z = if pair.is_some() { 2 } else { 1 };
        self.run("moe_gemv_q", &spec, [rows.div_ceil(8 * rpw), k, z], &[&w, &ids, &xq, &y, &(stride as u64), &(w2 as u64), &(y2 as u64),
            &(rows as u32), &nc, &(xg as u32), &(ntok as u32), &(rpw as u32)])
    }
}

/// Unique Vulkan heap indices usable by `DEVICE` or `HOST` allocations on an integrated GPU (excluding AMD uncached
/// flags 0xc0). Matches `Inner::buffer`'s fallback from `DEVICE` to `HOST` on APUs with a small BIOS VRAM carveout.
fn igpu_heaps(m: &vk::PhysicalDeviceMemoryProperties) -> Vec<usize> {
    let ok = |f: vk::MemoryPropertyFlags, want| f.contains(want) && (f & vk::MemoryPropertyFlags::from_raw(0xc0) & !want).is_empty();
    let mut heaps = Vec::new();
    for i in 0..m.memory_type_count as usize {
        let mt = m.memory_types[i];
        let h = mt.heap_index as usize;
        if h < m.memory_heap_count as usize
            && DEVICE.iter().chain(HOST.iter()).any(|&w| ok(mt.property_flags, w))
            && !heaps.contains(&h)
        {
            heaps.push(h);
        }
    }
    heaps
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn igpu_heaps_combines_vram_and_gtt_without_duplicates_or_uncached() {
        let mut m = vk::PhysicalDeviceMemoryProperties::default();
        m.memory_heap_count = 3;
        m.memory_heaps[0] = vk::MemoryHeap { size: 512 << 20, flags: vk::MemoryHeapFlags::DEVICE_LOCAL };
        m.memory_heaps[1] = vk::MemoryHeap { size: 16 << 30, flags: vk::MemoryHeapFlags::empty() };
        m.memory_heaps[2] = vk::MemoryHeap { size: 256 << 20, flags: vk::MemoryHeapFlags::empty() };
        m.memory_type_count = 5;
        // Heap 0: DEVICE_LOCAL (512 MB BIOS carveout on Radeon 890M)
        m.memory_types[0] = vk::MemoryType { property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL, heap_index: 0 };
        // Heap 0 duplicate: DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT
        m.memory_types[1] = vk::MemoryType {
            property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            heap_index: 0,
        };
        // Heap 1: GTT HOST_VISIBLE | HOST_COHERENT | HOST_CACHED (16 GB unified LPDDR)
        m.memory_types[2] = vk::MemoryType {
            property_flags: vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT | vk::MemoryPropertyFlags::HOST_CACHED,
            heap_index: 1,
        };
        // Heap 2: AMD device-coherent / uncached only (flags 0xc0) — must be excluded
        m.memory_types[3] = vk::MemoryType {
            property_flags: vk::MemoryPropertyFlags::from_raw(0xc6),
            heap_index: 2,
        };
        // Heap 1 duplicate: HOST_VISIBLE | HOST_COHERENT
        m.memory_types[4] = vk::MemoryType {
            property_flags: vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            heap_index: 1,
        };
        assert_eq!(igpu_heaps(&m), vec![0, 1]);
    }
}

