//! Metal backend feasibility spike (docs/metal-backend-feasibility.md).
//!
//! 1. Device query (GPU family, threadgroup memory, working set) and peak probes (read bandwidth, simdgroup_matrix
//!    f16 / bf16 FMA rate).
//! 2. Q4_K mat-vec and mat-mat (ggml-metal kernels, adapted) at real Qwen4-35B-A3B shapes, checked against Strata's
//!    CPU dequant (`quant::dequant_row`), timed with GPU timestamps.
//! 3. The same ops through Strata's own Vulkan backend on MoltenVK (`gemv`, `gemm_dense`), timed by wall clock
//!    around a sync, and compared with the Metal output.
//! 4. Strata's q8 K / q4 V KV row writer ported to MSL, compared byte for byte with a CPU reference of the CUDA rule.
//!
//! Run: cargo run --release (in spike/metal-bench). For the Vulkan part:
//!   DYLD_LIBRARY_PATH=/opt/homebrew/lib VK_ICD_FILENAMES=/opt/homebrew/opt/molten-vk/etc/vulkan/icd.d/MoltenVK_icd.json
//! `--no-vulkan` skips it.

use anyhow::{Context, Result, anyhow};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::*;
use rusting_strata::quant::{GgmlType, dequant_row};
use std::ffi::c_void;
use std::ptr::NonNull;
use std::time::Instant;

type Dev = ProtocolObject<dyn MTLDevice>;
type MBuf = ProtocolObject<dyn MTLBuffer>;
type Pso = ProtocolObject<dyn MTLComputePipelineState>;

const SRC: &str = include_str!("kernels.metal");

struct Gpu {
    dev: Retained<Dev>,
    q: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    lib: Retained<ProtocolObject<dyn MTLLibrary>>,
    lib_fast: Retained<ProtocolObject<dyn MTLLibrary>>,
}

/// A shared-storage buffer: on Apple silicon the CPU pointer and the GPU address are the same memory (no copies).
struct B {
    buf: Retained<MBuf>,
    len: usize,
}

impl B {
    fn addr(&self) -> u64 { self.buf.gpuAddress() }
    fn ptr<T>(&self) -> *mut T { self.buf.contents().as_ptr() as *mut T }
    fn slice<T>(&self) -> &mut [T] { unsafe { std::slice::from_raw_parts_mut(self.ptr::<T>(), self.len / std::mem::size_of::<T>()) } }
    fn res(&self) -> &ProtocolObject<dyn MTLResource> { ProtocolObject::from_ref(&*self.buf) }
}

impl Gpu {
    fn new() -> Result<Gpu> {
        let dev = MTLCreateSystemDefaultDevice().ok_or_else(|| anyhow!("no Metal device"))?;
        let q = dev.newCommandQueue().ok_or_else(|| anyhow!("no queue"))?;
        // Runtime compile (as the CUDA backend's NVRTC): the Command Line Tools have no offline `metal` compiler.
        let compile = |math: MTLMathMode| -> Result<Retained<ProtocolObject<dyn MTLLibrary>>> {
            let opts = MTLCompileOptions::new();
            opts.setMathMode(math);
            opts.setLanguageVersion(MTLLanguageVersion::Version3_1);
            let t = Instant::now();
            let lib = dev.newLibraryWithSource_options_error(&NSString::from_str(SRC), Some(&opts)).map_err(|e| anyhow!("MSL compile: {e}"))?;
            println!("  MSL runtime compile ({math:?}): {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
            Ok(lib)
        };
        let lib = compile(MTLMathMode::Safe)?;
        let lib_fast = compile(MTLMathMode::Fast)?;
        Ok(Gpu { dev, q, lib, lib_fast })
    }

    fn pso_from(&self, lib: &ProtocolObject<dyn MTLLibrary>, name: &str) -> Result<Retained<Pso>> {
        let f = lib.newFunctionWithName(&NSString::from_str(name)).with_context(|| format!("no function {name}"))?;
        self.dev.newComputePipelineStateWithFunction_error(&f).map_err(|e| anyhow!("pipeline {name}: {e}"))
    }
    fn pso(&self, name: &str) -> Result<Retained<Pso>> { self.pso_from(&self.lib, name) }

    fn buf(&self, len: usize) -> Result<B> {
        let buf = self.dev.newBufferWithLength_options(len.max(16), MTLResourceOptions::StorageModeShared).ok_or_else(|| anyhow!("alloc {len}"))?;
        Ok(B { buf, len })
    }

    /// Encode `reps` dispatches of `pso` into one serial compute encoder (no barriers needed: a serial encoder runs
    /// dispatches in order with their memory effects visible), commit, wait. Returns GPU seconds.
    fn run(&self, pso: &Pso, args: &[u8], used: &[&B], tg: [usize; 3], threads: [usize; 3], smem: usize, reps: usize) -> Result<f64> {
        let cb = self.q.commandBuffer().ok_or_else(|| anyhow!("cb"))?;
        let enc = cb.computeCommandEncoder().ok_or_else(|| anyhow!("enc"))?;
        enc.setComputePipelineState(pso);
        // Buffers reached only through pointers inside the argument struct must be made resident explicitly.
        for b in used { enc.useResource_usage(b.res(), MTLResourceUsage::Read | MTLResourceUsage::Write) }
        unsafe {
            enc.setBytes_length_atIndex(NonNull::new(args.as_ptr() as *mut c_void).unwrap(), args.len(), 0);
            if smem > 0 { enc.setThreadgroupMemoryLength_atIndex(smem, 0) }
        }
        let g = MTLSize { width: tg[0], height: tg[1], depth: tg[2] };
        let t = MTLSize { width: threads[0], height: threads[1], depth: threads[2] };
        for _ in 0..reps { enc.dispatchThreadgroups_threadsPerThreadgroup(g, t) }
        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
        if let Some(e) = cb.error() { return Err(anyhow!("command buffer: {e}")) }
        Ok(cb.GPUEndTime() - cb.GPUStartTime())
    }
}

fn bytes_of<T: Copy>(v: &T) -> Vec<u8> {
    unsafe { std::slice::from_raw_parts(v as *const T as *const u8, std::mem::size_of::<T>()).to_vec() }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MvArgs { w: u64, x: u64, y: u64, ids: u64, tab: u64, w_expert_stride: u64, rows: u32, cols: u32, x_per_expert: u32 }

#[repr(C)]
#[derive(Clone, Copy)]
struct MmArgs { w: u64, x: u64, y: u64, ids: u64, w_expert_stride: u64, rows: u32, cols: u32, n: u32 }

#[repr(C)]
#[derive(Clone, Copy)]
struct KvArgs { x: u64, k8: u64, v4: u64, hd: u32, n: u32, use_fdiv: u32 }

struct Rng(u32);
impl Rng {
    fn next(&mut self) -> u32 { let s = &mut self.0; *s ^= *s << 13; *s ^= *s >> 17; *s ^= *s << 5; *s }
    fn f(&mut self) -> f32 { (self.next() >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0 }
}

/// Random Q4_K blocks with sane scales (d, dmin ~0.01; random 6-bit scales and nibbles), like tests/kernels.rs.
fn random_q4k(rows: usize, cols: usize, seed: u32) -> Vec<u8> {
    let mut r = Rng(seed.wrapping_mul(2654435761) | 1);
    let nb = rows * cols / 256;
    let mut v = vec![0u8; nb * 144];
    for b in v.chunks_mut(144) {
        for x in b.iter_mut() { *x = r.next() as u8 }
        let d = half::f16::from_f32(0.01 + (r.next() % 100) as f32 * 1e-4).to_le_bytes();
        let m = half::f16::from_f32(0.01 + (r.next() % 100) as f32 * 1e-4).to_le_bytes();
        b[0..2].copy_from_slice(&d);
        b[2..4].copy_from_slice(&m);
    }
    v
}

fn dequant_rows(w: &[u8], rows: std::ops::Range<usize>, cols: usize) -> Vec<f32> {
    let rb = cols / 256 * 144;
    let mut out = vec![0f32; rows.len() * cols];
    for (i, r) in rows.enumerate() { dequant_row(GgmlType::Q4K, &w[r * rb..(r + 1) * rb], &mut out[i * cols..(i + 1) * cols]) }
    out
}

fn dot(a: &[f32], b: &[f32]) -> f64 { a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum() }

/// Max |got - want| / max(|want|, rms of want): relative error against the scale of the output.
fn rel_err(got: &[f32], want: &[f64]) -> f64 {
    let rms = (want.iter().map(|v| v * v).sum::<f64>() / want.len() as f64).sqrt();
    got.iter().zip(want).map(|(g, w)| (*g as f64 - w).abs() / w.abs().max(rms)).fold(0.0, f64::max)
}

fn device_query(g: &Gpu) {
    let d = &g.dev;
    println!("== Device");
    println!("  name: {}", d.name());
    println!("  architecture: {}", d.architecture().name());
    let fam: Vec<String> = [(MTLGPUFamily::Apple7, "Apple7"), (MTLGPUFamily::Apple8, "Apple8"), (MTLGPUFamily::Apple9, "Apple9"),
        (MTLGPUFamily::Apple10, "Apple10"), (MTLGPUFamily::Metal3, "Metal3"), (MTLGPUFamily::Metal4, "Metal4")]
        .iter().filter(|(f, _)| d.supportsFamily(*f)).map(|(_, n)| n.to_string()).collect();
    println!("  families: {}", fam.join(" "));
    println!("  unified memory: {}", d.hasUnifiedMemory());
    println!("  max threadgroup memory: {} B", d.maxThreadgroupMemoryLength());
    let m = d.maxThreadsPerThreadgroup();
    println!("  max threads per threadgroup: {}x{}x{}", m.width, m.height, m.depth);
    println!("  recommended max working set: {:.1} GiB", d.recommendedMaxWorkingSetSize() as f64 / (1u64 << 30) as f64);
    println!("  max buffer length: {:.1} GiB", d.maxBufferLength() as f64 / (1u64 << 30) as f64);
    println!("  current allocated: {:.1} MiB", d.currentAllocatedSize() as f64 / (1u64 << 20) as f64);
}

fn peak_kernel_fix(g: &Gpu, name: &str) -> Result<f64> {
    // The peak kernels take `device float* out [[buffer(0)]]` directly.
    let pso = g.pso(name)?;
    let sgs = 40 * 128usize;
    let o = g.buf(sgs * 4)?;
    let mut best = 0f64;
    for _ in 0..3 {
        let cb = g.q.commandBuffer().unwrap();
        let enc = cb.computeCommandEncoder().unwrap();
        enc.setComputePipelineState(&pso);
        unsafe { enc.setBuffer_offset_atIndex(Some(&o.buf), 0, 0) }
        enc.dispatchThreadgroups_threadsPerThreadgroup(MTLSize { width: sgs / 4, height: 1, depth: 1 }, MTLSize { width: 128, height: 1, depth: 1 });
        enc.endEncoding(); cb.commit(); cb.waitUntilCompleted();
        let t = cb.GPUEndTime() - cb.GPUStartTime();
        best = best.max(sgs as f64 * 4096.0 * 4.0 * 2.0 * 512.0 / t / 1e12);
    }
    Ok(best)
}

struct Results { mv_y: Vec<f32>, mm_y: Vec<f32>, w: Vec<u8>, x: Vec<f32>, rows: usize, cols: usize, n: usize }

fn q4k_bench(g: &Gpu) -> Result<Results> {
    println!("== Q4_K mat-vec (decode)");
    let mv = g.pso("mv_q4k")?;
    // A real Q4_K tensor: blk.40.ffn_gate_exps [2048 x 512 x 256] (144 MiB), as one dense 131072 x 2048 matrix.
    let (rows, cols) = (131072usize, 2048usize);
    let wv = random_q4k(rows, cols, 7);
    let w = g.buf(wv.len())?;
    w.slice::<u8>().copy_from_slice(&wv);
    let mut r = Rng(99);
    let xv: Vec<f32> = (0..cols * 512).map(|_| r.f()).collect();
    let x = g.buf(xv.len() * 4)?;
    x.slice::<f32>().copy_from_slice(&xv);
    let y = g.buf(rows * 4 * 8)?;
    let ids_v: Vec<i32> = vec![3, 17, 42, 99, 128, 200, 230, 255];
    let ids = g.buf(32)?;
    ids.slice::<i32>().copy_from_slice(&ids_v);

    let a = MvArgs { w: w.addr(), x: x.addr(), y: y.addr(), ids: 0, tab: 0, w_expert_stride: 0, rows: rows as u32, cols: cols as u32, x_per_expert: 0 };
    let rows_per_tg = 4;
    g.run(&mv, &bytes_of(&a), &[&w, &x, &y], [rows / rows_per_tg, 1, 1], [64, 1, 1], 0, 1)?;
    let mv_y = y.slice::<f32>()[..rows].to_vec();
    // Check 512 sampled rows against the CPU dequant.
    let sample: Vec<usize> = (0..512).map(|i| (i * 2654435761usize) % rows).collect();
    let want: Vec<f64> = sample.iter().map(|&rw| dot(&dequant_rows(&wv, rw..rw + 1, cols), &xv[..cols])).collect();
    let got: Vec<f32> = sample.iter().map(|&rw| mv_y[rw]).collect();
    println!("  dense {rows}x{cols} correctness vs CPU dequant: max rel err {:.2e} (512 rows)", rel_err(&got, &want));
    let reps = 50;
    let t = g.run(&mv, &bytes_of(&a), &[&w, &x, &y], [rows / rows_per_tg, 1, 1], [64, 1, 1], 0, reps)? / reps as f64;
    println!("  dense {rows}x{cols} ({:.0} MiB): {:.1} us, {:.0} GB/s", wv.len() as f64 / 1048576.0, t * 1e6, wv.len() as f64 / t / 1e9);

    // MoE decode shapes: 8 of 256 experts. gate/up: [512 x 2048] per expert, shared x. down: [2048 x 512], x per expert.
    for (name, er, ec, xpe) in [("moe gate/up 8x[512x2048]", 512usize, 2048usize, 0u32), ("moe down 8x[2048x512]", 2048, 512, 1)] {
        let stride = er * ec / 256 * 144;
        let a = MvArgs { w: w.addr(), x: x.addr(), y: y.addr(), ids: ids.addr(), tab: 0, w_expert_stride: stride as u64, rows: er as u32, cols: ec as u32, x_per_expert: xpe };
        g.run(&mv, &bytes_of(&a), &[&w, &x, &y, &ids], [er / rows_per_tg, 1, 8], [64, 1, 1], 0, 1)?;
        // correctness: expert 2, rows 0..64
        let yv = y.slice::<f32>();
        let e = ids_v[2] as usize;
        let xo = if xpe == 1 { 2 * ec } else { 0 };
        let want: Vec<f64> = (0..64).map(|rw| dot(&dequant_rows(&wv[e * stride..], rw..rw + 1, ec), &xv[xo..xo + ec])).collect();
        let err = rel_err(&yv[2 * er..2 * er + 64], &want);
        let reps = 1000;
        let t = g.run(&mv, &bytes_of(&a), &[&w, &x, &y, &ids], [er / rows_per_tg, 1, 8], [64, 1, 1], 0, reps)? / reps as f64;
        let bytes = 8 * stride;
        println!("  {name}: {:.1} us/dispatch, {:.0} GB/s effective, rel err {err:.2e}", t * 1e6, bytes as f64 / t / 1e9);
    }

    println!("== Q4_K mat-mat (prefill, simdgroup_matrix)");
    let mm = g.pso("mm_q4k")?;
    let smem = 64 * 32 * 2 + 32 * 32 * 2;
    // Dense: 8192 x 2048 weights (the first 8192 rows of the same tensor) x 512 positions.
    let (mrows, n) = (8192usize, 512usize);
    let ym = g.buf(mrows * n * 4)?;
    let a = MmArgs { w: w.addr(), x: x.addr(), y: ym.addr(), ids: 0, w_expert_stride: 0, rows: mrows as u32, cols: cols as u32, n: n as u32 };
    g.run(&mm, &bytes_of(&a), &[&w, &x, &ym], [n / 32, mrows / 64, 1], [128, 1, 1], smem, 1)?;
    let mm_y = ym.slice::<f32>().to_vec();
    let mut want = Vec::new();
    let mut got = Vec::new();
    for s in 0..256usize {
        let (rw, t) = ((s * 2654435761) % mrows, (s * 40503) % n);
        want.push(dot(&dequant_rows(&wv, rw..rw + 1, cols), &xv[t * cols..(t + 1) * cols]));
        got.push(mm_y[t * mrows + rw]);
    }
    println!("  dense {mrows}x{cols} x {n} correctness: max rel err {:.2e} (256 samples; x rounded to f16)", rel_err(&got, &want));
    let reps = 20;
    let t = g.run(&mm, &bytes_of(&a), &[&w, &x, &ym], [n / 32, mrows / 64, 1], [128, 1, 1], smem, reps)? / reps as f64;
    let fl = 2.0 * mrows as f64 * cols as f64 * n as f64;
    println!("  dense {mrows}x{cols} x {n}: {:.2} ms, {:.2} TFLOP/s", t * 1e3, fl / t / 1e12);

    // Grouped (MoE prefill of a 2048-token chunk: 8 of 256 experts a token, ~64 tokens an expert): 256 groups of
    // [512 x 2048] x 64 positions. Uses 512 x-rows cyclically (each group reads x + g * 64 rows: needs 256*64 rows).
    let (er, nper, groups) = (512usize, 64usize, 256usize);
    let xg = g.buf(groups * nper * cols * 4)?;
    xg.slice::<f32>().iter_mut().enumerate().for_each(|(i, v)| *v = xv[i % xv.len()]);
    let yg = g.buf(groups * nper * er * 4)?;
    let idg = g.buf(groups * 4)?;
    idg.slice::<i32>().iter_mut().enumerate().for_each(|(i, v)| *v = i as i32);
    let stride = er * cols / 256 * 144;
    let a = MmArgs { w: w.addr(), x: xg.addr(), y: yg.addr(), ids: idg.addr(), w_expert_stride: stride as u64, rows: er as u32, cols: cols as u32, n: nper as u32 };
    let reps = 10;
    let t = g.run(&mm, &bytes_of(&a), &[&w, &xg, &yg, &idg], [nper / 32, er / 64, groups], [128, 1, 1], smem, reps)? / reps as f64;
    let fl = 2.0 * er as f64 * cols as f64 * (nper * groups) as f64;
    println!("  grouped 256 x [512x2048] x 64: {:.2} ms, {:.2} TFLOP/s (one gate projection of a 2048-token chunk, 8 experts a token)",
        t * 1e3, fl / t / 1e12);
    Ok(Results { mv_y, mm_y, w: wv, x: xv, rows, cols, n })
}

fn vulkan_compare(r: &Results) -> Result<()> {
    use rusting_strata::backend::{self, GpuTensor};
    println!("== Same ops through Strata's Vulkan backend (MoltenVK)");
    let vk = backend::open(Some("vulkan"), 0)?;
    println!("  device: {}", vk.device());
    let wb = vk.alloc(r.w.len())?;
    vk.htod(&r.w, &wb, 0)?;
    let wt = GpuTensor::new(GgmlType::Q4K, r.rows, r.cols, wb);
    let xb = vk.alloc(r.x.len() * 4)?;
    vk.htod(unsafe { std::slice::from_raw_parts(r.x.as_ptr() as *const u8, r.x.len() * 4) }, &xb, 0)?;
    let yb = vk.alloc(r.rows * 4)?;
    // gemv = quant_xq (x to q8) + gemv_q (int8 dot, emulated on Apple GPUs).
    vk.gemv(&wt, xb.addr(), yb.addr())?;
    vk.sync()?;
    let mut yv = vec![0u8; r.rows * 4];
    vk.dtoh(&yb, 0, &mut yv)?;
    let yv: Vec<f32> = yv.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let want: Vec<f64> = r.mv_y.iter().map(|v| *v as f64).collect();
    println!("  gemv vs Metal mv_q4k: max rel err {:.2e} (Strata quantizes x to q8 first)", rel_err(&yv, &want));
    let reps = 50;
    let t0 = Instant::now();
    for _ in 0..reps { vk.gemv(&wt, xb.addr(), yb.addr())? }
    vk.sync()?;
    let t = t0.elapsed().as_secs_f64() / reps as f64;
    println!("  gemv {}x{} ({:.0} MiB): {:.1} us, {:.0} GB/s (wall clock incl. submit)", r.rows, r.cols, r.w.len() as f64 / 1048576.0, t * 1e6, r.w.len() as f64 / t / 1e9);

    // gemm_dense: first 8192 rows x 512 positions (gemm_f_dp on MoltenVK: f16 FMA, no cooperative matrix).
    let mrows = 8192usize;
    let wb2 = vk.alloc(mrows * r.cols / 256 * 144)?;
    vk.htod(&r.w[..mrows * r.cols / 256 * 144], &wb2, 0)?;
    let wt2 = GpuTensor::new(GgmlType::Q4K, mrows, r.cols, wb2);
    let ym = vk.alloc(mrows * r.n * 4)?;
    vk.gemm_dense(&wt2, r.n, xb.addr(), r.cols, ym.addr(), mrows, 0)?;
    vk.sync()?;
    let mut yv = vec![0u8; mrows * r.n * 4];
    vk.dtoh(&ym, 0, &mut yv)?;
    let yv: Vec<f32> = yv.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let want: Vec<f64> = r.mm_y.iter().map(|v| *v as f64).collect();
    println!("  gemm_dense vs Metal mm_q4k: max rel err {:.2e}", rel_err(&yv, &want));
    let reps = 10;
    let t0 = Instant::now();
    for _ in 0..reps { vk.gemm_dense(&wt2, r.n, xb.addr(), r.cols, ym.addr(), mrows, 0)? }
    vk.sync()?;
    let t = t0.elapsed().as_secs_f64() / reps as f64;
    let fl = 2.0 * mrows as f64 * r.cols as f64 * r.n as f64;
    println!("  gemm_dense {mrows}x{} x {}: {:.2} ms, {:.2} TFLOP/s (wall clock)", r.cols, r.n, t * 1e3, fl / t / 1e12);
    Ok(())
}

/// CPU reference of Strata's q8 / q4 KV row writer (CUDA kv_put: IEEE f32 divide, roundf, f16 round-to-nearest-even).
fn kv_ref(x: &[f32], hd: usize) -> (Vec<u8>, Vec<u8>) {
    let rows = x.len() / hd;
    let mut k8 = vec![0u8; rows * (hd + hd / 16)];
    let mut v4 = vec![0u8; rows * (hd / 2 + hd / 16)];
    for (e0, blk) in x.chunks(32).enumerate() {
        let e0 = e0 * 32;
        let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
        let (row, w0) = (e0 / hd, e0 % hd);
        // q8
        let d = amax / 127.0;
        let r = &mut k8[row * (hd + hd / 16)..(row + 1) * (hd + hd / 16)];
        for (i, &v) in blk.iter().enumerate() {
            let y = if d == 0.0 { 0.0 } else { v / d };
            r[w0 + i] = (y.round() as i32 & 255) as u8;
        }
        r[hd + 2 * (w0 / 32)..hd + 2 * (w0 / 32) + 2].copy_from_slice(&half::f16::from_f32(d).to_le_bytes());
        // q4
        let d = amax / 7.0;
        let r = &mut v4[row * (hd / 2 + hd / 16)..(row + 1) * (hd / 2 + hd / 16)];
        for i in (0..32).step_by(2) {
            let q = |v: f32| ((if d == 0.0 { 0.0 } else { v / d }).round() as i32).clamp(-7, 7) + 8;
            r[(w0 + i) / 2] = (q(blk[i]) | (q(blk[i + 1]) << 4)) as u8;
        }
        r[hd / 2 + 2 * (w0 / 32)..hd / 2 + 2 * (w0 / 32) + 2].copy_from_slice(&half::f16::from_f32(d).to_le_bytes());
    }
    (k8, v4)
}

fn kv_parity(g: &Gpu) -> Result<()> {
    println!("== KV row parity (q8 K / q4 V, hd 256) vs CPU reference of the CUDA/HIP writer");
    let hd = 256usize;
    let rows = 65536usize;
    let mut r = Rng(1234);
    // Mixed magnitudes, plus exact ties (multiples of amax/127) that stress the rounding.
    let xv: Vec<f32> = (0..rows * hd).map(|i| {
        let s = [1e-3f32, 0.1, 1.0, 30.0][(i / hd) % 4];
        if i % 97 == 0 { (r.next() % 255) as f32 - 127.0 } else { r.f() * s }
    }).collect();
    let (k_ref, v_ref) = kv_ref(&xv, hd);
    let x = g.buf(xv.len() * 4)?;
    x.slice::<f32>().copy_from_slice(&xv);
    let k8 = g.buf(k_ref.len())?;
    let v4 = g.buf(v_ref.len())?;
    for (lib_name, lib) in [("safe math", &g.lib), ("fast math", &g.lib_fast)] {
        let pso = g.pso_from(lib, "kv_put_q8q4")?;
        for use_fdiv in [1u32, 0] {
            let a = KvArgs { x: x.addr(), k8: k8.addr(), v4: v4.addr(), hd: hd as u32, n: (rows * hd) as u32, use_fdiv };
            g.run(&pso, &bytes_of(&a), &[&x, &k8, &v4], [rows * hd / 256, 1, 1], [256, 1, 1], 0, 1)?;
            let kd = k8.slice::<u8>().iter().zip(&k_ref).filter(|(a, b)| a != b).count();
            let vd = v4.slice::<u8>().iter().zip(&v_ref).filter(|(a, b)| a != b).count();
            println!("  {lib_name}, {}: K bytes differing {kd} of {}, V bytes differing {vd} of {}",
                if use_fdiv == 1 { "fdiv (ported helper)" } else { "plain '/'" }, k_ref.len(), v_ref.len());
        }
    }
    Ok(())
}


/// Cost of a dependent dispatch in one serial encoder: a decode token is ~1,700 of them (docs/macos-moltenvk-results.md).
fn dispatch_overhead(g: &Gpu) -> Result<()> {
    println!("== Dispatch overhead (serial compute encoder)");
    let mv = g.pso("mv_q4k")?;
    let (rows, cols) = (64usize, 256usize);
    let w = g.buf(rows * cols / 256 * 144)?;
    w.slice::<u8>().copy_from_slice(&random_q4k(rows, cols, 3));
    let x = g.buf(cols * 4)?;
    let y = g.buf(rows * 4)?;
    let a = MvArgs { w: w.addr(), x: x.addr(), y: y.addr(), ids: 0, tab: 0, w_expert_stride: 0, rows: rows as u32, cols: cols as u32, x_per_expert: 0 };
    for reps in [1usize, 1700] {
        let mut best = f64::MAX;
        for _ in 0..5 { best = best.min(g.run(&mv, &bytes_of(&a), &[&w, &x, &y], [rows / 4, 1, 1], [64, 1, 1], 0, reps)?) }
        println!("  {reps} tiny dispatches: {:.1} us total, {:.2} us each", best * 1e6, best * 1e6 / reps as f64);
    }
    // Wall clock of a command buffer round trip (commit + wait), the per-token sync a decode loop pays.
    let mut best = f64::MAX;
    for _ in 0..20 {
        let t = Instant::now();
        g.run(&mv, &bytes_of(&a), &[&w, &x, &y], [rows / 4, 1, 1], [64, 1, 1], 0, 1)?;
        best = best.min(t.elapsed().as_secs_f64());
    }
    println!("  command buffer commit + wait round trip: {:.0} us", best * 1e6);
    // CPU cost of encoding a decode token's worth of dispatches, each with its own pipeline and argument bytes
    // (what re-encoding every token, instead of replaying a recorded graph, would cost the host).
    let mut best = f64::MAX;
    for _ in 0..5 {
        let t = Instant::now();
        let cb = g.q.commandBuffer().unwrap();
        let enc = cb.computeCommandEncoder().unwrap();
        for b in [&w, &x, &y] { enc.useResource_usage(b.res(), MTLResourceUsage::Read | MTLResourceUsage::Write) }
        let ab = bytes_of(&a);
        for _ in 0..1700 {
            enc.setComputePipelineState(&mv);
            unsafe { enc.setBytes_length_atIndex(NonNull::new(ab.as_ptr() as *mut c_void).unwrap(), ab.len(), 0) }
            enc.dispatchThreadgroups_threadsPerThreadgroup(MTLSize { width: rows / 4, height: 1, depth: 1 }, MTLSize { width: 64, height: 1, depth: 1 });
        }
        enc.endEncoding();
        let enc_t = t.elapsed().as_secs_f64();
        cb.commit();
        cb.waitUntilCompleted();
        best = best.min(enc_t);
    }
    println!("  CPU encode of 1700 dispatches (pso + setBytes + dispatch each): {:.0} us", best * 1e6);
    Ok(())
}

/// Random blocks of `ty` with a sane f16 scale (byte 0, Q6_K's at 208; Q4_K's dmin at 2), like tests/kernels.rs.
fn random_blocks(ty: GgmlType, rows: usize, cols: usize, seed: u32) -> Vec<u8> {
    let mut r = Rng(seed.wrapping_mul(2654435761) | 1);
    if ty == GgmlType::F32 { return (0..rows * cols).flat_map(|_| r.f().to_le_bytes()).collect() }
    let (bb, be) = (ty.block_bytes(), ty.block_elems());
    let mut v = vec![0u8; rows * cols / be * bb];
    for b in v.chunks_mut(bb) {
        for x in b.iter_mut() { *x = r.next() as u8 }
        let at = if ty == GgmlType::Q6K { 208 } else { 0 }; // tests/kernels.rs random_tensor's table
        b[at..at + 2].copy_from_slice(&half::f16::from_f32(0.01 + (r.next() % 100) as f32 * 1e-4).to_le_bytes());
        if ty == GgmlType::Q4K { b[2..4].copy_from_slice(&half::f16::from_f32(0.01 + (r.next() % 100) as f32 * 1e-4).to_le_bytes()) }
    }
    v
}

fn read_bw(g: &Gpu) -> Result<f64> {
    let n = 1usize << 30;
    let src = g.buf(n)?;
    src.slice::<f32>().iter_mut().enumerate().for_each(|(i, v)| *v = (i & 1023) as f32);
    let out = g.buf(16)?;
    let pso = g.pso("bw_read")?;
    let n4 = (n / 16) as u32;
    let mut best = 0f64;
    for _ in 0..3 {
        let cb = g.q.commandBuffer().unwrap();
        let enc = cb.computeCommandEncoder().unwrap();
        enc.setComputePipelineState(&pso);
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&src.buf), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&out.buf), 0, 1);
            enc.setBytes_length_atIndex(NonNull::new(&n4 as *const u32 as *mut c_void).unwrap(), 4, 2);
        }
        for _ in 0..5 { enc.dispatchThreadgroups_threadsPerThreadgroup(MTLSize { width: 256, height: 1, depth: 1 }, MTLSize { width: 1024, height: 1, depth: 1 }) }
        enc.endEncoding(); cb.commit(); cb.waitUntilCompleted();
        best = best.max(5.0 * n as f64 / (cb.GPUEndTime() - cb.GPUStartTime()) / 1e9);
    }
    Ok(best)
}

/// `--matvec`: decode mat-vec per quant type at real tensor sizes, native Metal against Strata's Vulkan `gemv` on
/// MoltenVK (int8-activation `gemv_q`, or float-activation `gemv_qf` with STRATA_VK_GEMV_F=1).
fn matvec_types(g: &Gpu, vulkan: bool) -> Result<()> {
    use rusting_strata::backend::{self, GpuTensor};
    let peak = read_bw(g)?;
    let vk_mode = match std::env::var("STRATA_VK_GEMV_F").ok().as_deref() {
        Some("1") => "gemv_qf (f32 x)",
        Some("2") => "gemv_q4k_g for Q4_K (ggml mapping, f32 x), else gemv_qf",
        _ => "gemv_q (int8 x)",
    };
    println!("== Decode mat-vec per type (streaming-read peak {peak:.0} GB/s; Vulkan path: {vk_mode})");
    let vk = if vulkan { Some(backend::open(Some("vulkan"), 0)?) } else { None };
    let grid: Vec<u32> = rusting_strata::quant::tables::IQ3S_GRID.to_vec();
    let tab = g.buf(grid.len() * 4)?;
    tab.slice::<u32>().copy_from_slice(&grid);
    // (label, type, rows, cols, Metal kernel, rows per threadgroup)
    let cases = [
        ("IQ3_S experts gate/up (blk.0 ffn_gate_exps)", GgmlType::IQ3S, 131072usize, 2048usize, "mv_iq3s", 8usize),
        ("IQ4_XS experts gate/up (ffn_gate_exps)", GgmlType::IQ4XS, 131072, 2048, "mv_iq4xs", 4),
        ("Q4_K experts down (ffn_down_exps)", GgmlType::Q4K, 524288, 512, "mv_q4k", 4),
        ("Q4_K, 2048 columns (blk.40 ffn_gate_exps)", GgmlType::Q4K, 131072, 2048, "mv_q4k", 4),
        ("Q8_0 dense (4 x attn_qkv_gate)", GgmlType::Q8_0, 49152, 2048, "mv_q8_0", 8),
        ("Q6_K output (first 65536 rows of output.weight; no Metal kernel in the spike)", GgmlType::Q6K, 65536, 2048, "", 0),
        ("F32 router (41 x ffn_gate_inp stacked)", GgmlType::F32, 10496, 2048, "", 0),
    ];
    let mut r = Rng(5);
    let xv: Vec<f32> = (0..2048).map(|_| r.f()).collect();
    for (label, ty, rows, cols, kname, rpt) in cases {
        let wv = random_blocks(ty, rows, cols, rows as u32 ^ cols as u32);
        let rb = ty.row_bytes(cols as u64);
        let sample: Vec<usize> = (0..256).map(|i| (i * 2654435761usize) % rows).collect();
        let want: Vec<f64> = sample.iter().map(|&rw| {
            let mut d = vec![0f32; cols];
            dequant_row(ty, &wv[rw * rb..(rw + 1) * rb], &mut d);
            dot(&d, &xv[..cols])
        }).collect();
        let mut m_bw = 0.0;
        if kname.is_empty() {
            print!("  {label}: {rows}x{cols} {} ({:.0} MiB)\n    Metal: not ported in the spike", ty.name(), wv.len() as f64 / 1048576.0);
        } else {
        // Metal
        let w = g.buf(wv.len())?;
        w.slice::<u8>().copy_from_slice(&wv);
        let x = g.buf(cols * 4)?;
        x.slice::<f32>().copy_from_slice(&xv[..cols]);
        let y = g.buf(rows * 4)?;
        let pso = g.pso(kname)?;
        let a = MvArgs { w: w.addr(), x: x.addr(), y: y.addr(), ids: 0, tab: tab.addr(), w_expert_stride: 0, rows: rows as u32, cols: cols as u32, x_per_expert: 0 };
        let used = [&w, &x, &y, &tab];
        g.run(&pso, &bytes_of(&a), &used, [rows / rpt, 1, 1], [64, 1, 1], 0, 1)?;
        let got: Vec<f32> = sample.iter().map(|&rw| y.slice::<f32>()[rw]).collect();
        let m_err = rel_err(&got, &want);
        let mut t = f64::MAX;
        for _ in 0..3 { t = t.min(g.run(&pso, &bytes_of(&a), &used, [rows / rpt, 1, 1], [64, 1, 1], 0, 30)? / 30.0) }
        m_bw = wv.len() as f64 / t / 1e9;
        print!("  {label}: {rows}x{cols} {} ({:.0} MiB)\n    Metal {kname}: {m_bw:.0} GB/s ({:.0}% of peak), rel err {m_err:.1e}",
            ty.name(), wv.len() as f64 / 1048576.0, 100.0 * m_bw / peak);
        }
        if let Some(vk) = &vk {
            let wb = vk.alloc(wv.len())?;
            vk.htod(&wv, &wb, 0)?;
            let wt = GpuTensor::new(ty, rows, cols, wb);
            let xb = vk.alloc(cols * 4)?;
            vk.htod(unsafe { std::slice::from_raw_parts(xv.as_ptr() as *const u8, cols * 4) }, &xb, 0)?;
            let yb = vk.alloc(rows * 4)?;
            vk.gemv(&wt, xb.addr(), yb.addr())?;
            vk.sync()?;
            let mut yv = vec![0u8; rows * 4];
            vk.dtoh(&yb, 0, &mut yv)?;
            let got: Vec<f32> = sample.iter().map(|&rw| f32::from_le_bytes(yv[rw * 4..rw * 4 + 4].try_into().unwrap())).collect();
            let v_err = rel_err(&got, &want);
            let mut t = f64::MAX;
            for _ in 0..3 {
                let t0 = Instant::now();
                for _ in 0..30 { vk.gemv(&wt, xb.addr(), yb.addr())? }
                vk.sync()?;
                t = t.min(t0.elapsed().as_secs_f64() / 30.0);
            }
            let v_bw = wv.len() as f64 / t / 1e9;
            print!("\n    Vulkan {vk_mode}: {v_bw:.0} GB/s ({:.0}% of peak), rel err {v_err:.1e}", 100.0 * v_bw / peak);
            if m_bw > 0.0 { print!("; Metal is {:.1}x", m_bw / v_bw) }
        }
        println!();
    }
    if let Some(vk) = &vk {
        // Per-dispatch cost through MoltenVK: 1,700 tiny dependent GEMVs (Strata records a barrier after each), as one
        // decode token's worth, against the native serial-encoder figure from the default run.
        let (rows, cols) = (64usize, 256usize);
        let wv = random_blocks(GgmlType::Q4K, rows, cols, 3);
        let wb = vk.alloc(wv.len())?;
        vk.htod(&wv, &wb, 0)?;
        let wt = GpuTensor::new(GgmlType::Q4K, rows, cols, wb);
        let xb = vk.alloc(cols * 4)?;
        let yb = vk.alloc(rows * 4)?;
        let mut best = f64::MAX;
        for _ in 0..5 {
            let t0 = Instant::now();
            for _ in 0..1700 { vk.gemv(&wt, xb.addr(), yb.addr())? }
            vk.sync()?;
            best = best.min(t0.elapsed().as_secs_f64());
        }
        let per = if vk_mode.starts_with("gemv_q (") { 2.0 } else { 1.0 };
        println!("  Vulkan: 1700 tiny gemv calls ({} dispatches each) + sync: {:.2} ms, {:.2} us a dispatch", per, best * 1e3, best * 1e6 / (1700.0 * per));
    }
    Ok(())
}

fn main() -> Result<()> {
    let no_vk = std::env::args().any(|a| a == "--no-vulkan");
    let g = Gpu::new()?;
    if std::env::args().any(|a| a == "--matvec") { return matvec_types(&g, !no_vk) }
    device_query(&g);
    println!("== Peaks");
    // read bandwidth + mma peaks
    {
        let n = 1usize << 30;
        let src = g.buf(n)?;
        src.slice::<f32>().iter_mut().enumerate().for_each(|(i, v)| *v = (i & 1023) as f32);
        let out = g.buf(16)?;
        let pso = g.pso("bw_read")?;
        let n4 = (n / 16) as u32;
        let mut best = 0f64;
        for _ in 0..3 {
            let cb = g.q.commandBuffer().unwrap();
            let enc = cb.computeCommandEncoder().unwrap();
            enc.setComputePipelineState(&pso);
            unsafe {
                enc.setBuffer_offset_atIndex(Some(&src.buf), 0, 0);
                enc.setBuffer_offset_atIndex(Some(&out.buf), 0, 1);
                enc.setBytes_length_atIndex(NonNull::new(&n4 as *const u32 as *mut c_void).unwrap(), 4, 2);
            }
            for _ in 0..5 { enc.dispatchThreadgroups_threadsPerThreadgroup(MTLSize { width: 256, height: 1, depth: 1 }, MTLSize { width: 1024, height: 1, depth: 1 }) }
            enc.endEncoding(); cb.commit(); cb.waitUntilCompleted();
            best = best.max(5.0 * n as f64 / (cb.GPUEndTime() - cb.GPUStartTime()) / 1e9);
        }
        println!("  streaming read (1 GiB x 5): {best:.0} GB/s");
    }
    for name in ["peak_mma_f16", "peak_mma_bf16"] {
        match peak_kernel_fix(&g, name) {
            Ok(t) => println!("  {name}: {t:.2} TFLOP/s"),
            Err(e) => println!("  {name}: unavailable ({e:#})"),
        }
    }
    dispatch_overhead(&g)?;
    let r = q4k_bench(&g)?;
    kv_parity(&g)?;
    if !no_vk {
        if let Err(e) = vulkan_compare(&r) { println!("  Vulkan comparison failed: {e:#}") }
    }
    Ok(())
}
