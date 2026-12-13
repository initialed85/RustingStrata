//! Decode mat-vec shapes of Qwen4-35B-A3B (qwen4exp) through a GPU backend: time per dispatch, GB/s, and a hash of
//! the output bits, so two kernel paths can be compared for speed and bit-identity (run once per path).
//!
//!   cargo run --release --example vk_decode_bench -- [backend]        (default vulkan)
//!   STRATA_VK_APPLE=0 ... forces the original kernels on Apple / MoltenVK.

use rusting_strata::backend::{self, GpuTensor};
use rusting_strata::quant::GgmlType;
use std::time::Instant;

struct Rng(u32);
impl Rng {
    fn next(&mut self) -> u32 { let s = &mut self.0; *s ^= *s << 13; *s ^= *s >> 17; *s ^= *s << 5; *s }
    fn f(&mut self) -> f32 { (self.next() >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0 }
}

/// Random blocks with sane f16 scales (tests/kernels.rs random_tensor's offsets for these types).
fn random_blocks(ty: GgmlType, rows: usize, cols: usize, seed: u32) -> Vec<u8> {
    let mut r = Rng(seed.wrapping_mul(2654435761) | 1);
    if ty == GgmlType::F32 { return (0..rows * cols).flat_map(|_| r.f().to_le_bytes()).collect() }
    let (bb, be) = (ty.block_bytes(), ty.block_elems());
    let mut v = vec![0u8; rows * cols / be * bb];
    for b in v.chunks_mut(bb) {
        for x in b.iter_mut() { *x = r.next() as u8 }
        let at = match ty { GgmlType::Q6K => 208, GgmlType::Q3K => 108, _ => 0 };
        b[at..at + 2].copy_from_slice(&half::f16::from_f32(0.01 + (r.next() % 100) as f32 * 1e-4).to_le_bytes());
        if ty == GgmlType::Q4K { b[2..4].copy_from_slice(&half::f16::from_f32(0.01 + (r.next() % 100) as f32 * 1e-4).to_le_bytes()) }
    }
    v
}

fn fnv(v: &[u8]) -> u64 { v.iter().fold(0xcbf29ce484222325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x100000001b3)) }

fn main() -> anyhow::Result<()> {
    let kind = std::env::args().nth(1).unwrap_or_else(|| "vulkan".into());
    let g = backend::open(Some(&kind), 0)?;
    eprintln!("device: {}", g.device());
    // (label, type, rows, cols, dispatches a token)
    let dense = [
        ("attn_qkv_gate", GgmlType::Q8_0, 12288usize, 2048usize, 30usize),
        ("ssm_out / attn_output", GgmlType::Q8_0, 2048, 4096, 40),
        ("attn_q", GgmlType::Q8_0, 8192, 2048, 10),
        ("attn_k / attn_v / shexp gate,up", GgmlType::Q8_0, 512, 2048, 100),
        ("shexp down", GgmlType::Q8_0, 2048, 512, 40),
        ("hc_*_down_inject", GgmlType::Q8_0, 260, 8192, 80),
        ("hc_*_up", GgmlType::Q8_0, 8192, 256, 80),
        ("ssm_beta_alpha", GgmlType::Q8_0, 64, 2048, 30),
        ("output", GgmlType::Q6K, 248320, 2048, 1),
        ("Q4_K 2048 cols (layer 40)", GgmlType::Q4K, 8192, 2048, 0),
    ];
    let mut r = Rng(7);
    let xmax = 8192usize;
    let xv: Vec<f32> = (0..xmax * 8).map(|_| r.f()).collect();
    let x = g.alloc(xv.len() * 4)?;
    g.htod(unsafe { std::slice::from_raw_parts(xv.as_ptr() as *const u8, xv.len() * 4) }, &x, 0)?;
    let xq = g.alloc(xmax * 8 * 2)?;
    let mut modeled = 0.0;
    for (label, ty, rows, cols, per_tok) in dense {
        let wv = random_blocks(ty, rows, cols, (rows * 31 + cols) as u32);
        let wb = g.alloc(wv.len())?;
        g.htod(&wv, &wb, 0)?;
        let w = GpuTensor::new(ty, rows, cols, wb);
        let y = g.alloc(rows * 4)?;
        g.quant_xq(x.addr(), cols, cols, 1, xq.addr())?;
        g.gemvq(&w, x.addr(), cols, xq.addr(), y.addr(), rows, 1)?;
        g.sync()?;
        let mut out = vec![0u8; rows * 4];
        g.dtoh(&y, 0, &mut out)?;
        // CPU reference on 64 rows (f64 sums of the dequantized row times x).
        let rb = ty.row_bytes(cols as u64);
        let mut err = 0f64;
        let mut rms = 0f64;
        let mut refs = vec![];
        for i in 0..64usize {
            let rw = (i * 2654435761usize) % rows;
            let mut d = vec![0f32; cols];
            rusting_strata::quant::dequant_row(ty, &wv[rw * rb..(rw + 1) * rb], &mut d);
            let want: f64 = d.iter().zip(&xv[..cols]).map(|(a, b)| *a as f64 * *b as f64).sum();
            let got = f32::from_le_bytes(out[rw * 4..rw * 4 + 4].try_into().unwrap()) as f64;
            rms += want * want;
            refs.push((want, got));
        }
        let rms = (rms / 64.0).sqrt();
        for (want, got) in refs { err = err.max((got - want).abs() / want.abs().max(rms)) }
        let reps = (200_000_000 / wv.len()).clamp(20, 2000);
        let mut best = f64::MAX;
        for _ in 0..3 {
            let t0 = Instant::now();
            for _ in 0..reps { g.gemvq(&w, x.addr(), cols, xq.addr(), y.addr(), rows, 1)? }
            g.sync()?;
            best = best.min(t0.elapsed().as_secs_f64() / reps as f64);
        }
        modeled += best * per_tok as f64;
        println!("{label:34} {:>6} {rows:>6}x{cols:<5} {:>8.1} us {:>6.0} GB/s  x{per_tok:<3} hash {:016x} err {err:.1e}",
            ty.name(), best * 1e6, wv.len() as f64 / best / 1e9, fnv(&out));
    }
    println!("modeled Q8_0 + Q6_K a token: {:.2} ms", modeled * 1e3);

    // MoE: 8 of 256 experts, gate+up paired (IQ3_S / IQ4_XS [512 x 2048]), and down as a plain moe_gemv
    // ([2048 x 512] Q4_K, one token a slot) standing in for moe_down_combine.
    let mut moe_ms = 0.0;
    for (label, ty, rows, cols, pair, xg, per_tok) in [
        ("moe gate+up IQ3_S", GgmlType::IQ3S, 512usize, 2048usize, true, 8usize, 24usize),
        ("moe gate+up IQ4_XS", GgmlType::IQ4XS, 512, 2048, true, 8, 16),
        ("moe down Q4_K (moe_gemv)", GgmlType::Q4K, 2048, 512, false, 1, 40),
    ] {
        let ne = 256usize;
        let stride = ty.row_bytes(cols as u64) * rows;
        let wv = random_blocks(ty, rows * ne, cols, rows as u32 ^ 77);
        let wb = g.alloc(wv.len() * if pair { 2 } else { 1 })?;
        g.htod(&wv, &wb, 0)?;
        if pair { g.htod(&wv, &wb, wv.len())?; }
        let ids: Vec<i32> = vec![3, 17, 42, 99, 128, 200, 230, 255];
        let ib = g.alloc(32)?;
        g.htod(unsafe { std::slice::from_raw_parts(ids.as_ptr() as *const u8, 32) }, &ib, 0)?;
        let ntok = 8 / xg;
        let y = g.alloc(8 * rows * 4 * 2)?;
        g.quant_xq(x.addr(), cols, cols, ntok, xq.addr())?;
        let pr = if pair { Some((wv.len() as i64, (8 * rows * 4) as i64)) } else { None };
        g.moe_gemv(ty, rows, cols, wb.addr(), stride, ib.addr(), 8, x.addr(), cols, xg, y.addr(), pr, xq.addr())?;
        g.sync()?;
        let mut out = vec![0u8; 8 * rows * 4 * if pair { 2 } else { 1 }];
        g.dtoh(&y, 0, &mut out)?;
        let reps = 1000;
        let mut best = f64::MAX;
        for _ in 0..3 {
            let t0 = Instant::now();
            for _ in 0..reps { g.moe_gemv(ty, rows, cols, wb.addr(), stride, ib.addr(), 8, x.addr(), cols, xg, y.addr(), pr, xq.addr())? }
            g.sync()?;
            best = best.min(t0.elapsed().as_secs_f64() / reps as f64);
        }
        let bytes = 8 * stride * if pair { 2 } else { 1 };
        moe_ms += best * per_tok as f64 * 1e3;
        println!("{label:34} {:>6} 8x{rows}x{cols:<5} {:>8.1} us {:>6.0} GB/s  x{per_tok:<3} hash {:016x}",
            ty.name(), best * 1e6, bytes as f64 / best / 1e9, fnv(&out));
    }
    println!("modeled MoE mat-vec a token: {moe_ms:.2} ms");
    Ok(())
}
