//! gemm_mma (STRATA_VK_GEMM_MMA=1: native Metal on simdgroup matrices, Apple GPUs through MoltenVK) against gemm_f_dp2:
//! the same f16 inputs and exact f32 products, summed in another order, so the outputs agree to rounding (rel L2 below
//! 1e-5). Weight types from the fixtures plus IQ3_S from random blocks with a fixed scale, position counts that leave
//! part tiles, row counts that are not a multiple of 64, and the three `act` modes. Skips off Apple / without Vulkan.
mod common;
use common::{down, up};
use rusting_strata::backend::Backend;
use rusting_strata::quant::GgmlType;
use rusting_strata::vulkan::Vk;
use rusting_strata::weights::Tensor;

#[test]
fn vulkan_gemm_mma_matches_gemm_f_dp2() {
    if !cfg!(target_os = "macos") { eprintln!("SKIP: not macOS"); return; }
    let _lock = common::gpu_lock();
    let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return };
    let g: &dyn Backend = &vk;
    let types = [("Q8_0", GgmlType::Q8_0), ("Q4_K", GgmlType::Q4K), ("Q5_K", GgmlType::Q5K), ("Q6_K", GgmlType::Q6K), ("IQ4_XS", GgmlType::IQ4XS),
                 ("IQ3_XXS", GgmlType::IQ3XXS), ("IQ3_S", GgmlType::IQ3S), ("BF16", GgmlType::BF16)];
    for (name, ty) in types {
        let sbb = ty.row_bytes(256);
        let raw = if name == "IQ3_S" {
            // 64 random super-blocks with d = 0.01 (f16 0x211f).
            let mut s = 0x9e3779b9u32;
            (0..64 * sbb).map(|i| { s ^= s << 13; s ^= s >> 17; s ^= s << 5; match i % sbb { 0 => 0x1f, 1 => 0x21, _ => s as u8 } }).collect()
        } else { std::fs::read(format!("tests/fixtures/{name}.raw")).unwrap() };
        let nsb = raw.len() / sbb;
        for (rows, cols, n) in [(64usize, 256usize, 1usize), (200, 512, 37), (512, 2048, 128), (300, 1024, 300), (2048, 512, 129)] {
            let mut data = Vec::with_capacity(rows * cols / 256 * sbb);
            for r in 0..rows { for b in 0..cols / 256 { let s = (r * 7 + b * 3) % nsb; data.extend_from_slice(&raw[s * sbb..(s + 1) * sbb]); } }
            let w = g.upload(&Tensor { ty, cols, rows, data: &data, scale: 1.0 }).unwrap();
            let xv: Vec<f32> = (0..n * cols).map(|i| ((i as f32 * 0.6180339 + 0.1).fract() - 0.5) * 3.0).collect();
            let x = up(g, &xv);
            let y0: Vec<f32> = (0..n * rows).map(|i| ((i as f32 * 0.414 + 0.3).fract() - 0.5) * 2.0).collect();
            for act in [0, 1, 2] {
                let run = |mma: &str| {
                    unsafe { std::env::set_var("STRATA_VK_GEMM_MMA", mma) };
                    let y = up(g, &y0);
                    g.gemm_dense(&w, n, x.addr(), cols, y.addr(), rows, act).unwrap();
                    down::<f32>(g, &y)
                };
                let (old, new) = (run("0"), run("1"));
                let (mut num, mut den) = (0f64, 0f64);
                for (a, b) in old.iter().zip(&new) { num += ((a - b) as f64).powi(2); den += (*a as f64).powi(2); }
                let rel = (num / den.max(1e-30)).sqrt();
                eprintln!("{name} {rows}x{cols} n {n} act {act}: rel L2 {rel:.2e}");
                if rel >= 1e-5 { eprintln!("  old {:?}
  new {:?}", &old[..8.min(old.len())], &new[..8.min(new.len())]); }
                assert!(old.iter().any(|v| v.abs() > 1e-6), "{name}: empty result");
                assert!(new.iter().all(|v| v.is_finite()), "{name} {rows}x{cols} n {n} act {act}: non-finite output");
                assert!(rel < 1e-5, "{name} {rows}x{cols} n {n} act {act}: gemm_mma differs from gemm_f_dp2 (rel L2 {rel:.2e})");
            }
        }
    }
    unsafe { std::env::remove_var("STRATA_VK_GEMM_MMA") };
}
