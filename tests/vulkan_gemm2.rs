//! gemm_f_dp2 (STRATA_VK_GEMM2=1, 128 x 128 workgroup tiles, 64 outputs an invocation) against gemm_f_dp: the same
//! products in the same order, so the outputs must be equal bit for bit. Weight types from the fixtures, position
//! counts that leave part tiles, row counts that are not a multiple of 128, and the three `act` modes. Skips without
//! a Vulkan device that takes the f16 SIMT GEMM (no cooperative matrices; STRATA_VK_NO_COOP forces that elsewhere).
mod common;
use common::{down, up};
use rusting_strata::backend::Backend;
use rusting_strata::quant::GgmlType;
use rusting_strata::vulkan::Vk;
use rusting_strata::weights::Tensor;

#[test]
fn vulkan_gemm_f_dp2_matches_gemm_f_dp() {
    let _lock = common::gpu_lock();
    unsafe {
        std::env::set_var("STRATA_VK_NO_COOP", "1");
        std::env::set_var("STRATA_VK_DP4", "0");
    }
    let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return };
    let g: &dyn Backend = &vk;
    let types = [("Q8_0", GgmlType::Q8_0), ("Q4_K", GgmlType::Q4K), ("Q6_K", GgmlType::Q6K), ("IQ4_XS", GgmlType::IQ4XS),
                 ("IQ3_XXS", GgmlType::IQ3XXS), ("BF16", GgmlType::BF16)];
    for (name, ty) in types {
        let raw = std::fs::read(format!("tests/fixtures/{name}.raw")).unwrap();
        let sbb = ty.row_bytes(256);
        let nsb = raw.len() / sbb;
        for (rows, cols, n) in [(64usize, 256usize, 1usize), (200, 512, 37), (512, 2048, 128), (300, 1024, 300), (2048, 512, 129)] {
            // Rows of super-blocks cycled from the fixture, shifted per row so rows differ.
            let mut data = Vec::with_capacity(rows * cols / 256 * sbb);
            for r in 0..rows { for b in 0..cols / 256 { let s = (r * 7 + b * 3) % nsb; data.extend_from_slice(&raw[s * sbb..(s + 1) * sbb]); } }
            let t = Tensor { ty, cols, rows, data: &data, scale: 1.0 };
            let w = g.upload(&t).unwrap();
            let xv: Vec<f32> = (0..n * cols).map(|i| ((i as f32 * 0.6180339 + 0.1).fract() - 0.5) * 3.0).collect();
            let x = up(g, &xv);
            let y0: Vec<f32> = (0..n * rows).map(|i| ((i as f32 * 0.414 + 0.3).fract() - 0.5) * 2.0).collect();
            for act in [0, 1, 2] {
                let mut run = |gemm2: &str| {
                    unsafe { std::env::set_var("STRATA_VK_GEMM2", gemm2) };
                    let y = up(g, &y0);
                    g.gemm_dense(&w, n, x.addr(), cols, y.addr(), rows, act).unwrap();
                    down::<f32>(g, &y)
                };
                let (old, new) = (run("0"), run("1"));
                assert!(old.iter().any(|v| v.abs() > 1e-6), "{name} {rows}x{cols} n {n}: empty result");
                let diff = old.iter().zip(&new).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                eprintln!("{name} {rows}x{cols} n {n} act {act}: {diff} of {} outputs differ", old.len());
                assert_eq!(diff, 0, "{name} {rows}x{cols} n {n} act {act}: gemm_f_dp2 differs from gemm_f_dp");
            }
        }
    }
    unsafe {
        std::env::remove_var("STRATA_VK_GEMM2");
        std::env::remove_var("STRATA_VK_NO_COOP");
        std::env::remove_var("STRATA_VK_DP4");
    }
}

/// Prefill GEMM speed (`--ignored`): TFLOP/s of the f16 SIMT GEMM that STRATA_VK_GEMM2 selects, on Qwen4-35B-A3B's
/// dense shapes (2048 wide) at 4096 positions, for the weight types of the fixtures.
#[test]
#[ignore]
fn vulkan_gemm_f_speed() {
    let _lock = common::gpu_lock();
    unsafe { std::env::set_var("STRATA_VK_NO_COOP", "1") };
    let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return };
    let g: &dyn Backend = &vk;
    let n = 4096;
    for (name, ty) in [("Q8_0", GgmlType::Q8_0), ("Q4_K", GgmlType::Q4K), ("IQ4_XS", GgmlType::IQ4XS), ("IQ3_XXS", GgmlType::IQ3XXS)] {
        let raw = std::fs::read(format!("tests/fixtures/{name}.raw")).unwrap();
        let sbb = ty.row_bytes(256);
        let nsb = raw.len() / sbb;
        for (rows, cols) in [(2048usize, 2048usize), (512, 2048), (8192, 2048)] {
            let mut data = Vec::with_capacity(rows * cols / 256 * sbb);
            for r in 0..rows { for b in 0..cols / 256 { let s = (r * 7 + b * 3) % nsb; data.extend_from_slice(&raw[s * sbb..(s + 1) * sbb]); } }
            let w = g.upload(&Tensor { ty, cols, rows, data: &data, scale: 1.0 }).unwrap();
            let x = up(g, &(0..n * cols).map(|i| ((i as f32 * 0.6180339).fract() - 0.5) * 2.0).collect::<Vec<_>>());
            let y = g.zeros::<f32>(n * rows).unwrap();
            let run = || g.gemm_dense(&w, n, x.addr(), cols, y.addr(), rows, 0).unwrap();
            for _ in 0..3 { run(); }
            g.sync().unwrap();
            let it = 20;
            let t0 = std::time::Instant::now();
            for _ in 0..it { run(); }
            g.sync().unwrap();
            let s = t0.elapsed().as_secs_f64() / it as f64;
            eprintln!("gemm_f_speed {name} {rows}x{cols} n {n}: {:8.1} us, {:5.2} TFLOP/s", s * 1e6, 2.0 * (rows * cols * n) as f64 / s / 1e12);
        }
    }
    unsafe { std::env::remove_var("STRATA_VK_NO_COOP") };
}
