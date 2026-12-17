//! Decode GEMV speed (`--ignored`): GB/s of the Apple f32-x Q8_0 GEMV on Qwen4-35B-A3B's dense decode shapes, one
//! token. STRATA_VK_SPV_DIR / STRATA_VK_MSL_DIR / STRATA_VK_G_KS / STRATA_VK_GEMV_MMA select variants.
mod common;
use common::up;
use rusting_strata::backend::Backend;
use rusting_strata::quant::GgmlType;
use rusting_strata::vulkan::Vk;
use rusting_strata::weights::Tensor;

#[test]
#[ignore]
fn vulkan_gemv_q8_speed() {
    let _lock = common::gpu_lock();
    let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return };
    let g: &dyn Backend = &vk;
    let ty = GgmlType::Q8_0;
    let raw = std::fs::read("tests/fixtures/Q8_0.raw").unwrap();
    let sbb = ty.row_bytes(256);
    let nsb = raw.len() / sbb;
    for (rows, cols) in [(12288usize, 2048usize), (8704, 2048), (2048, 4096), (1024, 2048), (2048, 512), (8192, 256), (260, 8192)] {
        let mut data = Vec::with_capacity(rows * cols / 256 * sbb);
        for r in 0..rows { for b in 0..cols / 256 { let s = (r * 7 + b * 3) % nsb; data.extend_from_slice(&raw[s * sbb..(s + 1) * sbb]); } }
        // Copies past the system-level cache (256 MB in all), cycled, so the weights stream from DRAM as in a decode.
        let nw = (256 << 20) / data.len() + 1;
        let ws: Vec<_> = (0..nw).map(|_| g.upload(&Tensor { ty, cols, rows, data: &data, scale: 1.0 }).unwrap()).collect();
        let x = up(g, &(0..cols).map(|i| ((i as f32 * 0.6180339).fract() - 0.5) * 2.0).collect::<Vec<_>>());
        let y = g.zeros::<f32>(rows).unwrap();
        let run = |i: usize| g.gemvq(&ws[i % nw], x.addr(), cols, 0, y.addr(), rows, 1).unwrap();
        for i in 0..10 { run(i); }
        g.sync().unwrap();
        let it = 400;
        let t0 = std::time::Instant::now();
        for i in 0..it { run(i); }
        g.sync().unwrap();
        let s = t0.elapsed().as_secs_f64() / it as f64;
        eprintln!("gemv_speed Q8_0 {rows}x{cols}: {:7.1} us, {:6.1} GB/s", s * 1e6, data.len() as f64 / s / 1e9);
    }
}

/// gemv_q8m (STRATA_VK_GEMV_MSL=1) against gemv_g: the same products summed in another order (rel L2 below 1e-5), for
/// 1 to 4 inputs, single matrices and pairs (gemvq2, with the hc silu epilogue), and every work shape's row counts.
#[test]
fn vulkan_gemv_q8m_matches_gemv_g() {
    if !cfg!(target_os = "macos") { eprintln!("SKIP: not macOS"); return; }
    let _lock = common::gpu_lock();
    let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return };
    let g: &dyn Backend = &vk;
    let ty = GgmlType::Q8_0;
    let raw = std::fs::read("tests/fixtures/Q8_0.raw").unwrap();
    let sbb = ty.row_bytes(256);
    let nsb = raw.len() / sbb;
    let mk = |rows: usize, cols: usize, salt: usize| {
        let mut data = Vec::with_capacity(rows * cols / 256 * sbb);
        for r in 0..rows { for b in 0..cols / 256 { let s = (r * 7 + b * 3 + salt) % nsb; data.extend_from_slice(&raw[s * sbb..(s + 1) * sbb]); } }
        g.upload(&Tensor { ty, cols, rows, data: &data, scale: 0.75 }).unwrap()
    };
    let rel = |a: &[f32], b: &[f32]| {
        let (mut n, mut d) = (0f64, 0f64);
        for (x, y) in a.iter().zip(b) { n += ((x - y) as f64).powi(2); d += (*x as f64).powi(2); }
        (n / d.max(1e-30)).sqrt()
    };
    for (rows, rows2, cols) in [(37usize, 0usize, 256usize), (2048, 0, 512), (333, 0, 2048), (260, 0, 8192), (513, 77, 2048), (4, 3, 4096)] {
        let a = mk(rows, cols, 0);
        let b = if rows2 > 0 { Some(mk(rows2, cols, 5)) } else { None };
        for nt in 1..=4usize {
            let x = up(g, &(0..nt * cols).map(|i| ((i as f32 * 0.6180339).fract() - 0.5) * 2.0).collect::<Vec<_>>());
            for silu in [false, true] {
                if silu && b.is_none() { continue; }
                let run = |msl: &str| {
                    unsafe { std::env::set_var("STRATA_VK_GEMV_MSL", msl) };
                    let ya = g.zeros::<f32>(nt * rows).unwrap();
                    let yb = g.zeros::<f32>(nt * rows2.max(1)).unwrap();
                    match &b {
                        None => g.gemvq(&a, x.addr(), cols, 0, ya.addr(), rows, nt).unwrap(),
                        Some(b) if silu => assert!(g.gemvq2_silu_n(&a, b, x.addr(), cols, ya.addr(), yb.addr(), nt, 0.5).unwrap()),
                        Some(b) => g.gemvq2(&a, b, x.addr(), cols, 0, ya.addr(), yb.addr(), nt).unwrap(),
                    }
                    let mut v = common::down::<f32>(g, &ya);
                    if b.is_some() { v.extend(common::down::<f32>(g, &yb)); }
                    v
                };
                let (old, new) = (run("0"), run("1"));
                let r = rel(&old, &new);
                eprintln!("q8m {rows}+{rows2}x{cols} nt {nt} silu {silu}: rel L2 {r:.2e}");
                assert!(old.iter().any(|v| v.abs() > 1e-6) && r < 1e-5, "{rows}+{rows2}x{cols} nt {nt} silu {silu}: rel L2 {r:.2e}");
            }
        }
    }
    unsafe { std::env::remove_var("STRATA_VK_GEMV_MSL") };
}
