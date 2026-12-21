//! hc_read_fused (STRATA_VK_HC_MSL=1: hc_down + hc_upmix) against the four kernels it replaces (rms_norm_streams,
//! gemvq2_silu_n, the up GEMV, hc_mix_q) and against a CPU f64 reference from the dequantized weights, for qwen4exp's
//! shapes (hc 4, n 2048, rank 256) and 1 to 4 tokens. Skips off macOS / without Vulkan.
mod common;
use common::{down, up};
use rusting_strata::backend::Backend;
use rusting_strata::quant::{dequant_row, GgmlType};
use rusting_strata::vulkan::Vk;
use rusting_strata::weights::Tensor;

fn rel(a: &[f32], b: &[f32]) -> f64 {
    let (mut n, mut d) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) { n += ((x - y) as f64).powi(2); d += (*x as f64).powi(2); }
    (n / d.max(1e-30)).sqrt()
}

#[test]
fn vulkan_hc_read_fused_matches() {
    if !cfg!(target_os = "macos") { eprintln!("SKIP: not macOS"); return; }
    let _lock = common::gpu_lock();
    let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return };
    let g: &dyn Backend = &vk;
    let (hc, n, rank, eps) = (4usize, 2048usize, 256usize, 1e-6f32);
    let d = hc * n;
    let raw = std::fs::read("tests/fixtures/Q8_0.raw").unwrap();
    let sbb = GgmlType::Q8_0.row_bytes(256);
    let nsb = raw.len() / sbb;
    let mkq = |rows: usize, cols: usize, salt: usize, scale: f32| {
        let mut data = Vec::with_capacity(rows * cols / 256 * sbb);
        for r in 0..rows { for b in 0..cols / 256 { let s = (r * 7 + b * 3 + salt) % nsb; data.extend_from_slice(&raw[s * sbb..(s + 1) * sbb]); } }
        let mut f = vec![0f32; rows * cols];
        for r in 0..rows { dequant_row(GgmlType::Q8_0, &data[r * cols / 256 * sbb..(r + 1) * cols / 256 * sbb], &mut f[r * cols..(r + 1) * cols]); }
        (g.upload(&Tensor { ty: GgmlType::Q8_0, cols, rows, data: &data, scale }).unwrap(), f, scale)
    };
    let (wd, fd, sd) = mkq(rank, d, 0, 0.7);
    let (wi, fi, si) = mkq(hc, d, 3, 1.3);
    let (wu, fu, su) = mkq(d, rank, 5, 0.9);
    let gam: Vec<f32> = (0..d).map(|i| 0.5 + ((i as f32 * 0.37).fract())).collect();
    let gb: Vec<u8> = gam.iter().flat_map(|v| v.to_le_bytes()).collect();
    let wn = g.upload(&Tensor { ty: GgmlType::F32, cols: d, rows: 1, data: &gb, scale: 1.0 }).unwrap();
    let cnt = g.zeros::<u32>(64).unwrap();
    for (nt, pre) in [(1usize, false), (2, false), (4, false), (1, true), (2, true), (3, true), (4, true)] {
        let rv: Vec<f32> = (0..nt * d).map(|i| ((i as f32 * 0.6180339 + 0.2).fract() - 0.5) * 4.0).collect();
        let ov: Vec<f32> = (0..nt * n).map(|i| ((i as f32 * 0.31 + 0.7).fract() - 0.5) * 2.0).collect();
        let iv: Vec<f32> = (0..nt * hc).map(|i| (i as f32 * 0.9).sin()).collect();
        let run = |fused: bool| {
            let (r, outb, injb) = (up(g, &rv), up(g, &ov), up(g, &iv));
            let (xn, lo, inj, hg, h) = (g.zeros::<f32>(nt * d).unwrap(), g.zeros::<f32>(nt * rank).unwrap(), injb,
                                        g.zeros::<f32>(nt * d).unwrap(), g.zeros::<f32>(nt * n).unwrap());
            let pr = if pre { Some((outb.addr(), true)) } else { None };
            let hq = g.zeros::<u8>(nt * n + nt * n / 32 * 4).unwrap();
            unsafe { std::env::set_var("STRATA_VK_HC_MSL", if fused { "1" } else { "0" }) };
            let done = g.hc_read_fused(r.addr(), pr, &wn, &wd, &wi, &wu, xn.addr(), lo.addr(), inj.addr(), hg.addr(), h.addr(), hq.addr(), cnt.addr(), n, hc, nt, eps).unwrap();
            assert_eq!(done, fused);
            if !fused {
                match pr {
                    Some((o, c)) => g.hc_write_norm(r.addr(), o, inj.addr(), wn.ptr, xn.addr(), n, hc, nt, c, eps, cnt.addr(), 0).unwrap(),
                    None => g.rms_norm_streams(r.addr(), wn.ptr, xn.addr(), n, hc, nt, eps, 0).unwrap(),
                }
                assert!(g.gemvq2_silu(&wd, &wi, xn.addr(), 0, lo.addr(), inj.addr(), 1.0 / hc as f32, nt).unwrap());
                g.gemvq(&wu, lo.addr(), rank, 0, hg.addr(), d, nt).unwrap();
                g.hc_mix_q(xn.addr(), hg.addr(), h.addr(), n, hc, nt, hq.addr()).unwrap();
            }
            (down::<f32>(g, &xn), down::<f32>(g, &lo), down::<f32>(g, &inj), down::<f32>(g, &h), down::<u8>(g, &hq), down::<f32>(g, &r), down::<f32>(g, &outb))
        };
        let (a, b) = (run(false), run(true));
        // CPU f64 reference of h.
        let mut href = vec![0f32; nt * n];
        for t in 0..nt {
            let mut x = rv[t * d..(t + 1) * d].to_vec();
            if pre { for s in 0..hc { let f = 2.0 / (1.0 + (-(iv[t * hc + s] as f64) / hc as f64).exp()); for i in 0..n { x[s * n + i] = (x[s * n + i] as f64 + ov[t * n + i] as f64 * f) as f32; } } }
            let mut xn = vec![0f64; d];
            for s in 0..hc {
                let ss: f64 = x[s * n..(s + 1) * n].iter().map(|&v| (v as f64).powi(2)).sum();
                let sc = 1.0 / (ss / n as f64 + eps as f64).sqrt();
                for i in 0..n { xn[s * n + i] = x[s * n + i] as f64 * sc * gam[s * n + i] as f64; }
            }
            let lo: Vec<f64> = (0..rank).map(|k| { let v: f64 = (0..d).map(|j| fd[k * d + j] as f64 * xn[j]).sum::<f64>() * sd as f64 / hc as f64; v / (1.0 + (-v).exp()) }).collect();
            for i in 0..n {
                let mut v = 0f64;
                for s in 0..hc {
                    let row = s * n + i;
                    let gg: f64 = (0..rank).map(|k| fu[row * rank + k] as f64 * lo[k]).sum::<f64>() * su as f64;
                    v += xn[row] / (1.0 + (-gg).exp()) / hc as f64;
                }
                href[t * n + i] = v as f32;
            }
            let _ = (&fi, si);
        }
        let qdiff = a.4.iter().zip(&b.4).filter(|(x, y)| x != y).count();
        eprintln!("nt {nt} pre {pre}: stack {:.1e} out {:.1e}", rel(&a.5, &b.5), rel(&a.6, &b.6));
        assert!(rel(&a.5, &b.5) < 1e-6 && a.6 == b.6, "nt {nt} pre {pre}: the pending write differs");
        let cz = down::<u32>(g, &cnt);
        assert!(cz.iter().all(|&v| v == 0), "tickets not left zero");
        eprintln!("nt {nt}: xn {:.1e} lo {:.1e} inj {:.1e} h {:.1e} (vs CPU: old {:.1e} new {:.1e}), hq bytes differing {qdiff}/{}",
                  rel(&a.0, &b.0), rel(&a.1, &b.1), rel(&a.2, &b.2), rel(&a.3, &b.3), rel(&href, &a.3), rel(&href, &b.3), a.4.len());
        assert!(rel(&a.0, &b.0) < 1e-5 && rel(&a.1, &b.1) < 1e-5 && rel(&a.2, &b.2) < 1e-5 && rel(&a.3, &b.3) < 1e-5, "nt {nt}: fused differs");
        assert!(rel(&href, &b.3) < 1e-4, "nt {nt}: fused differs from the CPU");
        // hq: the int8 codes times their scales give h back to within half a step, for both paths.
        let deq = |q: &[u8]| -> Vec<f32> { (0..nt * n).map(|e| (q[e] as i8) as f32 * f32::from_le_bytes(q[nt * n + 4 * (e / 32)..nt * n + 4 * (e / 32) + 4].try_into().unwrap())).collect() };
        let (qa, qb) = (deq(&a.4), deq(&b.4));
        eprintln!("  hq dequantized vs h: old {:.1e} new {:.1e}", rel(&a.3, &qa), rel(&b.3, &qb));
        assert!(rel(&b.3, &qb) < 1e-2 && rel(&b.3, &qb) < 2.0 * rel(&a.3, &qa) + 1e-4, "nt {nt}: hq does not quantize h");
    }
    unsafe { std::env::remove_var("STRATA_VK_HC_MSL") };
}

/// Speed (`--ignored`): one token's hyper-connection read with a pending write, fused (STRATA_VK_HC_MSL=1) and not,
/// cycling 48 copies of the weights so they stream from DRAM as in a decode.
#[test]
#[ignore]
fn vulkan_hc_read_speed() {
    let _lock = common::gpu_lock();
    let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return };
    let g: &dyn Backend = &vk;
    let (hc, n, rank, eps) = (4usize, 2048usize, 256usize, 1e-6f32);
    let d = hc * n;
    let raw = std::fs::read("tests/fixtures/Q8_0.raw").unwrap();
    let sbb = GgmlType::Q8_0.row_bytes(256);
    let nsb = raw.len() / sbb;
    let mkq = |rows: usize, cols: usize, salt: usize| {
        let mut data = Vec::with_capacity(rows * cols / 256 * sbb);
        for r in 0..rows { for b in 0..cols / 256 { let s = (r * 7 + b * 3 + salt) % nsb; data.extend_from_slice(&raw[s * sbb..(s + 1) * sbb]); } }
        g.upload(&Tensor { ty: GgmlType::Q8_0, cols, rows, data: &data, scale: 1.0 }).unwrap()
    };
    let nw = 48;
    let ws: Vec<_> = (0..nw).map(|i| (mkq(rank, d, i), mkq(hc, d, i + 1), mkq(d, rank, i + 2))).collect();
    let gb: Vec<u8> = (0..d).flat_map(|i| (0.5 + (i as f32 * 0.37).fract()).to_le_bytes()).collect();
    let wn = g.upload(&Tensor { ty: GgmlType::F32, cols: d, rows: 1, data: &gb, scale: 1.0 }).unwrap();
    let r = up(g, &(0..d).map(|i| ((i as f32 * 0.618).fract() - 0.5) * 0.01).collect::<Vec<_>>());
    let o = g.zeros::<f32>(n).unwrap();
    let (xn, lo, inj, hg, h) = (g.zeros::<f32>(d).unwrap(), g.zeros::<f32>(rank).unwrap(), g.zeros::<f32>(hc).unwrap(), g.zeros::<f32>(d).unwrap(), g.zeros::<f32>(n).unwrap());
    let hq = g.zeros::<u8>(n + n / 8).unwrap();
    let cnt = g.zeros::<u32>(64).unwrap();
    for fused in [false, true, false, true] {
        unsafe { std::env::set_var("STRATA_VK_HC_MSL", if fused { "1" } else { "0" }) };
        let run = |i: usize| {
            let (wd, wi, wu) = &ws[i % nw];
            let pr = Some((o.addr(), true));
            if !g.hc_read_fused(r.addr(), pr, &wn, wd, wi, wu, xn.addr(), lo.addr(), inj.addr(), hg.addr(), h.addr(), hq.addr(), cnt.addr(), n, hc, 1, eps).unwrap() {
                g.hc_write_norm(r.addr(), o.addr(), inj.addr(), wn.ptr, xn.addr(), n, hc, 1, true, eps, cnt.addr(), 0).unwrap();
                assert!(g.gemvq2_silu(wd, wi, xn.addr(), 0, lo.addr(), inj.addr(), 0.25, 1).unwrap());
                g.gemvq(wu, lo.addr(), rank, 0, hg.addr(), d, 1).unwrap();
                g.hc_mix_q(xn.addr(), hg.addr(), h.addr(), n, hc, 1, hq.addr()).unwrap();
            }
        };
        for i in 0..20 { run(i); }
        g.sync().unwrap();
        let it = 400;
        let t0 = std::time::Instant::now();
        for i in 0..it { run(i); }
        g.sync().unwrap();
        eprintln!("hc_read_speed fused {fused}: {:.1} us a read", t0.elapsed().as_secs_f64() / it as f64 * 1e6);
    }
    unsafe { std::env::remove_var("STRATA_VK_HC_MSL") };
}
