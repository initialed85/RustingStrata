//! moe_gemv_g (Apple GPUs, STRATA_VK_MOE_G=1) against the CPU with f32 x, one and two tokens, the expert types of the
//! default model (IQ3_S / IQ4_XS gate and up, Q4_K down). Skips without an Apple GPU, like every moe_g path.
mod common;
use common::{down, up};
use rusting_strata::{gguf::Gguf, quant::GgmlType, weights::Weights};

fn xs(n: usize, seed: f32) -> Vec<f32> {
    (0..n).map(|i| ((i as f32 * 0.7548777 + seed).fract() - 0.5) * 2.0).collect()
}

fn rel_l2(a: &[f32], b: &[f32]) -> f32 {
    let num: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
    let den: f32 = b.iter().map(|y| y * y).sum();
    (num / den.max(1e-30)).sqrt()
}

#[test]
fn moe_gemv_g_matches_cpu() {
    let Some(p) = common::model_path() else { return };
    // SAFETY: set before any backend reads it (moe_g reads it once).
    unsafe { std::env::set_var("STRATA_VK_MOE_G", "1") }
    let g = Gguf::open(&p).unwrap();
    let w = Weights::new(&g).unwrap();
    for (bk, gpu) in common::backends() {
        if bk != "vulkan" { continue }
        let gpu = &*gpu;
        let mut seen = std::collections::BTreeSet::new();
        for il in 0..48 {
            for m in ["ffn_gate_exps", "ffn_down_exps"] {
                let name = format!("blk.{il}.{m}.weight");
                let Some(info) = g.tensors.get(&name) else { continue };
                let Ok(ty) = GgmlType::from_u32(info.ty) else { continue };
                if !matches!(ty, GgmlType::IQ3S | GgmlType::IQ4XS | GgmlType::Q4K) || !seen.insert((m, ty.name())) { continue }
                let t = w.get(&name).unwrap();
                let n_expert = info.dims[2] as usize;
                let rows = t.rows / n_expert;
                let dt = gpu.upload(&t).unwrap();
                let stride = dt.bytes() / n_expert;
                // (ids, tokens, slots a token): one token with a skipped slot; two tokens sharing experts 3 and 9.
                // Down: moe_gemv takes k / xg slots as the tokens, so 4 slots (4 rows of x), two of one expert.
                let cases: [(&[i32], usize); 2] = [(&[3, -1, n_expert as i32 - 1, 17], 1), (&[3, 9, 40, 77, 3, 120, 9, 200], 2)];
                let down_cases: [(&[i32], usize); 2] = [(&[3, -1, n_expert as i32 - 1, 17], 1), (&[3, 9, 3, 77], 4)];
                for (ids, ntok) in if m == "ffn_down_exps" { down_cases } else { cases } {
                    let k = ids.len();
                    let down_like = m == "ffn_down_exps";
                    // gate/up: k / ntok slots read one token row; down: a row of x a slot.
                    let (nx, xg) = if down_like { (k, 1) } else { (ntok, k / ntok) };
                    let x: Vec<f32> = (0..nx).flat_map(|i| xs(t.cols, i as f32 * 0.37)).collect();
                    let (di, dx) = (up(gpu, ids), up(gpu, &x));
                    let dy = gpu.zeros::<f32>(k * rows).unwrap();
                    gpu.moe_gemv(ty, rows, t.cols, dt.ptr, stride, di.addr(), k, dx.addr(), t.cols, xg, dy.addr(), None, 0).unwrap();
                    let got = down::<f32>(gpu, &dy);
                    for (j, &e) in ids.iter().enumerate() {
                        let gj = &got[j * rows..(j + 1) * rows];
                        if e < 0 { assert!(gj.iter().all(|&v| v == 0.0), "skipped slot written"); continue }
                        let xr = &x[(j / xg) * t.cols..(j / xg + 1) * t.cols];
                        let mut want = vec![0f32; rows];
                        t.expert(e as usize, n_expert).matvec(xr, &mut want);
                        let err = rel_l2(gj, &want);
                        eprintln!("{name} {} {rows}x{} slot {j} expert {e} token {}: rel err {err:.2e}", ty.name(), t.cols, j / xg);
                        assert!(err <= 2e-6, "{name} slot {j}: rel err {err}");
                    }
                }
            }
        }
        assert!(seen.len() >= 3, "types seen: {seen:?}");
    }
}
