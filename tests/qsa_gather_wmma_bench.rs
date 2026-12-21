//! Sizing bench for the matrix-core QSA gather: `attn_prefill_gather` (scalar) vs `attn_prefill_gather_wmma`
//! (STRATA_QSA_GATHER_WMMA=1, gfx12) at the production shape of Qwen4-35B-A3B prefill, not a correctness test (that
//! is `qsa_gather_wmma_q8.rs` and the unit tests in src/hip/mod.rs). One process, two devices: the WMMA switch is
//! read at `Gpu::new`, so the two kernels live in two Gpu instances over the same card, and the same buffers are
//! timed on each.
//!
//! Shape (from the GGUF and the 63k PF_PROF/kprof runs): nh 16 on nkv 2 (group 8), hd 256, gated (qwen4exp
//! q_gate), chunk t 4096, QSA top_k 2048 cells + QSA_POOL 4 -> sst 2053, cache q8 (k mode 1, v mode 1: the only
//! K/V pair the WMMA kernel takes; the dev config's v q4 blocks it). Each row selects 2048 cells spread over the
//! sequence, as qsa_select does at depth. step0 61440 is a chunk of the 64k prompt (the kprof average was
//! 30.16 ms/call at grid g4096x2); 16384 is a mid-depth chunk.
mod common;
use rusting_strata::backend::Backend;
use rusting_strata::hip::Gpu;

const REPS: usize = 15;
const WARM: usize = 3;

#[test]
fn qsa_gather_wmma_bench() {
    let _gpu = common::gpu_lock();
    unsafe {
        std::env::set_var("STRATA_KV", "q8");
        std::env::set_var("STRATA_KV_Q8", "1");
    }
    let open = |wmma: bool| -> Option<Gpu> {
        unsafe {
            if wmma { std::env::set_var("STRATA_QSA_GATHER_WMMA", "1") } else { std::env::remove_var("STRATA_QSA_GATHER_WMMA") }
        }
        match Gpu::new(0) {
            Ok(g) => Some(g),
            Err(e) if e.chain().any(|c| c.to_string() == "HIP init") => { eprintln!("SKIP: no HIP device: {e:#}"); None }
            Err(e) => panic!("{e:#}"),
        }
    };
    let Some(gw) = open(true) else { unsafe { std::env::remove_var("STRATA_KV"); std::env::remove_var("STRATA_KV_Q8"); } return };
    let gs = open(false).unwrap();
    unsafe { std::env::remove_var("STRATA_QSA_GATHER_WMMA"); }
    assert_eq!((gw.kv_k_mode, gw.kv_v_mode), (1, 1), "the bench lays out a q8 cache");

    let (nh, nkv, hd, t) = (16usize, 2usize, 256usize, 4096usize);
    let scale = 1.0 / (hd as f32).sqrt();
    let row_w = hd * 17 / 32;
    let gsb: &dyn Backend = &gs;
    let gwb: &dyn Backend = &gw;
    let mut st = 7u32;
    let mut rnd = || { st = st.wrapping_mul(1664525).wrapping_add(1013904223); (st >> 9) as f32 / 8388608.0 - 0.5 };

    for step0 in [61440usize, 16384] {
        let sst = 1 + 2048 + 4; // production: 1 + idx_top_k + QSA_POOL
        let q: Vec<f32> = (0..t * nh * hd).map(|_| rnd()).collect();
        let qg: Vec<f32> = (0..t * nh * 2 * hd).map(|_| 4.0 * rnd()).collect();
        let rows = (step0 + t) * nkv;
        let mut kc = vec![0u16; rows * row_w];
        let mut vc = vec![0u16; rows * row_w];
        for dst in [&mut kc, &mut vc] {
            for r in 0..rows {
                for b in 0..hd / 32 {
                    dst[r * row_w + hd / 2 + b] = half::f16::from_f32((rnd().abs() + 0.05) * 0.01).to_bits();
                    for i in 0..16 {
                        let (lo, hi) = ((rnd() * 25.0) as i8 as u8, (rnd() * 25.0) as i8 as u8);
                        dst[r * row_w + b * 16 + i] = lo as u16 | (hi as u16) << 8;
                    }
                }
            }
        }
        // 512 blocks of 4 cells spread over the sequence, ascending: what qsa_select hands the gather at depth.
        let mut sel = vec![0i32; t * sst];
        for r in 0..t {
            let blocks = ((step0 + r) / 4).max(512);
            sel[r * sst] = 2048;
            for i in 0..512 {
                let b = (i * blocks / 512) as i32;
                sel[r * sst + 1 + i * 4..r * sst + 1 + i * 4 + 4].copy_from_slice(&[4 * b, 4 * b + 1, 4 * b + 2, 4 * b + 3]);
            }
        }
        let (gq, gk, gv) = (gsb.alloc(4 * q.len()).unwrap(), gsb.alloc(2 * kc.len()).unwrap(), gsb.alloc(2 * vc.len()).unwrap());
        let (go, gsel, gst, gg) = (gsb.alloc(4 * q.len()).unwrap(), gsb.alloc(4 * sel.len()).unwrap(), gsb.alloc(4).unwrap(), gsb.alloc(4 * qg.len()).unwrap());
        gsb.put(&q, &gq, 0).unwrap();
        gsb.put(&kc, &gk, 0).unwrap();
        gsb.put(&vc, &gv, 0).unwrap();
        gsb.put(&sel, &gsel, 0).unwrap();
        gsb.put(&[step0 as i32], &gst, 0).unwrap();
        gsb.put(&qg, &gg, 0).unwrap();
        let run_once = |g: &dyn Backend| {
            g.attn_prefill_gather(gq.addr(), gk.addr(), gv.addr(), gg.addr(), go.addr(), gst.addr(), t, nh, nkv, hd, scale, gsel.addr(), sst).unwrap();
            g.sync().unwrap();
        };
        // Sanity: the same buffers through both kernels must agree to f16 rounding (~6e-6 per the unit tests), not
        // skip work at this shape (a skipped tile would differ by 1e-3 and up).
        run_once(gsb);
        let o_s: Vec<f32> = gsb.get(&go, 0, q.len()).unwrap();
        run_once(gwb);
        let o_w: Vec<f32> = gwb.get(&go, 0, q.len()).unwrap();
        let diff = o_s.iter().zip(&o_w).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(diff < 1e-4, "step {step0}: scalar and wmma outputs differ by {diff:e}");
        eprintln!("BENCH step {step0}: scalar-vs-wmma max |diff| {diff:e}");
        let time = |g: &dyn Backend, warm: usize| -> f64 {
            for _ in 0..warm { run_once(g); }
            let t0 = std::time::Instant::now();
            for _ in 0..REPS { run_once(g); }
            t0.elapsed().as_secs_f64() * 1e3 / REPS as f64
        };
        let (ms, mw) = (time(gsb, WARM), time(gwb, WARM));
        eprintln!("BENCH step {step0} t {t} cells 2048: scalar {ms:.2} ms, wmma {mw:.2} ms, speedup {:.3}x", ms / mw);
    }
    unsafe {
        std::env::remove_var("STRATA_KV");
        std::env::remove_var("STRATA_KV_Q8");
    }
}