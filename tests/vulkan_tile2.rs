//! attn_prefill_tile2 (opt-in Apple prefill attention, GK keys per subgroup step) against attn_prefill_tile and against decode
//! attention, on the same quantized caches. Skips without a Vulkan device that takes the tiled path (no cooperative
//! matrices; STRATA_VK_NO_COOP forces that on other devices).
mod common;
use common::{down, up};
use rusting_strata::backend::Backend;
use rusting_strata::cuda::{ATT_GQA_MIN, ATT_SPLITS};
use rusting_strata::vulkan::Vk;

fn xs(n: usize, seed: f32) -> Vec<f32> {
    (0..n).map(|i| ((i as f32 * 0.7548777 + seed).fract() - 0.5) * 2.0).collect()
}
fn rel_l2(a: &[f32], b: &[f32]) -> f32 {
    let num: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
    let den: f32 = b.iter().map(|y| y * y).sum();
    (num / den.max(1e-30)).sqrt()
}

/// (prefill with attn_prefill_tile, prefill with attn_prefill_tile2, decode) outputs for nh, nkv, hd, t queries at pos0.
fn run(vk: &Vk, nh: usize, nkv: usize, hd: usize, t: usize, pos0: usize, qsa: bool) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let n = (pos0 + t) * nkv * hd;
    let k = xs(n, 0.1);
    let v: Vec<f32> = xs(n, 0.3).iter().map(|x| 3.0 * x).collect();
    let q: Vec<f32> = xs(t * nh * hd, 0.7).iter().map(|v| 4.0 * v).collect();
    let qg = xs(t * nh * 2 * hd, 0.5);
    let scale = 1.0 / (hd as f32).sqrt();
    let g: &dyn Backend = vk;
    let (kc, vc) = (g.zeros::<u16>(g.kv_words(n, hd)).unwrap(), g.zeros::<u16>(g.kv_words_v(n, hd)).unwrap());
    let zero = up(g, &[0i32]);
    g.kv_store(up(g, &k).addr(), up(g, &v).addr(), kc.addr(), vc.addr(), nkv * hd, pos0 + t, zero.addr(), hd).unwrap();
    let (dq, dg, step) = (up(g, &q), up(g, &qg), up(g, &[pos0 as i32]));
    // qsa: a QSA block mask (one bit per 4 keys, rows of mw words), about 3 blocks in 8 kept, as Qwen4 prefill passes at depth.
    let mw = (pos0 + t).div_ceil(128);
    let bits: Vec<u32> = (0..t.div_ceil(64) * 64 * mw).map(|i| { let x = (i as u32).wrapping_mul(2654435761).rotate_left(7); x & x.rotate_left(11) | 0x8000_0001 }).collect();
    let dm = up(g, &bits);
    let mut pf = |tile2: &str| {
        unsafe { std::env::set_var("STRATA_VK_TILE2", tile2) };
        let out = g.zeros::<f32>(t * nh * hd).unwrap();
        if qsa { g.attn_prefill_m(dq.addr(), kc.addr(), vc.addr(), dg.addr(), out.addr(), step.addr(), t, nh, nkv, hd, scale, dm.addr(), mw, 0, 0).unwrap() }
        else { g.attn_prefill(dq.addr(), kc.addr(), vc.addr(), dg.addr(), out.addr(), step.addr(), t, nh, nkv, hd, scale).unwrap() }
        down::<f32>(g, &out)
    };
    let (old, new) = (pf("0"), pf("1"));
    unsafe { std::env::remove_var("STRATA_VK_TILE2") };
    let steps: Vec<i32> = (0..t).flat_map(|i| [(pos0 + i) as i32, 0]).collect();
    let (dd, part) = (g.zeros::<f32>(t * nh * hd).unwrap(), g.zeros::<f32>(t * nh * ATT_SPLITS * (hd + 2)).unwrap());
    g.attn_decode_gq(dq.addr(), kc.addr(), vc.addr(), dg.addr(), dd.addr(), part.addr(), up(g, &steps).addr(),
                     nh, nkv, hd, scale, ATT_GQA_MIN, t, 0, 0).unwrap();
    (old, new, down::<f32>(g, &dd))
}

#[test]
fn vulkan_attn_prefill_tile2() {
    let _lock = common::gpu_lock();
    unsafe { std::env::set_var("STRATA_VK_NO_COOP", "1") };
    for (k, v) in [("q8", "q4"), ("q8", "q8"), ("f16", "f16"), ("q4", "q4")] {
        unsafe {
            std::env::set_var("STRATA_KV_K", k);
            std::env::set_var("STRATA_KV_V", v);
            std::env::remove_var("STRATA_KV");
            std::env::remove_var("STRATA_KV_Q8");
        }
        let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return };
        // Qwen4-35B-A3B (16 / 2 heads of 256), a 128-dim GQA shape, part tiles, a query count not a multiple of bq.
        for (nh, nkv, hd, t, pos0) in [(16, 2, 256, 77, 301), (16, 2, 256, 64, 0), (8, 2, 128, 45, 130), (4, 4, 128, 9, 33), (16, 2, 256, 2048, 6000), (16, 2, 256, 300, 40000)] {
            let (old, new, _) = run(&vk, nh, nkv, hd, t, pos0, true);
            let e = rel_l2(&new, &old);
            eprintln!("{k}/{v} nh {nh} nkv {nkv} hd {hd} t {t} pos0 {pos0} QSA mask: tile2 vs tile {e:.2e}");
            assert!(new.iter().all(|x| x.is_finite()) && e < 5e-4, "{k}/{v} {nh}/{nkv}/{hd} t {t} pos0 {pos0} QSA: tile2 off by {e:.2e}");
            let (old, new, dec) = run(&vk, nh, nkv, hd, t, pos0, false);
            let (e_old, e_dec) = (rel_l2(&new, &old), rel_l2(&new, &dec));
            eprintln!("{k}/{v} nh {nh} nkv {nkv} hd {hd} t {t} pos0 {pos0}: tile2 vs tile {e_old:.2e}, vs decode {e_dec:.2e}, tile vs decode {:.2e}", rel_l2(&old, &dec));
            assert!(new.iter().all(|x| x.is_finite()), "tile2 non-finite");
            assert!(e_old < 5e-4 && e_dec < 5e-4, "{k}/{v} {nh}/{nkv}/{hd} t {t} pos0 {pos0}: tile2 off by {e_old:.2e} / {e_dec:.2e}");
        }
    }
    unsafe { std::env::remove_var("STRATA_VK_NO_COOP") };
}
