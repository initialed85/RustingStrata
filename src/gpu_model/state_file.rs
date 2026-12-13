//! The header of a prompt-state file (`--prompt-cache`, `/slots/{id}?action=save`, `/v1/state/{id}`), and the check
//! that decides whether a file's states may go into this model's buffers.
//!
//! Format 2 (`STRATAPC`, u32 2, u32 n, n bytes of header JSON, then the entries as format 1 wrote them, each part's
//! buffers in the order the header lists). The header names everything a state's bytes depend on: the KV cache types
//! (q4 and turbo4 rows are the same size, so sizes alone cannot tell them apart), the build that wrote it, the model
//! weights, and each part's buffers by role with their sizes (whole bytes for a slot buffer, bytes per token for a KV
//! buffer, so the header does not depend on `--ctx`). The backend is not in it: a state written on HIP loads on
//! Vulkan, and the other way round.
//!
//! Refused, with an error that says why: format 1 (it named neither the KV types nor the build, and builds that
//! wrote different layouts all called it version 1), another format, other KV types, other weights, another build
//! (unless `STRATA_STATE_ANY_BUILD=1`), another part count, and a buffer of the model's own layers that is missing,
//! extra, or another size. A draft head's buffers (`mtp.*`, `dflash.*`) are the one exception: a state written without
//! the head goes into a model that has one with the head's rows zeroed (its drafts start cold for that prefix and are
//! verified as always), and one written with the head goes into a model without one with them dropped.

use anyhow::{bail, ensure};
use serde::{Deserialize, Serialize};

/// The format `write_states` writes.
pub const FORMAT: u32 = 2;

/// The build that writes and reads state files: the crate version and the git commit (`build.rs`).
pub fn build_id() -> String { format!("{}+{}", env!("CARGO_PKG_VERSION"), env!("STRATA_GIT_COMMIT")) }

/// The `--k`/`--v` name of a KV mode (`cuda::kv_k_mode`).
pub fn kv_mode_name(m: u32) -> &'static str {
    match m { 0 => "f16", 1 => "q8", 2 => "q4", 3 => "q2", 4 => "turbo4", 5 => "turbo3", 6 => "turbo2", _ => "unknown" }
}

/// One part's buffers (`GpuModel::slot` and `GpuModel::kv_bufs`, in that order), each as (role, size). A slot buffer's
/// size is its length in bytes, a KV buffer's the bytes of one token's row.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PartLayout { pub slot: Vec<(String, usize)>, pub kv: Vec<(String, usize)> }

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Header {
    pub format: u32,
    pub build: String,
    pub kv_k: String,
    pub kv_v: String,
    /// `weights_fingerprint` of the model, as 16 hex digits.
    pub weights: String,
    pub parts: Vec<PartLayout>,
}

/// Where one of this model's buffers comes from: the file's buffer at that index, or zeros (a draft head's buffer the
/// file does not have).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Src { File(usize), Zero }

/// How a file's parts map onto this model's: per part, the source of each slot buffer and each KV buffer, and lines
/// worth logging (the draft head's buffers zeroed or dropped).
#[derive(Debug, Default, PartialEq)]
pub struct Plan { pub parts: Vec<(Vec<Src>, Vec<Src>)>, pub notes: Vec<String> }

/// A buffer of a draft head, which a state may lack or carry without changing what the model computes.
fn optional(role: &str) -> bool { role.starts_with("mtp.") || role.starts_with("dflash.") }

/// Map one list of (role, size) from the file onto this model's, by role.
fn map(what: &str, part: usize, file: &[(String, usize)], here: &[(String, usize)], notes: &mut Vec<String>) -> anyhow::Result<Vec<Src>> {
    let unit = if what == "kv" { " per token" } else { "" };
    let mut out = Vec::with_capacity(here.len());
    for (role, size) in here {
        match file.iter().position(|(r, _)| r == role) {
            Some(i) => {
                ensure!(file[i].1 == *size, "part {part} buffer {role}: {} bytes{unit} in the file, {size} here (a different model shape or KV layout)", file[i].1);
                out.push(Src::File(i));
            }
            None if optional(role) => { notes.push(format!("part {part}: {role} is not in the file, zeroed (the draft head starts cold for this prefix)")); out.push(Src::Zero); }
            None => bail!("part {part} buffer {role} is not in the file (a different model or build)"),
        }
    }
    for (role, _) in file {
        if here.iter().any(|(r, _)| r == role) { continue }
        ensure!(optional(role), "part {part}: the file has a buffer {role} this model does not (a different model or build)");
        notes.push(format!("part {part}: {role} from the file dropped (no draft head here)"));
    }
    Ok(out)
}

impl Header {
    /// Whether states written under `file` go into a model whose header is `self`, and how. `any_build` accepts another
    /// build (`STRATA_STATE_ANY_BUILD=1`); everything else must match regardless.
    pub fn plan(&self, file: &Header, any_build: bool) -> anyhow::Result<Plan> {
        ensure!(file.format == FORMAT, "state file format {}, this build reads format {FORMAT}", file.format);
        ensure!(file.kv_k == self.kv_k && file.kv_v == self.kv_v,
            "KV cache types differ: the file was written with --k {} --v {}, this server runs --k {} --v {}", file.kv_k, file.kv_v, self.kv_k, self.kv_v);
        ensure!(file.weights == self.weights, "model weights differ: the file's fingerprint is {}, this model's {}", file.weights, self.weights);
        ensure!(any_build || file.build == self.build,
            "written by build {}, this is build {} (both ends must run the same commit; STRATA_STATE_ANY_BUILD=1 accepts another build whose layout matches)", file.build, self.build);
        ensure!(file.parts.len() == self.parts.len(), "the file has {} model parts, this model {}", file.parts.len(), self.parts.len());
        let mut plan = Plan::default();
        for (i, (f, h)) in file.parts.iter().zip(&self.parts).enumerate() {
            let slot = map("slot", i, &f.slot, &h.slot, &mut plan.notes)?;
            let kv = map("kv", i, &f.kv, &h.kv, &mut plan.notes)?;
            plan.parts.push((slot, kv));
        }
        Ok(plan)
    }
}

/// The magic, format and header JSON at the start of a state file.
pub fn write_header(w: &mut impl std::io::Write, h: &Header) -> anyhow::Result<()> {
    let j = serde_json::to_vec(h)?;
    w.write_all(b"STRATAPC")?;
    w.write_all(&FORMAT.to_le_bytes())?;
    w.write_all(&(j.len() as u32).to_le_bytes())?;
    w.write_all(&j)?;
    Ok(())
}

/// Read what `write_header` wrote. Format 1 files are refused here with what to do about them.
pub fn read_header(r: &mut impl std::io::Read) -> anyhow::Result<Header> {
    let mut magic = [0u8; 8];
    ensure!(r.read_exact(&mut magic).is_ok() && &magic == b"STRATAPC", "not a prompt state file");
    let mut u4 = [0u8; 4];
    r.read_exact(&mut u4)?;
    let ver = u32::from_le_bytes(u4);
    ensure!(ver != 1, "a format 1 state file: it does not record the KV cache types or the build that wrote it, so it cannot be checked; save the state again with this build");
    ensure!(ver == FORMAT, "state file format {ver}, this build reads format {FORMAT}");
    r.read_exact(&mut u4)?;
    let n = u32::from_le_bytes(u4) as usize;
    ensure!(n <= 16 << 20, "state file header of {n} bytes: corrupt");
    let mut j = vec![0u8; n];
    r.read_exact(&mut j).map_err(|_| anyhow::anyhow!("state file cut off in its header"))?;
    serde_json::from_slice(&j).map_err(|e| anyhow::anyhow!("state file header: {e}"))
}

/// FNV-1a, 64 bits: a hash that is the same on every machine and Rust version (state ids, the weights fingerprint).
#[derive(Clone, Copy)]
pub struct Fnv(pub u64);

impl Default for Fnv { fn default() -> Self { Fnv(0xcbf29ce484222325) } }

impl Fnv {
    pub fn bytes(&mut self, b: &[u8]) { for &x in b { self.0 = (self.0 ^ x as u64).wrapping_mul(0x100000001b3); } }
    pub fn u64(&mut self, x: u64) { self.bytes(&x.to_le_bytes()) }
}

/// A parked state's id: its tokens, hashed. The same tokens give the same id on any machine, so an id names a prefix.
pub fn state_id(ids: &[u32]) -> String {
    let mut h = Fnv::default();
    for &t in ids { h.bytes(&t.to_le_bytes()); }
    format!("{:016x}", h.0)
}

/// A fingerprint of a GGUF's weights: every tensor's name, type, shape and offset, and the first 256 bytes of each
/// tensor's data (a re-upload at the same size, or another quantisation, changes those). Cheap on a loaded model: the
/// bytes it reads are in the page cache.
pub fn weights_fingerprint(g: &crate::gguf::Gguf) -> String {
    let mut h = Fnv::default();
    for (name, t) in &g.tensors {
        h.bytes(name.as_bytes());
        h.u64(t.ty as u64);
        for &d in &t.dims { h.u64(d); }
        h.u64(t.offset);
        h.u64(t.file as u64);
        if let Ok(b) = g.raw_bytes(t, 256) { h.bytes(b); }
    }
    format!("{:016x}", h.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header() -> Header {
        Header {
            format: FORMAT, build: "1.8.2+abc".into(), kv_k: "q8".into(), kv_v: "q4".into(), weights: "00ff".into(),
            parts: vec![PartLayout {
                slot: vec![("delta.conv.0".into(), 64), ("delta.rec.0".into(), 4096), ("ple".into(), 32)],
                kv: vec![("attn.k.3".into(), 272), ("attn.v.3".into(), 144)],
            }],
        }
    }

    fn with_mtp(mut h: Header) -> Header {
        h.parts[0].slot.insert(2, ("mtp.x".into(), 8192));
        h.parts[0].kv.extend([("mtp.k".into(), 272), ("mtp.v".into(), 144)]);
        h
    }

    fn err(here: &Header, file: &Header) -> String { format!("{:#}", here.plan(file, false).unwrap_err()) }

    #[test]
    fn the_same_header_maps_every_buffer_to_itself() {
        let h = header();
        let p = h.plan(&h, false).unwrap();
        assert_eq!(p.parts, vec![(vec![Src::File(0), Src::File(1), Src::File(2)], vec![Src::File(0), Src::File(1)])]);
        assert!(p.notes.is_empty());
    }

    #[test]
    fn refuses_other_kv_types_even_at_the_same_row_size() {
        // q4 and turbo4 rows are both n * 9 / 32 words: only the names tell them apart.
        let mut f = header();
        f.kv_v = "turbo4".into();
        assert!(err(&header(), &f).contains("KV cache types differ"), "{}", err(&header(), &f));
        let mut f = header();
        f.kv_k = "q4".into();
        assert!(err(&header(), &f).contains("--k q4 --v q4"));
    }

    #[test]
    fn refuses_other_weights() {
        let mut f = header();
        f.weights = "1234".into();
        assert!(err(&header(), &f).contains("model weights differ"));
    }

    #[test]
    fn refuses_another_build_unless_asked() {
        let mut f = header();
        f.build = "1.8.2+def".into();
        assert!(err(&header(), &f).contains("written by build 1.8.2+def"));
        assert!(header().plan(&f, true).is_ok(), "STRATA_STATE_ANY_BUILD accepts a matching layout");
        // ... but not a layout that differs.
        f.parts[0].slot[1].1 = 2048;
        assert!(header().plan(&f, true).is_err());
    }

    #[test]
    fn refuses_another_format() {
        let mut f = header();
        f.format = 3;
        assert!(err(&header(), &f).contains("format 3"));
    }

    #[test]
    fn refuses_another_part_count() {
        let mut f = header();
        f.parts.push(PartLayout::default());
        assert!(err(&header(), &f).contains("2 model parts"));
    }

    #[test]
    fn refuses_a_buffer_of_another_size() {
        let mut f = header();
        f.parts[0].kv[0].1 = 136;
        let e = err(&header(), &f);
        assert!(e.contains("attn.k.3") && e.contains("136 bytes per token"), "{e}");
        let mut f = header();
        f.parts[0].slot[1].1 = 2048;
        assert!(err(&header(), &f).contains("delta.rec.0: 2048 bytes in the file"));
    }

    #[test]
    fn refuses_a_missing_or_extra_layer_buffer() {
        let mut f = header();
        f.parts[0].slot.remove(2);
        assert!(err(&header(), &f).contains("ple is not in the file"));
        let mut f = header();
        f.parts[0].kv.push(("attn.k.7".into(), 272));
        assert!(err(&header(), &f).contains("attn.k.7 this model does not"));
    }

    #[test]
    fn draft_head_buffers_are_zeroed_or_dropped() {
        // Written without the head, read with one: the head's buffers come out as zeros.
        let p = with_mtp(header()).plan(&header(), false).unwrap();
        assert_eq!(p.parts[0].0, vec![Src::File(0), Src::File(1), Src::Zero, Src::File(2)]);
        assert_eq!(p.parts[0].1, vec![Src::File(0), Src::File(1), Src::Zero, Src::Zero]);
        assert_eq!(p.notes.len(), 3);
        // Written with the head, read without one: the file's head buffers are skipped.
        let p = header().plan(&with_mtp(header()), false).unwrap();
        assert_eq!(p.parts[0].0, vec![Src::File(0), Src::File(1), Src::File(3)]);
        assert_eq!(p.parts[0].1, vec![Src::File(0), Src::File(1)]);
        assert_eq!(p.notes.len(), 3);
        // A head buffer of another size is still refused.
        let mut f = with_mtp(header());
        f.parts[0].kv[2].1 = 1;
        assert!(with_mtp(header()).plan(&f, false).is_err());
    }

    #[test]
    fn header_round_trips_and_format_1_is_refused() {
        let mut b = vec![];
        write_header(&mut b, &header()).unwrap();
        assert_eq!(read_header(&mut b.as_slice()).unwrap(), header());
        let mut v1 = b"STRATAPC".to_vec();
        v1.extend(1u32.to_le_bytes());
        v1.extend(0u64.to_le_bytes());
        assert!(format!("{:#}", read_header(&mut v1.as_slice()).unwrap_err()).contains("format 1"));
        assert!(read_header(&mut &b"GGUF0000"[..]).is_err());
    }

    #[test]
    fn state_ids_are_stable() {
        // Fixed: the id must be the same on both machines and across Rust versions.
        assert_eq!(state_id(&[]), "cbf29ce484222325");
        assert_ne!(state_id(&[1, 2, 3]), state_id(&[1, 2, 4]));
        assert_eq!(state_id(&[1, 2, 3]), state_id(&[1, 2, 3]));
    }
}
