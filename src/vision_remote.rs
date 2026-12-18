//! The projector-only service and its bounded binary response.
use anyhow::{Context, Result, ensure};
use base64::Engine as _;
use half::f16;
use rusting_strata::{gguf::Gguf, gpu_model::state_file::weights_fingerprint, say, serve, vision};
use std::{
    io::{BufReader, Write},
    net::{TcpListener, TcpStream},
    path::Path,
    time::{Duration, Instant},
};

const MAX_EMBEDDINGS: usize = 128 << 20;
const MAX_IMAGE: usize = 24 << 20;
pub type Grid = (usize, usize);
pub type Embeddings = Vec<Vec<f32>>;

fn budget(name: &str) -> Option<usize> {
    std::env::var(name).ok()?.trim().parse::<usize>().ok().filter(|v| *v > 0)
}

#[derive(serde::Serialize, serde::Deserialize)]
struct EncodeRequest {
    fingerprint: String,
    image: String,
    min_tokens: Option<usize>,
    max_tokens: Option<usize>,
}

pub struct Client {
    url: String,
    pub fingerprint: String,
    key: String,
    agent: ureq::Agent,
}

fn key() -> Result<String> {
    let key = std::env::var("STRATA_VISION_KEY").context("set STRATA_VISION_KEY")?;
    ensure!(!key.is_empty() && !key.contains(char::is_whitespace), "invalid vision API key");
    Ok(key)
}

pub fn configured() -> bool {
    std::env::var_os("STRATA_VISION_REMOTE").is_some()
}

pub fn fingerprint(projector: &Path) -> Result<String> {
    Ok(weights_fingerprint(&Gguf::open(projector)?))
}

impl Client {
    pub fn from_env() -> Result<Self> {
        let url = std::env::var("STRATA_VISION_REMOTE")?.trim_end_matches('/').to_owned();
        ensure!(url.starts_with("http://") || url.starts_with("https://"), "vision remote requires an HTTP(S) URL");
        let fingerprint = std::env::var("STRATA_VISION_FINGERPRINT").context("set STRATA_VISION_FINGERPRINT")?;
        ensure!(!fingerprint.is_empty(), "empty vision projector fingerprint");
        let seconds = std::env::var("STRATA_VISION_TIMEOUT_SECS").ok().map(|v| v.parse::<u64>()).transpose()?.unwrap_or(45);
        ensure!(seconds > 0, "vision timeout must be positive");
        let agent = ureq::Agent::config_builder()
            .timeout_connect(Some(Duration::from_secs(2)))
            .timeout_global(Some(Duration::from_secs(seconds)))
            .max_redirects(0)
            .http_status_as_error(false)
            .build()
            .into();
        Ok(Self { url, fingerprint, key: key()?, agent })
    }

    pub fn encode(&self, bytes: &[u8]) -> Result<(Grid, Embeddings)> {
        ensure!(bytes.len() <= MAX_IMAGE, "image exceeds remote vision size limit");
        let request = EncodeRequest {
            fingerprint: self.fingerprint.clone(),
            image: base64::engine::general_purpose::STANDARD.encode(bytes),
            min_tokens: budget("STRATA_IMAGE_MIN_TOKENS"),
            max_tokens: budget("STRATA_IMAGE_MAX_TOKENS"),
        };
        let mut response = self.agent.post(format!("{}/v1/vision/encode", self.url))
            .header("Authorization", format!("Bearer {}", self.key))
            .header("Content-Type", "application/json")
            .send(serde_json::to_vec(&request)?)
            .map_err(|err| anyhow::anyhow!("vision encoder unavailable: {err}"))?;
        let status = response.status().as_u16();
        ensure!(status != 409, "remote vision projector or preprocessing settings differ");
        ensure!(status == 200, "vision encoder returned HTTP {status}");
        ensure!(response.headers().get("X-Strata-Projector").and_then(|h| h.to_str().ok()) == Some(&self.fingerprint),
            "incorrect remote vision projector fingerprint");
        let body = response.body_mut().with_config().limit((MAX_EMBEDDINGS + 12) as u64).read_to_vec()?;
        unpack(&body)
    }
}

fn unpack(body: &[u8]) -> Result<(Grid, Embeddings)> {
    ensure!(body.len() >= 12, "short vision response");
    let word = |i| u32::from_le_bytes(body[i..i + 4].try_into().unwrap()) as usize;
    let (nx, ny, width) = (word(0), word(4), word(8));
    let row = width.checked_mul(2).context("vision row size overflow")?;
    let size = nx.checked_mul(ny).and_then(|n| n.checked_mul(row)).context("vision response size overflow")?;
    ensure!(size > 0 && size <= MAX_EMBEDDINGS && body.len() == size + 12, "invalid vision response dimensions");
    let embeddings = body[12..].chunks_exact(row).map(|r| r.chunks_exact(2).map(|v|
        f16::from_bits(u16::from_le_bytes([v[0], v[1]])).to_f32()).collect()).collect();
    Ok(((nx, ny), embeddings))
}

fn pack(grid: Grid, embeddings: &Embeddings) -> Result<Vec<u8>> {
    let width = embeddings.first().context("empty vision response")?.len();
    let size = embeddings.len().checked_mul(width).and_then(|n| n.checked_mul(2)).context("vision response size overflow")?;
    ensure!(size > 0 && size <= MAX_EMBEDDINGS && grid.0.checked_mul(grid.1) == Some(embeddings.len()),
        "invalid vision embedding dimensions");
    let mut body = Vec::with_capacity(size + 12);
    for n in [grid.0, grid.1, width] { body.extend(u32::try_from(n)?.to_le_bytes()); }
    for row in embeddings {
        ensure!(row.len() == width, "inconsistent vision embedding widths");
        for value in row { body.extend(f16::from_f32(*value).to_bits().to_le_bytes()); }
    }
    Ok(body)
}

pub fn serve_encoder(projector_path: &Path, listen: &str, vulkan: bool) -> Result<()> {
    ensure!(!configured(), "remote vision clients cannot start a projector");
    let auth = format!("Bearer {}", key()?);
    let fingerprint = fingerprint(projector_path)?;
    let projector = vision::VisionProjector::open(projector_path)?;
    if vulkan { vision::use_gpu(Some("vulkan".into()), 0, 512 << 20); }
    let listener = TcpListener::bind(listen)?;
    say!("vision encoder listening on {listen}, projector {fingerprint}");
    for incoming in listener.incoming() {
        let mut stream = incoming?;
        if let Err(err) = handle(&mut stream, &projector, &fingerprint, &auth) {
            say!("vision encode request failed: {err:#}");
            let _ = reply(&mut stream, "400 Bad Request", "", b"invalid image or encode failed");
        }
    }
    Ok(())
}

fn handle(stream: &mut TcpStream, projector: &vision::VisionProjector, fingerprint: &str, auth: &str) -> Result<()> {
    stream.set_read_timeout(Some(Duration::from_secs(10)))?;
    stream.set_write_timeout(Some(Duration::from_secs(15)))?;
    let q = serve::read_request_limited(&mut BufReader::new(&mut *stream), MAX_IMAGE * 4 / 3 + 4096, &|_| false)?;
    if q.method != "POST" || q.path != "/v1/vision/encode" { return reply(stream, "404 Not Found", "", b""); }
    if q.auth != auth { return reply(stream, "401 Unauthorized", "", b""); }
    if !q.json { return reply(stream, "415 Unsupported Media Type", "", b""); }
    let q: EncodeRequest = serde_json::from_slice(&q.body)?;
    if q.fingerprint != fingerprint || q.min_tokens != budget("STRATA_IMAGE_MIN_TOKENS") || q.max_tokens != budget("STRATA_IMAGE_MAX_TOKENS") {
        return reply(stream, "409 Conflict", "", b"projector or preprocessing settings differ");
    }
    let start = Instant::now();
    let image = base64::engine::general_purpose::STANDARD.decode(q.image)?;
    ensure!(image.len() <= MAX_IMAGE, "image exceeds size limit");
    let image = vision::decode_bytes(&image)?;
    let (embeddings, nx, ny) = vision::encode_image(projector, &image)?;
    let body = pack((nx, ny), &embeddings)?;
    say!("vision: {nx}x{ny} tokens encoded in {:.3} s", start.elapsed().as_secs_f64());
    reply(stream, "200 OK", fingerprint, &body)
}

fn reply(stream: &mut TcpStream, status: &str, fingerprint: &str, body: &[u8]) -> Result<()> {
    write!(stream, "HTTP/1.1 {status}\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nX-Strata-Projector: {fingerprint}\r\nConnection: close\r\n\r\n", body.len())?;
    stream.write_all(body)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binary_embeddings_round_trip_and_reject_truncation() {
        let embeddings = vec![vec![0.5, -1.25], vec![0.125, 2.0]];
        let mut body = pack((2, 1), &embeddings).unwrap();
        assert_eq!(unpack(&body).unwrap(), ((2, 1), embeddings));
        body.pop();
        assert!(unpack(&body).is_err());
    }

    #[test]
    fn client_reports_conflicting_projector() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = Client {
            url: format!("http://{}", listener.local_addr().unwrap()),
            fingerprint: "other-projector".into(),
            key: "test-only".into(),
            agent: ureq::Agent::config_builder().http_status_as_error(false)
                .timeout_global(Some(Duration::from_secs(3))).build().into(),
        };
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            stream.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
            let request = serve::read_request(&mut BufReader::new(&mut stream)).unwrap();
            assert_eq!(request.path, "/v1/vision/encode");
            reply(&mut stream, "409 Conflict", "", b"").unwrap();
        });
        let error = client.encode(b"image").unwrap_err();
        assert!(error.to_string().contains("projector or preprocessing settings differ"));
        server.join().unwrap();
    }

    #[test]
    #[ignore = "requires a real model and projector"]
    fn real_projector_matches_remote_prompt() -> Result<()> {
        use rusting_strata::tokenizer::Tokenizer;
        let model = std::env::var("STRATA_MODEL")?;
        let projector = std::env::var("STRATA_MMPROJ")?;
        let fingerprint = fingerprint(Path::new(&projector))?;
        let tok = Tokenizer::from_gguf(&Gguf::open(Path::new(&model))?)?;
        vision::use_gpu(Some("vulkan".into()), 0, 512 << 20);
        let projector = vision::VisionProjector::open(Path::new(&projector))?;
        let rgb = image::RgbImage::from_fn(96, 64, |x, y| image::Rgb([x as u8, y as u8, 90]));
        let mut png = std::io::Cursor::new(Vec::new());
        rgb.write_to(&mut png, image::ImageFormat::Png)?;
        let png = png.into_inner();
        let (local, nx, ny) = vision::encode_image(&projector, &rgb)?;
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let client = Client {
            url: format!("http://{}", listener.local_addr()?),
            fingerprint: fingerprint.clone(),
            key: "test-only".into(),
            agent: ureq::Agent::config_builder().http_status_as_error(false)
                .timeout_global(Some(Duration::from_secs(90))).build().into(),
        };
        let server = std::thread::spawn(move || -> Result<()> {
            let (mut stream, _) = listener.accept()?;
            handle(&mut stream, &projector, &fingerprint, "Bearer test-only")
        });
        let (grid, remote) = client.encode(&png)?;
        server.join().unwrap()?;
        assert_eq!(grid, (nx, ny));
        assert_eq!(local.len(), remote.len());
        for (local, remote) in local.iter().zip(&remote) {
            assert_eq!(local.len(), remote.len());
            for (&local, &remote) in local.iter().zip(remote) {
                assert!((local - remote).abs() <= 0.001 + 0.001 * local.abs());
            }
        }
        let src = format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(&png));
        let hash = super::super::image_key_for(&client.fingerprint, &src);
        let prompt = |grid, embeddings| super::super::build_image_prompt(&tok,
            &super::super::ImageInput { grids: vec![grid], embeddings: vec![embeddings], hashes: vec![hash] },
            std::slice::from_ref(&src), "<image>\nDescribe this image.");
        let (local, remote) = (prompt((nx, ny), local)?, prompt(grid, remote)?);
        assert_eq!(local.cache_keys(&[hash]), remote.cache_keys(&[hash]));
        assert_eq!(local.ids, remote.ids);
        assert_eq!(local.positions, remote.positions);
        Ok(())
    }
}
