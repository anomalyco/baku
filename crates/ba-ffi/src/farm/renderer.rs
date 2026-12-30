//! Standalone native farm renderer (`FfiRenderer`) implementing `ba_farm::worker::Renderer`
//! for both `.blend` scenes (via `ba_core::dom::NativeEngine`) and raw `BSG1` snapshot
//! sequences, with deterministic child-process reaping and PNG/EXR/RGBA8 output formatting.
use crate::farm::types::{BA_FARM_OUTPUT_EXR, BA_FARM_OUTPUT_PNG, BA_FARM_OUTPUT_RAW_RGBA8};
use anyhow::{Context, Result, anyhow, bail, ensure};
use ba_core::dom::NativeEngine;
use ba_farm::{CancellationToken, Hash, Recipe, Unit, bsg, wire::Reason, worker::Renderer};
use ba_scene_graph::{Snapshot, Validated};
use serde_json::{Value, json};
use std::{
    collections::HashSet,
    io::{Read, Seek},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    process::{ChildStdin, ChildStdout},
    sync::Mutex,
};

const BSGS_MAGIC: &[u8; 4] = b"BSGS";
const BSGS_VERSION: u16 = 1;
const FLAG_DENOISE: u16 = 1;
const BAFD_MAGIC: &[u8; 4] = b"BAFD";
pub(crate) const WILDCARD_FRAME: i32 = i32::MIN;
const ALIGNMENT: usize = 64;

fn validate_bsg1_pair(descriptor: &[u8], arena: &[u8]) -> Result<()> {
    ensure!(
        descriptor.len() >= 128 && &descriptor[..4] == b"BSG1",
        "invalid BSG1 descriptor header"
    );
    let count = u32::from_le_bytes(descriptor[24..28].try_into().unwrap()) as usize;
    ensure!(count > 0, "BSG1 descriptor has zero slabs");
    let expected_desc_len = 128usize
        .checked_add(count.checked_mul(64).context("BSG1 table overflow")?)
        .context("BSG1 descriptor length overflow")?;
    ensure!(
        descriptor.len() == expected_desc_len,
        "BSG1 descriptor length does not match slab count"
    );
    let mut payloads = Vec::with_capacity(count);
    let mut offset = 0usize;
    for index in 0..count {
        let row = &descriptor[128 + index * 64..128 + (index + 1) * 64];
        let len = usize::try_from(u64::from_le_bytes(row[48..56].try_into().unwrap()))
            .context("BSG1 slab length overflow")?;
        let end = offset
            .checked_add(len)
            .context("BSG1 arena offset overflow")?;
        ensure!(end <= arena.len(), "BSG1 arena truncated at slab {index}");
        payloads.push(&arena[offset..end]);
        let pad = if len == 0 {
            ALIGNMENT
        } else {
            (ALIGNMENT - len % ALIGNMENT) % ALIGNMENT
        };
        let padded_end = end.checked_add(pad).context("BSG1 padding overflow")?;
        offset = if index + 1 < count {
            ensure!(padded_end <= arena.len(), "BSG1 arena truncated in padding");
            ensure!(
                arena[end..padded_end].iter().all(|&b| b == 0),
                "BSG1 arena nonzero padding"
            );
            padded_end
        } else if end == arena.len() {
            end
        } else {
            ensure!(
                padded_end == arena.len(),
                "BSG1 arena final padding mismatch"
            );
            ensure!(
                arena[end..padded_end].iter().all(|&b| b == 0),
                "BSG1 arena nonzero final padding"
            );
            padded_end
        };
    }
    ensure!(offset == arena.len(), "BSG1 arena length mismatch");
    Validated::new(descriptor, payloads).map_err(|err| anyhow!("invalid BSG1 payload: {err}"))?;
    Ok(())
}

/// Pack one or more validated `(frame, descriptor, arena)` BSG1 snapshots into a
/// deterministic binary `BSGS` payload for farm distribution.
pub(crate) fn pack_bsg1_sequence(
    entries: &[(i32, Vec<u8>, Vec<u8>)],
    denoise: bool,
) -> Result<Vec<u8>> {
    ensure!(!entries.is_empty(), "BSG1 sequence has no frames");
    let count = u32::try_from(entries.len()).context("BSG1 sequence count overflow")?;
    let mut total_bytes = 12usize;
    for (_, desc, arena) in entries {
        // Validate BSG1 descriptor + slab arena digests upfront before staging.
        validate_bsg1_pair(desc, arena)?;
        total_bytes = total_bytes
            .checked_add(20)
            .and_then(|n| n.checked_add(desc.len()))
            .and_then(|n| n.checked_add(arena.len()))
            .context("BSG1 sequence byte length overflow")?;
    }
    let mut out = Vec::new();
    out.try_reserve_exact(total_bytes)
        .context("allocate BSG1 sequence payload")?;
    out.extend_from_slice(BSGS_MAGIC);
    out.extend_from_slice(&BSGS_VERSION.to_le_bytes());
    let flags = if denoise { FLAG_DENOISE } else { 0 };
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    for (frame, desc, arena) in entries {
        out.extend_from_slice(&frame.to_le_bytes());
        out.extend_from_slice(&(desc.len() as u64).to_le_bytes());
        out.extend_from_slice(&(arena.len() as u64).to_le_bytes());
        out.extend_from_slice(desc);
        out.extend_from_slice(arena);
    }
    Ok(out)
}

/// Wrap `.blend` bytes when `denoise` is enabled; pass raw `.blend` bytes otherwise.
pub(crate) fn pack_blend_payload(blend_bytes: Vec<u8>, denoise: bool) -> Result<Vec<u8>> {
    ensure!(!blend_bytes.is_empty(), "empty .blend scene");
    if !denoise {
        return Ok(blend_bytes);
    }
    let mut out = Vec::with_capacity(8 + blend_bytes.len());
    out.extend_from_slice(BAFD_MAGIC);
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&FLAG_DENOISE.to_le_bytes());
    out.extend_from_slice(&blend_bytes);
    Ok(out)
}

fn unpack_bsgs_for_frame(bytes: &[u8], target_frame: i32) -> Result<(Vec<u8>, Vec<u8>, bool)> {
    ensure!(
        bytes.len() >= 12 && &bytes[..4] == BSGS_MAGIC,
        "bad BSGS header"
    );
    let version = u16::from_le_bytes(bytes[4..6].try_into().unwrap());
    ensure!(
        version == BSGS_VERSION,
        "unsupported BSGS version {version}"
    );
    let flags = u16::from_le_bytes(bytes[6..8].try_into().unwrap());
    let denoise = (flags & FLAG_DENOISE) != 0;
    let count = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    ensure!(count > 0, "empty BSGS container");
    let mut pos = 12usize;
    let mut first: Option<(&[u8], &[u8])> = None;
    for _ in 0..count {
        ensure!(
            pos.checked_add(20).is_some_and(|end| end <= bytes.len()),
            "truncated BSGS entry"
        );
        let frame = i32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap());
        let d_len = usize::try_from(u64::from_le_bytes(
            bytes[pos + 4..pos + 12].try_into().unwrap(),
        ))
        .context("BSGS descriptor size overflow")?;
        let a_len = usize::try_from(u64::from_le_bytes(
            bytes[pos + 12..pos + 20].try_into().unwrap(),
        ))
        .context("BSGS arena size overflow")?;
        let d_start = pos + 20;
        let a_start = d_start.checked_add(d_len).context("BSGS offset overflow")?;
        let a_end = a_start.checked_add(a_len).context("BSGS offset overflow")?;
        ensure!(a_end <= bytes.len(), "truncated BSGS payload");
        let desc = &bytes[d_start..a_start];
        let arena = &bytes[a_start..a_end];
        if frame == target_frame || frame == WILDCARD_FRAME {
            return Ok((desc.to_vec(), arena.to_vec(), denoise));
        }
        if first.is_none() {
            first = Some((desc, arena));
        }
        pos = a_end;
    }
    if count == 1
        && let Some((d, a)) = first
    {
        return Ok((d.to_vec(), a.to_vec(), denoise));
    }
    bail!("BSGS sequence does not contain frame {target_frame}")
}

/// Convert a `ba_scene_graph::Snapshot` into `(descriptor, arena)` with zero artificial
/// byte ceiling (only integer-overflow and BSG1 structural digest verification).
pub(crate) fn snapshot_to_bsg1(snapshot: &Snapshot) -> Result<(Vec<u8>, Vec<u8>)> {
    let descriptor = snapshot.descriptor();
    let mut total_arena = 0usize;
    for slab in snapshot.slabs() {
        let len = slab.bytes().len();
        let pad = if len == 0 {
            ALIGNMENT
        } else {
            (ALIGNMENT - len % ALIGNMENT) % ALIGNMENT
        };
        total_arena = total_arena
            .checked_add(len)
            .and_then(|n| n.checked_add(pad))
            .context("BSG1 arena size overflow")?;
    }
    let mut arena = Vec::new();
    arena
        .try_reserve_exact(total_arena)
        .context("allocate BSG1 arena")?;
    for slab in snapshot.slabs() {
        let bytes = slab.bytes();
        arena.extend_from_slice(bytes);
        let pad = if bytes.is_empty() {
            ALIGNMENT
        } else {
            (ALIGNMENT - bytes.len() % ALIGNMENT) % ALIGNMENT
        };
        arena.resize(arena.len() + pad, 0);
    }
    ensure!(
        descriptor.len() >= 128 && &descriptor[..4] == b"BSG1",
        "invalid BSG1 descriptor header"
    );
    let count = u32::from_le_bytes(descriptor[24..28].try_into().unwrap()) as usize;
    let mut payloads = Vec::with_capacity(count);
    let mut offset = 0usize;
    for i in 0..count {
        let row = &descriptor[128 + i * 64..128 + (i + 1) * 64];
        let len = usize::try_from(u64::from_le_bytes(row[48..56].try_into().unwrap()))
            .context("BSG1 slab length overflow")?;
        let end = offset
            .checked_add(len)
            .context("BSG1 slab offset overflow")?;
        ensure!(end <= arena.len(), "BSG1 arena truncated");
        payloads.push(&arena[offset..end]);
        let pad = if len == 0 {
            ALIGNMENT
        } else {
            (ALIGNMENT - len % ALIGNMENT) % ALIGNMENT
        };
        offset = end.checked_add(pad).context("BSG1 padding overflow")?;
    }
    Validated::new(&descriptor, payloads).map_err(|err| anyhow!("invalid BSG1 snapshot: {err}"))?;
    Ok((descriptor, arena))
}

fn stamp_bsg1_revision(descriptor: &mut [u8], revision: u64) -> Result<()> {
    ensure!(
        descriptor.len() >= 128 && &descriptor[..4] == b"BSG1",
        "invalid BSG1 descriptor"
    );
    descriptor[16..24].copy_from_slice(&revision.to_le_bytes());
    let mut table = blake3::Hasher::new();
    table.update(b"BSG1/table");
    table.update(&descriptor[..96]);
    table.update(&descriptor[128..]);
    descriptor[96..128].copy_from_slice(table.finalize().as_bytes());
    Ok(())
}

struct Reap {
    child: Child,
    pid: u32,
    live_pids: Arc<std::sync::Mutex<HashSet<u32>>>,
}

impl Drop for Reap {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Ok(mut set) = self.live_pids.lock() {
            set.remove(&self.pid);
        }
    }
}

struct WorkerSession {
    _child: Reap,
    stdin: ChildStdin,
    replies: BufReader<ChildStdout>,
    scratch: Arc<tempfile::TempDir>,
}

fn private_dir(spool: &Path) -> std::io::Result<tempfile::TempDir> {
    let mut builder = tempfile::Builder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        builder.permissions(std::fs::Permissions::from_mode(0o700));
    }
    #[cfg(unix)]
    let root = spool.canonicalize().unwrap_or_else(|_| spool.to_path_buf());
    #[cfg(not(unix))]
    let root = std::path::absolute(spool).unwrap_or_else(|_| spool.to_path_buf());
    builder.prefix("ba-ffi-farm-cycles-").tempdir_in(root)
}

impl WorkerSession {
    fn spawn(
        exe: &Path,
        device: &str,
        spool: &Path,
        live_pids: Arc<std::sync::Mutex<HashSet<u32>>>,
    ) -> Result<Self> {
        let scratch = Arc::new(private_dir(spool)?);
        let worker_device = match device {
            "CUDA" | "OPTIX" => "OPTIX",
            "METAL" => "METAL",
            _ => "CPU",
        };
        let mut command = Command::new(exe);
        ba_protocol::platform::suppress_console_window(&mut command);
        let spawned = command
            .args(["--serve", "stdio", "--device", worker_device])
            .current_dir(scratch.path())
            .env("BA_CYCLES_PRIVATE_SLOTS", "1")
            .env("TMPDIR", scratch.path())
            .env("TMP", scratch.path())
            .env("TEMP", scratch.path())
            .env_remove("LD_LIBRARY_PATH")
            .env_remove("DYLD_LIBRARY_PATH")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .with_context(|| format!("spawn cycles worker {}", exe.display()))?;
        let pid = spawned.id();
        if let Ok(mut set) = live_pids.lock() {
            set.insert(pid);
        }
        let mut child = Reap {
            child: spawned,
            pid,
            live_pids,
        };
        let stdin =
            ChildStdin::from_std(child.child.stdin.take().context("missing worker stdin")?)?;
        let replies = BufReader::new(ChildStdout::from_std(
            child.child.stdout.take().context("missing worker stdout")?,
        )?);
        Ok(Self {
            _child: child,
            stdin,
            replies,
            scratch,
        })
    }

    async fn render_bsg1(
        &mut self,
        bsg_dir: &Path,
        revision: u64,
        dimensions: [u32; 2],
        samples: u32,
        denoise: bool,
    ) -> Result<Vec<u8>> {
        let [w, h] = dimensions;
        let mut req = json!({
            "revision": revision,
            "bsg_path": bsg_dir.join("scene.bsg"),
            "arena_path": bsg_dir.join("scene.bin"),
            "width": w,
            "height": h,
            "progressive_samples": [samples],
            "denoise_start_sample": if denoise { 1 } else { 0 },
            "cancel_previous": true,
        });
        if denoise {
            req["denoise"] = Value::Bool(true);
        }
        let mut line = serde_json::to_vec(&req)?;
        line.push(b'\n');
        self.stdin.write_all(&line).await?;
        self.stdin.flush().await?;
        line.clear();
        self.replies.read_until(b'\n', &mut line).await?;
        ensure!(line.last() == Some(&b'\n'), "truncated worker reply");
        let reply: Value = serde_json::from_slice(&line)?;
        let expected_denoised = denoise;
        ensure!(
            reply["revision"] == revision
                && reply["width"] == w
                && reply["height"] == h
                && reply["samples_done"] == samples
                && reply["denoised"] == expected_denoised,
            "unexpected worker frame reply: {reply}"
        );
        let seq = reply["frame_seq"]
            .as_u64()
            .filter(|n| *n != 0)
            .context("missing frame_seq")?;
        let shm_path = PathBuf::from(reply["shm_path"].as_str().context("missing shm_path")?);
        ensure!(
            shm_path.parent().context("shm parent")?.canonicalize()?
                == self.scratch.path().canonicalize()?,
            "foreign shm frame path"
        );
        let scratch = self.scratch.clone();
        tokio::task::spawn_blocking(move || {
            let _hold = scratch;
            read_shm_slot_to_png(&shm_path, seq, revision, w, h, samples, expected_denoised)
        })
        .await?
    }
}

fn read_shm_slot_to_png(
    path: &Path,
    seq: u64,
    revision: u64,
    w: u32,
    h: u32,
    samples: u32,
    denoised: bool,
) -> Result<Vec<u8>> {
    let pixels = u64::from(w) * u64::from(h);
    ensure!(path.symlink_metadata()?.is_file(), "not a regular shm slot");
    let mut f = std::fs::File::open(path)?;
    ensure!(
        f.metadata()?.len() == 64 + 20 * pixels,
        "shm slot length mismatch"
    );
    let mut header = [0u8; 64];
    f.read_exact(&mut header)?;
    let want_denoise = u32::from(denoised).to_le_bytes();
    ensure!(
        header[..8] == seq.to_le_bytes()
            && header[8..16] == revision.to_le_bytes()
            && header[16..20] == samples.to_le_bytes()
            && header[20..24] == w.to_le_bytes()
            && header[24..28] == h.to_le_bytes()
            && header[28..32] == want_denoise,
        "shm slot header mismatch"
    );
    let byte_count = usize::try_from(pixels.checked_mul(4).context("pixel byte overflow")?)
        .context("frame exceeds host memory")?;
    let mut rgba = vec![0u8; byte_count];
    f.read_exact(&mut rgba)?;
    f.rewind()?;
    f.read_exact(&mut header[..8])?;
    ensure!(
        header[..8] == seq.to_le_bytes(),
        "shm slot torn during read"
    );
    let mut png = Vec::new();
    let mut enc = png::Encoder::new(&mut png, w, h);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    enc.set_compression(png::Compression::Fast);
    enc.write_header()?.write_image_data(&rgba)?;
    Ok(png)
}

struct StagedInputs {
    dir: tempfile::TempDir,
    denoise: bool,
}

impl Drop for StagedInputs {
    fn drop(&mut self) {
        #[cfg(windows)]
        for name in ["scene.bsg", "scene.bin"] {
            let p = self.dir.path().join(name);
            if let Ok(meta) = p.metadata() {
                let mut perms = meta.permissions();
                #[expect(clippy::permissions_set_readonly_false)]
                perms.set_readonly(false);
                let _ = std::fs::set_permissions(p, perms);
            }
        }
    }
}

pub(crate) struct FfiRenderer {
    requested_worker: Option<String>,
    device: String,
    spool_fallback: PathBuf,
    next_revision: AtomicU64,
    idle: Mutex<Option<WorkerSession>>,
    blend_cache: std::sync::Mutex<Option<(Hash, NativeEngine)>>,
    live_pids: Arc<std::sync::Mutex<HashSet<u32>>>,
}

impl FfiRenderer {
    pub(crate) fn new(
        requested_worker: Option<String>,
        device: String,
        spool_fallback: PathBuf,
        live_pids: Arc<std::sync::Mutex<HashSet<u32>>>,
    ) -> Result<Self> {
        if let Some(ref explicit) = requested_worker {
            ensure!(
                Path::new(explicit).is_file(),
                "worker binary does not exist: {explicit}"
            );
        }
        Ok(Self {
            requested_worker,
            device,
            spool_fallback,
            next_revision: AtomicU64::new(1),
            idle: Mutex::new(None),
            blend_cache: std::sync::Mutex::new(None),
            live_pids,
        })
    }

    fn resolve_exe(&self) -> Result<PathBuf> {
        crate::worker::resolve(self.requested_worker.clone()).map_err(|(_, msg)| anyhow!("{msg}"))
    }

    fn stage_unit(&self, scene_path: &Path, frame: i32, revision: u64) -> Result<StagedInputs> {
        let spool = scene_path.parent().unwrap_or(&self.spool_fallback);
        let bytes = std::fs::read(scene_path)?;
        let (mut desc, arena, denoise) = if bytes.starts_with(BSGS_MAGIC) {
            unpack_bsgs_for_frame(&bytes, frame)?
        } else if bytes.starts_with(b"BSGF") {
            let (d, a) = bsg::unpack(&bytes)?;
            (d.to_vec(), a.to_vec(), false)
        } else {
            let (denoise, blend_slice) = if bytes.len() > 8 && &bytes[..4] == BAFD_MAGIC {
                let flags = u16::from_le_bytes(bytes[6..8].try_into().unwrap());
                ((flags & FLAG_DENOISE) != 0, &bytes[8..])
            } else {
                (false, bytes.as_slice())
            };
            let digest: Hash = *blake3::hash(blend_slice).as_bytes();
            let mut cache = self.blend_cache.lock().unwrap_or_else(|e| e.into_inner());
            let need_open = !cache.as_ref().is_some_and(|(h, _)| *h == digest);
            if need_open {
                let engine = NativeEngine::from_bytes(blend_slice)
                    .map_err(|e| anyhow!("open .blend scene: {e}"))?;
                *cache = Some((digest, engine));
            }
            let (_, engine) = cache.as_mut().expect("cached engine");
            engine
                .frame_set(frame)
                .map_err(|e| anyhow!("evaluate frame {frame}: {e}"))?;
            let snap = engine.snapshot();
            let (d, a) = snapshot_to_bsg1(&snap)?;
            (d, a, denoise)
        };
        stamp_bsg1_revision(&mut desc, revision)?;
        let dir = private_dir(spool)?;
        for (name, payload) in [
            ("scene.bsg", desc.as_slice()),
            ("scene.bin", arena.as_slice()),
        ] {
            let dest = dir.path().join(name);
            std::fs::write(&dest, payload)?;
            let mut perms = dest.metadata()?.permissions();
            perms.set_readonly(true);
            std::fs::set_permissions(&dest, perms)?;
        }
        Ok(StagedInputs { dir, denoise })
    }

    pub(crate) async fn render_direct(
        &self,
        scene: Arc<tempfile::TempPath>,
        recipe: Recipe,
        unit: Unit,
        stop: CancellationToken,
    ) -> std::result::Result<Vec<u8>, Reason> {
        let dims = recipe.dimensions().ok_or(Reason::Invalid)?;
        let exe = self.resolve_exe().map_err(|_| Reason::DeviceInit)?;
        let mut slot = self.idle.lock().await;
        let rev = self.next_revision.fetch_add(1, Ordering::Relaxed);
        let spool = scene.parent().unwrap_or(&self.spool_fallback).to_path_buf();
        let staged = self
            .stage_unit(&scene, unit.frame, rev)
            .map_err(|_| Reason::SceneOpen)?;
        let mut session = match slot.take() {
            Some(s) => s,
            None => WorkerSession::spawn(&exe, &self.device, &spool, self.live_pids.clone())
                .map_err(|_| Reason::RenderCrash)?,
        };
        let outcome = tokio::select! {
            biased;
            _ = stop.cancelled() => {
                // Dropping `session` immediately kills and reaps the child worker!
                drop(session);
                return Err(Reason::Cancelled);
            }
            res = session.render_bsg1(staged.dir.path(), rev, dims, recipe.samples, staged.denoise) => res,
        };
        match outcome {
            Ok(png) => {
                *slot = Some(session);
                Ok(png)
            }
            Err(_) => {
                drop(session);
                Err(Reason::CyclesRender)
            }
        }
    }
}

impl Renderer for FfiRenderer {
    fn busy(&self) -> bool {
        false
    }

    fn warm_after_offer(&self) -> bool {
        true
    }

    async fn retire(&self) {
        *self.idle.lock().await = None;
        *self.blend_cache.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    async fn render(
        &self,
        scene: Arc<tempfile::TempPath>,
        recipe: Recipe,
        unit: Unit,
        stop: CancellationToken,
    ) -> std::result::Result<Vec<u8>, Reason> {
        self.render_direct(scene, recipe, unit, stop).await
    }
}

fn srgb_u8_to_linear_f32(c: u8) -> f32 {
    let s = f32::from(c) / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

fn decode_png_rgba8(png_bytes: &[u8]) -> Result<(u32, u32, Vec<u8>)> {
    let mut decoder = png::Decoder::new(std::io::Cursor::new(png_bytes));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().context("decode PNG header")?;
    let buf_size = reader
        .output_buffer_size()
        .context("PNG output buffer overflow")?;
    let mut raw = vec![0u8; buf_size];
    let info = reader.next_frame(&mut raw).context("decode PNG pixels")?;
    raw.truncate(info.buffer_size());
    let (w, h) = (info.width, info.height);
    let rgba = match info.color_type {
        png::ColorType::Rgba => raw,
        png::ColorType::Rgb => {
            let mut out = Vec::with_capacity((w as usize) * (h as usize) * 4);
            for &[r, g, b] in raw.as_chunks::<3>().0 {
                out.extend_from_slice(&[r, g, b, 255]);
            }
            out
        }
        png::ColorType::GrayscaleAlpha => {
            let mut out = Vec::with_capacity((w as usize) * (h as usize) * 4);
            for &[g, a] in raw.as_chunks::<2>().0 {
                out.extend_from_slice(&[g, g, g, a]);
            }
            out
        }
        png::ColorType::Grayscale => {
            let mut out = Vec::with_capacity((w as usize) * (h as usize) * 4);
            for &g in &raw {
                out.extend_from_slice(&[g, g, g, 255]);
            }
            out
        }
        png::ColorType::Indexed => bail!("unexpected indexed PNG after EXPAND"),
    };
    Ok((w, h, rgba))
}

/// Write a valid single-part scanline OpenEXR 2.0 image (uncompressed FLOAT32 A, B, G, R).
fn encode_scanline_exr(w: u32, h: u32, rgba8: &[u8]) -> Result<Vec<u8>> {
    ensure!(w > 0 && h > 0, "invalid EXR dimensions");
    let expected = (w as usize)
        .checked_mul(h as usize)
        .and_then(|n| n.checked_mul(4))
        .context("EXR pixel count overflow")?;
    ensure!(rgba8.len() == expected, "RGBA8 buffer length mismatch");

    let mut out = Vec::new();
    // OpenEXR magic (0x01312f76 LE) + version 2 (scanline, single-part).
    out.extend_from_slice(&0x0131_2f76u32.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());

    let put_attr = |buf: &mut Vec<u8>, name: &[u8], ty: &[u8], val: &[u8]| {
        buf.extend_from_slice(name);
        buf.push(0);
        buf.extend_from_slice(ty);
        buf.push(0);
        buf.extend_from_slice(&(val.len() as u32).to_le_bytes());
        buf.extend_from_slice(val);
    };

    // Channels attribute in alphabetical order: A, B, G, R (pixel_type=2 FLOAT).
    let mut chlist = Vec::with_capacity(4 * 18 + 1);
    for ch in *b"ABGR" {
        chlist.push(ch);
        chlist.push(0);
        chlist.extend_from_slice(&2u32.to_le_bytes()); // FLOAT
        chlist.extend_from_slice(&0u32.to_le_bytes()); // pLinear + reserved
        chlist.extend_from_slice(&1u32.to_le_bytes()); // xSampling
        chlist.extend_from_slice(&1u32.to_le_bytes()); // ySampling
    }
    chlist.push(0);
    put_attr(&mut out, b"channels", b"chlist", &chlist);
    put_attr(&mut out, b"compression", b"compression", &[0u8]); // NO_COMPRESSION

    let mut box2i = Vec::with_capacity(16);
    box2i.extend_from_slice(&0i32.to_le_bytes());
    box2i.extend_from_slice(&0i32.to_le_bytes());
    box2i.extend_from_slice(&((w - 1) as i32).to_le_bytes());
    box2i.extend_from_slice(&((h - 1) as i32).to_le_bytes());
    put_attr(&mut out, b"dataWindow", b"box2i", &box2i);
    put_attr(&mut out, b"displayWindow", b"box2i", &box2i);
    put_attr(&mut out, b"lineOrder", b"lineOrder", &[0u8]); // INCREASING_Y
    put_attr(
        &mut out,
        b"pixelAspectRatio",
        b"float",
        &1.0f32.to_le_bytes(),
    );
    put_attr(&mut out, b"screenWindowCenter", b"v2f", &[0u8; 8]);
    put_attr(
        &mut out,
        b"screenWindowWidth",
        b"float",
        &1.0f32.to_le_bytes(),
    );
    out.push(0); // End of header.

    let row_bytes = (w as usize)
        .checked_mul(16)
        .context("EXR scanline row overflow")?;
    let chunk_stride = (row_bytes + 8) as u64;
    let first_chunk = (out.len() as u64) + u64::from(h) * 8;
    for y in 0..u64::from(h) {
        out.extend_from_slice(&(first_chunk + y * chunk_stride).to_le_bytes());
    }

    let width = w as usize;
    for y in 0..(h as usize) {
        out.extend_from_slice(&(y as i32).to_le_bytes());
        out.extend_from_slice(&(row_bytes as u32).to_le_bytes());
        let row = &rgba8[y * width * 4..(y + 1) * width * 4];
        // Planar channel order inside each scanline: A, B, G, R.
        for x in 0..width {
            let a = f32::from(row[x * 4 + 3]) / 255.0;
            out.extend_from_slice(&a.to_le_bytes());
        }
        for c in [2usize, 1, 0] {
            for x in 0..width {
                let lin = srgb_u8_to_linear_f32(row[x * 4 + c]);
                out.extend_from_slice(&lin.to_le_bytes());
            }
        }
    }
    Ok(out)
}

/// Convert a verified canonical PNG frame into the job's requested `BaFarmOutputFormat`.
pub(crate) fn format_verified_frame(
    png_bytes: &[u8],
    output_format: u8,
) -> Result<(Vec<u8>, &'static str)> {
    match output_format {
        BA_FARM_OUTPUT_PNG => Ok((png_bytes.to_vec(), "png")),
        BA_FARM_OUTPUT_RAW_RGBA8 => {
            let (_, _, rgba) = decode_png_rgba8(png_bytes)?;
            Ok((rgba, "rgba"))
        }
        BA_FARM_OUTPUT_EXR => {
            let (w, h, rgba) = decode_png_rgba8(png_bytes)?;
            let exr = encode_scanline_exr(w, h, &rgba)?;
            Ok((exr, "exr"))
        }
        _ => bail!("unknown BaFarmOutputFormat {output_format}"),
    }
}
