//! Standalone, explicitly trusted LAN lane. The local installation chooses
//! the executable, backend and scratch directory; control data contains no
//! paths from the peer. One caller owns a child through the entire request.
use crate::{CancellationToken, Recipe, Unit, bsg, wire::Reason, worker::Renderer};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::Arc,
    time::Duration,
};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    process::{ChildStdin, ChildStdout},
    sync::Mutex,
    time::timeout,
};

pub struct CyclesRenderer {
    exe: PathBuf,
    caps: bsg::Capabilities,
    idle: Mutex<Option<Session>>,
}
// Reap synchronously even if Tokio drops a pending frame (including timeout
// and runtime teardown). Do this before releasing the scratch and lane lock.
struct Reap(Child);

impl Drop for Reap {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

struct Session {
    _child: Reap,
    stdin: ChildStdin,
    replies: BufReader<ChildStdout>,
    scratch: Arc<tempfile::TempDir>,
    last: Option<u64>,
}
fn private_dir(spool: &Path) -> std::io::Result<tempfile::TempDir> {
    let mut builder = tempfile::Builder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        builder.permissions(std::fs::Permissions::from_mode(0o700));
    }
    builder
        .prefix("ba-farm-cycles-")
        .tempdir_in(spool.canonicalize()?)
}

impl Session {
    fn spawn(exe: &Path, device: &str, spool: &Path) -> Result<Self> {
        let scratch = Arc::new(private_dir(spool)?);
        let mut child = Reap(
            Command::new(exe)
                .args(["--serve", "stdio", "--device", device])
                .current_dir(scratch.path())
                .env("BA_CYCLES_PRIVATE_SLOTS", "1")
                .env("TMPDIR", scratch.path())
                .env("TMP", scratch.path())
                .env("TEMP", scratch.path())
                .env_remove("LD_LIBRARY_PATH")
                .env_remove("DYLD_LIBRARY_PATH")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()?,
        );
        let stdin = ChildStdin::from_std(child.0.stdin.take().context("no stdin")?)?;
        let replies = BufReader::new(ChildStdout::from_std(
            child.0.stdout.take().context("no stdout")?,
        )?);
        Ok(Self {
            _child: child,
            stdin,
            replies,
            scratch,
            last: None,
        })
    }
    async fn request(
        &mut self,
        inputs: &Inputs,
        dimensions: [u32; 2],
        samples: u32,
    ) -> Result<Vec<u8>> {
        let [w, h] = dimensions;
        let revision = inputs.revision;
        let request = json!({
            "revision": revision,
            "bsg_path": inputs.path.path().join("scene.bsg"),
            "arena_path": inputs.path.path().join("scene.bin"),
            "width": w,
            "height": h,
            "progressive_samples": [samples],
            "denoise_start_sample": 0,
            "cancel_previous": true,
        });
        let mut line = serde_json::to_vec(&request)?;
        ensure!(line.len() <= 16382, "oversized request");
        line.push(b'\n');
        let stdin = &mut self.stdin;
        stdin.write_all(&line).await?;
        stdin.flush().await?;
        line.clear();
        (&mut self.replies)
            .take(16384)
            .read_until(b'\n', &mut line)
            .await?;
        ensure!(line.last() == Some(&b'\n'), "truncated worker notification");
        let reply: Value = serde_json::from_slice(&line)?;
        ensure!(
            reply["revision"] == revision
                && reply["width"] == w
                && reply["height"] == h
                && reply["samples_done"] == samples
                && reply["denoised"] == false,
            "bad frame reply"
        );
        let seq = reply["frame_seq"]
            .as_u64()
            .filter(|n| *n != 0)
            .context("missing sequence")?;
        let path = PathBuf::from(reply["shm_path"].as_str().context("missing frame path")?);
        ensure!(
            path.parent().context("frame parent")?.canonicalize()?
                == self.scratch.path().canonicalize()?,
            "foreign frame"
        );
        let scratch = self.scratch.clone();
        let png = tokio::task::spawn_blocking(move || {
            // An aborted caller cannot remove the slot from a running read.
            let _keep_alive = scratch;
            read_frame(&path, seq, revision, w, h, samples)
        })
        .await??;
        self.last = Some(revision);
        Ok(png)
    }
}

// No new revision can be written while this lane is reading the published slot.
// Check both sequence fences without holding a mapping across cancellation.
fn read_frame(
    path: &Path,
    seq: u64,
    revision: u64,
    w: u32,
    h: u32,
    samples: u32,
) -> Result<Vec<u8>> {
    use std::io::{Read, Seek};
    let pixels = u64::from(w) * u64::from(h);
    ensure!(path.symlink_metadata()?.is_file(), "not a regular slot");
    let mut f = std::fs::File::open(path)?;
    ensure!(f.metadata()?.len() == 64 + 20 * pixels, "slot length");
    let mut header = [0u8; 64];
    f.read_exact(&mut header)?;
    ensure!(
        header[..8] == seq.to_le_bytes()
            && header[8..16] == revision.to_le_bytes()
            && header[16..20] == samples.to_le_bytes()
            && header[20..24] == w.to_le_bytes()
            && header[24..28] == h.to_le_bytes()
            && header[28..32] == [0; 4],
        "slot identity"
    );
    let mut rgba = vec![0; pixels as usize * 4];
    f.read_exact(&mut rgba)?;
    f.rewind()?;
    f.read_exact(&mut header[..8])?;
    ensure!(header[..8] == seq.to_le_bytes(), "slot replaced");
    let mut png = Vec::new();
    let mut enc = png::Encoder::new(&mut png, w, h);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    enc.set_compression(png::Compression::Fast);
    enc.write_header()?.write_image_data(&rgba)?;
    Ok(png)
}
struct Inputs {
    path: tempfile::TempDir,
    revision: u64,
}
fn prepare(scene: Arc<tempfile::TempPath>) -> Result<Inputs> {
    let file = std::fs::File::open(&*scene)?;
    // SAFETY: private completed spool; all staging writers are gone and
    // the TempPath stays alive while both slices are being materialized.
    let bytes = unsafe { memmap2::Mmap::map(&file)? };
    let (desc, arena) = bsg::unpack(&bytes)?;
    let inputs = Inputs {
        path: private_dir(scene.parent().context("no spool")?)?,
        revision: u64::from_le_bytes(desc[16..24].try_into()?),
    };
    for (name, data) in [("scene.bsg", desc), ("scene.bin", arena)] {
        let dest = inputs.path.path().join(name);
        std::fs::write(&dest, data)?;
        let mut perms = dest.metadata()?.permissions();
        perms.set_readonly(true);
        std::fs::set_permissions(dest, perms)?;
    }
    Ok(inputs)
}

// Windows refuses deletion of read-only files, including on partial writes.
#[cfg(windows)]
impl Drop for Inputs {
    fn drop(&mut self) {
        for name in ["scene.bsg", "scene.bin"] {
            let path = self.path.path().join(name);
            if let Ok(meta) = path.metadata() {
                let mut permissions = meta.permissions();
                // Windows-only: restore the file attribute for deletion. This
                // cannot change Unix mode bits.
                #[expect(clippy::permissions_set_readonly_false)]
                permissions.set_readonly(false);
                let _ = std::fs::set_permissions(path, permissions);
            }
        }
    }
}
impl CyclesRenderer {
    pub fn new(executable: PathBuf, device: String) -> Result<Self> {
        let exe = executable.canonicalize()?;
        let caps = bsg::Capabilities {
            bsg1_schema_hash: bsg::SCHEMA_HASH,
            cycles_worker_version: 1,
            ocio_hash: bsg::ocio_hash(&exe)?,
            gpu: device,
        };
        caps.validate()?;
        Ok(Self {
            exe,
            caps,
            idle: Mutex::new(None),
        })
    }
    async fn frame(
        &self,
        scene: Arc<tempfile::TempPath>,
        recipe: Recipe,
        stop: CancellationToken,
    ) -> Result<Vec<u8>, Reason> {
        let dims = recipe.dimensions().ok_or(Reason::Invalid)?;
        if recipe.device.backend() != self.caps.gpu
            || dims.iter().any(|n| *n > 16384)
            || dims[0] * dims[1] > 16 << 20
        {
            return Err(Reason::Invalid);
        }
        let mut slot = self.idle.lock().await;
        let spool = scene.parent().ok_or(Reason::FrameAssets)?.to_owned();
        let inputs = tokio::task::spawn_blocking(move || prepare(scene))
            .await
            .map_err(|_| Reason::Failed)?
            .map_err(|err| match err.downcast_ref::<std::io::Error>() {
                Some(io) if io.kind() == std::io::ErrorKind::StorageFull => Reason::CacheFull,
                Some(_) => Reason::FrameAssets,
                None => Reason::Invalid,
            })?;
        if slot
            .as_ref()
            .and_then(|s| s.last)
            .is_some_and(|n| n >= inputs.revision)
        {
            *slot = None;
        }
        let mut session = match slot.take() {
            Some(s) => s,
            None => Session::spawn(&self.exe, &self.caps.gpu, &spool)
                .map_err(|_| Reason::RenderCrash)?,
        };
        let result = tokio::select! {
            biased;
            _ = stop.cancelled() => Err(Reason::Cancelled),
            result = session.request(&inputs, dims, recipe.samples) => result.map_err(|_| Reason::RenderCrash),
        };
        if result.is_ok() {
            *slot = Some(session);
        }
        result
    }
}
impl Renderer for CyclesRenderer {
    fn busy(&self) -> bool {
        false
    }
    fn bsg1(&self) -> Option<bsg::Capabilities> {
        Some(self.caps.clone())
    }
    async fn retire(&self) {
        *self.idle.lock().await = None;
    }
    async fn render(
        &self,
        scene: Arc<tempfile::TempPath>,
        recipe: Recipe,
        _unit: Unit,
        stop: CancellationToken,
    ) -> Result<Vec<u8>, Reason> {
        timeout(Duration::from_secs(600), self.frame(scene, recipe, stop))
            .await
            .unwrap_or(Err(Reason::RenderTimeout))
    }
}
