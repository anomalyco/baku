//! Deterministic and live-capable farm stress scenarios covering staggered
//! late-join P2P swarm upgrades (G1), cloud-only cross-checked failover (G2),
//! high-RTT BDP windows and active-run grant TTL renewal (G3), non-blocking
//! status storms during foreground renders (G4), short-job upload-ETA guards
//! and overrides (G5), and RunPod region/volume placement wiring (G6).

use crate::{
    Harness, Profile, config::Worker, lan::Lane, process::stop_broker,
    scenarios::udp_proxy::UdpDelayProxy,
};
use anyhow::{Context, Result, bail, ensure};
use ba_ui_rpc::binary::{
    self, Call, Frame, Response,
    farm::{Snapshot, Watch},
};
use image::{ImageFormat, Rgb, RgbImage};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::{BufReader, Read, Write},
    net::{Ipv4Addr, SocketAddr, SocketAddrV4},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, Command, Stdio},
    sync::Mutex,
    thread,
    time::{Duration, Instant},
};
use tempfile::TempDir;

struct CmdResult {
    success: bool,
    status_code: Option<i32>,
    stdout: String,
    stderr: String,
    elapsed: Duration,
}

struct IsolatedHome {
    ba_bin: String,
    daemon_bin: String,
    deadline: Instant,
    private: TempDir,
    base: PathBuf,
    rt: PathBuf,
    sessions: Mutex<BTreeSet<String>>,
    extra_env: Vec<(String, String)>,
}

impl IsolatedHome {
    fn new(
        h: &Harness,
        prefix: &str,
        device: &str,
        gpu_enabled: bool,
        relay: bool,
    ) -> Result<Self> {
        let private = tempfile::Builder::new()
            .prefix(prefix)
            .tempdir_in(&h.cfg.home.workdir)
            .context("create isolated scenario directory")?;
        let base = private
            .path()
            .canonicalize()
            .unwrap_or_else(|_| private.path().to_path_buf());
        let rt = base.join("rt");
        for sub in ["rt", "state", "baku", "cache", "data", "tmp", "assets"] {
            let dir = base.join(sub);
            fs::create_dir_all(&dir)?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                fs::set_permissions(&dir, fs::Permissions::from_mode(0o700))?;
            }
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&base, fs::Permissions::from_mode(0o700))?;
        }
        let policy = json!({
            "device": device,
            "loopback": !relay,
            "relay": relay,
            "mdns": false,
            "farm_peers": {},
        });
        let config = if gpu_enabled {
            json!({
                "farm": true,
                "cycles_device": device,
            })
        } else {
            json!({
                "farm": true,
                "gpu": "off",
                "cycles_device": "CPU",
            })
        };
        write_private_file(
            &base.join("baku/farm-policy.json"),
            policy.to_string().as_bytes(),
        )?;
        write_private_file(
            &base.join("baku/config.json"),
            config.to_string().as_bytes(),
        )?;

        let ba_bin = resolve_program(&h.cfg.home.ba_bin);
        let daemon_bin = sibling_daemon(&ba_bin);
        let extra_env = h
            .cfg
            .home
            .extra_env
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();

        Ok(Self {
            ba_bin,
            daemon_bin,
            deadline: h.deadline,
            private,
            base,
            rt,
            sessions: Mutex::new(BTreeSet::new()),
            extra_env,
        })
    }

    fn check(&self) -> Result<()> {
        crate::check_until(self.deadline)
    }

    fn pause(&self, duration: Duration) -> Result<()> {
        let until = Instant::now() + duration;
        while let Some(left) = until.checked_duration_since(Instant::now()) {
            self.check()?;
            thread::sleep(left.min(Duration::from_millis(80)));
        }
        self.check()
    }

    fn note_session(&self, session: &str) {
        if let Ok(mut guard) = self.sessions.lock() {
            guard.insert(session.to_owned());
        }
    }

    fn command(&self, program: &str, envs: &[(&str, &str)]) -> Command {
        let mut c = Command::new(program);
        c.envs(self.extra_env.iter().map(|(k, v)| (k.as_str(), v.as_str())))
            .env_remove("BAKU_TOKEN")
            .env_remove("BAKU_JOIN_TOKEN")
            .env_remove("BAKU_FRAME_STORE")
            .env_remove("BAKU_SOCKET")
            .env("HOME", &self.base)
            .env("USERPROFILE", &self.base)
            .env("XDG_CONFIG_HOME", &self.base)
            .env("BAKU_CONFIG_DIR", self.base.join("baku"))
            .env("XDG_CACHE_HOME", self.base.join("cache"))
            .env("XDG_DATA_HOME", self.base.join("data"))
            .env("XDG_RUNTIME_DIR", &self.rt)
            .env("TMPDIR", self.base.join("tmp"))
            .env("TMP", self.base.join("tmp"))
            .env("TEMP", self.base.join("tmp"))
            .env("BAKU_CONFIG", self.base.join("baku/config.json"))
            .env("BAKU_RUNTIME_DIR", &self.rt)
            .env("BAKU_STATE_DIR", self.base.join("state"))
            .env("BAKU_FARM_ASSET_ROOT", self.base.join("assets"))
            .env("BAKU_DAEMON_BIN", &self.daemon_bin)
            .stdin(Stdio::null());
        for &(k, v) in envs {
            c.env(k, v);
        }
        c
    }

    fn ba_session(&self, session: &str, args: &[&str], envs: &[(&str, &str)]) -> Result<CmdResult> {
        self.check()?;
        self.note_session(session);
        let mut cmd = self.command(&self.ba_bin, envs);
        cmd.args(["--session", session]).args(args);
        run_cmd(cmd, None, self.deadline)
    }

    fn ba_ok(&self, session: &str, args: &[&str], envs: &[(&str, &str)]) -> Result<String> {
        let out = self.ba_session(session, args, envs)?;
        if !out.success {
            bail!(
                "ba {} failed ({:?}): {}",
                args.first().copied().unwrap_or("cmd"),
                out.status_code,
                redact_diagnostic(&out.stdout, &out.stderr)
            );
        }
        Ok(out.stdout)
    }

    fn ba_json(&self, session: &str, args: &[&str], envs: &[(&str, &str)]) -> Result<Value> {
        let text = self.ba_ok(session, args, envs)?;
        serde_json::from_str(&text).with_context(|| {
            format!(
                "invalid JSON from ba {}",
                args.first().copied().unwrap_or("cmd")
            )
        })
    }

    fn spawn_render(
        &self,
        session: &str,
        args: &[String],
        envs: &[(&str, &str)],
    ) -> Result<BgCommand> {
        self.check()?;
        self.note_session(session);
        let mut cmd = self.command(&self.ba_bin, envs);
        cmd.args(["--session", session]).args(args);
        BgCommand::spawn(cmd, self.deadline)
    }

    fn admin_ok(&self, args: &[&str]) -> Result<String> {
        self.check()?;
        let mut cmd = self.command(&self.daemon_bin, &[]);
        cmd.arg("--farm-admin").args(args);
        let out = run_cmd(cmd, None, self.deadline)?;
        if !out.success {
            bail!(
                "ba-daemon --farm-admin {} failed ({:?})",
                args.first().copied().unwrap_or("cmd"),
                out.status_code
            );
        }
        Ok(out.stdout)
    }

    fn status_snapshot(&self) -> Result<Value> {
        let bytes = fs::read(self.rt.join("farm/status.json"))?;
        let mut doc: Value = serde_json::from_slice(&bytes)?;
        ensure!(doc["snapshot"]["role"] == "home", "missing Home snapshot");
        Ok(doc["snapshot"].take())
    }

    fn subscribe_watch(&self) -> Result<impl Iterator<Item = Result<Snapshot>> + '_> {
        let socket = binary::connect(&self.rt, None, 1, &Call::FarmWatch {})?;
        socket.set_read_timeout(Some(Duration::from_secs(5)))?;
        let mut input = BufReader::new(socket);
        let mut watch = Watch::new();
        Ok(std::iter::from_fn(move || {
            Some(
                self.check()
                    .and_then(|_| read_next_watch(&mut input, &mut watch))
                    .map(|_| watch.snapshot().clone()),
            )
        }))
    }

    fn wait_workers_idle(&self, ids: &[String], timeout: Duration) -> Result<()> {
        let until = Instant::now() + timeout;
        loop {
            self.check()?;
            if let Ok(snap) = self.status_snapshot()
                && let Some(ws) = snap["workers"].as_array()
                && ids
                    .iter()
                    .all(|id| ws.iter().any(|w| w["id"] == *id && w["state"] == "idle"))
            {
                return Ok(());
            }
            ensure!(
                Instant::now() < until,
                "timed out waiting for paired workers to reach idle"
            );
            self.pause(Duration::from_millis(120))?;
        }
    }
}

impl Drop for IsolatedHome {
    fn drop(&mut self) {
        let sessions: Vec<String> = self
            .sessions
            .lock()
            .map(|g| g.iter().cloned().collect())
            .unwrap_or_default();
        let cleanup_deadline = Instant::now() + Duration::from_secs(20);
        for s in sessions {
            let mut cmd = self.command(&self.ba_bin, &[]);
            cmd.args(["daemon", "stop", "--session", &s, "--kill"]);
            let _ = run_cmd(cmd, None, cleanup_deadline);
        }
        let _ = stop_broker(&self.rt, "TERM");
        let _ = &self.private;
    }
}

struct BgCommand {
    child: Child,
    out_thread: Option<thread::JoinHandle<Vec<u8>>>,
    err_thread: Option<thread::JoinHandle<Vec<u8>>>,
    deadline: Instant,
}

impl BgCommand {
    fn spawn(mut cmd: Command, deadline: Instant) -> Result<Self> {
        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = cmd.spawn().context("spawn background ba command")?;
        let stdout = child.stdout.take();
        let stderr = child.stderr.take();
        let out_thread = Some(thread::spawn(move || drain_pipe(stdout)));
        let err_thread = Some(thread::spawn(move || drain_pipe(stderr)));
        Ok(Self {
            child,
            out_thread,
            err_thread,
            deadline,
        })
    }

    fn finished(&mut self) -> Result<bool> {
        crate::check_until(self.deadline)?;
        Ok(self.child.try_wait()?.is_some())
    }

    fn wait_json(mut self) -> Result<Value> {
        let res = self.wait_raw()?;
        if !res.success {
            bail!(
                "render command failed ({:?}): {}",
                res.status_code,
                redact_diagnostic(&res.stdout, &res.stderr)
            );
        }
        serde_json::from_str(&res.stdout).context("invalid render JSON receipt")
    }

    fn wait_raw(&mut self) -> Result<CmdResult> {
        let started = Instant::now();
        let status = loop {
            if let Some(s) = self.child.try_wait()? {
                break s;
            }
            if let Err(e) = crate::check_until(self.deadline) {
                let _ = self.child.kill();
                let _ = self.child.wait();
                return Err(e);
            }
            thread::sleep(Duration::from_millis(15));
        };
        let out = self
            .out_thread
            .take()
            .and_then(|h| h.join().ok())
            .unwrap_or_default();
        let err = self
            .err_thread
            .take()
            .and_then(|h| h.join().ok())
            .unwrap_or_default();
        Ok(CmdResult {
            success: status.success(),
            status_code: status.code(),
            stdout: String::from_utf8_lossy(&out).into_owned(),
            stderr: String::from_utf8_lossy(&err).into_owned(),
            elapsed: started.elapsed(),
        })
    }
}

impl Drop for BgCommand {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(h) = self.out_thread.take() {
            let _ = h.join();
        }
        if let Some(h) = self.err_thread.take() {
            let _ = h.join();
        }
    }
}

struct EphemeralCloudWorker {
    invite_id: String,
    _dir: TempDir,
    stdin_hold: Option<ChildStdin>,
    child: Child,
}

impl EphemeralCloudWorker {
    fn spawn(daemon_bin: &str, device: &str, invite_id: String, token: &str) -> Result<Self> {
        let base_parent = if cfg!(unix) && Path::new("/tmp").is_dir() {
            PathBuf::from("/tmp")
        } else {
            std::env::temp_dir()
        };
        let dir = tempfile::Builder::new()
            .prefix("ba-ephem-")
            .tempdir_in(&base_parent)
            .context("create ephemeral cloud worker directory")?;
        let root = dir
            .path()
            .canonicalize()
            .unwrap_or_else(|_| dir.path().to_path_buf());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&root, fs::Permissions::from_mode(0o700))?;
        }
        for sub in [
            "home",
            "config",
            "config/baku",
            "state",
            "rt",
            "cache",
            "tmp",
            "run",
        ] {
            let p = root.join(sub);
            fs::create_dir_all(&p)?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                fs::set_permissions(&p, fs::Permissions::from_mode(0o700))?;
            }
        }
        let policy = json!({
            "loopback": true,
            "relay": false,
            "mdns": false,
            "device": device,
        });
        let cfg = json!({
            "farm": true,
            "cycles_device": device,
        });
        write_private_file(
            &root.join("config/baku/farm-policy.json"),
            policy.to_string().as_bytes(),
        )?;
        write_private_file(
            &root.join("config/baku/config.json"),
            cfg.to_string().as_bytes(),
        )?;

        let path_env = std::env::var("PATH")
            .unwrap_or_else(|_| "/usr/bin:/bin:/usr/sbin:/sbin:/usr/local/bin".into());
        let mut cmd = Command::new(daemon_bin);
        cmd.args(["--farm-worker", "--ephemeral"])
            .current_dir(&root)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .env_clear()
            .env("HOME", root.join("home"))
            .env("USERPROFILE", root.join("home"))
            .env("XDG_CONFIG_HOME", root.join("config"))
            .env("XDG_STATE_HOME", root.join("state"))
            .env("XDG_CACHE_HOME", root.join("cache"))
            .env("XDG_RUNTIME_DIR", root.join("run"))
            .env("BAKU_RUNTIME_DIR", root.join("rt"))
            .env("BAKU_STATE_DIR", root.join("state"))
            .env("BAKU_CONFIG", root.join("config/baku/config.json"))
            .env("TMPDIR", root.join("tmp"))
            .env("TMP", root.join("tmp"))
            .env("TEMP", root.join("tmp"))
            .env("PATH", path_env)
            .env("LANG", "C")
            .env("LC_ALL", "C");
        for key in [
            "LD_LIBRARY_PATH",
            "DYLD_LIBRARY_PATH",
            "DYLD_FALLBACK_LIBRARY_PATH",
            "BA_CYCLES_WORKER",
            "BAKU_CYCLES_WORKER",
            "BA_BLOOD_CYCLES",
            "BAKU_EDIT_LIB_DIR",
            "BAKU_BLOOD_SDK",
        ] {
            if let Some(val) = std::env::var_os(key) {
                cmd.env(key, val);
            }
        }
        #[cfg(windows)]
        for key in ["SystemRoot", "WINDIR", "PATHEXT", "COMSPEC"] {
            if let Some(val) = std::env::var_os(key) {
                cmd.env(key, val);
            }
        }
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0);
        }

        let mut child = cmd.spawn().context("spawn ephemeral cloud worker")?;
        let mut pipe = child.stdin.take().context("ephemeral worker stdin")?;
        pipe.write_all(format!("{}\n", token.trim()).as_bytes())
            .context("deliver ephemeral ticket")?;
        pipe.flush()?;

        Ok(Self {
            invite_id,
            _dir: dir,
            stdin_hold: Some(pipe),
            child,
        })
    }

    fn kill_abruptly(&mut self) {
        self.stdin_hold.take();
        #[cfg(unix)]
        if let Ok(pid) = i32::try_from(self.child.id())
            && pid > 1
        {
            // SAFETY: child was spawned as leader of its own process group.
            unsafe {
                libc::killpg(pid, libc::SIGKILL);
            }
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for EphemeralCloudWorker {
    fn drop(&mut self) {
        self.kill_abruptly();
    }
}

fn resolve_program(raw: &str) -> String {
    let p = Path::new(raw);
    if p.components().count() > 1 {
        return p
            .canonicalize()
            .unwrap_or_else(|_| p.to_path_buf())
            .to_string_lossy()
            .into_owned();
    }
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            let candidate = dir.join(raw);
            if candidate.is_file() {
                return candidate.to_string_lossy().into_owned();
            }
            #[cfg(windows)]
            {
                let exe = dir.join(format!("{raw}.exe"));
                if exe.is_file() {
                    return exe.to_string_lossy().into_owned();
                }
            }
        }
    }
    raw.to_owned()
}

fn sibling_daemon(ba_bin: &str) -> String {
    crate::lan::resolve_local_daemon(ba_bin)
        .to_string_lossy()
        .into_owned()
}

fn write_private_file(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut opts = fs::OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts.open(path)?;
    file.write_all(bytes)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o600))?;
    }
    Ok(())
}

fn drain_pipe<R: Read>(pipe: Option<R>) -> Vec<u8> {
    let mut buf = Vec::new();
    if let Some(reader) = pipe {
        let _ = reader.take(8 << 20).read_to_end(&mut buf);
    }
    buf
}

fn run_cmd(mut cmd: Command, input: Option<&[u8]>, deadline: Instant) -> Result<CmdResult> {
    let started = Instant::now();
    cmd.stdin(if input.is_some() {
        Stdio::piped()
    } else {
        Stdio::null()
    })
    .stdout(Stdio::piped())
    .stderr(Stdio::piped());
    let mut child = cmd.spawn().context("spawn command")?;
    if let Some(bytes) = input
        && let Some(mut stdin) = child.stdin.take()
    {
        let _ = stdin.write_all(bytes);
    }
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let out_t = thread::spawn(move || drain_pipe(stdout));
    let err_t = thread::spawn(move || drain_pipe(stderr));
    let status = loop {
        if let Some(s) = child.try_wait()? {
            break s;
        }
        if let Err(err) = crate::check_until(deadline) {
            let _ = child.kill();
            let _ = child.wait();
            let _ = out_t.join();
            let _ = err_t.join();
            return Err(err);
        }
        thread::sleep(Duration::from_millis(10));
    };
    let out = out_t.join().unwrap_or_default();
    let err = err_t.join().unwrap_or_default();
    Ok(CmdResult {
        success: status.success(),
        status_code: status.code(),
        stdout: String::from_utf8_lossy(&out).into_owned(),
        stderr: String::from_utf8_lossy(&err).into_owned(),
        elapsed: started.elapsed(),
    })
}

fn redact_diagnostic(stdout: &str, stderr: &str) -> String {
    for src in [stdout, stderr] {
        if let Ok(v) = serde_json::from_str::<Value>(src)
            && let Some(code) = v
                .pointer("/error/code")
                .or_else(|| v.get("code"))
                .and_then(Value::as_str)
        {
            let reason = v
                .pointer("/error/details/reason")
                .and_then(Value::as_str)
                .unwrap_or("");
            if reason.is_empty() {
                return code.to_owned();
            }
            return format!("{code}:{reason}");
        }
    }
    let raw = if !stderr.trim().is_empty() {
        stderr.trim()
    } else {
        stdout.trim()
    };
    if raw.contains("bkt1_") || raw.contains("bakuwrk") {
        return "redacted ticket output".into();
    }
    raw.chars()
        .take(240)
        .collect::<String>()
        .replace('\n', " | ")
}

fn read_next_watch(input: &mut impl Read, watch: &mut Watch) -> Result<()> {
    loop {
        let frame = Frame::read(input, 1)?;
        match frame.response {
            Response::FarmWatch {} => {
                watch.apply(&frame.buffers[0])?;
                return Ok(());
            }
            Response::Heartbeat {} => continue,
            Response::Error { code, .. } => bail!("watch refused: {code}"),
            _ => bail!("unexpected watch response"),
        }
    }
}

fn audit_png_sequence(out_dir: &Path, frames: u32, width: u32, height: u32) -> Result<Vec<String>> {
    let entries = fs::read_dir(out_dir)?.collect::<std::io::Result<Vec<_>>>()?;
    let png_count = entries
        .iter()
        .filter(|e| e.path().extension().is_some_and(|ext| ext == "png"))
        .count();
    ensure!(
        png_count == frames as usize,
        "expected {frames} PNGs in {}, found {png_count}",
        out_dir.display()
    );
    let mut hashes = Vec::with_capacity(frames as usize);
    for idx in 1..=frames {
        let data = fs::read(out_dir.join(format!("frame_{idx:04}.png")))?;
        let decoded = image::load_from_memory_with_format(&data, ImageFormat::Png)?;
        ensure!(
            (decoded.width(), decoded.height()) == (width, height),
            "frame {idx} dimensions {}x{} != {width}x{height}",
            decoded.width(),
            decoded.height()
        );
        hashes.push(format!("{:x}", Sha256::digest(&data)));
    }
    Ok(hashes)
}

fn write_noise_png(path: &Path, dim: u32, seed: u64) -> Result<u64> {
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    let img = RgbImage::from_fn(dim, dim, |x, y| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let mix = state
            .wrapping_add(u64::from(x).wrapping_mul(0x517C_C1B7_2722_0A95))
            .wrapping_add(u64::from(y).wrapping_mul(0x94D0_49BB_1331_11EB));
        Rgb([mix as u8, (mix >> 8) as u8, (mix >> 16) as u8])
    });
    img.save_with_format(path, ImageFormat::Png)
        .with_context(|| format!("encode PNG {}", path.display()))?;
    Ok(fs::metadata(path)?.len())
}

fn build_textured_blend(
    env: &IsolatedHome,
    session: &str,
    work_dir: &Path,
    tex_count: usize,
    tex_dim: u32,
    frames: u32,
) -> Result<(PathBuf, u64)> {
    fs::create_dir_all(work_dir)?;
    let mut names = Vec::with_capacity(tex_count);
    for idx in 0..tex_count {
        let file = work_dir.join(format!("noise_{idx:02}.png"));
        write_noise_png(&file, tex_dim, 0xA5A5_0001_u64 + idx as u64 * 7919)?;
        names.push(file.to_string_lossy().into_owned());
    }
    let blend = work_dir.join("heavy_scene.blend");
    let script = work_dir.join("heavy_scene.blood");
    fs::write(&script, crate::workloads::textured_blood(frames, &names, &blend))?;
    let script_str = script.to_string_lossy().into_owned();
    env.ba_ok(session, &["session.reset"], &[])?;
    env.ba_ok(session, &["run", &script_str, "--no-qa"], &[])?;
    let size = fs::metadata(&blend)?.len();
    Ok((blend, size))
}

fn calibrate_cpu_samples(
    env: &IsolatedHome,
    session: &str,
    probe_dir: &Path,
    width: u32,
    height: u32,
    target_ms: f64,
    max_samples: u32,
) -> Result<u32> {
    fs::create_dir_all(probe_dir)?;
    let probe_png = probe_dir.join("probe.png");
    let probe_str = probe_png.to_string_lossy().into_owned();
    let base_spp = 128u32;
    let w_s = width.to_string();
    let h_s = height.to_string();
    let spp_s = base_spp.to_string();
    // Warm the daemon renderer worker once, then measure a warm frame on the daemon.
    let _ = env.ba_json(
        session,
        &[
            "--daemon",
            "render.frame",
            "--device",
            "CPU",
            "--width",
            &w_s,
            "--height",
            &h_s,
            "--samples",
            "4",
            "--path",
            &probe_str,
        ],
        &[],
    )?;
    // Measure 3 warm frames and take the median so a single background-noise
    // spike on a many-core host does not under-estimate `samples` and let Home
    // drain the queue before remote/high-RTT workers finish staging.
    let mut probes = Vec::with_capacity(3);
    for _ in 0..3 {
        let t0 = Instant::now();
        let receipt = env.ba_json(
            session,
            &[
                "--daemon",
                "render.frame",
                "--device",
                "CPU",
                "--width",
                &w_s,
                "--height",
                &h_s,
                "--samples",
                &spp_s,
                "--path",
                &probe_str,
            ],
            &[],
        )?;
        let ms = receipt["render_ms"]
            .as_f64()
            .unwrap_or_else(|| t0.elapsed().as_secs_f64() * 1000.0)
            .max(4.0);
        probes.push(ms);
    }
    let measured_ms = median_f64(&mut probes);
    Ok(scale_cpu_samples(target_ms, measured_ms, base_spp, max_samples))
}

fn median_f64(values: &mut [f64]) -> f64 {
    assert!(!values.is_empty(), "median requires at least one value");
    values.sort_by(f64::total_cmp);
    let mid = values.len() / 2;
    if values.len().is_multiple_of(2) {
        (values[mid - 1] + values[mid]) * 0.5
    } else {
        values[mid]
    }
}

fn scale_cpu_samples(target_ms: f64, measured_ms: f64, base_spp: u32, max_samples: u32) -> u32 {
    let clamped_ms = measured_ms.max(4.0);
    let scaled = ((target_ms / clamped_ms) * f64::from(base_spp)).round() as u32;
    scaled.clamp(16, max_samples)
}

fn find_file_recursive(dir: &Path, target_name: &str, max_depth: usize) -> Option<PathBuf> {
    if max_depth == 0 {
        return None;
    }
    let entries = fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_file() && path.file_name().and_then(|n| n.to_str()) == Some(target_name) {
            return Some(path);
        }
        if path.is_dir()
            && let Some(found) = find_file_recursive(&path, target_name, max_depth - 1)
        {
            return Some(found);
        }
    }
    None
}

fn receipt_metric(receipt: &Value, key: &str) -> Option<u64> {
    receipt.get(key).and_then(Value::as_u64).or_else(|| {
        receipt
            .pointer(&format!("/detail/{key}"))
            .and_then(Value::as_u64)
    })
}

fn lane_verified_frames(job: &Value, worker_id: &str) -> u64 {
    let prefix = &worker_id[..worker_id.len().min(16)];
    job["lanes"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|l| {
            l["id"]
                .as_str()
                .is_some_and(|id| id == worker_id || id.starts_with(prefix))
        })
        .and_then(|l| l["verified"].as_u64())
        .unwrap_or(0)
}

fn local_cpu_worker_spec(ba_bin: &str, name: &str) -> Worker {
    Worker {
        name: name.to_owned(),
        transport: "local".into(),
        host: "local".into(),
        ba_bin: ba_bin.to_owned(),
        device: "CPU".into(),
        faults: Vec::new(),
    }
}

#[cfg(target_os = "linux")]
const LINUX_UDP_NAT_GUARD_C: &str = r#"
#define _GNU_SOURCE
#include <arpa/inet.h>
#include <dlfcn.h>
#include <netinet/in.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/types.h>

static uint16_t g_allowed_ports[64];
static size_t g_allowed_count = 0;

__attribute__((constructor)) static void init_nat_guard(void) {
    const char *env = getenv("BA_CHAOS_PROXY_UPSTREAM_PORTS");
    if (!env || !*env) return;
    char buf[1024];
    strncpy(buf, env, sizeof(buf) - 1);
    buf[sizeof(buf) - 1] = '\0';
    char *save = NULL;
    for (char *tok = strtok_r(buf, ",", &save); tok && g_allowed_count < 64;
         tok = strtok_r(NULL, ",", &save)) {
        long p = strtol(tok, NULL, 10);
        if (p > 0 && p <= 65535) {
            g_allowed_ports[g_allowed_count++] = (uint16_t)p;
        }
    }
}

static int is_blocked_loopback_udp(const void *name, socklen_t namelen) {
    if (g_allowed_count == 0 || !name || namelen < (socklen_t)sizeof(struct sockaddr_in)) {
        return 0;
    }
    const struct sockaddr *sa = (const struct sockaddr *)name;
    if (sa->sa_family != AF_INET) {
        return 0;
    }
    const struct sockaddr_in *sin = (const struct sockaddr_in *)name;
    if (ntohl(sin->sin_addr.s_addr) != INADDR_LOOPBACK) {
        return 0;
    }
    uint16_t port = ntohs(sin->sin_port);
    for (size_t i = 0; i < g_allowed_count; i++) {
        if (g_allowed_ports[i] == port) {
            return 0;
        }
    }
    return 1;
}

static size_t iov_total(const struct msghdr *msg) {
    size_t sum = 0;
    for (size_t i = 0; i < (size_t)msg->msg_iovlen; i++) {
        sum += msg->msg_iov[i].iov_len;
    }
    return sum;
}

ssize_t sendto(int fd, const void *buf, size_t len, int flags,
               const struct sockaddr *dest_addr, socklen_t addrlen) {
    static ssize_t (*real_sendto)(int, const void *, size_t, int,
                                  const struct sockaddr *, socklen_t) = NULL;
    if (!real_sendto) real_sendto = dlsym(RTLD_NEXT, "sendto");
    if (is_blocked_loopback_udp(dest_addr, addrlen)) {
        return (ssize_t)len;
    }
    return real_sendto(fd, buf, len, flags, dest_addr, addrlen);
}

ssize_t sendmsg(int fd, const struct msghdr *msg, int flags) {
    static ssize_t (*real_sendmsg)(int, const struct msghdr *, int) = NULL;
    if (!real_sendmsg) real_sendmsg = dlsym(RTLD_NEXT, "sendmsg");
    if (msg && is_blocked_loopback_udp(msg->msg_name, msg->msg_namelen)) {
        return (ssize_t)iov_total(msg);
    }
    return real_sendmsg(fd, msg, flags);
}

int sendmmsg(int fd, struct mmsghdr *msgvec, unsigned int vlen, int flags) {
    static ssize_t (*real_sendmsg)(int, const struct msghdr *, int) = NULL;
    static int (*real_sendmmsg)(int, struct mmsghdr *, unsigned int, int) = NULL;
    if (!real_sendmsg) real_sendmsg = dlsym(RTLD_NEXT, "sendmsg");
    if (!real_sendmmsg) real_sendmmsg = dlsym(RTLD_NEXT, "sendmmsg");
    if (g_allowed_count == 0) {
        return real_sendmmsg(fd, msgvec, vlen, flags);
    }
    unsigned int sent = 0;
    for (unsigned int i = 0; i < vlen; i++) {
        struct msghdr *m = &msgvec[i].msg_hdr;
        if (is_blocked_loopback_udp(m->msg_name, m->msg_namelen)) {
            msgvec[i].msg_len = (unsigned int)iov_total(m);
            sent++;
        } else {
            ssize_t n = real_sendmsg(fd, m, flags);
            if (n < 0) {
                return sent > 0 ? (int)sent : -1;
            }
            msgvec[i].msg_len = (unsigned int)n;
            sent++;
        }
    }
    return (int)sent;
}
"#;

#[cfg(target_os = "linux")]
fn build_linux_udp_nat_guard(dir: &Path) -> Option<PathBuf> {
    fs::create_dir_all(dir).ok()?;
    let src = dir.join("nat_guard.c");
    let so = dir.join("libba_chaos_nat_guard.so");
    fs::write(&src, LINUX_UDP_NAT_GUARD_C).ok()?;
    let status = Command::new("cc")
        .args(["-O2", "-shared", "-fPIC"])
        .arg(&src)
        .arg("-ldl")
        .arg("-o")
        .arg(&so)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .ok()?;
    (status.success() && so.is_file()).then_some(so)
}

fn rewrite_worker_routes_to_proxy(workers_json_path: &Path, proxy_port: u16) -> Result<u16> {
    let raw = fs::read(workers_json_path)
        .with_context(|| format!("read {}", workers_json_path.display()))?;
    let mut doc: Value = serde_json::from_slice(&raw).context("parse worker trust JSON")?;
    let mut home_port = None;
    rewrite_loopback_strings(&mut doc, proxy_port, &mut home_port);
    let found = home_port.context("no loopback Home route found in workers.json")?;
    let encoded = serde_json::to_vec_pretty(&doc)?;
    write_private_file(workers_json_path, &encoded)?;
    Ok(found)
}

fn rewrite_loopback_strings(node: &mut Value, proxy_port: u16, found: &mut Option<u16>) {
    match node {
        Value::String(s) => {
            if let Some(port_str) = s.strip_prefix("127.0.0.1:")
                && let Ok(port) = port_str.parse::<u16>()
                && port != 0
            {
                if found.is_none() {
                    *found = Some(port);
                }
                *s = format!("127.0.0.1:{proxy_port}");
            }
        }
        Value::Array(items) => {
            for item in items {
                rewrite_loopback_strings(item, proxy_port, found);
            }
        }
        Value::Object(map) => {
            for val in map.values_mut() {
                rewrite_loopback_strings(val, proxy_port, found);
            }
        }
        _ => {}
    }
}

/// G1 (`async_late_join_p2p_swarm`):
/// Worker 1 connects and stages solo while Worker 2 is offline; Worker 2 boots
/// and joins 5-15s later during the active run -> dynamic `Message::Swarm`
/// upgrade pushes out-of-band, Worker 2 pulls chunks over `baku/seed/1`
/// (`peer_bytes_transferred > 0`, `p2p_saved_bytes > 0`), and Home uploads ~1x
/// instead of 2x.
pub fn async_late_join_p2p_swarm(h: &Harness) -> Result<Value> {
    let env = IsolatedHome::new(h, "ba-g1-", "CPU", false, false)?;
    // Size the frame count and resolution like G3 so Cycles adaptive sampling
    // cannot cap per-frame CPU time far below `target_ms` on 64C/128T hosts
    // and drain the queue before the 5.3s staggered late worker joins, pulls
    // P2P chunks, and commits verified frames. `calibrate_cpu_samples` scales
    // `samples` down proportionally on smaller hosts.
    let frames = 72u32;
    let (width, height) = (1024u32, 768u32);
    let scene_dir = env.base.join("assets/g1-scene");
    let (_blend, blend_bytes) = build_textured_blend(&env, "chaos", &scene_dir, 5, 1024, frames)?;
    ensure!(
        blend_bytes >= 12 << 20,
        "expected multi-chunk textured scene (>= 12 MiB), got {blend_bytes} bytes"
    );

    let samples = calibrate_cpu_samples(
        &env,
        "chaos",
        &scene_dir.join("probe"),
        width,
        height,
        1200.0,
        65536,
    )?;

    let early = Lane::prepare(
        &local_cpu_worker_spec(&env.ba_bin, "g1-early"),
        true,
        env.deadline,
    )?;
    let late = Lane::prepare(
        &local_cpu_worker_spec(&env.ba_bin, "g1-late"),
        true,
        env.deadline,
    )?;
    struct LaneCleanup<'a>(&'a [Lane]);
    impl Drop for LaneCleanup<'_> {
        fn drop(&mut self) {
            for lane in self.0 {
                let _ = lane.cleanup();
            }
        }
    }
    let lanes = [early, late];
    let _cleanup = LaneCleanup(&lanes);

    let ticket_early = env.ba_ok("chaos", &["worker", "host", &lanes[0].id], &[])?;
    let ticket_late = env.ba_ok("chaos", &["worker", "host", &lanes[1].id], &[])?;
    lanes[0].join(ticket_early.trim())?;
    env.wait_workers_idle(std::slice::from_ref(&lanes[0].id), Duration::from_secs(30))?;

    let out_dir = h.root.join("g1-out");
    let mut watch = env.subscribe_watch()?;
    let _ = watch
        .next()
        .context("missing initial G1 watch snapshot")??;

    let render_args = vec![
        "render.sequence".to_owned(),
        "--out_dir".into(),
        out_dir.to_string_lossy().into_owned(),
        "--frame_start".into(),
        "1".into(),
        "--frame_end".into(),
        frames.to_string(),
        "--width".into(),
        width.to_string(),
        "--height".into(),
        height.to_string(),
        "--samples".into(),
        samples.to_string(),
        "--chunk_size".into(),
        "1".into(),
        "--device".into(),
        "CPU".into(),
        "--farm_calibration".into(),
        "off".into(),
        "--detail".into(),
    ];
    let mut render = env.spawn_render("chaos", &render_args, &[])?;

    let mut early_staged_at: Option<Instant> = None;
    let mut solo_home_bytes = 0u64;
    let stage_deadline = Instant::now() + Duration::from_secs(45);
    while Instant::now() < stage_deadline {
        env.check()?;
        if let Ok(snap) = env.status_snapshot()
            && let Some(ws) = snap["workers"].as_array()
            && let Some(w1) = ws.iter().find(|w| w["id"] == lanes[0].id)
        {
            let state = w1["state"].as_str().unwrap_or("");
            let sent = snap["jobs"]
                .as_array()
                .and_then(|j| j.first())
                .and_then(|j| j["home_bytes_sent"].as_u64())
                .unwrap_or(0);
            if matches!(state, "staging" | "rendering") && early_staged_at.is_none() {
                early_staged_at = Some(Instant::now());
            }
            if state == "rendering" && sent >= blend_bytes / 2 {
                solo_home_bytes = sent;
                break;
            }
        }
        ensure!(
            !render.finished()?,
            "G1 render finished before late worker boot skew window"
        );
        env.pause(Duration::from_millis(40))?;
    }
    let staged_start = early_staged_at.context("early worker never entered staging")?;
    while staged_start.elapsed() < Duration::from_millis(5300) {
        ensure!(
            !render.finished()?,
            "G1 render finished at {:.2}s before 5s staggered late-join delay (frames={frames}, samples={samples}, solo_home_bytes={solo_home_bytes})",
            staged_start.elapsed().as_secs_f64()
        );
        env.pause(Duration::from_millis(80))?;
    }
    let late_join_skew_s = staged_start.elapsed().as_secs_f64();
    ensure!(
        (5.0..=15.0).contains(&late_join_skew_s),
        "late join skew {late_join_skew_s:.3}s outside 5-15s target window"
    );

    lanes[1].join(ticket_late.trim())?;

    let mut max_peer_bytes = 0u64;
    let mut max_p2p_saved = 0u64;
    let mut max_home_sent = solo_home_bytes;
    let mut max_link_seed_bytes = 0u64;
    while !render.finished()? {
        if let Some(Ok(snap)) = watch.next() {
            for job in &snap.jobs {
                if job.session == "chaos" && job.total == frames {
                    max_peer_bytes = max_peer_bytes.max(job.peer_bytes_transferred);
                    max_p2p_saved = max_p2p_saved.max(job.p2p_saved_bytes);
                }
            }
            for link in &snap.links {
                if link.kind.contains("p2p") || link.kind.contains("seed") {
                    max_link_seed_bytes = max_link_seed_bytes.max(link.bytes_transferred);
                }
            }
        }
    }

    let receipt = render.wait_json()?;
    env.pause(Duration::from_millis(200))?;
    let hashes = audit_png_sequence(&out_dir, frames, width, height)?;

    let mut late_rendered_frames = 0u64;
    if let Ok(final_snap) = env.status_snapshot()
        && let Some(job) = final_snap["jobs"].as_array().and_then(|j| j.first())
    {
        max_peer_bytes = max_peer_bytes.max(job["peer_bytes_transferred"].as_u64().unwrap_or(0));
        max_p2p_saved = max_p2p_saved.max(job["p2p_saved_bytes"].as_u64().unwrap_or(0));
        max_home_sent = max_home_sent.max(job["home_bytes_sent"].as_u64().unwrap_or(0));
        late_rendered_frames = lane_verified_frames(job, &lanes[1].id);
    }

    let peer_bytes = receipt_metric(&receipt, "peer_bytes_transferred")
        .unwrap_or(0)
        .max(max_peer_bytes);
    let p2p_saved = receipt_metric(&receipt, "p2p_saved_bytes")
        .unwrap_or(0)
        .max(max_p2p_saved);
    let home_sent = receipt_metric(&receipt, "home_bytes_sent")
        .unwrap_or(0)
        .max(max_home_sent);
    let baseline_payload = solo_home_bytes.max(blend_bytes);
    let upload_ratio = home_sent as f64 / baseline_payload as f64;

    ensure!(
        peer_bytes > 0 && p2p_saved > 0,
        "expected dynamic Message::Swarm P2P transfer > 0, got peer_bytes={peer_bytes}, p2p_saved={p2p_saved} (frames={frames}, samples={samples}, late_join_skew_s={late_join_skew_s:.2}, late_worker_frames={late_rendered_frames}, home_sent={home_sent}, solo_home_bytes={solo_home_bytes})"
    );
    ensure!(
        late_rendered_frames > 0,
        "late-joining worker did not commit any verified frames"
    );
    ensure!(
        upload_ratio < 1.35,
        "Home uploaded {upload_ratio:.3}x scene payload ({home_sent} vs {baseline_payload}), expected ~1.0x instead of 2.0x"
    );

    Ok(json!({
        "late_join_skew_s": late_join_skew_s,
        "scene_blend_bytes": blend_bytes,
        "solo_stage_home_bytes": solo_home_bytes,
        "home_bytes_sent": home_sent,
        "home_upload_multiplier": upload_ratio,
        "peer_bytes_transferred": peer_bytes,
        "p2p_saved_bytes": p2p_saved,
        "p2p_link_bytes": max_link_seed_bytes,
        "late_worker_frames": late_rendered_frames,
        "frames_audited": hashes.len(),
        "samples": samples,
    }))
}

/// G2 (`cloud_only_and_crosscheck_fault`):
/// Home runs strictly CPU-only (`gpu = off`); `--cloud-only` skips Home frame
/// rendering (`home_frames == 0`), performs cloud-to-cloud ordinal-0 strict
/// calibration cross-check across 2 ephemeral cloud workers, kills 1 cloud
/// worker mid-render, and verifies the survivor completes 100% of frames.
pub fn cloud_only_and_crosscheck_fault(h: &Harness) -> Result<Value> {
    let env = IsolatedHome::new(h, "ba-g2-", "CPU", false, false)?;
    let frames = 20u32;
    let (width, height) = (384u32, 256u32);
    let scene_dir = env.base.join("assets/g2-scene");
    let (_blend, _blend_bytes) = build_textured_blend(&env, "chaos", &scene_dir, 1, 256, frames)?;
    let samples = calibrate_cpu_samples(
        &env,
        "chaos",
        &scene_dir.join("probe"),
        width,
        height,
        380.0,
        8192,
    )?;

    let issue_cloud_invite = || -> Result<(String, String)> {
        let raw = env.admin_ok(&["invite", "chaos", "600"])?;
        let parsed: Value = serde_json::from_str(raw.trim()).context("parse cloud invite JSON")?;
        let id = parsed["id"]
            .as_str()
            .context("invite missing id")?
            .to_owned();
        let token = parsed["token"]
            .as_str()
            .context("invite missing token")?
            .to_owned();
        Ok((id, token))
    };

    let (id1, tok1) = issue_cloud_invite()?;
    let mut cloud1 = EphemeralCloudWorker::spawn(&env.daemon_bin, "CPU", id1.clone(), &tok1)?;

    let wait_invite_idle = |invite_id: &str| -> Result<()> {
        let until = Instant::now() + Duration::from_secs(30);
        loop {
            env.check()?;
            let state = env.admin_ok(&["inspect", invite_id])?;
            if state.trim() == "idle" {
                return Ok(());
            }
            ensure!(
                Instant::now() < until,
                "ephemeral cloud invite {invite_id} stayed {}",
                state.trim()
            );
            env.pause(Duration::from_millis(100))?;
        }
    };
    wait_invite_idle(&id1)?;

    // Single cloud worker with --cloud-only --farm_calibration strict must fail closed.
    let single_out = h.root.join("g2-single-reject");
    let single_res = env.ba_session(
        "chaos",
        &[
            "render.sequence",
            "--invite",
            &id1,
            "--cloud-only",
            "--farm_calibration",
            "strict",
            "--frame_start",
            "1",
            "--frame_end",
            "4",
            "--width",
            &width.to_string(),
            "--height",
            &height.to_string(),
            "--samples",
            "8",
            "--out_dir",
            &single_out.to_string_lossy(),
        ],
        &[],
    )?;
    ensure!(
        !single_res.success,
        "single-worker --cloud-only --farm_calibration strict unexpectedly succeeded"
    );

    let (id2, tok2) = issue_cloud_invite()?;
    let mut cloud2 = EphemeralCloudWorker::spawn(&env.daemon_bin, "CPU", id2.clone(), &tok2)?;
    wait_invite_idle(&id2)?;

    let out_dir = h.root.join("g2-out");
    let mut watch = env.subscribe_watch()?;
    let _ = watch
        .next()
        .context("missing initial G2 watch snapshot")??;

    let invites_csv = format!("{id1},{id2}");
    let render_args = vec![
        "render.sequence".to_owned(),
        "--invite".into(),
        invites_csv,
        "--cloud-only".into(),
        "--farm_calibration".into(),
        "strict".into(),
        "--out_dir".into(),
        out_dir.to_string_lossy().into_owned(),
        "--frame_start".into(),
        "1".into(),
        "--frame_end".into(),
        frames.to_string(),
        "--width".into(),
        width.to_string(),
        "--height".into(),
        height.to_string(),
        "--samples".into(),
        samples.to_string(),
        "--chunk_size".into(),
        "1".into(),
        "--detail".into(),
    ];
    let mut render = env.spawn_render("chaos", &render_args, &[])?;

    let mut killed_mid_render = false;
    let mut killed_at_verified = 0u32;
    let mut home_leased_any = false;
    let mut max_active_cloud = 0usize;
    let mut final_owners: BTreeMap<String, usize> = BTreeMap::new();

    while !render.finished()? {
        let Some(item) = watch.next() else {
            break;
        };
        let snap = item?;
        for node in &snap.nodes {
            if node.role == "home" && !node.leased_frames.is_empty() {
                home_leased_any = true;
            }
        }
        let active_cloud = snap
            .nodes
            .iter()
            .filter(|n| n.role == "cloud" && n.state == "rendering" && !n.leased_frames.is_empty())
            .count();
        max_active_cloud = max_active_cloud.max(active_cloud);

        if let Some(job) = snap
            .jobs
            .iter()
            .find(|j| j.session == "chaos" && j.total == frames)
        {
            if !killed_mid_render
                && job.stage == "render"
                && job.verified >= 3
                && job.verified + 3 < job.total
                && active_cloud >= 1
            {
                killed_at_verified = job.verified;
                cloud1.kill_abruptly();
                let _ = env.admin_ok(&["health", &cloud1.invite_id, "terminated"]);
                killed_mid_render = true;
            }

            final_owners.clear();
            for f in &job.frames {
                if f.state == 2
                    && let Some(node) = snap.nodes.get(f.owner as usize)
                {
                    *final_owners.entry(node.role.clone()).or_default() += 1;
                }
            }
        }
    }

    let receipt = render.wait_json()?;
    let hashes = audit_png_sequence(&out_dir, frames, width, height)?;

    env.pause(Duration::from_millis(200))?;
    let mut home_frames_prov = 0usize;
    let mut cloud_frames_prov = 0usize;
    let mut retries_observed = 0u64;
    if let Ok(snap) = env.status_snapshot()
        && let Some(job) = snap["jobs"].as_array().and_then(|j| j.first())
    {
        retries_observed = job["retries"].as_u64().unwrap_or(0);
        home_frames_prov = job["home_frames"].as_u64().unwrap_or(0) as usize;
        cloud_frames_prov = job["lanes"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|l| l["verified"].as_u64())
            .sum::<u64>() as usize;
    }
    cloud2.kill_abruptly();

    let home_frames = home_frames_prov.max(*final_owners.get("home").unwrap_or(&0));
    ensure!(
        !home_leased_any && home_frames == 0,
        "--cloud-only leaked work to Home (home_leased={home_leased_any}, home_frames={home_frames})"
    );
    ensure!(
        killed_mid_render,
        "did not trigger mid-render cloud worker kill before completion"
    );
    ensure!(
        receipt_metric(&receipt, "frames_rendered") == Some(u64::from(frames)),
        "survivor did not complete 100% of frames: {receipt}"
    );

    Ok(json!({
        "single_worker_strict_rejected": true,
        "home_cpu_only": true,
        "home_frames": home_frames,
        "cloud_frames_provenance": cloud_frames_prov,
        "max_active_cloud_workers": max_active_cloud,
        "killed_mid_render": killed_mid_render,
        "killed_at_verified": killed_at_verified,
        "retries": retries_observed,
        "frames_audited": hashes.len(),
        "samples": samples,
    }))
}

/// G10 (`cloud_in_dc_remote_run`):
/// Three ephemeral cloud workers run a one-shot in-DC `ba run --cloud-only`
/// (packed Blood script bundle -> baked scene + BASIM001 pinned in worker CAS)
/// and render 3 frames back through the pinned manifest. Verifies valid
/// non-black PNGs, zero Home bake bytes in both directions, zero Home render
/// scene bytes, active pod-to-pod transfer, and fail-closed behavior without
/// any live worker.
pub fn cloud_in_dc_remote_run(h: &Harness) -> Result<Value> {
    let env = IsolatedHome::new(h, "ba-g10-", "CPU", false, false)?;
    let frames = 3u32;
    let (width, height) = (128u32, 96u32);
    let work = env.base.join("assets/g10");
    fs::create_dir_all(&work)?;
    let script = work.join("remote_scene.blood");
    fs::write(&script, crate::workloads::synthetic_blood(frames))?;
    let script_str = script.to_string_lossy().into_owned();

    let issue_cloud_invite = || -> Result<(String, String)> {
        let raw = env.admin_ok(&["invite", "chaos", "600"])?;
        let parsed: Value = serde_json::from_str(raw.trim()).context("parse cloud invite JSON")?;
        let id = parsed["id"]
            .as_str()
            .context("invite missing id")?
            .to_owned();
        let token = parsed["token"]
            .as_str()
            .context("invite missing token")?
            .to_owned();
        Ok((id, token))
    };
    let wait_invite_idle = |invite_id: &str| -> Result<()> {
        let until = Instant::now() + Duration::from_secs(30);
        loop {
            env.check()?;
            let state = env.admin_ok(&["inspect", invite_id])?;
            if state.trim() == "idle" {
                return Ok(());
            }
            ensure!(
                Instant::now() < until,
                "ephemeral cloud invite {invite_id} stayed {}",
                state.trim()
            );
            env.pause(Duration::from_millis(100))?;
        }
    };

    // Fail closed with a valid invite but zero live workers: no Home fallback,
    // no output frames.
    let (dead_id, _dead_tok) = issue_cloud_invite()?;
    env.admin_ok(&["health", &dead_id, "terminated"])?;
    let fail_out = h.root.join("g10-fail-closed");
    let failed = env.ba_session(
        "chaos",
        &[
            "run",
            &script_str,
            "--invite",
            &dead_id,
            "--cloud-only",
            "--frame_start",
            "1",
            "--frame_end",
            &frames.to_string(),
            "--width",
            &width.to_string(),
            "--height",
            &height.to_string(),
            "--samples",
            "2",
            "--out_dir",
            &fail_out.to_string_lossy(),
        ],
        &[],
    )?;
    ensure!(
        !failed.success,
        "cloud-only ba run without live workers unexpectedly succeeded"
    );
    ensure!(
        !fail_out.exists()
            || !fs::read_dir(&fail_out)?
                .flatten()
                .any(|e| e.path().extension().is_some_and(|x| x == "png")),
        "fail-closed cloud-only ba run leaked PNG frames"
    );

    let mut ids = Vec::new();
    let mut workers = Vec::new();
    for _ in 0..3 {
        let (id, token) = issue_cloud_invite()?;
        let worker = EphemeralCloudWorker::spawn(&env.daemon_bin, "CPU", id.clone(), &token)?;
        wait_invite_idle(&id)?;
        ids.push(id);
        workers.push(worker);
    }

    let out_dir = h.root.join("g10-out");
    let invites_csv = ids.join(",");
    let receipt = env.ba_session(
        "chaos",
        &[
            "run",
            &script_str,
            "--invite",
            &invites_csv,
            "--cloud-only",
            "--frame_start",
            "1",
            "--frame_end",
            &frames.to_string(),
            "--width",
            &width.to_string(),
            "--height",
            &height.to_string(),
            "--samples",
            "2",
            "--out_dir",
            &out_dir.to_string_lossy(),
        ],
        &[],
    )?;
    ensure!(
        receipt.success,
        "three-pod in-DC remote ba run failed ({:?}): {}",
        receipt.status_code,
        redact_diagnostic(&receipt.stdout, &receipt.stderr)
    );
    let run_json: Value =
        serde_json::from_str(&receipt.stdout).context("invalid remote ba run JSON receipt")?;
    ensure!(
        run_json["ok"] == true && run_json["remote"] == true,
        "remote ba run receipt not ok/remote: {run_json}"
    );
    ensure!(
        run_json
            .pointer("/sequence/frames_rendered")
            .and_then(Value::as_u64)
            == Some(u64::from(frames)),
        "remote ba run did not render {frames} frames: {run_json}"
    );
    let hashes = audit_png_sequence(&out_dir, frames, width, height)?;
    for idx in 1..=frames {
        let img = image::open(out_dir.join(format!("frame_{idx:04}.png")))?.into_rgb8();
        ensure!(
            img.pixels().any(|p| p[0].max(p[1]).max(p[2]) > 8),
            "frame {idx} is black"
        );
    }

    let home_bake_bytes_sent = run_json["home_bake_bytes_sent"]
        .as_u64()
        .context("receipt missing home_bake_bytes_sent")?;
    let home_bake_bytes_recv = run_json["home_bake_bytes_recv"]
        .as_u64()
        .context("receipt missing home_bake_bytes_recv")?;
    ensure!(
        home_bake_bytes_sent == 0 && home_bake_bytes_recv == 0,
        "Home bake bytes must be zero in both directions, got sent={home_bake_bytes_sent} recv={home_bake_bytes_recv}"
    );

    env.pause(Duration::from_millis(250))?;
    let snap = env.status_snapshot()?;
    let job = snap["jobs"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|j| j["session"] == "chaos" && j["total"] == frames && j["stage"] == "complete")
        .with_context(|| format!("missing completed in-DC run in status snapshot: {snap}"))?;
    let home_scene_bytes_sent = job["home_scene_bytes_sent"]
        .as_u64()
        .context("status job missing home_scene_bytes_sent")?;
    let peer_bytes_transferred = job["peer_bytes_transferred"]
        .as_u64()
        .context("status job missing peer_bytes_transferred")?;
    ensure!(
        home_scene_bytes_sent == 0,
        "Home render scene bytes sent must be zero, got {home_scene_bytes_sent}"
    );
    ensure!(
        peer_bytes_transferred > 0,
        "expected pod-to-pod transfer during pinned in-DC render, got 0"
    );

    for worker in &mut workers {
        worker.kill_abruptly();
    }
    for id in &ids {
        let _ = env.admin_ok(&["health", id, "terminated"]);
    }

    Ok(json!({
        "fail_closed_without_workers": true,
        "workers": ids.len(),
        "frames_audited": hashes.len(),
        "width": width,
        "height": height,
        "home_bake_bytes_sent": home_bake_bytes_sent,
        "home_bake_bytes_recv": home_bake_bytes_recv,
        "home_scene_bytes_sent": home_scene_bytes_sent,
        "peer_bytes_transferred": peer_bytes_transferred,
        "logical_bytes": run_json["logical_bytes"].as_u64().unwrap_or(0),
        "cas_new_bytes": run_json["cas_new_bytes"].as_u64().unwrap_or(0),
        "cas_reused_bytes": run_json["cas_reused_bytes"].as_u64().unwrap_or(0),
        "input_bytes_uploaded": run_json["input_bytes_uploaded"].as_u64().unwrap_or(0),
        "sha256": hashes,
    }))
}
/// G3 (`high_rtt_bdp_and_ttl_renewal`):
/// Routes worker QUIC links through a 380 ms RTT (`350-420 ms`) bidirectional
/// UDP delay and uplink bandwidth shaper, verifying:
/// 1. High-BDP 6 MiB / 64 MiB QUIC windows stream multi-leaf (> 20 MiB) scene
///    bundles over ~380 ms RTT without mid-leaf stalls;
/// 2. Active-run `Message::Ping { active: [run] }` heartbeats renew `SwarmGrant`
///    `Fence` TTL across sustained slow-uplink transfers (exceeding the legacy
///    180s TTL ceiling in `Profile::Nightmare`) and a post-renewal late peer
///    still pulls 100% via P2P without expiring.
pub fn high_rtt_bdp_and_ttl_renewal(h: &Harness) -> Result<Value> {
    let env = IsolatedHome::new(h, "ba-g3-", "CPU", false, false)?;
    let nightmare = h.cfg.run.profile == Profile::Nightmare;
    let tex_count = if nightmare { 7 } else { 6 };
    // Size the frame and per-frame sample budget so a fast many-core Home
    // cannot drain the entire queue before the 380 ms RTT cohort completes
    // initial P2P staging and the post-renewal late peer joins.
    let total_frames = if nightmare { 160u32 } else { 96u32 };
    // Use 1024x768 so Cycles adaptive sampling cannot cap per-frame CPU time
    // far below `target_frame_ms` on 64C/128T hosts (where 512x384 finishes in
    // ~300 ms/frame even at >1000 spp); `calibrate_cpu_samples` scales `samples`
    // down proportionally on smaller hosts.
    let (width, height) = (1024u32, 768u32);
    let scene_dir = env.base.join("assets/g3-scene");
    let (_blend, blend_bytes) =
        build_textured_blend(&env, "chaos", &scene_dir, tex_count, 1024, total_frames)?;
    ensure!(
        blend_bytes >= 16 << 20,
        "expected >= 16 MiB multi-leaf scene for 6 MiB/64 MiB QUIC BDP test, got {blend_bytes}"
    );

    let renewal_target = if nightmare {
        Duration::from_secs(183)
    } else {
        Duration::from_secs(13)
    };
    let target_frame_ms = if nightmare { 2800.0 } else { 1500.0 };
    let samples = calibrate_cpu_samples(
        &env,
        "chaos",
        &scene_dir.join("probe"),
        width,
        height,
        target_frame_ms,
        262144,
    )?;

    let seed_a = Lane::prepare(
        &local_cpu_worker_spec(&env.ba_bin, "g3-seed-a"),
        true,
        env.deadline,
    )?;
    let seed_b = Lane::prepare(
        &local_cpu_worker_spec(&env.ba_bin, "g3-seed-b"),
        true,
        env.deadline,
    )?;
    let late_c = Lane::prepare(
        &local_cpu_worker_spec(&env.ba_bin, "g3-late-c"),
        true,
        env.deadline,
    )?;
    struct LaneCleanup<'a>(&'a [Lane]);
    impl Drop for LaneCleanup<'_> {
        fn drop(&mut self) {
            for lane in self.0 {
                let _ = lane.cleanup();
            }
        }
    }
    let lanes = [seed_a, seed_b, late_c];
    let _cleanup = LaneCleanup(&lanes);

    for lane in &lanes {
        let ticket = env.ba_ok("chaos", &["worker", "host", &lane.id], &[])?;
        lane.join(ticket.trim())?;
    }
    let all_ids: Vec<String> = lanes.iter().map(|l| l.id.clone()).collect();
    env.wait_workers_idle(&all_ids, Duration::from_secs(30))?;

    for lane in &lanes {
        lane.signal("KILL")?;
    }

    let home_port_raw = fs::read_to_string(env.base.join("state/farm/home.port"))
        .ok()
        .and_then(|s| s.trim().parse::<u16>().ok());
    let discover_port = {
        let raw = fs::read(lanes[0].root_path().join("config/baku/workers.json"))?;
        let mut doc: Value = serde_json::from_slice(&raw)?;
        let mut found = None;
        rewrite_loopback_strings(&mut doc, 1, &mut found);
        found
    };
    let home_port = home_port_raw
        .or(discover_port)
        .context("could not determine Home UDP port")?;
    let home_addr = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, home_port));
    let one_way = Duration::from_millis(190); // 380 ms RTT

    let proxy_a = UdpDelayProxy::start(home_addr, one_way, None)?;
    let proxy_b = UdpDelayProxy::start(home_addr, one_way, Some(2_500_000))?;
    let proxy_c = UdpDelayProxy::start(home_addr, one_way, Some(2_500_000))?;

    struct ChildGuard(Option<Child>);
    impl Drop for ChildGuard {
        fn drop(&mut self) {
            if let Some(mut c) = self.0.take() {
                let _ = c.kill();
                let _ = c.wait();
            }
        }
    }
    let upstream_ports: Vec<u16> = [&proxy_a, &proxy_b, &proxy_c]
        .into_iter()
        .flat_map(UdpDelayProxy::upstream_ports)
        .collect();
    let (_nat_home_guard, nat_enforced) = {
        #[cfg(target_os = "linux")]
        {
            if let Some(nat_so) = build_linux_udp_nat_guard(&env.base.join("nat")) {
                let ports_csv = upstream_ports
                    .iter()
                    .map(u16::to_string)
                    .collect::<Vec<_>>()
                    .join(",");
                let so_str = nat_so.to_string_lossy().into_owned();
                stop_broker(&env.rt, "TERM")?;
                // Ensure Home rebinds the exact saved UDP port so proxy_a/b/c reach it.
                write_private_file(
                    &env.base.join("state/farm/home.port"),
                    home_port.to_string().as_bytes(),
                )?;
                let mut home_cmd = env.command(
                    &env.daemon_bin,
                    &[
                        ("LD_PRELOAD", so_str.as_str()),
                        ("BA_CHAOS_PROXY_UPSTREAM_PORTS", ports_csv.as_str()),
                    ],
                );
                home_cmd
                    .args(["--farm-home", "--resume"])
                    .stdout(Stdio::null())
                    .stderr(Stdio::null());
                let mut restart_ms = crate::now_unix_ms();
                while crate::status_published_at_ms(&env.rt).is_some_and(|ts| ts >= restart_ms) {
                    std::thread::sleep(Duration::from_millis(1));
                    restart_ms = crate::now_unix_ms();
                }
                let mut child = home_cmd
                    .spawn()
                    .context("restart NAT-guarded Home broker")?;
                let wait_home = Instant::now() + Duration::from_secs(30);
                while crate::status_published_at_ms(&env.rt).is_none_or(|ts| ts < restart_ms)
                    || child.try_wait()?.is_some()
                {
                    ensure!(
                        child.try_wait()?.is_none(),
                        "NAT-guarded Home broker exited unexpectedly"
                    );
                    ensure!(
                        Instant::now() < wait_home,
                        "NAT-guarded Home broker startup timeout"
                    );
                    env.pause(Duration::from_millis(80))?;
                }
                (ChildGuard(Some(child)), true)
            } else {
                (ChildGuard(None), false)
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = &upstream_ports;
            (ChildGuard(None), false)
        }
    };

    rewrite_worker_routes_to_proxy(
        &lanes[0].root_path().join("config/baku/workers.json"),
        proxy_a.local_addr().port(),
    )?;
    rewrite_worker_routes_to_proxy(
        &lanes[1].root_path().join("config/baku/workers.json"),
        proxy_b.local_addr().port(),
    )?;
    rewrite_worker_routes_to_proxy(
        &lanes[2].root_path().join("config/baku/workers.json"),
        proxy_c.local_addr().port(),
    )?;

    // Start both `seed_a` and `seed_b` over 380 ms RTT proxies at t=0 so Home issues
    // an initial SwarmGrant (`swarm.is_some()` -> `INPUT_WINDOW = 16` high-BDP striping
    // across 6 MiB/64 MiB QUIC windows) and arms `Fence` from the start of the run.
    lanes[0].restart()?;
    lanes[1].restart()?;
    env.wait_workers_idle(&all_ids[..2], Duration::from_secs(45))?;

    let out_dir = h.root.join("g3-high-rtt-out");
    let render_args = vec![
        "render.sequence".to_owned(),
        "--out_dir".into(),
        out_dir.to_string_lossy().into_owned(),
        "--frame_start".into(),
        "1".into(),
        "--frame_end".into(),
        total_frames.to_string(),
        "--width".into(),
        width.to_string(),
        "--height".into(),
        height.to_string(),
        "--samples".into(),
        samples.to_string(),
        "--chunk_size".into(),
        "1".into(),
        "--device".into(),
        "CPU".into(),
        "--farm_calibration".into(),
        "off".into(),
        "--detail".into(),
    ];
    let run_started = Instant::now();
    let mut render = env.spawn_render("chaos", &render_args, &[])?;

    // Stage 1: Verify `seed_a` and `seed_b` stripe and cross-seed 100% of the >= 18 MiB
    // multi-leaf scene over their 380 ms RTT QUIC connections (`INPUT_WINDOW = 16`,
    // 6 MiB/64 MiB QUIC BDP windows) without stalling.
    let mut observed_rtt_ms: f64 = 0.0;
    let mut stage_elapsed_s: Option<f64> = None;
    let mut pre_renewal_peer_bytes = 0u64;
    let mut last_pb = 0u64;
    let mut last_both_rendering = false;
    let mut last_states = String::new();
    let stage_deadline = Instant::now() + Duration::from_secs(60);
    while Instant::now() < stage_deadline {
        env.check()?;
        if let Ok(snap) = env.status_snapshot()
            && let Some(ws) = snap["workers"].as_array()
        {
            for w in ws {
                if let Some(rtt) = w["rtt_ms"].as_f64() {
                    observed_rtt_ms = observed_rtt_ms.max(rtt);
                }
            }
            let both_rendering = all_ids[..2].iter().all(|id| {
                ws.iter()
                    .any(|w| w["id"] == *id && w["state"] == "rendering")
            });
            let pb = snap["jobs"]
                .as_array()
                .and_then(|j| j.first())
                .and_then(|j| j["peer_bytes_transferred"].as_u64())
                .unwrap_or(0);
            last_both_rendering = both_rendering;
            last_pb = last_pb.max(pb);
            last_states = all_ids[..2]
                .iter()
                .enumerate()
                .map(|(i, id)| {
                    let st = ws
                        .iter()
                        .find(|w| w["id"] == *id)
                        .and_then(|w| w["state"].as_str())
                        .unwrap_or("missing");
                    format!("s{i}={st}")
                })
                .collect::<Vec<_>>()
                .join(",");
            if both_rendering && pb >= blend_bytes / 2 {
                pre_renewal_peer_bytes = pb;
                stage_elapsed_s = Some(run_started.elapsed().as_secs_f64());
                break;
            }
        }
        if render.finished()? {
            let proxy_bytes = proxy_a.bytes_up()
                + proxy_a.bytes_down()
                + proxy_b.bytes_up()
                + proxy_b.bytes_down();
            anyhow::bail!(
                "G3 render finished at {:.1}s before high-RTT cohort finished initial P2P staging (observed_rtt_ms={observed_rtt_ms:.1}, pb={last_pb}, blend_bytes={blend_bytes}, both_rendering={last_both_rendering}, states=[{last_states}], proxy_bytes={proxy_bytes}, samples={samples})",
                run_started.elapsed().as_secs_f64()
            );
        }
        env.pause(Duration::from_millis(60))?;
    }
    let bdp_stage_s = stage_elapsed_s.with_context(|| {
        let proxy_bytes =
            proxy_a.bytes_up() + proxy_a.bytes_down() + proxy_b.bytes_up() + proxy_b.bytes_down();
        format!(
            "high-RTT cohort did not complete initial staging within 60s (observed_rtt_ms={observed_rtt_ms:.1}, pb={last_pb}, blend_bytes={blend_bytes}, both_rendering={last_both_rendering}, states=[{last_states}], proxy_bytes={proxy_bytes}, samples={samples})"
        )
    })?;
    let proxy_a_bytes =
        proxy_a.bytes_up() + proxy_a.bytes_down() + proxy_b.bytes_up() + proxy_b.bytes_down();
    let proxy_a_packets = proxy_a.packets_up()
        + proxy_a.packets_down()
        + proxy_b.packets_up()
        + proxy_b.packets_down();
    ensure!(
        proxy_a_packets >= 20,
        "expected delayed UDP packets through proxy, got {proxy_a_packets}"
    );
    if nat_enforced {
        ensure!(
            proxy_a_bytes >= (blend_bytes * 4) / 5,
            "NAT-enforced high-RTT UDP proxies carried only {proxy_a_bytes} bytes (< 80% of scene {blend_bytes}); rtt={observed_rtt_ms}"
        );
        ensure!(
            observed_rtt_ms >= 320.0,
            "expected QUIC RTT >= 320 ms through 380 ms delay proxy, observed {observed_rtt_ms:.1} ms"
        );
    }

    // Hold the active run across `renewal_target` (>= 13s in Quick/Standard; >= 183s > legacy
    // 180s TTL in Nightmare) while 5s `Message::Ping { active: [run] }` heartbeats renew Fence TTL.
    while run_started.elapsed() < renewal_target {
        ensure!(
            !render.finished()?,
            "G3 render finished at {:.1}s before {:.1}s TTL renewal target",
            run_started.elapsed().as_secs_f64(),
            renewal_target.as_secs_f64()
        );
        env.pause(Duration::from_millis(250))?;
    }

    // Stage 3: Bring `late_c` online over 380 ms RTT AFTER `renewal_target` (> 180s in Nightmare)
    // and verify `SwarmGrant` P2P seeding and frame rendering succeed with zero grant expiry.
    let late_join_at_s = run_started.elapsed().as_secs_f64();
    lanes[2].restart()?;

    while !render.finished()? {
        env.pause(Duration::from_millis(120))?;
    }
    let receipt = render.wait_json()?;
    env.pause(Duration::from_millis(200))?;
    audit_png_sequence(&out_dir, total_frames, width, height)?;

    let mut post_renewal_peer_bytes =
        receipt_metric(&receipt, "peer_bytes_transferred").unwrap_or(0);
    let mut seed_a_frames = 0u64;
    let mut seed_b_frames = 0u64;
    let mut late_c_frames = 0u64;
    if let Ok(snap) = env.status_snapshot()
        && let Some(job) = snap["jobs"].as_array().and_then(|j| j.first())
    {
        post_renewal_peer_bytes =
            post_renewal_peer_bytes.max(job["peer_bytes_transferred"].as_u64().unwrap_or(0));
        seed_a_frames = lane_verified_frames(job, &lanes[0].id);
        seed_b_frames = lane_verified_frames(job, &lanes[1].id);
        late_c_frames = lane_verified_frames(job, &lanes[2].id);
    }
    let total_proxy_bytes = proxy_a.bytes_up()
        + proxy_a.bytes_down()
        + proxy_b.bytes_up()
        + proxy_b.bytes_down()
        + proxy_c.bytes_up()
        + proxy_c.bytes_down();

    ensure!(
        post_renewal_peer_bytes >= pre_renewal_peer_bytes + (blend_bytes / 2),
        "post-renewal late peer did not pull full P2P scene (before={pre_renewal_peer_bytes}, after={post_renewal_peer_bytes})"
    );
    ensure!(
        seed_a_frames > 0 && seed_b_frames > 0 && late_c_frames > 0,
        "expected all 3 high-RTT workers to commit frames (a={seed_a_frames}, b={seed_b_frames}, c={late_c_frames})"
    );

    Ok(json!({
        "simulated_rtt_target_ms": 380,
        "observed_quic_rtt_ms": observed_rtt_ms,
        "scene_blend_bytes": blend_bytes,
        "bdp_primary_stage_s": bdp_stage_s,
        "bdp_primary_mb_per_s": (blend_bytes as f64 / 1_000_000.0) / bdp_stage_s.max(0.001),
        "bdp_proxy_a_bytes": proxy_a_bytes,
        "bdp_proxy_a_packets": proxy_a_packets,
        "total_proxy_bytes": total_proxy_bytes,
        "ttl_renewal_window_s": late_join_at_s,
        "exceeded_legacy_180s_ttl": late_join_at_s > 180.0,
        "pre_renewal_peer_bytes": pre_renewal_peer_bytes,
        "post_renewal_peer_bytes": post_renewal_peer_bytes,
        "worker_frames": {
            "seed_a": seed_a_frames,
            "seed_b": seed_b_frames,
            "late_c": late_c_frames,
        },
        "samples": samples,
    }))
}

/// G4 (`nonblocking_status_storm`):
/// Fires 60-96 concurrent and rapid `ba --session <name> status` calls while a
/// heavy foreground `render.sequence` actively occupies the session daemon,
/// asserting 100% exit 0 in `< 200 ms` (`p99 < 200 ms`, `max < 200 ms`, 0 hangs).
pub fn nonblocking_status_storm(h: &Harness) -> Result<Value> {
    let env = IsolatedHome::new(h, "ba-g4-", "CPU", false, false)?;
    let session = "g4-storm";
    let frames = 16u32;
    let (width, height) = (512u32, 384u32);
    let scene_dir = env.base.join("assets/g4-scene");
    let (_blend, _) = build_textured_blend(&env, session, &scene_dir, 1, 256, frames)?;
    // Ensure the session is warm on `ba-daemon` before launching the foreground sequence.
    env.ba_ok(session, &["--daemon", "session.ping"], &[])?;

    let samples = calibrate_cpu_samples(
        &env,
        session,
        &scene_dir.join("probe"),
        width,
        height,
        550.0,
        16384,
    )?;

    let out_dir = h.root.join("g4-out");
    let render_args = vec![
        "--daemon".to_owned(),
        "render.sequence".into(),
        "--out_dir".into(),
        out_dir.to_string_lossy().into_owned(),
        "--frame_start".into(),
        "1".into(),
        "--frame_end".into(),
        frames.to_string(),
        "--width".into(),
        width.to_string(),
        "--height".into(),
        height.to_string(),
        "--samples".into(),
        samples.to_string(),
        "--device".into(),
        "CPU".into(),
    ];
    let mut render = env.spawn_render(session, &render_args, &[])?;

    // Wait until `status` reports `running.command == "render.sequence"`.
    let active_deadline = Instant::now() + Duration::from_secs(20);
    loop {
        env.check()?;
        let status = env.ba_json(session, &["status"], &[])?;
        if status["running"]["command"].as_str() == Some("render.sequence") {
            break;
        }
        ensure!(
            !render.finished()?,
            "foreground render finished before status storm started"
        );
        ensure!(
            Instant::now() < active_deadline,
            "foreground render.sequence never appeared in running status"
        );
        env.pause(Duration::from_millis(25))?;
    }

    let workers = 4usize;
    let per_worker = match h.cfg.run.profile {
        Profile::Quick => 14,     // 56 calls
        Profile::Standard => 16,  // 64 calls
        Profile::Nightmare => 24, // 96 calls
    };

    let mut latencies_ms: Vec<f64> = Vec::with_capacity(workers * per_worker);
    let mut running_hits = 0usize;
    let mut failures = Vec::new();

    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            handles.push(scope.spawn(|| {
                let mut local_ms = Vec::with_capacity(per_worker);
                let mut local_running = 0usize;
                let mut local_errs = Vec::new();
                for _ in 0..per_worker {
                    match env.ba_session(session, &["status"], &[]) {
                        Ok(res) if res.success => {
                            let ms = res.elapsed.as_secs_f64() * 1000.0;
                            local_ms.push(ms);
                            match serde_json::from_str::<Value>(&res.stdout) {
                                Ok(v) => {
                                    if v["session_id"].as_str() != Some(session) {
                                        local_errs.push("wrong session_id".to_owned());
                                    }
                                    if v["entities"].as_u64().unwrap_or(0) < 3 {
                                        local_errs.push("missing entities in status".to_owned());
                                    }
                                    if v["running"]["command"].as_str() == Some("render.sequence") {
                                        local_running += 1;
                                    }
                                }
                                Err(e) => local_errs.push(format!("invalid JSON: {e}")),
                            }
                        }
                        Ok(res) => {
                            local_errs.push(format!(
                                "status exited {:?}: {}",
                                res.status_code,
                                redact_diagnostic(&res.stdout, &res.stderr)
                            ));
                        }
                        Err(e) => local_errs.push(format!("status error: {e}")),
                    }
                }
                (local_ms, local_running, local_errs)
            }));
        }
        for handle in handles {
            match handle.join() {
                Ok((ms, run_cnt, errs)) => {
                    latencies_ms.extend(ms);
                    running_hits += run_cnt;
                    failures.extend(errs);
                }
                Err(_) => failures.push("status storm worker thread panicked".into()),
            }
        }
    });

    let receipt = render.wait_json()?;
    audit_png_sequence(&out_dir, frames, width, height)?;
    ensure!(
        receipt_metric(&receipt, "frames_rendered") == Some(u64::from(frames)),
        "foreground render failed during status storm"
    );
    ensure!(
        failures.is_empty(),
        "status storm errors: {}",
        failures.join("; ")
    );
    let total_calls = latencies_ms.len();
    ensure!(
        total_calls >= 50,
        "expected >= 50 status calls, completed {total_calls}"
    );
    ensure!(
        running_hits >= 50,
        "expected >= 50 status calls overlapping active render.sequence, got {running_hits}"
    );

    latencies_ms.sort_by(|a, b| a.total_cmp(b));
    let p50_ms = latencies_ms[total_calls / 2];
    let p99_idx = ((total_calls * 99) / 100).min(total_calls - 1);
    let p99_ms = latencies_ms[p99_idx];
    let max_ms = *latencies_ms.last().unwrap_or(&0.0);
    let over_200 = latencies_ms.iter().filter(|&&ms| ms >= 200.0).count();

    ensure!(
        over_200 == 0 && p99_ms < 200.0 && max_ms < 200.0,
        "status storm exceeded 200 ms budget: over_200={over_200}, p99={p99_ms:.2} ms, max={max_ms:.2} ms"
    );

    Ok(json!({
        "total_calls": total_calls,
        "concurrent_workers": workers,
        "overlapping_running_calls": running_hits,
        "failures": 0,
        "over_200ms": over_200,
        "p50_ms": p50_ms,
        "p99_ms": p99_ms,
        "max_ms": max_ms,
    }))
}

/// G5 (`short_job_upload_eta_guard`):
/// Large scene + short local-fast render -> verifies `render.farm_preflight`
/// estimates upload vs local render duration and refuses provisioning paid
/// cloud GPUs with `INVALID_STATE` / `reason: "upload_slower_than_local"`,
/// and verifies `--cloud-only`, `--force-cloud`, and `--cloud-volume` cleanly
/// override that guard.
pub fn short_job_upload_eta_guard(h: &Harness) -> Result<Value> {
    let preferred_device = if h.cfg.home.device == "CPU" {
        "AUTO"
    } else {
        h.cfg.home.device.as_str()
    };
    let env = IsolatedHome::new(h, "ba-g5-", preferred_device, true, false)?;
    let session = "g5-eta";
    let scene_dir = env.base.join("assets/g5-scene");
    let (_blend, blend_bytes) = build_textured_blend(&env, session, &scene_dir, 4, 1024, 4)?;
    ensure!(
        blend_bytes >= 10 << 20,
        "expected >= 10 MiB scene for upload-ETA guard, got {blend_bytes}"
    );

    let dummy_env = [("BAKU_G5_API_KEY", "uncontacted_eta_guard_key_0001")];
    let pinned_image = format!("registry.io/baku/worker@sha256:{}", "a".repeat(64));
    env.ba_ok(
        session,
        &[
            "farm",
            "provider",
            "add",
            "g5eta",
            "--builtin",
            "runpod",
            "--api-key-env",
            "BAKU_G5_API_KEY",
            "--image",
            &pinned_image,
            "--funding-project",
            "g5-eta-guard",
            "--funding-cap-usd",
            "25.0",
            "--sandbox-ready",
        ],
        &dummy_env,
    )?;

    let out_dir = h.root.join("g5-out");
    let out_str = out_dir.to_string_lossy().into_owned();
    let probe_png = scene_dir.join("gpu_probe.png");
    let probe_png_str = probe_png.to_string_lossy().into_owned();
    let gpu_probe = env.ba_session(
        session,
        &[
            "render.frame",
            "--device",
            "GPU",
            "--width",
            "32",
            "--height",
            "32",
            "--samples",
            "1",
            "--path",
            &probe_png_str,
        ],
        &dummy_env,
    )?;
    let host_has_gpu = gpu_probe.success;

    let slow_env = [
        ("BAKU_G5_API_KEY", "uncontacted_eta_guard_key_0001"),
        ("BAKU_CLOUD_UPLINK_MBPS", "0.2"),
    ];

    let mut base_args = vec![
        "render.sequence",
        "--provider",
        "g5eta",
        "--preset",
        "rtx5090",
        "--count",
        "2",
        "--frame_start",
        "1",
        "--frame_end",
        "2",
        "--width",
        "192",
        "--height",
        "128",
        "--samples",
        "1",
        "--out_dir",
        &out_str,
    ];
    if host_has_gpu {
        base_args.extend(["--device", "GPU"]);
    }

    let guarded = env.ba_session(session, &base_args, &slow_env)?;
    ensure!(
        !guarded.success,
        "short job unexpectedly passed paid cloud provisioning without override"
    );
    let err_raw = if !guarded.stdout.trim().is_empty() {
        &guarded.stdout
    } else {
        &guarded.stderr
    };
    let err_json: Value = serde_json::from_str(err_raw).context("parse guarded error JSON")?;
    let reason = err_json["error"]["details"]["reason"]
        .as_str()
        .unwrap_or("");
    let mut est_bytes = blend_bytes;
    let mut est_local_s = 0.0;
    if host_has_gpu {
        ensure!(
            err_json["error"]["code"] == "INVALID_STATE" && reason == "upload_slower_than_local",
            "expected INVALID_STATE upload_slower_than_local, got {err_json}"
        );
        est_bytes = err_json["error"]["details"]["estimated_scene_bytes"]
            .as_u64()
            .context("guarded error missing estimated_scene_bytes")?;
        est_local_s = err_json["error"]["details"]["estimated_local_render_s"]
            .as_f64()
            .context("guarded error missing estimated_local_render_s")?;
        ensure!(
            est_bytes >= 8 << 20 && est_local_s > 0.0,
            "unexpected preflight estimates: bytes={est_bytes}, local_s={est_local_s}"
        );
        ensure!(
            err_json["error"]["code"] == "INVALID_STATE" && reason == "upload_slower_than_local",
            "expected INVALID_STATE upload_slower_than_local, got {err_json}"
        );
        let up_s = err_json["error"]["details"]["estimated_upload_s"]
            .as_f64()
            .unwrap_or(0.0);
        let loc_s = err_json["error"]["details"]["estimated_local_render_s"]
            .as_f64()
            .unwrap_or(0.0);
        ensure!(
            up_s > loc_s,
            "expected estimated_upload_s ({up_s}) > estimated_local_render_s ({loc_s})"
        );
        let hint = err_json["error"]["fix_hint"].as_str().unwrap_or("");
        ensure!(
            hint.contains("--cloud-only") && hint.contains("--force-cloud"),
            "fix_hint missing override flags: {hint}"
        );
    } else {
        ensure!(
            err_json["error"]["code"] == "INVALID_STATE"
                && matches!(reason, "cpu_only_device" | "upload_slower_than_local"),
            "unexpected preflight refusal on CPU-only host: {err_json}"
        );
    }

    // Override 1: `--force-cloud` bypasses the upload_slower_than_local refusal (stopping cleanly
    // at the local non-relay broker invite check before any external HTTP call).
    if host_has_gpu {
        let mut force_args = base_args.clone();
        force_args.push("--force-cloud");
        let forced = env.ba_session(session, &force_args, &slow_env)?;
        ensure!(
            !forced.success,
            "expected non-relay broker stop after ETA override"
        );
        ensure!(
            forced.stderr.contains("upload_slower_than_local"),
            "expected --force-cloud to emit upload_slower_than_local warning on stderr"
        );
        let forced_reason = serde_json::from_str::<Value>(&forced.stdout)
            .ok()
            .or_else(|| serde_json::from_str::<Value>(&forced.stderr).ok())
            .and_then(|v| v["error"]["details"]["reason"].as_str().map(str::to_owned))
            .unwrap_or_default();
        ensure!(
            forced_reason != "upload_slower_than_local",
            "--force-cloud failed to override upload_slower_than_local refusal"
        );
    }

    // Override 2: `--cloud-only` bypasses both cpu_only_device and upload_slower_than_local.
    let mut cloud_only_args = vec![
        "render.sequence",
        "--provider",
        "g5eta",
        "--preset",
        "rtx5090",
        "--count",
        "2",
        "--cloud-only",
        "--frame_start",
        "1",
        "--frame_end",
        "2",
        "--width",
        "192",
        "height",
    ];
    // Fix flag name `--height` cleanly:
    cloud_only_args.pop();
    cloud_only_args.extend(["--height", "128", "--samples", "1", "--out_dir", &out_str]);
    let co_res = env.ba_session(session, &cloud_only_args, &slow_env)?;
    ensure!(
        !co_res.success,
        "expected non-relay broker stop after --cloud-only override"
    );
    let co_reason = serde_json::from_str::<Value>(&co_res.stdout)
        .ok()
        .or_else(|| serde_json::from_str::<Value>(&co_res.stderr).ok())
        .and_then(|v| v["error"]["details"]["reason"].as_str().map(str::to_owned))
        .unwrap_or_default();
    ensure!(
        co_reason != "upload_slower_than_local" && co_reason != "cpu_only_device",
        "--cloud-only did not bypass preflight guard (reason={co_reason})"
    );

    // Override 3: `--cloud-volume` skips the upload-ETA guard because assets live on shared storage.
    if host_has_gpu {
        let mut vol_args = base_args.clone();
        vol_args.extend(["--cloud-volume", "vol_shared_01:/runpod-volume"]);
        let vol_res = env.ba_session(session, &vol_args, &slow_env)?;
        ensure!(
            !vol_res.success,
            "expected non-relay broker stop after --cloud-volume override"
        );
        ensure!(
            !vol_res.stderr.contains("upload_slower_than_local"),
            "--cloud-volume should skip upload_slower_than_local warning entirely"
        );
        let vol_reason = serde_json::from_str::<Value>(&vol_res.stdout)
            .ok()
            .or_else(|| serde_json::from_str::<Value>(&vol_res.stderr).ok())
            .and_then(|v| v["error"]["details"]["reason"].as_str().map(str::to_owned))
            .unwrap_or_default();
        ensure!(
            vol_reason != "upload_slower_than_local",
            "--cloud-volume did not bypass upload_slower_than_local refusal"
        );
    }

    let _ = env.ba_ok(session, &["farm", "provider", "rm", "g5eta"], &dummy_env);

    Ok(json!({
        "host_has_gpu": host_has_gpu,
        "estimated_scene_bytes": est_bytes,
        "estimated_local_render_s": est_local_s,
        "guarded_reason": reason,
        "cloud_only_override_verified": true,
        "force_cloud_override_verified": host_has_gpu,
        "cloud_volume_override_verified": host_has_gpu,
    }))
}

/// G6 (`runpod_region_and_volume_wiring`):
/// Verifies `--cloud-region EU|US|auto` `/dataCenterIds` + `--cloud-volume ID[:MOUNT]`
/// provider registration schema, preset overrides, dry-run validation, and
/// fail-closed rejection of invalid regions/volumes and unsupported adapters.
pub fn runpod_region_and_volume_wiring(h: &Harness) -> Result<Value> {
    let env = IsolatedHome::new(h, "ba-g6-", "CPU", false, false)?;
    let session = "g6-wiring";
    let key_env = [("BAKU_G6_API_KEY", "uncontacted_g6_wiring_key_0001")];
    let pinned_image = format!("registry.io/baku/worker@sha256:{}", "b".repeat(64));

    env.ba_ok(
        session,
        &[
            "farm",
            "provider",
            "add",
            "g6rp",
            "--builtin",
            "runpod",
            "--api-key-env",
            "BAKU_G6_API_KEY",
            "--image",
            &pinned_image,
            "--funding-project",
            "g6-wiring-project",
            "--funding-cap-usd",
            "6.0",
            "--sandbox-ready",
            "--cloud-region",
            "EU",
            "--cloud-volume",
            "vol_eu_default",
        ],
        &key_env,
    )?;

    let shown = env.ba_json(session, &["farm", "provider", "show", "g6rp"], &key_env)?;
    ensure!(
        shown["presets"]["rtx4090"]["region"] == "EU"
            && shown["presets"]["rtx5090"]["region"] == "EU"
            && shown["presets"]["rtx4090"]["volume_id"] == "vol_eu_default"
            && shown["presets"]["rtx4090"]["volume_mount"] == "/runpod-volume",
        "provider show did not persist --cloud-region/--cloud-volume defaults: {shown}"
    );

    // Inspect persisted RunPod adapter descriptor to verify `/dataCenterIds`,
    // `/mounts/network/0/volumeId`, and `/mounts/network/0/path` request body wiring.
    let reg_path = find_file_recursive(&env.base, "g6rp.json", 6)
        .context("locate registered g6rp.json under isolated root")?;
    let reg_doc: Value =
        serde_json::from_slice(&fs::read(&reg_path).context("read registered g6rp.json")?)?;
    let create_body = &reg_doc["config"]["adapter"]["create"]["body"];
    ensure!(
        reg_doc["config"]["adapter"]["create"]["path"] == "/v2/pods"
            && create_body["data_centers"] == "/dataCenterIds"
            && create_body["volume_id"] == "/mounts/network/0/volumeId"
            && create_body["volume_mount"] == "/mounts/network/0/path"
            && create_body["private_env"]["map"] == "/env",
        "unexpected RunPod create body mapping: {create_body}"
    );

    // Dry-run validation across EU, US + custom mount, auto (Europe & US TZ), and explicit DC list.
    let dry_eu = env.ba_json(
        session,
        &[
            "farm",
            "up",
            "--provider",
            "g6rp",
            "--preset",
            "rtx4090",
            "--count",
            "2",
            "--dry-run",
        ],
        &key_env,
    )?;
    ensure!(
        dry_eu["dry_run"] == true
            && dry_eu["region"] == "EU"
            && dry_eu["volume_id"] == "vol_eu_default"
            && dry_eu["volume_mount"] == "/runpod-volume",
        "unexpected EU dry-run output: {dry_eu}"
    );

    let out_dir = h.root.join("g6-dry-out");
    let dry_us = env.ba_json(
        session,
        &[
            "render.sequence",
            "--provider",
            "g6rp",
            "--preset",
            "rtx5090",
            "--count",
            "2",
            "--cloud-only",
            "--cloud-region",
            "US",
            "--cloud-volume",
            "vol_us_99:/workspace/shared-cas",
            "--dry-run",
            "--out_dir",
            &out_dir.to_string_lossy(),
        ],
        &key_env,
    )?;
    ensure!(
        dry_us["dry_run"] == true
            && dry_us["region"] == "US"
            && dry_us["volume_id"] == "vol_us_99"
            && dry_us["volume_mount"] == "/workspace/shared-cas",
        "unexpected US render.sequence dry-run output: {dry_us}"
    );

    for tz in ["Europe/Berlin", "America/New_York"] {
        let tz_env = [
            ("BAKU_G6_API_KEY", "uncontacted_g6_wiring_key_0001"),
            ("TZ", tz),
        ];
        let dry_auto = env.ba_json(
            session,
            &[
                "farm",
                "up",
                "--provider",
                "g6rp",
                "--preset",
                "rtx4090",
                "--count",
                "2",
                "--cloud-region",
                "auto",
                "--dry-run",
            ],
            &tz_env,
        )?;
        ensure!(
            dry_auto["dry_run"] == true && dry_auto["region"] == "auto",
            "auto region dry-run failed for TZ={tz}: {dry_auto}"
        );
    }

    let dry_explicit_dcs = env.ba_json(
        session,
        &[
            "farm",
            "up",
            "--provider",
            "g6rp",
            "--preset",
            "rtx4090",
            "--count",
            "2",
            "--cloud-region",
            "EU-RO-1,EU-NL-1",
            "--dry-run",
        ],
        &key_env,
    )?;
    ensure!(
        dry_explicit_dcs["region"] == "EU-RO-1,EU-NL-1",
        "explicit datacenter list rejected: {dry_explicit_dcs}"
    );

    // Preset update via `ba farm provider preset` + BAKU_CLOUD_REGION env fallback.
    env.ba_ok(
        session,
        &[
            "farm",
            "provider",
            "preset",
            "g6rp",
            "rtx4090",
            "--cloud-region",
            "CA",
            "--cloud-volume",
            "vol_ca_7:/mnt/baku-cas",
        ],
        &key_env,
    )?;
    let dry_preset = env.ba_json(
        session,
        &[
            "farm",
            "up",
            "--provider",
            "g6rp",
            "--preset",
            "rtx4090",
            "--count",
            "1",
            "--dry-run",
        ],
        &[
            ("BAKU_G6_API_KEY", "uncontacted_g6_wiring_key_0001"),
            ("BAKU_CLOUD_REGION", "AP"),
        ],
    )?;
    ensure!(
        dry_preset["region"] == "AP"
            && dry_preset["volume_id"] == "vol_ca_7"
            && dry_preset["volume_mount"] == "/mnt/baku-cas",
        "BAKU_CLOUD_REGION env or preset volume update mismatch: {dry_preset}"
    );

    // Negative validation checks (must all fail closed).
    let bad_cases: &[&[&str]] = &[
        &[
            "farm",
            "up",
            "--provider",
            "g6rp",
            "--preset",
            "rtx4090",
            "--count",
            "1",
            "--cloud-region",
            "../escape",
            "--dry-run",
        ],
        &[
            "farm",
            "up",
            "--provider",
            "g6rp",
            "--preset",
            "rtx4090",
            "--count",
            "1",
            "--cloud-region",
            "EU-RO-1,EU-RO-1",
            "--dry-run",
        ],
        &[
            "farm",
            "up",
            "--provider",
            "g6rp",
            "--preset",
            "rtx4090",
            "--count",
            "1",
            "--cloud-region",
            "EU",
            "--region",
            "US",
            "--dry-run",
        ],
        &[
            "farm",
            "up",
            "--provider",
            "g6rp",
            "--preset",
            "rtx4090",
            "--count",
            "1",
            "--cloud-volume",
            "vol_1:",
            "--dry-run",
        ],
        &[
            "farm",
            "up",
            "--provider",
            "g6rp",
            "--preset",
            "rtx4090",
            "--count",
            "1",
            "--cloud-volume",
            "vol_1",
            "--volume-id",
            "vol_2",
            "--dry-run",
        ],
    ];
    for case in bad_cases {
        let res = env.ba_session(session, case, &key_env)?;
        ensure!(
            !res.success,
            "invalid placement arguments unexpectedly succeeded: {case:?}"
        );
    }

    env.ba_ok(session, &["farm", "provider", "rm", "g6rp"], &key_env)?;

    Ok(json!({
        "create_path": "/v2/pods",
        "data_centers_pointer": "/dataCenterIds",
        "volume_id_pointer": "/mounts/network/0/volumeId",
        "volume_mount_pointer": "/mounts/network/0/path",
        "regions_verified": ["EU", "US", "auto", "EU-RO-1,EU-NL-1", "AP"],
        "volumes_verified": ["vol_eu_default:/runpod-volume", "vol_us_99:/workspace/shared-cas", "vol_ca_7:/mnt/baku-cas"],
        "negative_cases_rejected": bad_cases.len(),
    }))
}

fn strip_cloud_api_keys(cmd: &mut Command) {
    for (name, _) in std::env::vars_os() {
        let key = name.to_string_lossy().to_ascii_uppercase();
        if key.starts_with("BAKU_") && key.ends_with("_API_KEY") {
            cmd.env_remove(name);
        }
    }
}

/// Recursively scan `root` and return any file path whose raw bytes contain any
/// of `needles` (used to prove zero secret replication onto a paired LAN peer).
pub(crate) fn find_secret_leaks(root: &Path, needles: &[&str]) -> Result<Vec<PathBuf>> {
    let mut hits = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let entries = match fs::read_dir(&dir) {
            Ok(e) => e,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e.into()),
        };
        for entry in entries {
            let entry = entry?;
            let path = entry.path();
            let meta = match fs::symlink_metadata(&path) {
                Ok(m) => m,
                Err(_) => continue,
            };
            if meta.is_dir() {
                stack.push(path);
            } else if meta.is_file() {
                let Ok(bytes) = fs::read(&path) else {
                    continue;
                };
                if needles.iter().any(|n| {
                    let nb = n.as_bytes();
                    !nb.is_empty() && bytes.windows(nb.len()).any(|w| w == nb)
                }) {
                    hits.push(path);
                }
            }
        }
    }
    hits.sort();
    Ok(hits)
}

/// G9: Secretless paired LAN peer -> Home cloud-broker forwarding.
///
/// Verifies:
/// 1. Secretless paired LAN peer (all `BAKU_*_API_KEY` stripped, zero local
///    provider configs) discovers Home's non-secret provider catalog.
/// 2. Zero secret exposure (neither API key value nor `api_key_env` name) in
///    peer stdout/stderr or anywhere on the peer's disk.
/// 3. Updating the worker image once on Home (`ba farm provider set-image`)
///    propagates immediately to the paired LAN peer.
/// 4. Concurrent Home + Peer requests and unified ledger cap enforcement
///    (`max_instances`, `--max-usd`, and `max_usd_per_hour`).
/// 5. Revoked peer is rejected loudly with a clear reason.
/// 6. Zero leaked pods / zero remaining ledger rows after teardown.
pub fn lan_peer_cloud_broker(h: &Harness) -> Result<Value> {
    let secret_env = "BAKU_G7_BROKER_API_KEY";
    let secret_val = "g7_sentinel_secret_9f8e7d6c5b4a3210_never_on_peer";
    let provider = "g7studio";
    let image_v1 = "ghcr.io/anomalyco/baku-worker:g7-v1";
    let image_v2 = "ghcr.io/anomalyco/baku-worker:g7-v2";
    let home_env = [(secret_env, secret_val)];

    let home = IsolatedHome::new(h, "ba-chaos-g7-home-", "CPU", false, false)?;
    let peer = IsolatedHome::new(h, "ba-chaos-g7-peer-", "CPU", false, false)?;
    let session = "g7-home";
    let peer_session = "g7-peer";

    let peer_run = |args: &[&str], input: Option<&[u8]>| -> Result<CmdResult> {
        peer.check()?;
        let mut cmd = peer.command(&peer.ba_bin, &[]);
        strip_cloud_api_keys(&mut cmd);
        cmd.args(["--session", peer_session]).args(args);
        run_cmd(cmd, input, peer.deadline)
    };

    // 1. Register a capped provider on Home ONLY.
    home.ba_ok(
        session,
        &[
            "farm",
            "provider",
            "add",
            provider,
            "--builtin",
            "runpod",
            "--api-key-env",
            secret_env,
            "--image",
            image_v1,
            "--max-instances",
            "2",
            "--max-usd-per-hour",
            "4.0",
            "--max-total-usd",
            "10.0",
            "--idle-shutdown-s",
            "60",
            "--max-lifetime-s",
            "600",
        ],
        &home_env,
    )?;

    // 2. Read peer's worker ID via `ba-daemon --farm-admin id` (secretless).
    let mut id_cmd = peer.command(&peer.daemon_bin, &[]);
    strip_cloud_api_keys(&mut id_cmd);
    id_cmd.args(["--farm-admin", "id"]);
    let id_out = run_cmd(id_cmd, None, peer.deadline)?;
    ensure!(
        id_out.success,
        "peer worker id failed: {}",
        id_out.stderr.trim()
    );
    let peer_id = id_out
        .stdout
        .split_whitespace()
        .next()
        .context("missing peer worker ID")?
        .to_owned();

    // Unpaired peer MUST be rejected before pairing.
    let unpaired = peer_run(&["farm", "provider", "list", "--remote"], None)?;
    ensure!(
        !unpaired.success,
        "unpaired peer unexpectedly listed Home's cloud providers"
    );

    // 3. Pair peer with Home (Home broker is launched with `secret_env` set).
    let ticket_raw = home.ba_ok(session, &["worker", "host", &peer_id], &home_env)?;
    let ticket = ticket_raw.trim();
    ensure!(!ticket.is_empty(), "Home did not emit a pairing ticket");
    let join_line = format!("{ticket}\n");
    let joined = peer_run(&["worker", "join", "-"], Some(join_line.as_bytes()))?;
    ensure!(
        joined.success,
        "peer failed to join Home: {} {}",
        joined.stdout.trim(),
        joined.stderr.trim()
    );

    // 4. Secretless peer discovers Home's provider catalog.
    let list_res = peer_run(&["farm", "provider", "list", "--remote"], None)?;
    ensure!(
        list_res.success,
        "peer remote provider list failed: {} {}",
        list_res.stdout.trim(),
        list_res.stderr.trim()
    );
    for needle in [secret_val, secret_env] {
        ensure!(
            !list_res.stdout.contains(needle) && !list_res.stderr.contains(needle),
            "secret marker '{needle}' leaked in peer provider list output"
        );
    }
    let list_json: Value = serde_json::from_str(&list_res.stdout)
        .context("invalid peer provider list output")?;
    let remote = list_json["remote"]
        .as_array()
        .context("missing remote array in peer provider list")?;
    let entry = remote
        .iter()
        .find(|p| p["provider"] == provider)
        .context("Home provider missing from peer remote catalog")?;
    ensure!(entry["image"] == image_v1, "unexpected initial image: {entry}");
    ensure!(
        entry["ready"] == true,
        "expected Home provider ready=true when Home broker started with key: {entry}"
    );
    ensure!(
        !peer
            .base
            .join("baku/farm/providers")
            .join(format!("{provider}.json"))
            .exists(),
        "peer must not replicate Home's provider config to disk"
    );

    // 5. Update worker image once on Home and verify immediate propagation.
    home.ba_ok(
        session,
        &["farm", "provider", "set-image", provider, image_v2],
        &home_env,
    )?;
    let show_res = peer_run(&["farm", "provider", "show", provider], None)?;
    ensure!(
        show_res.success,
        "peer provider show failed: {} {}",
        show_res.stdout.trim(),
        show_res.stderr.trim()
    );
    for needle in [secret_val, secret_env] {
        ensure!(
            !show_res.stdout.contains(needle) && !show_res.stderr.contains(needle),
            "secret marker '{needle}' leaked in peer provider show output"
        );
    }
    let show_json: Value = serde_json::from_str(&show_res.stdout)
        .context("invalid peer provider show output")?;
    ensure!(
        show_json["image"] == image_v2,
        "Home set-image did not propagate to peer: expected {image_v2}, got {}",
        show_json["image"]
    );

    // 6. Concurrent Home + Peer dry-run submissions and unified cap enforcement.
    let home_out = home.base.join("out-home");
    let peer_out = peer.base.join("out-peer");
    let (home_dry, peer_dry) = thread::scope(|scope| {
        let h_task = scope.spawn(|| {
            home.ba_session(
                session,
                &[
                    "render.sequence",
                    "--provider",
                    provider,
                    "--preset",
                    "rtx4090",
                    "--count",
                    "1",
                    "--dry-run",
                    "--out_dir",
                    home_out.to_str().unwrap_or("out-home"),
                ],
                &home_env,
            )
        });
        let p_task = scope.spawn(|| {
            peer_run(
                &[
                    "render.sequence",
                    "--provider",
                    provider,
                    "--preset",
                    "rtx4090",
                    "--count",
                    "1",
                    "--dry-run",
                    "--out_dir",
                    peer_out.to_str().unwrap_or("out-peer"),
                ],
                None,
            )
        });
        (h_task.join(), p_task.join())
    });
    let home_dry = home_dry.map_err(|_| anyhow::anyhow!("home dry-run thread panicked"))??;
    let peer_dry = peer_dry.map_err(|_| anyhow::anyhow!("peer dry-run thread panicked"))??;
    ensure!(
        home_dry.success,
        "Home dry-run failed: {} {}",
        home_dry.stdout.trim(),
        home_dry.stderr.trim()
    );
    ensure!(
        peer_dry.success,
        "Peer forwarded dry-run failed: {} {}",
        peer_dry.stdout.trim(),
        peer_dry.stderr.trim()
    );
    let peer_dry_json: Value = serde_json::from_str(&peer_dry.stdout)
        .context("invalid peer dry-run output")?;
    ensure!(
        peer_dry_json["source"] == "home" && peer_dry_json["image"] == image_v2,
        "unexpected peer dry-run summary: {peer_dry_json}"
    );

    // Over max_instances (2) must be rejected loudly on peer.
    let over_instances = peer_run(
        &[
            "render.sequence",
            "--provider",
            provider,
            "--preset",
            "rtx4090",
            "--count",
            "3",
            "--dry-run",
            "--out_dir",
            peer_out.to_str().unwrap_or("out-peer"),
        ],
        None,
    )?;
    ensure!(
        !over_instances.success,
        "peer over-max_instances request unexpectedly succeeded"
    );

    // Over --max-usd must be rejected loudly on peer.
    let over_budget = peer_run(
        &[
            "render.sequence",
            "--provider",
            provider,
            "--preset",
            "rtx4090",
            "--count",
            "1",
            "--max-usd",
            "0.000001",
            "--dry-run",
            "--out_dir",
            peer_out.to_str().unwrap_or("out-peer"),
        ],
        None,
    )?;
    ensure!(
        !over_budget.success,
        "peer over-budget request unexpectedly succeeded"
    );

    // 7. Revoke peer on Home and verify subsequent discovery is rejected loudly.
    home.ba_ok(session, &["worker", "revoke", &peer_id], &home_env)?;
    let revoked = peer_run(&["farm", "provider", "list", "--remote"], None)?;
    ensure!(
        !revoked.success,
        "revoked peer unexpectedly listed Home's cloud providers"
    );

    // 8. Scan peer's entire disk tree for zero secret exposure.
    let leaks = find_secret_leaks(&peer.base, &[secret_val, secret_env])?;
    ensure!(
        leaks.is_empty(),
        "secret leaked onto peer filesystem: {leaks:?}"
    );

    // 9. Confirm 0 leaked pods / 0 remaining ledger instances on Home.
    let status = home.ba_json(session, &["farm", "status", "--provider", provider], &home_env)?;
    let remaining = status["instances"]
        .as_array()
        .map(Vec::len)
        .unwrap_or(0);
    ensure!(
        remaining == 0,
        "expected 0 remaining ledger instances after G7, got {remaining}"
    );
    home.ba_ok(session, &["farm", "provider", "rm", provider], &home_env)?;

    Ok(json!({
        "provider": provider,
        "peer_id": peer_id,
        "image_propagated": image_v2,
        "unpaired_rejected": true,
        "revoked_rejected": true,
        "concurrent_dry_run_ok": true,
        "over_instances_rejected": true,
        "over_budget_rejected": true,
        "secret_leaks_on_peer": 0,
        "leaked_pods": 0,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn secret_leak_scanner_catches_nested_files_and_passes_clean_tree() {
        let dir = tempfile::tempdir().unwrap();
        let nested = dir.path().join("a/b");
        fs::create_dir_all(&nested).unwrap();
        fs::write(nested.join("clean.bin"), b"BCB1\x01\x65studio").unwrap();
        assert!(
            find_secret_leaks(dir.path(), &["SUPER_SECRET_123", "BAKU_TEST_API_KEY"])
                .unwrap()
                .is_empty()
        );
        let leaky = nested.join("leak.txt");
        fs::write(&leaky, b"prefix SUPER_SECRET_123 suffix").unwrap();
        assert_eq!(
            find_secret_leaks(dir.path(), &["SUPER_SECRET_123", "BAKU_TEST_API_KEY"]).unwrap(),
            vec![leaky]
        );
    }

    #[test]
    fn median_and_sample_scaling_reject_single_spike() {
        let mut odd = [900.0, 150.0, 160.0];
        assert_eq!(median_f64(&mut odd), 160.0);
        let mut even = [400.0, 100.0, 200.0, 300.0];
        assert_eq!(median_f64(&mut even), 250.0);

        assert_eq!(scale_cpu_samples(1500.0, 160.0, 128, 262_144), 1200);
        assert_eq!(scale_cpu_samples(10.0, 10_000.0, 128, 262_144), 16);
        assert_eq!(scale_cpu_samples(100_000.0, 1.0, 128, 4096), 4096);
    }
}
