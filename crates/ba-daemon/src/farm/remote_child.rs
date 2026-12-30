//! Persistent, process-isolated `ba-daemon --remote-run-child` for compiling
//! and executing Blood programs and sealing `.blend` + `BASIM001` bakes on a
//! remote farm worker.
//!
//! Each named session gets its own warm child (and workspace outside Baku's
//! protected config/state/runtime directories so `render_export::policy` can
//! pack linked assets and `.bsnow`/`BFLUID01` caches). One-shot runs shut the
//! child down immediately after sealing. IPC uses packed little-endian
//! `BRRC0001` frames over stdin and a private duplicated stdout fd (zero JSON).

use anyhow::{Context, Result, anyhow};
use ba_commands::{CommandContext, HandlerRegistry, SessionState};
use ba_core::dom::NativeEngine;
use ba_farm::{CancellationToken, Device, sandbox, worker::RemoteRunChildOutput};
use ba_protocol::{
    BaConfig,
    farm::remote_run::{
        CHILD_HEADER_LEN, RemoteRunChildReq, RemoteRunChildResp, RemoteRunErr, RemoteRunStage,
        decode_child_header, read_child_frame_sync, read_input_bundle_spec, unpack_input_bundle,
    },
};
use ba_spec::SpecRegistry;
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{self, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::Instant,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

const ENV_SESSION: &str = "BA_REMOTE_RUN_SESSION";
const ENV_WORKSPACE: &str = "BA_REMOTE_RUN_WORKSPACE";
const ENV_DEVICE: &str = "BA_REMOTE_RUN_DEVICE";
const ENV_RUNTIME: &str = "BA_REMOTE_RUN_RUNTIME";

/// Duplicate stdout to a private `FD_CLOEXEC` handle for `BRRC0001` frames and
/// redirect `fd 1` to `/dev/null` so stray library output can never corrupt the
/// binary control stream, while `render_console::capture_stdout` still captures
/// Blood script stdout during `program.run`.
#[cfg(unix)]
fn detach_ipc_stdout() -> Result<File> {
    use std::os::fd::{AsRawFd, FromRawFd};
    let devnull = fs::OpenOptions::new().write(true).open("/dev/null")?;
    // SAFETY: duplicating STDOUT_FILENO and redirecting it to an open /dev/null fd.
    let ipc_fd = unsafe { libc::dup(libc::STDOUT_FILENO) };
    if ipc_fd < 0 {
        return Err(io::Error::last_os_error()).context("dup stdout for remote-run IPC");
    }
    // SAFETY: `ipc_fd` is a valid newly duplicated descriptor owned exclusively here.
    unsafe {
        libc::fcntl(ipc_fd, libc::F_SETFD, libc::FD_CLOEXEC);
        if libc::dup2(devnull.as_raw_fd(), libc::STDOUT_FILENO) < 0 {
            let err = io::Error::last_os_error();
            libc::close(ipc_fd);
            return Err(err).context("redirect stdout to /dev/null");
        }
        Ok(File::from_raw_fd(ipc_fd))
    }
}

#[cfg(not(unix))]
fn detach_ipc_stdout() -> Result<io::Stdout> {
    Ok(io::stdout())
}

fn send_resp(out: &mut impl Write, resp: &RemoteRunChildResp) -> Result<()> {
    let frame = resp.encode_frame().map_err(anyhow::Error::msg)?;
    out.write_all(&frame)?;
    out.flush()?;
    Ok(())
}

/// Entry point for `ba-daemon --remote-run-child`.
pub(super) fn serve() -> Result<()> {
    let mut ipc_out = detach_ipc_stdout()?;
    let session_id = std::env::var(ENV_SESSION)
        .ok()
        .filter(|s| !s.is_empty())
        .context("missing BA_REMOTE_RUN_SESSION")?;
    let workspace = std::env::var_os(ENV_WORKSPACE)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .context("missing BA_REMOTE_RUN_WORKSPACE")?;
    let device_str = std::env::var(ENV_DEVICE).unwrap_or_else(|_| "CPU".to_owned());
    let device = Device::from_backend(&device_str).unwrap_or(Device::Cpu);
    let runtime_root = std::env::var_os(ENV_RUNTIME)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);

    let project_root = workspace.join("project");
    let scratch_root = workspace.join("scratch");
    fs::create_dir_all(&project_root)?;
    fs::create_dir_all(&scratch_root)?;

    let gpu = !matches!(device, Device::Cpu);
    ba_ffi::install_actors();
    let mut engine = NativeEngine::init_default(gpu)
        .map_err(|e| anyhow!("remote-run engine init failed: {e}"))?;
    let mut config = BaConfig::default();
    let owned_scratch = ba_supervisor::OwnedDir::create(&scratch_root.join(format!("p-{}", std::process::id())))
        .map_err(|e| anyhow!("creating remote-run scratch dir: {e}"))?;
    let mut state = SessionState::in_dir(&session_id, owned_scratch);
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let names = handlers.names();

    let mut stdin = io::stdin().lock();
    while let Some(body) = read_child_frame_sync(&mut stdin)? {
        let req = RemoteRunChildReq::decode_body(&body).map_err(anyhow::Error::msg)?;
        match req {
            RemoteRunChildReq::Shutdown => break,
            RemoteRunChildReq::Run {
                bundle_path,
                out_scene_path,
            } => {
                let started = Instant::now();
                let elapsed = || u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
                let _ = send_resp(
                    &mut ipc_out,
                    &RemoteRunChildResp::Progress {
                        stage: RemoteRunStage::Unpacking.code(),
                        elapsed_ms: elapsed(),
                    },
                );
                let spec = match unpack_input_bundle(Path::new(&bundle_path), &project_root) {
                    Ok(s) => s,
                    Err(e) => {
                        send_resp(
                            &mut ipc_out,
                            &RemoteRunChildResp::Error(RemoteRunErr {
                                error_code: "IO_ERROR".to_owned(),
                                message: format!("failed to unpack remote-run input bundle: {e}"),
                                hint: "Verify input bundle integrity and retry.".to_owned(),
                                stdout: String::new(),
                            }),
                        )?;
                        continue;
                    }
                };
                let mut ctx = CommandContext {
                    engine: &mut engine,
                    state: &mut state,
                    config: &mut config,
                    registry: &specs,
                    registered_commands: &names,
                };
                let res = ba_commands::handlers::remote_run::execute_remote_run_local(
                    &mut ctx,
                    &spec,
                    &project_root,
                    Path::new(&out_scene_path),
                    runtime_root.as_deref(),
                    |stage| {
                        let _ = send_resp(
                            &mut ipc_out,
                            &RemoteRunChildResp::Progress {
                                stage,
                                elapsed_ms: elapsed(),
                            },
                        );
                    },
                );
                match res {
                    Ok(done) => {
                        send_resp(
                            &mut ipc_out,
                            &RemoteRunChildResp::Done {
                                meta: Box::new(done.meta),
                                stdout: done.stdout,
                                artifact_hash: done.artifact_hash,
                                cache_hit: done.cache_hit,
                                compile_ms: done.compile_ms,
                                exec_ms: done.exec_ms,
                                pack_ms: done.pack_ms,
                                qa_summary: done.qa_summary,
                            },
                        )?;
                    }
                    Err(err) => {
                        let stdout = err
                            .details
                            .as_ref()
                            .and_then(|d| d.get("stdout"))
                            .and_then(serde_json::Value::as_str)
                            .unwrap_or_default()
                            .to_owned();
                        let code = err
                            .details
                            .as_ref()
                            .and_then(|d| d.get("blood_code"))
                            .and_then(serde_json::Value::as_str)
                            .unwrap_or_else(|| err.code.as_str())
                            .to_owned();
                        send_resp(
                            &mut ipc_out,
                            &RemoteRunChildResp::Error(RemoteRunErr {
                                error_code: code,
                                message: err.message,
                                hint: err.fix_hint.unwrap_or_default(),
                                stdout,
                            }),
                        )?;
                    }
                }
            }
        }
    }
    Ok(())
}

struct WarmLane {
    child: tokio::process::Child,
    stdin: tokio::process::ChildStdin,
    stdout: tokio::process::ChildStdout,
    ext_dirs: Vec<PathBuf>,
    workspace: PathBuf,
}

impl WarmLane {
    async fn shutdown(mut self, remove_workspace: bool) {
        if let Ok(frame) = RemoteRunChildReq::Shutdown.encode_frame() {
            let _ = self.stdin.write_all(&frame).await;
            let _ = self.stdin.flush().await;
        }
        drop(self.stdin);
        let exited =
            tokio::time::timeout(std::time::Duration::from_secs(5), self.child.wait()).await;
        if exited.is_err() {
            #[cfg(unix)]
            super::launcher::kill_process_tree(&mut self.child).await;
            #[cfg(not(unix))]
            {
                let _ = self.child.kill().await;
                let _ = self.child.wait().await;
            }
        }
        if remove_workspace {
            let _ = fs::remove_dir_all(&self.workspace);
        }
    }

    async fn kill(mut self, remove_workspace: bool) {
        drop(self.stdin);
        #[cfg(unix)]
        super::launcher::kill_process_tree(&mut self.child).await;
        #[cfg(not(unix))]
        {
            let _ = self.child.kill().await;
            let _ = self.child.wait().await;
        }
        if remove_workspace {
            let _ = fs::remove_dir_all(&self.workspace);
        }
    }
}

/// Pool of warm `--remote-run-child` processes keyed by `session_id`.
#[derive(Default)]
pub(super) struct RemoteRunPool {
    lanes: tokio::sync::Mutex<BTreeMap<String, WarmLane>>,
}

fn safe_session_key(session_id: &str) -> String {
    let hash = blake3::hash(session_id.as_bytes());
    let hex = hash.to_hex();
    format!("s-{}", &hex[..24])
}

/// Choose a workspace root strictly outside Baku's protected config/state/runtime
/// directories so `render_export::policy::is_denied_path` accepts unpacked
/// project assets and automatic `.bsnow`/`BFLUID01` caches.
fn workspace_base_dir() -> PathBuf {
    let candidate = std::env::var_os("BAKU_REMOTE_RUN_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let base = candidate.join(format!("ba-remote-run-{}", std::process::id()));
    let in_protected = [
        ba_protocol::platform::config_dir(),
        ba_protocol::platform::state_dir(),
        ba_protocol::platform::runtime_dir(),
    ]
    .into_iter()
    .any(|p| base.starts_with(&p) || fs::canonicalize(&p).is_ok_and(|c| base.starts_with(c)));
    if !in_protected && !base.components().any(|c| c.as_os_str() == ".baku") {
        return base;
    }
    #[cfg(unix)]
    {
        PathBuf::from("/tmp").join(format!("ba-remote-run-{}", std::process::id()))
    }
    #[cfg(not(unix))]
    {
        base
    }
}

fn spawn_lane(
    exe: &Path,
    state_dir: &Path,
    device: Device,
    session_id: &str,
    ext_dirs: &[PathBuf],
    workspace: &Path,
) -> Result<WarmLane> {
    let project_root = workspace.join("project");
    let scratch_root = workspace.join("scratch");
    let runtime_root = state_dir.join("remote-run-runtime");
    fs::create_dir_all(&project_root)?;
    fs::create_dir_all(&scratch_root)?;
    fs::create_dir_all(&runtime_root)?;

    let mut cmd = Command::new(exe);
    ba_protocol::platform::suppress_console_window(&mut cmd);
    cmd.arg("--remote-run-child")
        .current_dir(&project_root)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    // Strip broker credentials and provider API keys.
    cmd.env_remove("BAKU_JOIN_TOKEN")
        .env_remove("BAKU_TOKEN")
        .env_remove("BAKU_REQUIRE_CHECKPOINT");
    for (name, _) in std::env::vars_os() {
        let key = name.to_string_lossy().to_ascii_uppercase();
        if key.starts_with("BAKU_") && key.ends_with("_API_KEY") {
            cmd.env_remove(name);
        }
    }

    cmd.env(ENV_SESSION, session_id)
        .env(ENV_WORKSPACE, workspace)
        .env(ENV_DEVICE, device.backend())
        .env(ENV_RUNTIME, &runtime_root)
        .env("BAKU_FARM_ASSET_ROOT", &project_root)
        .env("BA_CYCLES_PRIVATE_SLOTS", "1");

    if let Ok(rt) = crate::cycles_runtime() {
        cmd.env("BA_CYCLES_WORKER", rt.worker);
        cmd.env("OCIO", rt.ocio_config);
    }
    if device == Device::Cpu {
        cmd.env("CUDA_VISIBLE_DEVICES", "")
            .env("HIP_VISIBLE_DEVICES", "")
            .env("ROCR_VISIBLE_DEVICES", "");
    }
    sandbox::prepend_ext_dirs(&mut cmd, ext_dirs);

    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
        #[cfg(target_os = "linux")]
        {
            // SAFETY: `getpid` and `prctl(PR_SET_PDEATHSIG)` are async-signal-safe.
            let parent_pid = unsafe { libc::getpid() };
            unsafe {
                cmd.pre_exec(move || {
                    if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0 {
                        return Err(io::Error::last_os_error());
                    }
                    if libc::getppid() != parent_pid {
                        libc::_exit(128 + libc::SIGKILL);
                    }
                    Ok(())
                });
            }
        }
    }

    let mut child = tokio::process::Command::from(cmd)
        .spawn()
        .with_context(|| format!("spawning {} --remote-run-child", exe.display()))?;
    let stdin = child.stdin.take().context("missing remote-run child stdin")?;
    let stdout = child
        .stdout
        .take()
        .context("missing remote-run child stdout")?;
    // Drain stderr asynchronously so a noisy compiler/driver can never fill the pipe.
    if let Some(mut stderr) = child.stderr.take() {
        tokio::spawn(async move {
            let mut buf = [0u8; 4096];
            while let Ok(n) = stderr.read(&mut buf).await {
                if n == 0 {
                    break;
                }
                let _ = io::stderr().write_all(&buf[..n]);
            }
        });
    }
    Ok(WarmLane {
        child,
        stdin,
        stdout,
        ext_dirs: ext_dirs.to_vec(),
        workspace: workspace.to_path_buf(),
    })
}

async fn read_child_resp(stdout: &mut tokio::process::ChildStdout) -> Result<RemoteRunChildResp> {
    let mut hdr = [0u8; CHILD_HEADER_LEN];
    stdout
        .read_exact(&mut hdr)
        .await
        .context("remote-run child exited before sending response")?;
    let len = decode_child_header(&hdr).map_err(anyhow::Error::msg)? as usize;
    let mut body = vec![0u8; len];
    if !body.is_empty() {
        stdout
            .read_exact(&mut body)
            .await
            .context("truncated remote-run child response")?;
    }
    RemoteRunChildResp::decode_body(&body).map_err(anyhow::Error::msg)
}

impl RemoteRunPool {
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn run(
        &self,
        exe: &Path,
        state_dir: &Path,
        device: Device,
        bundle_path: PathBuf,
        ext_dirs: Vec<PathBuf>,
        progress: tokio::sync::mpsc::UnboundedSender<(u8, u64)>,
        stop: CancellationToken,
    ) -> std::result::Result<RemoteRunChildOutput, RemoteRunErr> {
        let internal = |msg: String| RemoteRunErr {
            error_code: "INTERNAL_ERROR".to_owned(),
            message: msg,
            hint: String::new(),
            stdout: String::new(),
        };
        let spec = read_input_bundle_spec(&bundle_path)
            .map_err(|e| internal(format!("reading BRRB0001 header on worker: {e}")))?;
        let key = safe_session_key(&spec.session_id);
        let base = workspace_base_dir();
        let workspace = base.join(&key);

        let mut lane = {
            let mut map = self.lanes.lock().await;
            map.remove(&key)
        };
        // Recycle if extension directories changed or the child already exited.
        if let Some(mut existing) = lane.take() {
            let alive = matches!(existing.child.try_wait(), Ok(None));
            if alive && existing.ext_dirs == ext_dirs {
                lane = Some(existing);
            } else {
                existing.shutdown(false).await;
            }
        }
        let mut lane = match lane {
            Some(l) => l,
            None => spawn_lane(exe, state_dir, device, &spec.session_id, &ext_dirs, &workspace)
                .map_err(|e| internal(format!("{e:#}")))?,
        };

        // Place the sealed output file outside `workspace` so one-shot workspace
        // cleanup never deletes it before `Worker` indexes it into CAS.
        let out_dir = state_dir.join("remote-run-out");
        if let Err(e) = fs::create_dir_all(&out_dir) {
            lane.kill(!spec.keep_session).await;
            return Err(internal(format!("creating remote-run output dir: {e}")));
        }
        let out_scene_path = out_dir.join(format!(
            "{key}-{}.scene",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));

        let req = RemoteRunChildReq::Run {
            bundle_path: bundle_path.to_string_lossy().into_owned(),
            out_scene_path: out_scene_path.to_string_lossy().into_owned(),
        };
        let frame = match req.encode_frame() {
            Ok(f) => f,
            Err(e) => {
                lane.kill(!spec.keep_session).await;
                return Err(internal(e));
            }
        };
        if let Err(e) = async {
            lane.stdin.write_all(&frame).await?;
            lane.stdin.flush().await?;
            Ok::<_, io::Error>(())
        }
        .await
        {
            lane.kill(!spec.keep_session).await;
            return Err(internal(format!("writing request to remote-run child: {e}")));
        }

        let outcome = loop {
            tokio::select! {
                biased;
                _ = stop.cancelled() => {
                    lane.kill(!spec.keep_session).await;
                    let _ = fs::remove_file(&out_scene_path);
                    return Err(RemoteRunErr {
                        error_code: "JOB_CANCELLED".to_owned(),
                        message: "Remote Blood run was cancelled.".to_owned(),
                        hint: String::new(),
                        stdout: String::new(),
                    });
                }
                resp = read_child_resp(&mut lane.stdout) => match resp {
                    Ok(RemoteRunChildResp::Progress { stage, elapsed_ms }) => {
                        let _ = progress.send((stage, elapsed_ms));
                    }
                    Ok(RemoteRunChildResp::Done {
                        meta,
                        stdout,
                        artifact_hash,
                        cache_hit,
                        compile_ms,
                        exec_ms,
                        pack_ms,
                        qa_summary,
                    }) => {
                        break Ok(RemoteRunChildOutput {
                            sealed_scene_path: out_scene_path.clone(),
                            meta: *meta,
                            stdout,
                            artifact_hash,
                            cache_hit,
                            compile_ms,
                            exec_ms,
                            pack_ms,
                            qa_summary,
                        });
                    }
                    Ok(RemoteRunChildResp::Error(err)) => {
                        let _ = fs::remove_file(&out_scene_path);
                        break Err(err);
                    }
                    Err(e) => {
                        lane.kill(!spec.keep_session).await;
                        let _ = fs::remove_file(&out_scene_path);
                        return Err(internal(format!("remote-run child failed: {e:#}")));
                    }
                }
            }
        };

        if spec.keep_session {
            self.lanes.lock().await.insert(key, lane);
        } else {
            lane.shutdown(true).await;
        }
        outcome
    }
}