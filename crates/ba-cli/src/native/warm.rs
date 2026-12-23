//! A short-lived owner for the worker's stdin. Session routing serializes
//! clients, so the renderer can consume exactly one immutable pin at a time.
//! The endpoint is in a private temporary directory, not a public listener.
use super::{fallback, frame, write_atomic};
use anyhow::{Context, Result};
use ba_native_script::FallbackRequired;
use ba_protocol::{read_frame, transport, write_frame};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    fs,
    io::{self, Read},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::{Duration, Instant},
};

#[derive(Serialize, Deserialize)]
struct Endpoint {
    socket: PathBuf,
    binary: PathBuf,
    build: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct CameraMeta {
    pub name: String,
    pub source: String,
    pub auto_selected: bool,
    #[serde(default)]
    pub scene_path: Option<String>,
}

#[derive(Serialize, Deserialize)]
struct Job {
    blend: PathBuf,
    command: String,
    params: Value,
    #[serde(default)]
    camera: Option<CameraMeta>,
}

#[derive(Serialize, Deserialize)]
enum Reply {
    Completed(Value),
    Unsupported(String),
    Failed(String),
}

fn connect(dir: &Path, binary: Option<&Path>) -> Option<transport::Stream> {
    let saved: Endpoint =
        serde_json::from_slice(&fs::read(dir.join("renderer.json")).ok()?).ok()?;
    let mut stream = transport::connect(&saved.socket).ok()?;
    if binary != Some(saved.binary.as_path()) || saved.build != crate::output::cli_build() {
        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
        if write_frame(&mut stream, &None::<Job>).is_ok() {
            let _ = stream.read_exact(&mut [0; 1]);
        }
        return None;
    }
    Some(stream)
}

pub(super) fn stop(dir: &Path) {
    connect(dir, None);
    let _ = fs::remove_file(dir.join("renderer.json"));
}

fn start(dir: &Path, binary: &Path) -> Result<transport::Stream> {
    let mut spawn = Command::new(std::env::current_exe()?);
    spawn
        .arg("__cycles_serve")
        .arg(binary)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        // SAFETY: setsid and close_range/getrlimit/fcntl are async-signal-safe before exec.
        unsafe {
            spawn.pre_exec(|| {
                if libc::setsid() == -1 {
                    return Err(io::Error::last_os_error());
                }
                #[cfg(target_os = "linux")]
                {
                    const CLOSE_RANGE_CLOEXEC: libc::c_uint = 1 << 2;
                    if libc::syscall(
                        libc::SYS_close_range,
                        3 as libc::c_uint,
                        libc::c_uint::MAX,
                        CLOSE_RANGE_CLOEXEC,
                    ) == 0
                    {
                        return Ok(());
                    }
                }
                let mut limit = libc::rlimit {
                    rlim_cur: 0,
                    rlim_max: 0,
                };
                let max_fd: libc::c_int =
                    if libc::getrlimit(libc::RLIMIT_NOFILE, &mut limit) == 0 && limit.rlim_cur > 3 {
                        limit.rlim_cur.min(libc::c_int::MAX as libc::rlim_t) as libc::c_int
                    } else {
                        1024
                    };
                for fd in 3..max_fd {
                    let flags = libc::fcntl(fd, libc::F_GETFD);
                    if flags != -1 && (flags & libc::FD_CLOEXEC) == 0 {
                        let _ = libc::fcntl(fd, libc::F_SETFD, flags | libc::FD_CLOEXEC);
                    }
                }
                Ok(())
            });
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::io::AsRawHandle;
        use std::os::windows::process::CommandExt;
        use windows_sys::Win32::Foundation::{HANDLE_FLAG_INHERIT, SetHandleInformation};
        use windows_sys::Win32::Storage::FileSystem::{FILE_TYPE_PIPE, GetFileType};
        for handle in [
            io::stdin().as_raw_handle(),
            io::stdout().as_raw_handle(),
            io::stderr().as_raw_handle(),
        ] {
            // SAFETY: borrowed handles; prevent inheriting the CLI caller's
            // original capture pipes into the long-lived child.
            unsafe {
                if GetFileType(handle) == FILE_TYPE_PIPE
                    && SetHandleInformation(handle, HANDLE_FLAG_INHERIT, 0) == 0
                {
                    return Err(io::Error::last_os_error().into());
                }
            }
        }
        spawn.creation_flags(0x08000200);
    }
    let mut child = spawn.spawn()?;
    let mut ready = child.stdout.take().context("renderer readiness pipe")?;
    let Some(endpoint): Option<Endpoint> = read_frame(&mut ready)? else {
        anyhow::bail!("renderer failed to bind: {}", child.wait()?);
    };
    let stream = transport::connect(&endpoint.socket)?;
    write_atomic(&dir.join("renderer.json"), &serde_json::to_vec(&endpoint)?)?;
    Ok(stream)
}

pub(super) fn run(
    dir: &Path,
    binary: &Path,
    blend: &Path,
    cmd: &str,
    mut params: Value,
    camera: Option<CameraMeta>,
) -> Result<Value> {
    for key in ["path", "out_dir"] {
        if let Some(path) = params[key].as_str() {
            let dir_hint = key == "path" && (path.ends_with('/') || path.ends_with('\\'));
            let mut abs = std::path::absolute(path)?.into_os_string();
            if dir_hint {
                abs.push(std::path::MAIN_SEPARATOR_STR);
            }
            params[key] = serde_json::to_value(PathBuf::from(abs))?;
        }
    }
    let mut stream = match connect(dir, Some(binary)) {
        Some(s) => s,
        None => start(dir, binary)?,
    };
    let job = Job {
        blend: blend.to_owned(),
        command: cmd.to_owned(),
        params,
        camera,
    };
    write_frame(&mut stream, &Some(job))?;
    // Never resubmit a sent job: output may already have been installed.
    match read_frame::<_, Reply>(&mut stream)?.context("renderer disconnected")? {
        Reply::Completed(value) => Ok(value),
        Reply::Unsupported(reason) => Err(fallback(reason)),
        Reply::Failed(message) => anyhow::bail!("{message}"),
    }
}

pub(crate) fn serve(binary: &Path) -> Result<()> {
    let mut builder = tempfile::Builder::new();
    builder.prefix("bac");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        builder.permissions(fs::Permissions::from_mode(0o700));
    }
    let folder = builder.tempdir()?;
    let endpoint = Endpoint {
        socket: folder.path().join("r"),
        binary: binary.to_owned(),
        build: crate::output::cli_build().to_owned(),
    };
    let listener = transport::bind(&endpoint.socket)?;
    listener.set_nonblocking(true)?;
    write_frame(&mut io::stdout().lock(), &endpoint)?;
    let mut renderer = frame::Renderer::default();
    let mut last = Instant::now();
    let mut draining = false;
    loop {
        if !draining && last.elapsed() >= Duration::from_secs(60) {
            // Stop accepting new work first, then drain already connected clients.
            let _ = transport::remove_endpoint(&endpoint.socket);
            draining = true;
        }
        let (mut stream, _) = match listener.accept() {
            Ok(pair) => pair,
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                if draining {
                    break;
                }
                std::thread::sleep(Duration::from_millis(15));
                continue;
            }
            Err(e) => return Err(e.into()),
        };
        stream.set_nonblocking(false)?;
        stream.set_read_timeout(Some(Duration::from_secs(5)))?;
        let job = match read_frame::<_, Option<Job>>(&mut stream) {
            Ok(Some(Some(job))) => job,
            Ok(Some(None)) => {
                drop(renderer);
                let _ = std::io::Write::write_all(&mut stream, &[1]);
                return Ok(());
            }
            Ok(None) | Err(_) => continue,
        };
        let reply = match renderer.run(
            binary,
            &job.blend,
            &job.command,
            &job.params,
            job.camera.as_ref(),
        ) {
            Ok(v) => Reply::Completed(v),
            Err(e) => match e.downcast_ref::<FallbackRequired>() {
                Some(f) => Reply::Unsupported(f.reason.clone()),
                None => Reply::Failed(format!("{e:#}")),
            },
        };
        let _ = write_frame(&mut stream, &reply);
        last = Instant::now();
    }
    Ok(())
}
