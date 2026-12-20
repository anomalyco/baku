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
    fs, io,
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

#[derive(Serialize, Deserialize)]
struct Job {
    blend: PathBuf,
    command: String,
    params: Value,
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
        let _ = write_frame(&mut stream, &None::<Job>);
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
        spawn.process_group(0);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        spawn.creation_flags(0x08000000);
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
) -> Result<Value> {
    for key in ["path", "out_dir"] {
        if let Some(path) = params[key].as_str() {
            params[key] = serde_json::to_value(std::path::absolute(path)?)?;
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
    while last.elapsed() < Duration::from_secs(60) {
        let (mut stream, _) = match listener.accept() {
            Ok(pair) => pair,
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(15));
                continue;
            }
            Err(e) => return Err(e.into()),
        };
        stream.set_nonblocking(false)?;
        stream.set_read_timeout(Some(Duration::from_secs(5)))?;
        let Some(Some(job)) = read_frame::<_, Option<Job>>(&mut stream)? else {
            break;
        };
        let reply = match renderer.run(binary, &job.blend, &job.command, &job.params) {
            Ok(v) => Reply::Completed(v),
            Err(e) => match e.downcast_ref::<FallbackRequired>() {
                Some(f) => Reply::Unsupported(f.reason.clone()),
                None => Reply::Failed(format!("{e:#}")),
            },
        };
        write_frame(&mut stream, &reply)?;
        last = Instant::now();
    }
    Ok(())
}
