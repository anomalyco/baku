//! `ba worker` talks to this administrative channel, never the session
//! server or the public command registry. Invitations travel only in pipes
//! and in the paired TLS handshake.
use super::{ipc, trust_dir};
use anyhow::{Context, Result, bail, ensure};
use ba_commands::handlers::config;
use ba_farm::{
    Hash,
    invite::Invite,
    iroh::EndpointId,
    random,
    trust::{Role, Trust},
};
use ba_protocol::{BaConfig, platform, transport::Stream};
use ba_supervisor::{FileLock, farm};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    io::{BufRead, Read, Seek, Write},
    path::Path,
    process::{Command, Stdio},
};
use tokio::sync::mpsc;

// Do not derive Debug: these messages can carry one-use bearer material.
#[derive(Serialize, Deserialize)]
pub(super) enum Admin {
    Who,
    Host {
        session: String,
        worker: String,
    },
    Unhost {
        session: String,
        worker: String,
    },
    Invite {
        session: String,
        lifetime_s: u64,
        loopback: bool,
    },
    Inspect {
        id: String,
    },
    ReportHealth {
        id: String,
        status: String,
    },
    Permit {
        session: String,
        invites: Vec<String>,
        #[serde(default)]
        skip_home: bool,
    },
    Join {
        ticket: String,
    },
    Resume,
    Revoke {
        id: String,
    },
}

#[derive(Serialize, Deserialize)]
pub(super) enum Reply {
    Who {
        id: String,
        paired: bool,
    },
    Ticket {
        id: String,
        home: String,
        expires: u64,
        text: String,
    },
    Invitation {
        id: String,
        token: String,
    },
    State(String),
    Permit(String),
    Ok,
    Rejected,
}

pub(super) struct Request {
    pub action: Admin,
    stream: Stream,
}

impl Request {
    pub fn respond(&mut self, reply: Reply) {
        let _ = ipc::write(&mut self.stream, &reply);
    }
}

pub(super) fn accept(listener: ipc::Listener) -> mpsc::Receiver<Request> {
    let (tx, rx) = mpsc::channel(8);
    std::thread::spawn(move || {
        loop {
            if let Ok(mut stream) = listener.accept()
                && let Ok((scope, action)) = ipc::read::<(Hash, Admin)>(&mut stream)
                && super::names(&platform::runtime_dir()).is_ok_and(|n| n.scope() == scope)
                && tx.blocking_send(Request { action, stream }).is_err()
            {
                break;
            }
        }
    });
    rx
}

pub(super) fn enabled(on: bool) -> Result<()> {
    let file = BaConfig::config_path();
    let mut cfg = BaConfig::load_file(&file)?;
    if cfg.farm != on {
        cfg.farm = on;
        let keys = ["farm"];
        let (set, remove): (&[&str], &[&str]) = if on { (&keys, &[]) } else { (&[], &keys) };
        config::persist_keys_to(&file, &cfg, set, remove).map_err(anyhow::Error::msg)?;
    }
    Ok(())
}

/// A launching administrator supplies two independent fresh capabilities
/// over an inherited pipe. A user service rotates both on every restart.
pub(super) fn capabilities(activate: bool) -> Result<[Hash; 2]> {
    let mut caps = [random(), random()];
    if activate {
        std::io::stdin()
            .lock()
            .read_exact(caps.as_flattened_mut())?;
    }
    Ok(caps)
}

pub(super) fn scrub(cmd: &mut Command) {
    cmd.env_remove("BAKU_JOIN_TOKEN")
        .env_remove("BAKU_TOKEN")
        .env_remove("BAKU_REQUIRE_CHECKPOINT");
    for (name, _) in std::env::vars_os() {
        let key = name.to_string_lossy().to_ascii_uppercase();
        if key.starts_with("BAKU_") && key.ends_with("_API_KEY") {
            cmd.env_remove(name);
        }
    }
    if std::env::var_os("RUST_BACKTRACE").is_none() {
        cmd.env("RUST_BACKTRACE", "1");
    }
}

fn launch(root: &Path, role: Role) -> Result<Stream> {
    let private = farm::private_dir(root)?;
    let _lock = FileLock::acquire(&private.join("start.lock"))?;
    let admin = farm::admin_path(root);
    // A just-revoked broker withdraws its admin endpoint before draining
    // iroh and releasing the identity and runtime locks. Do not race its
    // final cleanup, or wait indefinitely for a wedged service.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
    loop {
        if let Ok(s) = ipc::connect(&admin) {
            return Ok(s);
        }
        match fs::OpenOptions::new()
            .write(true)
            .open(private.join("broker.lock"))
        {
            Ok(file) => match file.try_lock() {
                Ok(()) => break,
                Err(fs::TryLockError::WouldBlock) => (),
                Err(fs::TryLockError::Error(e)) => return Err(e.into()),
            },
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => break,
            Err(e) => return Err(e.into()),
        }
        ensure!(
            std::time::Instant::now() < deadline,
            "broker still draining"
        );
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    // A pipe can fill before the ready byte, or wait for EOF throughout
    // the broker lifetime. Read a bounded diagnostic only on startup failure.
    let mut diagnostic = tempfile::tempfile_in(&private)?;
    let mut cmd = Command::new(std::env::current_exe()?);
    cmd.arg(match role {
        Role::Home => "--farm-home",
        Role::Worker => "--farm-worker",
    })
    .arg("--resume")
    .arg("--activate")
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(diagnostic.try_clone()?);
    scrub(&mut cmd);
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    let mut child = cmd.spawn()?;
    let caps: [Hash; 2] = [random(), random()];
    child
        .stdin
        .take()
        .context("broker bootstrap")?
        .write_all(caps.as_flattened())?;
    let mut response = [0; 1];
    if child
        .stdout
        .take()
        .context("broker startup")?
        .read_exact(&mut response)
        .is_err()
        || response != [1]
    {
        diagnostic.rewind()?;
        let mut bytes = Vec::new();
        diagnostic.read_to_end(&mut bytes)?;
        bail!(
            "cannot start broker: {}",
            String::from_utf8_lossy(&bytes).trim()
        );
    }
    ipc::connect(&admin)
}

fn call(mut s: Stream, action: Admin) -> Result<Reply> {
    s.set_read_timeout(Some(std::time::Duration::from_secs(35)))?;
    ipc::write(
        &mut s,
        &(super::names(&platform::runtime_dir())?.scope(), action),
    )?;
    match ipc::read(&mut s)? {
        Reply::Rejected => {
            bail!("worker request refused; check the identity, grant and invite expiry")
        }
        result => Ok(result),
    }
}

fn worker_id(root: &Path) -> Result<(EndpointId, bool)> {
    if let Ok(s) = ipc::connect(&farm::admin_path(root)) {
        let Reply::Who { id, paired } = call(s, Admin::Who)? else {
            bail!("not a worker")
        };
        return Ok((id.parse()?, paired));
    }
    let trust = Trust::open(&trust_dir()?, Role::Worker)?;
    Ok((trust.id(), trust.is_paired()))
}

pub(super) fn read_ticket() -> Result<String> {
    let mut text = String::new();
    std::io::stdin().lock().take(8194).read_line(&mut text)?;
    let text = text.trim_end_matches(['\r', '\n']);
    ensure!((1..=8192).contains(&text.len()), "invalid ticket length");
    Ok(text.to_owned())
}

fn cloud_id(id: &str) -> bool {
    id.len() == 32
        && id
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

fn permit_ids(raw: &str) -> Result<Vec<String>> {
    let mut ids = Vec::new();
    for id in raw.split(',') {
        ensure!(
            ids.len() < ba_protocol::farm::MAX_PEERS
                && cloud_id(id)
                && !ids.iter().any(|old| old == id),
            "expected distinct full invitation IDs"
        );
        ids.push(id.to_owned());
    }
    Ok(ids)
}

/// Inspection must never resurrect a broker. An absent or stale socket is
/// normal after a crash; a missing capability on a live socket, a refused
/// scope or a malformed response is not evidence that a lease is gone.
fn inspect(root: &Path, id: &str) -> Result<String> {
    ensure!(cloud_id(id), "invalid invitation ID");
    let path = farm::admin_path(root);
    let stream = match ipc::connect(&path) {
        Ok(s) => s,
        Err(e) => match e.downcast_ref::<std::io::Error>().map(std::io::Error::kind) {
            Some(std::io::ErrorKind::ConnectionRefused) => return Ok("gone".into()),
            Some(std::io::ErrorKind::NotFound) if !path.try_exists()? => return Ok("gone".into()),
            _ => return Err(e),
        },
    };
    match call(stream, Admin::Inspect { id: id.into() })? {
        Reply::State(state)
            if matches!(
                state.as_str(),
                "pending" | "idle" | "busy" | "reconnecting" | "gone"
            ) =>
        {
            Ok(state)
        }
        _ => bail!("invalid inspection reply"),
    }
}

#[cfg(unix)]
fn output_pipe() -> bool {
    use std::os::{fd::AsFd, unix::fs::FileTypeExt};
    std::io::stdout()
        .as_fd()
        .try_clone_to_owned()
        .and_then(|fd| fs::File::from(fd).metadata())
        .is_ok_and(|m| m.file_type().is_fifo())
}

#[cfg(windows)]
fn output_pipe() -> bool {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{FILE_TYPE_PIPE, GetFileType};
    // SAFETY: the standard output handle is borrowed for this call only.
    unsafe { GetFileType(std::io::stdout().as_raw_handle()) == FILE_TYPE_PIPE }
}

fn existing_role() -> Result<Role> {
    #[derive(Deserialize)]
    struct Header {
        role: Role,
    }
    let file = fs::File::open(trust_dir()?.join("workers.json"))?;
    Ok(serde_json::from_reader::<_, Header>(file.take(256 << 10))?.role)
}

fn provision(role: Role) {
    // A private invocation/test root must never leak into login services.
    if std::env::var_os(platform::ENV_RUNTIME_DIR).is_some()
        || std::env::var_os(platform::ENV_STATE_DIR).is_some()
        || std::env::var_os("BAKU_CONFIG").is_some()
        || std::env::var_os("XDG_CONFIG_HOME").is_some()
    {
        return;
    }
    if let Ok(exe) = std::env::current_exe()
        && let Err(e) = farm::service::install(&exe, role.as_str())
    {
        eprintln!("worker is running; automatic login resume unavailable: {e}");
    }
}

pub(super) fn run(args: &[String]) -> Result<()> {
    let root = platform::runtime_dir();
    match args {
        [action] if action == "id" => {
            let (id, paired) = worker_id(&root)?;
            println!("{id}{}", if paired { " paired" } else { "" });
        }
        [action, session, seconds] if action == "invite" => {
            ensure!(
                output_pipe(),
                "a cloud invitation needs a private stdout pipe"
            );
            ensure!(
                ba_supervisor::paths::validate_session_id(session).is_ok(),
                "invalid session ID"
            );
            let lifetime_s = seconds.parse::<u64>()?;
            ensure!(
                (1..=86_400).contains(&lifetime_s),
                "invalid cloud invitation lifetime"
            );
            let policy = super::Policy::load(&trust_dir()?)?;
            ensure!(
                policy.loopback != policy.relay,
                "enable relay or loopback in farm-policy.json"
            );
            let request = Admin::Invite {
                session: session.clone(),
                lifetime_s,
                loopback: policy.loopback,
            };
            let Reply::Invitation { id, token } = call(launch(&root, Role::Home)?, request)? else {
                bail!("invalid invitation reply")
            };
            let reply = serde_json::json!({ "id": id, "token": token });
            let mut out = std::io::stdout().lock();
            if writeln!(out, "{reply}").and_then(|()| out.flush()).is_err() {
                if let Ok(s) = ipc::connect(&farm::admin_path(&root)) {
                    let _ = call(s, Admin::Revoke { id });
                }
                bail!("cannot deliver cloud invitation");
            }
        }
        [action, id] if action == "inspect" => {
            println!("{}", inspect(&root, id)?);
        }
        [action, id, status] if action == "health" => {
            ensure!(cloud_id(id), "invalid invitation ID");
            ensure!(
                ba_farm::health::HealthStatus::parse(status).is_some(),
                "invalid health status"
            );
            if let Ok(stream) = ipc::connect(&farm::admin_path(&root)) {
                let _ = call(
                    stream,
                    Admin::ReportHealth {
                        id: id.clone(),
                        status: status.clone(),
                    },
                )?;
            }
        }
        [action, session, ids, tail @ ..]
            if action == "permit"
                && (tail.is_empty() || (tail.len() == 1 && tail[0] == "--cloud-only")) =>
        {
            ensure!(output_pipe(), "a render permit needs a private stdout pipe");
            ensure!(
                ba_supervisor::paths::validate_session_id(session).is_ok(),
                "invalid session ID"
            );
            let request = Admin::Permit {
                session: session.clone(),
                invites: permit_ids(ids)?,
                skip_home: !tail.is_empty(),
            };
            let Reply::Permit(operation) = call(ipc::connect(&farm::admin_path(&root))?, request)?
            else {
                bail!("invalid permit reply")
            };
            ensure!(cloud_id(&operation), "invalid render permit");
            println!("{operation}");
        }
        [action, session, worker] if action == "host" => {
            ba_supervisor::paths::validate_session_id(session)?;
            let id = worker.parse::<EndpointId>().context("invalid worker ID")?;
            let s = launch(&root, Role::Home)?;
            match call(
                s,
                Admin::Host {
                    session: session.clone(),
                    worker: id.to_string(),
                },
            )? {
                Reply::Ticket {
                    id,
                    home,
                    expires,
                    text,
                } => {
                    eprintln!("home {home}");
                    eprintln!("invite {id} expires at {expires} (Unix seconds)");
                    println!("{text}");
                }
                Reply::Ok => eprintln!("session authorized for {id}"),
                _ => bail!("invalid admin reply"),
            }
            provision(Role::Home);
        }
        [action, session, worker] if action == "unhost" => {
            ba_supervisor::paths::validate_session_id(session)?;
            let worker = worker.parse::<EndpointId>()?.to_string();
            ensure!(existing_role()? == Role::Home, "not a home");
            let stream = launch(&root, Role::Home)?;
            ensure!(
                matches!(
                    call(
                        stream,
                        Admin::Unhost {
                            session: session.clone(),
                            worker
                        }
                    )?,
                    Reply::Ok
                ),
                "unhost failed"
            );
        }
        [action] if action == "join" => {
            let ticket = read_ticket()?;
            let (id, _) = worker_id(&root)?;
            let invite = Invite::decode(&ticket, id)
                .map_err(|_| anyhow::anyhow!("invalid, expired or incorrectly bound invitation"))?;
            eprintln!("home {} (compare on your trusted channel)", invite.addr.id);
            let s = launch(&root, Role::Worker)?;
            ensure!(
                matches!(call(s, Admin::Join { ticket })?, Reply::Ok),
                "pairing failed"
            );
            provision(Role::Worker);
        }
        [action] if action == "resume" => {
            let s = launch(&root, Role::Worker)?;
            ensure!(
                matches!(call(s, Admin::Resume)?, Reply::Ok),
                "resume failed"
            );
        }
        [action, id] if action == "revoke" => {
            let role = existing_role()?;
            if let Ok(s) = ipc::connect(&farm::admin_path(&root)) {
                ensure!(
                    matches!(call(s, Admin::Revoke { id: id.clone() })?, Reply::Ok),
                    "revocation failed"
                );
            } else {
                let mut t = Trust::open(&trust_dir()?, role)?;
                if role == Role::Home {
                    t = t.with_names(super::names(&root)?)?;
                }
                ensure!(t.revoke(id)?, "unknown worker or invite");
                if !t.active() {
                    enabled(false)?;
                    if role == Role::Worker {
                        super::purge_cache()?;
                    }
                }
            }
            if !BaConfig::load_file(BaConfig::config_path())?.farm
                && std::env::var_os(platform::ENV_RUNTIME_DIR).is_none()
                && std::env::var_os(platform::ENV_STATE_DIR).is_none()
                && std::env::var_os("XDG_CONFIG_HOME").is_none()
                && std::env::var_os("BAKU_CONFIG").is_none()
            {
                let _ = farm::service::uninstall(role.as_str());
            }
        }
        _ => bail!("invalid worker administration request"),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const ID: &str = "0123456789abcdef0123456789abcdef";

    #[test]
    fn permits_require_an_exact_nonempty_set() {
        let other = "fedcba9876543210fedcba9876543210";
        assert_eq!(permit_ids(&format!("{ID},{other}")).unwrap(), [ID, other]);
        for invalid in [
            String::new(),
            ID.to_uppercase(),
            ID[1..].to_owned(),
            format!("{ID},{ID}"),
            format!("{ID},"),
            format!("{ID}, {other}"),
        ] {
            assert!(permit_ids(&invalid).is_err());
        }
    }

    #[test]
    fn inspection_distinguishes_absence_from_an_inaccessible_broker() -> Result<()> {
        let dir = tempfile::tempdir_in(ba_test_support::test_root())?;
        let root = dir.path();
        assert_eq!(inspect(root, ID)?, "gone");
        assert!(!root.join("farm").exists());
        farm::prepare_endpoints(root)?;
        let path = farm::admin_path(root);
        drop(ba_protocol::transport::bind(&path)?);
        assert_eq!(inspect(root, ID)?, "gone");
        ba_protocol::transport::remove_endpoint(&path)?;
        let listener = ipc::Listener::bind(path.clone(), random())?;
        fs::remove_file(ipc::cap_path(&path))?;
        assert!(inspect(root, ID).is_err());
        drop(listener);

        for reply in [
            Reply::Rejected,
            Reply::State("invalid".into()),
            Reply::State("idle".into()),
        ] {
            let allowed = matches!(&reply, Reply::State(state) if state == "idle");
            let listener = ipc::Listener::bind(path.clone(), random())?;
            let broker = std::thread::spawn(move || -> Result<()> {
                let mut stream = listener.accept()?;
                let (_, action): (Hash, Admin) = ipc::read(&mut stream)?;
                assert!(matches!(action, Admin::Inspect { id } if id == ID));
                ipc::write(&mut stream, &reply)
            });
            let result = inspect(root, ID);
            broker.join().unwrap()?;
            if allowed {
                assert_eq!(result?, "idle");
            } else {
                assert!(result.is_err());
            }
        }
        Ok(())
    }

    #[test]
    fn farm_admin_writes_no_bperf_files() -> Result<()> {
        assert!(!super::super::records_perf("--farm-admin"));
        assert!(super::super::records_perf("--farm-home"));
        assert!(super::super::records_perf("--farm-worker"));

        let dir = tempfile::tempdir_in(ba_test_support::test_root())?;
        let out = Command::new(std::env::current_exe()?)
            .args([
                "--ignored",
                "farm_admin_no_bperf_sentinel",
                "--test-threads=1",
            ])
            .env(platform::ENV_RUNTIME_DIR, dir.path())
            .output()?;
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        ensure!(
            out.status.success() && stdout.contains("1 passed"),
            "sentinel failed: status={:?}\nstdout:\n{stdout}\nstderr:\n{stderr}",
            out.status
        );
        let logs = dir.path().join("logs");
        if logs.exists() {
            let bperf: Vec<_> = fs::read_dir(&logs)?
                .filter_map(Result::ok)
                .map(|e| e.path())
                .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("bperf"))
                .collect();
            assert!(
                bperf.is_empty(),
                "--farm-admin wrote unexpected .bperf files: {bperf:?}"
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "sentinel: only run by farm_admin_writes_no_bperf_files"]
    fn farm_admin_no_bperf_sentinel() {
        let args = vec!["--farm-admin".to_owned(), "inspect".to_owned(), ID.to_owned()];
        crate::engine_ops::farm_run(&args).expect("--farm-admin inspect");
    }
}
