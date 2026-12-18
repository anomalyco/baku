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

// Do not derive Debug: two messages carry one-use bearer material.
#[derive(Serialize, Deserialize)]
pub(super) enum Admin {
    Who,
    Host { session: String, worker: String },
    Unhost { session: String, worker: String },
    Join { ticket: String },
    Resume,
    Revoke { id: String },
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

fn launch(root: &Path, role: Role) -> Result<Stream> {
    let private = farm::private_dir(root)?;
    let _lock = FileLock::acquire(&private.join("start.lock"))?;
    let admin = farm::admin_path(root);
    if let Ok(s) = ipc::connect(&admin) {
        return Ok(s);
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
    .stderr(diagnostic.try_clone()?)
    .env_remove("BAKU_TOKEN")
    .env_remove("BAKU_REQUIRE_CHECKPOINT");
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
        diagnostic.take(2048).read_to_end(&mut bytes)?;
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

fn read_ticket() -> Result<String> {
    let mut text = String::new();
    std::io::stdin().lock().take(8194).read_line(&mut text)?;
    let text = text.trim_end_matches(['\r', '\n']);
    ensure!((1..=8192).contains(&text.len()), "invalid ticket length");
    Ok(text.to_owned())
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
