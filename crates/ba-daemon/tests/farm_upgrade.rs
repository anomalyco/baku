//! Real standalone brokers, private roots and two distinct installed paths.
//! The same signed-update activation (atomic current switch) must also work
//! without a CLI or a service manager remaining alive to supervise it.
#![cfg(all(feature = "farm", target_os = "linux"))]
use anyhow::{Result, ensure};
use ba_farm::{
    iroh::{EndpointAddr, TransportAddr},
    trust::{Role, Trust},
};
use ba_supervisor::farm::{self, upgrade};
use std::{
    fs,
    os::unix::fs::{PermissionsExt, symlink},
    path::PathBuf,
    process::{Child, Command},
    time::{Duration, Instant},
};

mod common;

fn daemon_bin() -> PathBuf {
    common::daemon_bin()
}

struct Process(Child);
impl Drop for Process {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[test]
fn idle_brokers_exec_current_once_and_keep_their_role() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path().canonicalize()?;
    fs::write(
        root.join("install.json"),
        r#"{"app":"baku","artifact":"cli","method":"direct"}"#,
    )?;
    for version in ["0.7.2", "0.7.2~.update-repair"] {
        let bin = root.join("versions").join(version).join("bin");
        fs::create_dir_all(&bin)?;
        fs::set_permissions(&bin, fs::Permissions::from_mode(0o700))?;
        let src_daemon = daemon_bin();
        let exe = bin.join("ba-daemon");
        fs::copy(&src_daemon, &exe)?;
        fs::set_permissions(&exe, fs::Permissions::from_mode(0o700))?;
        common::copy_sibling_blood_runtime(&src_daemon, &exe);
    }
    let current = root.join("current");
    let activate = |version: &str| -> Result<()> {
        let link = root.join("staged");
        symlink(root.join("versions").join(version), &link)?;
        fs::rename(link, &current)?;
        Ok(())
    };
    for role in [Role::Worker, Role::Home] {
        activate("0.7.2")?;
        let local = root.join(role.as_str());
        let runtime = local.join("rt");
        let config = local.join("baku");
        fs::create_dir_all(&local)?;
        let mut trust = Trust::open(&config, role)?;
        let other = Trust::open(&local.join("other"), role.counterpart())?;
        let id = if role == Role::Home {
            trust.id()
        } else {
            other.id()
        };
        let addr = EndpointAddr::from_parts(id, [TransportAddr::Ip("127.0.0.1:4433".parse()?)]);
        if role == Role::Home {
            let generation = farm::grant(&runtime, "film")?;
            let ticket = trust.host(other.id(), generation, addr)?.unwrap();
            trust.redeem(other.id(), ticket.id, ticket.token)?;
        } else {
            trust.pin(addr)?;
            trust.paired(id)?;
        }
        drop(trust);
        let cfg = config.join("config.json");
        fs::write(&cfg, r#"{"farm":true}"#)?;
        fs::write(config.join("farm-policy.json"), r#"{"loopback":true}"#)?;
        let mut cmd = Command::new(current.join("bin/ba-daemon"));
        cmd.arg(format!("--farm-{}", role.as_str()))
            .arg("--resume")
            .env("BAKU_CONFIG", cfg)
            .env("XDG_CONFIG_HOME", &local)
            .env("BAKU_RUNTIME_DIR", &runtime)
            .env("BAKU_STATE_DIR", local.join("state"));
        if role == Role::Worker {
            cmd.arg("--cpu");
        } else {
            cmd.env("BAKU_GPU", "off");
        }
        let mut process = Process(cmd.spawn()?);
        let start = Instant::now();
        let before = loop {
            if let Ok(Some(broker)) = upgrade::watch(&runtime) {
                break broker;
            }
            ensure!(
                process.0.try_wait()?.is_none() && start.elapsed() < Duration::from_secs(20),
                "broker failed to start"
            );
            std::thread::sleep(Duration::from_millis(25));
        };
        assert!(before.replacement().is_none());
        let proc = format!("/proc/{}/exe", process.0.id());
        assert_eq!(
            fs::read_link(&proc)?,
            current.join("bin/ba-daemon").canonicalize()?
        );
        activate("0.7.2~.update-repair")?;
        assert_eq!(before.wait_for_update(&runtime, &root), Ok(true));
        assert_eq!(
            fs::read_link(proc)?,
            current.join("bin/ba-daemon").canonicalize()?
        );
        assert!(upgrade::watch(&runtime)?.unwrap().replacement().is_none());
        assert!(farm::admin_path(&runtime).exists());
        assert_eq!(farm::session_path(&runtime).exists(), role == Role::Home);
        drop(process);
        assert!(upgrade::watch(&runtime)?.is_none());
    }
    Ok(())
}

#[test]
fn permanent_policy_error_stops_service_and_reaches_interactive_caller() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let config = root.join("baku");
    fs::create_dir(&config)?;
    fs::set_permissions(&config, fs::Permissions::from_mode(0o700))?;
    let cfg = config.join("config.json");
    fs::write(&cfg, r#"{"farm":true}"#)?;
    fs::write(config.join("farm-policy.json"), b"invalid")?;
    let invoke = |args: &[&str]| {
        Command::new(daemon_bin())
            .env("XDG_CONFIG_HOME", root)
            .env("BAKU_CONFIG", &cfg)
            .env("BAKU_RUNTIME_DIR", root.join("rt"))
            .env("BAKU_STATE_DIR", root.join("state"))
            .args(args)
            .output()
    };
    let stopped = invoke(&["--farm-worker", "--resume"])?;
    assert_eq!(stopped.status.code(), Some(farm::service::EXIT_STOPPED));
    assert!(String::from_utf8_lossy(&stopped.stderr).contains("farm-policy.json"));
    let admin = invoke(&["--farm-admin", "resume"])?;
    assert!(!admin.status.success());
    assert!(String::from_utf8_lossy(&admin.stderr).contains("farm-policy.json"));
    assert!(admin.stderr.len() < 2200);
    Ok(())
}

#[test]
fn admin_id_does_not_skip_ticket_prompt_for_pending_home() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let config = root.join("baku");
    let home = Trust::open(&root.join("home"), Role::Home)?;
    let mut worker = Trust::open(&config, Role::Worker)?;
    worker.pin(EndpointAddr::from_parts(
        home.id(),
        [TransportAddr::Ip("127.0.0.1:4433".parse()?)],
    ))?;
    let id = worker.id().to_string();
    drop(worker);
    let query = || {
        Command::new(daemon_bin())
            .env("XDG_CONFIG_HOME", root)
            .env("BAKU_RUNTIME_DIR", root.join("rt"))
            .args(["--farm-admin", "id"])
            .output()
    };
    assert_eq!(String::from_utf8(query()?.stdout)?.trim(), id);
    Trust::open(&config, Role::Worker)?.paired(home.id())?;
    assert_eq!(
        String::from_utf8(query()?.stdout)?.trim(),
        format!("{id} paired")
    );
    Ok(())
}
