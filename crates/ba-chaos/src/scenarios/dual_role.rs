//! H4 (`dual_role_frame_chaos`): exercises dual-role Home+Worker peer execution
//! on a single installation (both Home-first and Worker-first, sharing each
//! host's runtime directory and GPU-slot admission), exact non-opaque rejection
//! diagnostics, `render.frame --worker <NAME|ID>` and `--farm` remote
//! single-still dispatch (plus unknown-worker errors), and SIGKILL/resume of a
//! secondary worker while the same host's Home broker stays alive.

use crate::{
    Harness, Profile, lan,
    process::{self, Process},
    scenarios::verify,
    workloads,
};
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::{Duration, Instant},
};
use tempfile::TempDir;

const SESSION_A: &str = "chaos-dual-a";
const SESSION_B: &str = "chaos-dual-b";
const READY_TIMEOUT: Duration = Duration::from_secs(120);

/// One isolated Baku installation capable of running BOTH `--farm-home` and
/// `--farm-worker` simultaneously on the same config, runtime and state roots.
struct PeerHost {
    label: &'static str,
    ba_bin: String,
    daemon_bin: PathBuf,
    deadline: Instant,
    _private: TempDir,
    base: PathBuf,
    rt: PathBuf,
    session: &'static str,
    extra_env: Vec<(String, String)>,
}

impl PeerHost {
    fn new(
        h: &Harness,
        label: &'static str,
        session: &'static str,
        device: &str,
    ) -> Result<Self> {
        let private = tempfile::Builder::new()
            .prefix(&format!("ba-cm-h4-{label}-"))
            .tempdir_in(&h.cfg.home.workdir)
            .with_context(|| format!("create isolated peer {label}"))?;
        let base = private
            .path()
            .canonicalize()
            .unwrap_or_else(|_| private.path().to_path_buf());
        let rt = base.join("rt");
        for sub in ["rt", "state", "baku", "cache", "data", "tmp"] {
            fs::create_dir_all(base.join(sub))?;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(base.join("baku"), fs::Permissions::from_mode(0o700))?;
        }
        let slot_prefix = rt.join("gpu-slot");
        fs::write(
            base.join("baku/farm-policy.json"),
            json!({
                "device": device,
                "loopback": true,
                "relay": false,
            })
            .to_string(),
        )?;
        fs::write(
            base.join("baku/config.json"),
            json!({
                "farm": true,
                "cycles_device": device,
                "gpu_slot_prefix": slot_prefix,
            })
            .to_string(),
        )?;
        let daemon_bin = lan::resolve_local_daemon(&h.cfg.home.ba_bin);
        let extra_env = h
            .cfg
            .home
            .extra_env
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        Ok(Self {
            label,
            ba_bin: h.cfg.home.ba_bin.clone(),
            daemon_bin,
            deadline: h.deadline,
            _private: private,
            base,
            rt,
            session,
            extra_env,
        })
    }

    fn cmd(&self, program: &Path) -> Command {
        let mut c = Command::new(program);
        for (k, v) in &self.extra_env {
            c.env(k, v);
        }
        c.env_remove("BAKU_TOKEN")
            .env_remove("BAKU_JOIN_TOKEN")
            .env_remove("BAKU_DAEMON_BIN")
            .env_remove("BAKU_FRAME_STORE")
            .env("HOME", &self.base)
            .env("XDG_CONFIG_HOME", &self.base)
            .env("XDG_CACHE_HOME", self.base.join("cache"))
            .env("XDG_DATA_HOME", self.base.join("data"))
            .env("XDG_RUNTIME_DIR", &self.rt)
            .env("TMPDIR", self.base.join("tmp"))
            .env("BAKU_CONFIG", self.base.join("baku/config.json"))
            .env("BAKU_RUNTIME_DIR", &self.rt)
            .env("BAKU_STATE_DIR", self.base.join("state"))
            .stdin(Stdio::null());
        c
    }

    fn ba_cmd(&self, args: &[&str]) -> Command {
        let mut c = self.cmd(Path::new(&self.ba_bin));
        c.args(["--session", self.session]).args(args);
        c
    }

    fn ba(&self, args: &[&str], label: &str) -> Result<String> {
        let mut c = self.ba_cmd(args);
        process::capture_diag(&mut c, self.deadline)
            .with_context(|| format!("peer {}: {label}", self.label))
    }

    fn admin(&self, args: &[&str], label: &str) -> Result<String> {
        let mut c = self.cmd(&self.daemon_bin);
        c.arg("--farm-admin").args(args);
        process::capture_diag(&mut c, self.deadline)
            .with_context(|| format!("peer {}: {label}", self.label))
    }

    fn worker_id(&self) -> Result<(String, bool)> {
        let out = self.admin(&["id"], "farm-admin id")?;
        parse_worker_id(&out)
    }

    fn join_ticket(&self, ticket: &str) -> Result<std::process::Output> {
        let mut child = self
            .cmd(&self.daemon_bin)
            .args(["--farm-admin", "join"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .with_context(|| format!("peer {}: spawn farm-admin join", self.label))?;
        if let Some(mut stdin) = child.stdin.take() {
            let _ = writeln!(stdin, "{}", ticket.trim());
        }
        child
            .wait_with_output()
            .with_context(|| format!("peer {}: wait farm-admin join", self.label))
    }

    fn read_self_id(&self, rel_store: &str) -> Result<String> {
        let path = self.base.join(rel_store);
        let doc: Value = serde_json::from_slice(&fs::read(&path)?)
            .with_context(|| format!("parse {}", path.display()))?;
        doc["self_id"]
            .as_str()
            .map(str::to_owned)
            .with_context(|| format!("missing self_id in {}", path.display()))
    }

    fn wait_idle_worker(&self, h: &Harness, worker_id: &str) -> Result<()> {
        let start = Instant::now();
        let status_path = self.rt.join("farm/status.json");
        loop {
            h.check()?;
            if let Ok(bytes) = fs::read(&status_path)
                && let Ok(doc) = serde_json::from_slice::<Value>(&bytes)
                && status_has_idle_worker(&doc, worker_id)
            {
                return Ok(());
            }
            ensure!(
                start.elapsed() < READY_TIMEOUT,
                "peer {}: timed out waiting for worker {worker_id} to become idle",
                self.label
            );
            h.pause(Duration::from_millis(150))?;
        }
    }

    fn load_synthetic_scene(&self, script: &Path) -> Result<()> {
        let script_str = script.to_str().context("script path")?;
        self.ba(&["session.reset"], "session.reset")?;
        self.ba(&["run", script_str], "load synthetic scene")?;
        Ok(())
    }

    fn spawn_render_frame(
        &self,
        frame: u32,
        out: &Path,
        dims: (u32, u32),
        samples: u32,
        device_flag: &str,
        extra: &[&str],
    ) -> Result<Process> {
        let mut c = self.ba_cmd(&[
            "render.frame",
            "--frame",
            &frame.to_string(),
            "--path",
            out.to_str().context("output path")?,
            "--width",
            &dims.0.to_string(),
            "--height",
            &dims.1.to_string(),
            "--samples",
            &samples.to_string(),
            "--engine",
            "CYCLES",
            "--device",
            device_flag,
            "--attach",
            "none",
        ]);
        c.args(extra);
        Process::spawn(&mut c, self.deadline)
    }

    fn config_farm_enabled(&self) -> Result<bool> {
        let bytes = fs::read(self.base.join("baku/config.json"))?;
        config_keeps_farm_enabled(&bytes)
    }

    fn teardown(&self) {
        let mut shutdown = self.ba_cmd(&["session.shutdown"]);
        let _ = process::capture(&mut shutdown, Instant::now() + Duration::from_secs(5));
        for (lock, flag) in [
            ("worker-broker.lock", "--farm-worker"),
            ("home-broker.lock", "--farm-home"),
            ("broker.lock", "--farm-worker"),
            ("broker.lock", "--farm-home"),
        ] {
            let _ = process::stop_role_broker(&self.rt, lock, flag, "TERM");
        }
    }
}

impl Drop for PeerHost {
    fn drop(&mut self) {
        self.teardown();
    }
}

fn parse_worker_id(output: &str) -> Result<(String, bool)> {
    let line = output
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .context("empty farm-admin id output")?;
    let mut parts = line.split_whitespace();
    let id = parts.next().context("missing worker id")?;
    ensure!(
        id.len() == 64 && id.bytes().all(|b| b.is_ascii_hexdigit()),
        "invalid 64-hex worker id in farm-admin id output"
    );
    let paired = match parts.next() {
        None => false,
        Some("paired") => true,
        Some(other) => bail!("unexpected farm-admin id suffix: {other}"),
    };
    ensure!(parts.next().is_none(), "trailing tokens in farm-admin id output");
    Ok((id.to_owned(), paired))
}

fn status_has_idle_worker(doc: &Value, worker_id: &str) -> bool {
    let snap = doc.get("snapshot").unwrap_or(doc);
    if snap["role"] != "home" {
        return false;
    }
    snap["workers"].as_array().is_some_and(|ws| {
        ws.iter()
            .any(|w| w["id"].as_str() == Some(worker_id) && w["state"].as_str() == Some("idle"))
    })
}

fn check_unknown_worker_error(err: &str, expected_worker_id: &str, selector: &str) -> Result<()> {
    ensure!(
        err.contains("Available workers:"),
        "unknown-worker error missing 'Available workers:': {err}"
    );
    ensure!(
        err.contains(expected_worker_id),
        "unknown-worker error missing paired worker {expected_worker_id}: {err}"
    );
    ensure!(
        !err.contains(selector),
        "unknown-worker error echoed caller selector '{selector}'"
    );
    Ok(())
}

fn check_rejection_not_opaque(stderr: &str, secret_ticket: &str) -> Result<()> {
    let trimmed = stderr.trim();
    ensure!(!trimmed.is_empty(), "rejected join produced empty stderr");
    ensure!(
        !trimmed.contains("worker request refused"),
        "rejected join emitted opaque 'worker request refused': {trimmed}"
    );
    ensure!(
        !trimmed.contains(secret_ticket),
        "rejected join echoed raw invitation ticket"
    );
    Ok(())
}

fn config_keeps_farm_enabled(bytes: &[u8]) -> Result<bool> {
    let doc: Value = serde_json::from_slice(bytes).context("parse config.json")?;
    Ok(doc["farm"].as_bool() == Some(true))
}

pub fn run(h: &Harness) -> Result<Value> {
    let started = Instant::now();
    let (width, height, samples) = match h.cfg.run.profile {
        Profile::Quick => (128u32, 96u32, 2u32),
        Profile::Standard => (192u32, 144u32, 4u32),
        Profile::Nightmare => (320u32, 240u32, 8u32),
    };
    let device = h.cfg.home.device.as_str();
    let device_flag = if device == "CPU" { "CPU" } else { "GPU" };

    let work = h.root.join("h4-dual-role-frame");
    fs::create_dir_all(&work)?;
    let script = work.join("scene.blood");
    fs::write(&script, workloads::synthetic_blood(2))?;

    // Optional live-LAN check when the harness already has paired LAN workers.
    let mut lan_still_sha = None;
    if let Some(lane) = h.workers.first() {
        h.ready()?;
        let bad_lan = work.join("lan-bad.png");
        let mut bad_cmd = h.command();
        bad_cmd.args([
            "render.frame",
            "--frame",
            "1",
            "--path",
            bad_lan.to_str().context("lan bad path")?,
            "--width",
            &width.to_string(),
            "--height",
            &height.to_string(),
            "--samples",
            &samples.to_string(),
            "--engine",
            "CYCLES",
            "--device",
            device_flag,
            "--worker",
            "no-such-chaos-lan-worker",
            "--attach",
            "none",
        ]);
        let err = process::capture_diag(&mut bad_cmd, h.deadline)
            .expect_err("unknown LAN worker must be rejected");
        check_unknown_worker_error(&format!("{err:#}"), &lane.id, "no-such-chaos-lan-worker")?;
        ensure!(!bad_lan.exists(), "unknown LAN worker wrote output file");

        let lan_out = work.join("lan-still.png");
        let mut ok_cmd = h.command();
        ok_cmd.args([
            "render.frame",
            "--frame",
            "1",
            "--path",
            lan_out.to_str().context("lan out path")?,
            "--width",
            &width.to_string(),
            "--height",
            &height.to_string(),
            "--samples",
            &samples.to_string(),
            "--engine",
            "CYCLES",
            "--device",
            device_flag,
            "--worker",
            &lane.id,
            "--attach",
            "none",
        ]);
        process::capture_diag(&mut ok_cmd, h.deadline).context("LAN render.frame --worker")?;
        lan_still_sha = Some(verify::verify_png(&lan_out, Some((width, height)), true)?);
    }

    // Two isolated loopback peers: A starts Home-first, B starts Worker-first.
    let peer_a = PeerHost::new(h, "a", SESSION_A, device)?;
    let peer_b = PeerHost::new(h, "b", SESSION_B, device)?;

    // 1. Pair B (primary Worker) -> A (primary Home).
    let (b_worker_id, b_paired) = peer_b.worker_id()?;
    ensure!(!b_paired, "fresh peer B should not be paired");
    let ticket_a_for_b = peer_a.ba(&["worker", "host", &b_worker_id], "host B worker")?;
    let a_home_id = peer_a.read_self_id("baku/workers.json")?;
    let joined_b = peer_b.join_ticket(&ticket_a_for_b)?;
    ensure!(
        joined_b.status.success(),
        "peer B failed to join A: {}",
        verify::redact_output(
            &String::from_utf8_lossy(&joined_b.stdout),
            &String::from_utf8_lossy(&joined_b.stderr),
        )
    );
    peer_a.wait_idle_worker(h, &b_worker_id)?;

    // 2. Upgrade BOTH peers to dual-role (A gains secondary Worker, B gains secondary Home).
    let (a_worker_id, a_paired) = peer_a.worker_id()?;
    ensure!(!a_paired && a_worker_id != a_home_id);
    ensure!(
        peer_a.base.join("baku/worker/workers.json").is_file(),
        "peer A secondary worker store missing"
    );
    ensure!(
        peer_a.rt.join("farm/admin.sock").exists() && peer_a.rt.join("farm/s.sock").exists(),
        "peer A Home sockets disturbed by worker init"
    );

    // Bad ticket rejection must be explicit, never opaque, and never echo the ticket.
    let bogus = "bakuwrk1_invalid_chaos_probe_ticket";
    let bad_join = peer_a.join_ticket(bogus)?;
    ensure!(!bad_join.status.success(), "bogus ticket was accepted");
    check_rejection_not_opaque(&String::from_utf8_lossy(&bad_join.stderr), bogus)?;

    let ticket_b_for_a = peer_b.ba(&["worker", "host", &a_worker_id], "host A worker")?;
    let b_home_id = peer_b.read_self_id("baku/home/workers.json")?;
    ensure!(b_home_id != b_worker_id);
    let joined_a = peer_a.join_ticket(&ticket_b_for_a)?;
    ensure!(
        joined_a.status.success(),
        "peer A secondary worker failed to join B: {}",
        verify::redact_output(
            &String::from_utf8_lossy(&joined_a.stdout),
            &String::from_utf8_lossy(&joined_a.stderr),
        )
    );
    peer_b.wait_idle_worker(h, &a_worker_id)?;
    peer_a.wait_idle_worker(h, &b_worker_id)?;
    ensure!(process::is_locked(&peer_a.rt.join("farm/broker.lock"))?);
    ensure!(process::is_locked(
        &peer_a.rt.join("farm/worker-broker.lock")
    )?);
    ensure!(process::is_locked(&peer_b.rt.join("farm/broker.lock"))?);
    ensure!(process::is_locked(&peer_b.rt.join("farm/home-broker.lock"))?);

    // 3. Load scenes and verify unknown-worker error on render.frame.
    peer_a.load_synthetic_scene(&script)?;
    peer_b.load_synthetic_scene(&script)?;
    let bad_out = work.join("b-unknown.png");
    let bad_selector = "no-such-chaos-worker";
    let bad_err = peer_b
        .ba(
            &[
                "render.frame",
                "--frame",
                "1",
                "--path",
                bad_out.to_str().context("bad path")?,
                "--width",
                &width.to_string(),
                "--height",
                &height.to_string(),
                "--samples",
                &samples.to_string(),
                "--engine",
                "CYCLES",
                "--device",
                device_flag,
                "--worker",
                bad_selector,
                "--attach",
                "none",
            ],
            "unknown worker render.frame",
        )
        .expect_err("unknown worker must fail");
    check_unknown_worker_error(&format!("{bad_err:#}"), &a_worker_id, bad_selector)?;
    ensure!(!bad_out.exists(), "unknown worker wrote output file");

    // 4. Concurrent bidirectional render.frame --worker dispatch (A->B and B->A).
    let a_to_b = work.join("a_to_b.png");
    let b_to_a = work.join("b_to_a.png");
    let proc_ab = peer_a.spawn_render_frame(
        1,
        &a_to_b,
        (width, height),
        samples,
        device_flag,
        &["--worker", &b_worker_id],
    )?;
    let proc_ba = peer_b.spawn_render_frame(
        2,
        &b_to_a,
        (width, height),
        samples,
        device_flag,
        &["--worker", &a_worker_id],
    )?;
    let _ = proc_ab.wait().context("A->B render.frame --worker")?;
    let _ = proc_ba.wait().context("B->A render.frame --worker")?;
    let sha_ab = verify::verify_png(&a_to_b, Some((width, height)), true)?;
    let sha_ba = verify::verify_png(&b_to_a, Some((width, height)), true)?;

    // Auto-select via --farm on B.
    let b_auto = work.join("b_auto.png");
    let _ = peer_b
        .spawn_render_frame(
            1,
            &b_auto,
            (width, height),
            samples,
            device_flag,
            &["--farm"],
        )?
        .wait()
        .context("B render.frame --farm")?;
    let sha_auto = verify::verify_png(&b_auto, Some((width, height)), true)?;

    // 5. Fault injection: SIGKILL A's secondary worker; A's Home must survive.
    process::stop_role_broker(&peer_a.rt, "worker-broker.lock", "--farm-worker", "KILL")?;
    ensure!(
        process::is_locked(&peer_a.rt.join("farm/broker.lock"))?,
        "killing A's secondary worker must not stop A's Home broker"
    );
    let a_survive = work.join("a_after_worker_kill.png");
    let _ = peer_a
        .spawn_render_frame(
            2,
            &a_survive,
            (width, height),
            samples,
            device_flag,
            &["--worker", &b_worker_id],
        )?
        .wait()
        .context("A->B render.frame after A worker SIGKILL")?;
    let sha_survive = verify::verify_png(&a_survive, Some((width, height)), true)?;

    // Resume A's secondary worker and confirm B can render on it again.
    peer_a.admin(&["resume"], "resume A secondary worker")?;
    peer_b.wait_idle_worker(h, &a_worker_id)?;
    let b_recovered = work.join("b_after_resume.png");
    let _ = peer_b
        .spawn_render_frame(
            1,
            &b_recovered,
            (width, height),
            samples,
            device_flag,
            &["--worker", &a_worker_id],
        )?
        .wait()
        .context("B->A render.frame after resume")?;
    let sha_recovered = verify::verify_png(&b_recovered, Some((width, height)), true)?;

    // 6. Partial revoke: revoking B's Home from A's Worker keeps A's Home active & farm=true.
    peer_a.admin(&["revoke", &b_home_id], "revoke B home on A")?;
    ensure!(
        peer_a.config_farm_enabled()?,
        "revoking A's secondary worker must keep config.farm=true while A's Home is active"
    );
    ensure!(
        process::is_locked(&peer_a.rt.join("farm/broker.lock"))?,
        "A's Home broker must stay alive after revoking A's secondary worker"
    );

    Ok(json!({
        "elapsed_s": started.elapsed().as_secs_f64(),
        "width": width,
        "height": height,
        "samples": samples,
        "a_home_id": a_home_id,
        "a_worker_id": a_worker_id,
        "b_home_id": b_home_id,
        "b_worker_id": b_worker_id,
        "sha_a_to_b": sha_ab,
        "sha_b_to_a": sha_ba,
        "sha_b_auto": sha_auto,
        "sha_a_survive": sha_survive,
        "sha_b_recovered": sha_recovered,
        "lan_still_sha": lan_still_sha,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_worker_id_and_paired_flag() {
        let id = "0f".repeat(32);
        assert_eq!(parse_worker_id(&format!("{id}\n")).unwrap(), (id.clone(), false));
        assert_eq!(
            parse_worker_id(&format!("  {id} paired \n")).unwrap(),
            (id, true)
        );
        assert!(parse_worker_id("").is_err());
        assert!(parse_worker_id("short").is_err());
        assert!(parse_worker_id(&format!("{} extra", "aa".repeat(32))).is_err());
    }

    #[test]
    fn status_and_error_guards_enforce_contracts() {
        let id = "cd".repeat(32);
        let home_idle = json!({
            "snapshot": {
                "role": "home",
                "workers": [{"id": id, "state": "idle"}]
            }
        });
        let worker_snap = json!({
            "snapshot": {
                "role": "worker",
                "workers": [{"id": id, "state": "idle"}]
            }
        });
        let home_busy = json!({
            "snapshot": {
                "role": "home",
                "workers": [{"id": id, "state": "rendering"}]
            }
        });
        assert!(status_has_idle_worker(&home_idle, &id));
        assert!(!status_has_idle_worker(&worker_snap, &id));
        assert!(!status_has_idle_worker(&home_busy, &id));

        let good_err = format!(
            "Cannot render on requested worker: unknown, offline or not authorized for this session. Available workers: home, {id}"
        );
        assert!(check_unknown_worker_error(&good_err, &id, "ghost").is_ok());
        assert!(check_unknown_worker_error("missing list", &id, "ghost").is_err());
        assert!(
            check_unknown_worker_error(&format!("{good_err} ghost"), &id, "ghost").is_err()
        );

        let secret = "bakuwrk1_secret_probe";
        assert!(check_rejection_not_opaque("invalid ticket: expired", secret).is_ok());
        assert!(check_rejection_not_opaque("worker request refused", secret).is_err());
        assert!(check_rejection_not_opaque(&format!("bad {secret}"), secret).is_err());
        assert!(check_rejection_not_opaque("   ", secret).is_err());

        assert!(config_keeps_farm_enabled(br#"{"farm":true}"#).unwrap());
        assert!(!config_keeps_farm_enabled(br#"{"farm":false}"#).unwrap());
        assert!(!config_keeps_farm_enabled(br#"{}"#).unwrap());
    }
}