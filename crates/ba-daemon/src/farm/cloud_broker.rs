//! Home-side `CloudBrokerBackend` and worker-side pending-forward table for
//! paired LAN-peer cloud-broker forwarding (`baku/cloud-broker/1`).
//!
//! Home captures `BAKU_*_API_KEY` from its environment once before spawning
//! threads and immediately removes them from `std::env` so render children and
//! unrelated subprocesses never inherit cloud credentials. Only the sibling
//! `ba farm __lease` helper receives the single `api_key_env` registered for
//! the requested provider.

use anyhow::{Context, Result, bail};
use ba_farm::{
    CancellationToken,
    cloud_broker::{
        AcquiredLease, BoxFuture, BrokerError, BrokerErrorKind, CloudBrokerBackend,
        CloudSelection, LeaseGuard, ProviderSummary, format_usd_micro,
    },
    iroh::EndpointId,
    random,
};
use ba_protocol::platform;
use ba_supervisor::{
    durable::now_secs,
    farm::{self, cloud as billing},
};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    process::Stdio,
    sync::{Arc, Mutex, OnceLock},
    time::{Duration, Instant},
};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    process::{Child, ChildStdin, Command},
};

const FORWARD_PERMIT_TTL: Duration = Duration::from_secs(120);

static HOME_KEYS: OnceLock<BTreeMap<String, String>> = OnceLock::new();

fn is_key_name(s: &str) -> bool {
    s.starts_with("BAKU_")
        && s.ends_with("_API_KEY")
        && (14..=96).contains(&s.len())
        && s.bytes()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
}

/// Capture all `BAKU_*_API_KEY` environment variables into memory and remove
/// them from the process environment. Must be called on the main thread before
/// spawning any worker threads.
pub fn capture_home_keys() {
    let mut keys = BTreeMap::new();
    for (name, value) in std::env::vars_os() {
        let Some(name) = name.to_str() else { continue };
        if is_key_name(name) {
            // SAFETY: called at process startup in `main` before spawning threads.
            unsafe { std::env::remove_var(name) };
            if let Ok(val) = value.into_string()
                && (1..=4096).contains(&val.len())
                && val.bytes().all(|b| b.is_ascii_graphic())
            {
                keys.insert(name.to_owned(), val);
            }
        }
    }
    let _ = HOME_KEYS.set(keys);
}

/// Re-inject captured `BAKU_*_API_KEY` variables into a `Role::Home` broker
/// subprocess (never a worker, ephemeral worker, or render child).
pub(super) fn apply_home_keys(cmd: &mut std::process::Command) {
    if let Some(keys) = HOME_KEYS.get() {
        for (k, v) in keys {
            cmd.env(k, v);
        }
    }
}

fn home_key(name: &str) -> Option<&'static str> {
    HOME_KEYS.get().and_then(|m| m.get(name)).map(String::as_str)
}

fn has_home_key(name: &str) -> bool {
    home_key(name).is_some()
}

/// Stable, valid Home-local session ID scoped to one paired LAN peer.
/// Reusing the same session per peer allows `--keep-warm` pod reuse across
/// sequential jobs while `ba`'s per-instance claim locks isolate concurrent jobs.
pub(super) fn peer_session_name(peer: EndpointId) -> String {
    let full = peer.to_string();
    format!("peer-{}", &full[..16.min(full.len())])
}

/// Classify an unredacted error string from `ba farm __lease` or `Ledger::plan`.
pub(super) fn classify_provider_error(msg: &str) -> BrokerErrorKind {
    let lower = msg.to_ascii_lowercase();
    if lower.contains("instance limit exceeded")
        || lower.contains("spend limit exceeded")
        || lower.contains("exceeds --max-usd")
        || lower.contains("exceeds preset ceiling")
        || lower.contains("over budget")
    {
        BrokerErrorKind::OverBudget
    } else if lower.contains("provider not installed") {
        BrokerErrorKind::UnknownProvider
    } else if lower.contains("unknown provider preset") || lower.contains("unknown preset") {
        BrokerErrorKind::UnknownPreset
    } else if lower.contains("cancelled") {
        BrokerErrorKind::Cancelled
    } else {
        BrokerErrorKind::Unavailable
    }
}

fn sibling_ba() -> Result<PathBuf> {
    let exe = std::env::current_exe()?.canonicalize()?;
    Ok(exe.with_file_name(if cfg!(windows) { "ba.exe" } else { "ba" }))
}

struct ChildLeaseGuard {
    stdin: Option<ChildStdin>,
    child: Child,
    stderr_task: tokio::task::JoinHandle<String>,
}

impl LeaseGuard for ChildLeaseGuard {
    fn finish(mut self: Box<Self>, committed: bool) -> BoxFuture<'static, Result<()>> {
        Box::pin(async move {
            if let Some(mut stdin) = self.stdin.take() {
                let marker = if committed { b"1" } else { b"0" };
                let _ = stdin.write_all(marker).await;
                let _ = stdin.flush().await;
                drop(stdin);
            }
            let status = self.child.wait().await.context("waiting for ba farm __lease")?;
            let stderr = self.stderr_task.await.unwrap_or_default();
            if !status.success() {
                let detail = stderr.trim();
                if detail.is_empty() {
                    bail!("ba farm __lease exited with {status}");
                }
                bail!("ba farm __lease exited with {status}: {detail}");
            }
            Ok(())
        })
    }
}

/// Home-side backend delegating pod provisioning, reuse, and teardown to
/// sibling `ba farm __lease` so local and forwarded LAN-peer jobs share the
/// exact same provider adapters and single authoritative `Store` ledger.
#[derive(Clone)]
pub(super) struct HomeCloudBackend {
    root: PathBuf,
    config_dir: PathBuf,
    state_dir: PathBuf,
}

impl HomeCloudBackend {
    pub fn new(root: PathBuf) -> Self {
        Self {
            root,
            config_dir: platform::config_dir(),
            state_dir: platform::state_dir(),
        }
    }

    fn load_catalog(&self) -> std::result::Result<Vec<ProviderSummary>, BrokerError> {
        billing::provider_catalog(&self.state_dir, &self.config_dir, has_home_key).map_err(|e| {
            BrokerError::new(
                BrokerErrorKind::Unavailable,
                format!("cannot read Home cloud provider catalog: {e}"),
            )
        })
    }

    fn check_preflight(
        &self,
        peer: EndpointId,
        selection: &CloudSelection,
    ) -> std::result::Result<ProviderSummary, BrokerError> {
        let catalog = self.load_catalog()?;
        let summary = catalog
            .into_iter()
            .find(|p| p.name == selection.provider)
            .ok_or_else(|| {
                BrokerError::new(
                    BrokerErrorKind::UnknownProvider,
                    format!(
                        "cloud provider '{}' is not installed on Home; run `ba farm provider list` on Home",
                        selection.provider
                    ),
                )
            })?;
        let candidates: Vec<&ba_protocol::farm::cloud_broker::PresetSummary> =
            if selection.preset.is_empty() {
                if summary.presets.is_empty() {
                    return Err(BrokerError::new(
                        BrokerErrorKind::UnknownPreset,
                        format!("Home cloud provider '{}' has no configured presets", selection.provider),
                    ));
                }
                summary.presets.iter().collect()
            } else {
                let mut list = Vec::new();
                for part in selection.preset.split(',') {
                    let name = part.trim();
                    if name.is_empty() {
                        return Err(BrokerError::new(
                            BrokerErrorKind::UnknownPreset,
                            format!("empty preset entry in '{}'", selection.preset),
                        ));
                    }
                    let found = summary.presets.iter().find(|p| p.name == name).ok_or_else(|| {
                        BrokerError::new(
                            BrokerErrorKind::UnknownPreset,
                            format!(
                                "unknown preset '{}' for Home cloud provider '{}'",
                                name, selection.provider
                            ),
                        )
                    })?;
                    if !list.iter().any(|p: &&ba_protocol::farm::cloud_broker::PresetSummary| p.name == found.name) {
                        list.push(found);
                    }
                }
                list
            };
        if !summary.ready {
            return Err(BrokerError::new(
                BrokerErrorKind::Unavailable,
                format!(
                    "Home cloud provider '{}' has no API key loaded in the Home broker; start or restart Home's broker with its configured BAKU_*_API_KEY set",
                    selection.provider
                ),
            ));
        }
        let session = peer_session_name(peer);
        let store = billing::Store::open(&self.state_dir, &selection.provider).map_err(|e| {
            BrokerError::new(
                BrokerErrorKind::Unavailable,
                format!("cannot open Home cloud ledger for '{}': {e}", selection.provider),
            )
        })?;
        let now = now_secs();
        let reusable = store
            .ledger
            .instances
            .iter()
            .filter(|row| {
                !row.retiring
                    && !row.due(now)
                    && row.id.is_some()
                    && row.session == session
                    && candidates.iter().any(|c| c.name == row.preset)
            })
            .count() as u32;
        let deficit = selection.count.saturating_sub(reusable);
        let limits = billing::Limits {
            max_instances: summary.limits.max_instances,
            max_hourly_micro: summary.limits.max_hourly_micro,
            max_total_micro: summary.limits.max_total_micro,
            idle_shutdown_s: summary.limits.idle_shutdown_s,
            max_lifetime_s: summary.limits.max_lifetime_s,
        };
        let keep_warm_s = selection.keep_warm_s.unwrap_or(0);
        let mut last_plan_err = None;
        for preset in &candidates {
            let req = billing::Request {
                session: &session,
                preset: &preset.name,
                rate_micro: preset.max_usd_per_hour_micro,
                count: deficit,
                keep_warm_s,
                now,
                max_usd_micro: selection.max_usd_micro,
            };
            match store.ledger.plan(limits, req) {
                Ok(_) => {
                    last_plan_err = None;
                    break;
                }
                Err(err) => last_plan_err = Some(err),
            }
        }
        if let Some(err) = last_plan_err {
            let msg = err.to_string();
            return Err(BrokerError::new(classify_provider_error(&msg), msg));
        }
        Ok(summary)
    }
}

fn build_lease_args(session: &str, s: &CloudSelection) -> Vec<String> {
    let mut args = vec![
        "--session".to_owned(),
        session.to_owned(),
        "farm".to_owned(),
        "__lease".to_owned(),
        "--provider".to_owned(),
        s.provider.clone(),
        "--count".to_owned(),
        s.count.to_string(),
    ];
    if !s.preset.is_empty() {
        args.push("--preset".to_owned());
        args.push(s.preset.clone());
    }
    if let Some(image) = &s.image {
        args.push("--image".to_owned());
        args.push(image.clone());
    }
    if let Some(keep) = s.keep_warm_s {
        args.push("--keep-warm".to_owned());
        args.push(format!("{keep}s"));
    }
    if let Some(cap) = s.max_usd_micro {
        args.push("--max-usd".to_owned());
        args.push(format_usd_micro(cap));
    }
    if let Some(region) = &s.region {
        args.push("--cloud-region".to_owned());
        args.push(region.clone());
    }
    if let Some(vol) = &s.volume_id {
        args.push("--volume-id".to_owned());
        args.push(vol.clone());
    }
    if let Some(mount) = &s.volume_mount {
        args.push("--volume-mount".to_owned());
        args.push(mount.clone());
    }
    args
}

impl CloudBrokerBackend for HomeCloudBackend {
    fn catalog(&self) -> BoxFuture<'static, std::result::Result<Vec<ProviderSummary>, BrokerError>> {
        let this = self.clone();
        Box::pin(async move {
            tokio::task::spawn_blocking(move || this.load_catalog())
                .await
                .map_err(|e| {
                    BrokerError::new(
                        BrokerErrorKind::Unavailable,
                        format!("Home catalog task failed: {e}"),
                    )
                })?
        })
    }

    fn preflight(
        &self,
        peer: EndpointId,
        selection: CloudSelection,
    ) -> BoxFuture<'static, std::result::Result<ProviderSummary, BrokerError>> {
        let this = self.clone();
        Box::pin(async move {
            tokio::task::spawn_blocking(move || this.check_preflight(peer, &selection))
                .await
                .map_err(|e| {
                    BrokerError::new(
                        BrokerErrorKind::Unavailable,
                        format!("Home preflight task failed: {e}"),
                    )
                })?
        })
    }

    fn acquire(
        &self,
        peer: EndpointId,
        selection: CloudSelection,
        cancel: CancellationToken,
    ) -> BoxFuture<'static, std::result::Result<AcquiredLease, BrokerError>> {
        let this = self.clone();
        Box::pin(async move {
            let key_env = billing::provider_api_key_env(&this.config_dir, &selection.provider)
                .map_err(|e| {
                    BrokerError::new(
                        BrokerErrorKind::Unavailable,
                        format!("cannot read Home provider '{}': {e}", selection.provider),
                    )
                })?
                .ok_or_else(|| {
                    BrokerError::new(
                        BrokerErrorKind::UnknownProvider,
                        format!(
                            "cloud provider '{}' is not installed on Home",
                            selection.provider
                        ),
                    )
                })?;
            let secret = home_key(&key_env).ok_or_else(|| {
                BrokerError::new(
                    BrokerErrorKind::Unavailable,
                    format!(
                        "Home cloud provider '{}' has no API key loaded in the Home broker; start or restart Home's broker with its configured BAKU_*_API_KEY set",
                        selection.provider
                    ),
                )
            })?;
            let session = peer_session_name(peer);
            let document = farm::grant(&this.root, &session).map_err(|e| {
                BrokerError::new(
                    BrokerErrorKind::Unavailable,
                    format!("cannot create Home document generation for peer job: {e}"),
                )
            })?;
            let ba_bin = sibling_ba().map_err(|e| {
                BrokerError::new(
                    BrokerErrorKind::Unavailable,
                    format!("cannot locate sibling ba binary on Home: {e}"),
                )
            })?;
            let args = build_lease_args(&session, &selection);
            let mut cmd = Command::new(&ba_bin);
            platform::suppress_console_window(cmd.as_std_mut());
            cmd.args(&args)
                .env("BAKU_RUNTIME_DIR", &this.root)
                .env(&key_env, secret)
                .env_remove("BAKU_TOKEN")
                .env_remove("BAKU_JOIN_TOKEN")
                .env_remove("BAKU_SOCKET")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
            let mut child = cmd.spawn().map_err(|e| {
                BrokerError::new(
                    BrokerErrorKind::Unavailable,
                    format!("failed to spawn {} on Home: {e}", ba_bin.display()),
                )
            })?;
            let stdin = child.stdin.take();
            let stdout = child.stdout.take().ok_or_else(|| {
                BrokerError::new(BrokerErrorKind::Unavailable, "missing lease stdout pipe")
            })?;
            let stderr = child.stderr.take().ok_or_else(|| {
                BrokerError::new(BrokerErrorKind::Unavailable, "missing lease stderr pipe")
            })?;
            let stderr_task = tokio::spawn(async move {
                let mut buf = String::new();
                let mut reader = stderr;
                let _ = reader.read_to_string(&mut buf).await;
                buf
            });
            let mut reader = BufReader::new(stdout);
            let mut line = String::new();
            let read_res = tokio::select! {
                _ = cancel.cancelled() => {
                    // Close stdin so `ba farm __lease` aborts and retires any
                    // newly created pods cleanly via `Lease::drop`.
                    drop(stdin);
                    if tokio::time::timeout(Duration::from_secs(30), child.wait()).await.is_err() {
                        let _ = child.kill().await;
                        let _ = child.wait().await;
                    }
                    let _ = stderr_task.await;
                    return Err(BrokerError::new(
                        BrokerErrorKind::Cancelled,
                        "forwarded cloud lease cancelled during provisioning",
                    ));
                }
                res = reader.read_line(&mut line) => res,
            };
            let n = read_res.map_err(|e| {
                BrokerError::new(
                    BrokerErrorKind::Unavailable,
                    format!("failed reading Home lease handshake: {e}"),
                )
            })?;
            if n == 0 || !line.starts_with("READY ") {
                drop(stdin);
                let mut rest = String::new();
                let _ = reader.read_to_string(&mut rest).await;
                let status = child.wait().await.ok();
                let err_text = stderr_task.await.unwrap_or_default();
                let combined = [line.trim(), rest.trim(), err_text.trim()]
                    .into_iter()
                    .filter(|s| !s.is_empty())
                    .collect::<Vec<_>>()
                    .join("\n");
                let msg = if combined.is_empty() {
                    format!(
                        "Home cloud lease failed for provider '{}' (status: {:?})",
                        selection.provider, status
                    )
                } else {
                    combined
                };
                return Err(BrokerError::new(classify_provider_error(&msg), msg));
            }
            // Format: `READY <image> <reused_pods> <id1,id2,...>\n`
            let mut parts = line.trim().splitn(4, ' ');
            let _tag = parts.next();
            let (Some(image), Some(reused_raw), Some(ids_raw)) =
                (parts.next(), parts.next(), parts.next())
            else {
                let guard = Box::new(ChildLeaseGuard {
                    stdin,
                    child,
                    stderr_task,
                });
                let _ = guard.finish(false).await;
                return Err(BrokerError::new(
                    BrokerErrorKind::Unavailable,
                    format!("malformed Home lease handshake: {}", line.trim()),
                ));
            };
            let reused_pods = reused_raw.parse::<u32>().unwrap_or(0);
            let invite_ids: Vec<String> = ids_raw
                .split(',')
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect();
            if invite_ids.is_empty() {
                let guard = Box::new(ChildLeaseGuard {
                    stdin,
                    child,
                    stderr_task,
                });
                let _ = guard.finish(false).await;
                return Err(BrokerError::new(
                    BrokerErrorKind::Unavailable,
                    "Home lease returned zero cloud worker invitations",
                ));
            }
            Ok(AcquiredLease {
                session,
                document,
                invite_ids,
                image: image.to_owned(),
                reused_pods,
                diagnostics: Vec::new(),
                guard: Box::new(ChildLeaseGuard {
                    stdin,
                    child,
                    stderr_task,
                }),
            })
        })
    }
}

/// Worker-side table of one-shot pending cloud-forward permits issued by
/// `ba-daemon --farm-admin cloud-forward-prepare` and consumed by the peer's
/// local `render.sequence` session over `farm::session_path`.
#[derive(Clone, Default)]
pub(super) struct PendingForwards {
    inner: Arc<Mutex<BTreeMap<String, (CloudSelection, Instant)>>>,
}

impl PendingForwards {
    pub fn insert(&self, selection: CloudSelection) -> String {
        let mut map = self.inner.lock().unwrap();
        let now = Instant::now();
        map.retain(|_, (_, expires)| *expires > now);
        let id_bytes: [u8; 16] = random();
        let id: String = id_bytes.iter().map(|b| format!("{b:02x}")).collect();
        map.insert(id.clone(), (selection, now + FORWARD_PERMIT_TTL));
        id
    }

    pub fn take(&self, id: &str) -> Option<CloudSelection> {
        let mut map = self.inner.lock().unwrap();
        let now = Instant::now();
        map.retain(|_, (_, expires)| *expires > now);
        map.remove(id).map(|(sel, _)| sel)
    }
}

/// Stage directory for forwarded LAN-peer scenes on Home.
pub(super) fn stage_dir(state: &Path) -> PathBuf {
    state.join("cloud-forward")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classify_budget_and_provider_errors() {
        assert_eq!(
            classify_provider_error("cloud instance limit exceeded"),
            BrokerErrorKind::OverBudget
        );
        assert_eq!(
            classify_provider_error("cloud cumulative spend limit exceeded: $10 required, $5 available"),
            BrokerErrorKind::OverBudget
        );
        assert_eq!(
            classify_provider_error("cloud reservation exceeds --max-usd"),
            BrokerErrorKind::OverBudget
        );
        assert_eq!(
            classify_provider_error("provider not installed or invalid"),
            BrokerErrorKind::UnknownProvider
        );
        assert_eq!(
            classify_provider_error("unknown provider preset"),
            BrokerErrorKind::UnknownPreset
        );
    }

    #[test]
    fn pending_forwards_are_one_shot() {
        let table = PendingForwards::default();
        let sel = CloudSelection {
            provider: "studio".into(),
            preset: "rtx4090".into(),
            count: 1,
            image: None,
            keep_warm_s: None,
            max_usd_micro: None,
            cloud_only: true,
            region: None,
            volume_id: None,
            volume_mount: None,
        };
        let id = table.insert(sel.clone());
        assert_eq!(id.len(), 32);
        assert_eq!(table.take(&id), Some(sel));
        assert_eq!(table.take(&id), None);
    }

    fn write_test_provider(config_dir: &Path, name: &str, api_key_env: &str) -> Result<()> {
        use ba_protocol::platform::OwnerOnly;
        use std::io::Write;
        let dir = config_dir.join("farm").join("providers");
        std::fs::create_dir_all(&dir)?;
        let body = serde_json::json!({
            "config": {
                "image": "ghcr.io/anomalyco/baku-worker:test",
                "api_key_env": api_key_env,
                "limits": {
                    "max_instances": 2,
                    "max_usd_per_hour": "5.00",
                    "max_total_usd": "20.00",
                    "idle_shutdown_s": 300,
                    "max_lifetime_s": 3600
                },
                "presets": {
                    "rtx4090": {
                        "gpu": "RTX 4090",
                        "vram_gb": 24,
                        "disk_gb": 50,
                        "max_usd_per_hour": "1.00"
                    }
                }
            }
        });
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .owner_only()
            .open(dir.join(format!("{name}.json")))?;
        file.write_all(&serde_json::to_vec(&body)?)?;
        Ok(())
    }

    #[test]
    fn farm_run_captures_home_keys_and_marks_provider_ready() -> Result<()> {
        for (mode, expect_captured) in [
            ("--farm-home", "1"),
            ("--farm-admin", "1"),
            ("--farm-worker", "0"),
        ] {
            let dir = tempfile::tempdir_in(ba_test_support::test_root())?;
            let out = std::process::Command::new(std::env::current_exe()?)
                .args([
                    "--ignored",
                    "farm_run_captures_home_keys_sentinel",
                    "--test-threads=1",
                ])
                .env(platform::ENV_RUNTIME_DIR, dir.path())
                .env("BAKU_TEST_FARM_MODE", mode)
                .env("BAKU_TEST_EXPECT_CAPTURED", expect_captured)
                .env("BAKU_STUDIO_API_KEY", "test-secret-key-9876")
                .env_remove("BAKU_MISSING_API_KEY")
                .output()?;
            let stdout = String::from_utf8_lossy(&out.stdout);
            let stderr = String::from_utf8_lossy(&out.stderr);
            anyhow::ensure!(
                out.status.success() && stdout.contains("1 passed"),
                "sentinel failed for {mode}: status={:?}\nstdout:\n{stdout}\nstderr:\n{stderr}",
                out.status
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "sentinel: only run by farm_run_captures_home_keys_and_marks_provider_ready"]
    fn farm_run_captures_home_keys_sentinel() {
        let mode = std::env::var("BAKU_TEST_FARM_MODE").expect("BAKU_TEST_FARM_MODE");
        let expect_captured =
            std::env::var("BAKU_TEST_EXPECT_CAPTURED").expect("BAKU_TEST_EXPECT_CAPTURED") == "1";
        let dir = tempfile::tempdir_in(ba_test_support::test_root()).expect("tempdir");
        let config_dir = dir.path().join("config");
        let state_dir = dir.path().join("state");
        write_test_provider(&config_dir, "studio", "BAKU_STUDIO_API_KEY").expect("studio");
        write_test_provider(&config_dir, "other", "BAKU_MISSING_API_KEY").expect("other");

        // Trigger the pure-Blood `ba_farm_run` -> `engine_ops::farm_run` entrypoint
        // with an unknown trailing option so it returns immediately after startup capture.
        let args = vec![mode.clone(), "--no-such-farm-flag".to_owned()];
        assert!(
            crate::engine_ops::farm_run(&args).is_err(),
            "unexpected success for {mode}"
        );

        assert_eq!(has_home_key("BAKU_STUDIO_API_KEY"), expect_captured, "{mode}");
        assert!(!has_home_key("BAKU_MISSING_API_KEY"), "{mode}");
        if expect_captured {
            assert!(
                std::env::var_os("BAKU_STUDIO_API_KEY").is_none(),
                "{mode} must scrub captured API key from process env"
            );
            assert_eq!(home_key("BAKU_STUDIO_API_KEY"), Some("test-secret-key-9876"));
        } else {
            assert_eq!(
                std::env::var("BAKU_STUDIO_API_KEY").as_deref(),
                Ok("test-secret-key-9876"),
                "{mode} must not capture home API keys"
            );
        }

        let mut child_cmd = std::process::Command::new("true");
        apply_home_keys(&mut child_cmd);
        let injected = child_cmd
            .get_envs()
            .find(|(k, _)| *k == "BAKU_STUDIO_API_KEY")
            .and_then(|(_, v)| v);
        assert_eq!(
            injected.and_then(|v| v.to_str()),
            expect_captured.then_some("test-secret-key-9876"),
            "{mode}"
        );

        let backend = HomeCloudBackend {
            root: dir.path().to_path_buf(),
            config_dir,
            state_dir,
        };
        let catalog = backend.load_catalog().expect("load_catalog");
        assert_eq!(catalog.len(), 2);
        let other = catalog.iter().find(|p| p.name == "other").expect("other");
        let studio = catalog.iter().find(|p| p.name == "studio").expect("studio");
        assert!(!other.ready, "{mode}");
        assert_eq!(studio.ready, expect_captured, "{mode}");
    }
}
