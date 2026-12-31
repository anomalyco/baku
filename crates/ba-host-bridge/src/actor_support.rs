//! Main-thread actor helpers and the thread-local cloud-permit scope moved out
//! of the retired daemon crate.

use crate::support::ServerOptions;
#[cfg(feature = "farm")]
use crate::server_support::Work;
use ba_commands::NativeEngine;
use ba_commands::handlers;
use ba_protocol::BaConfig;
#[cfg(feature = "farm")]
use ba_protocol::{CommandError, ErrorCode, Request};
#[cfg(feature = "farm")]
use std::cell::RefCell;
#[cfg(feature = "farm")]
use std::marker::PhantomData;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

/// Opaque handle to a single operation authorized by the local broker. It is
/// never a scene parameter, session setting, job property or public tool.
#[cfg(feature = "farm")]
#[derive(Clone, serde::Serialize, serde::Deserialize)]
#[serde(try_from = "String", into = "String")]
pub(crate) struct CloudPermit {
    id: String,
    skip_home: bool,
    forward: bool,
}

#[cfg(feature = "farm")]
impl From<CloudPermit> for String {
    fn from(p: CloudPermit) -> Self {
        p.as_wire_string()
    }
}

#[cfg(feature = "farm")]
impl TryFrom<String> for CloudPermit {
    type Error = &'static str;

    fn try_from(raw: String) -> Result<Self, Self::Error> {
        let (skip_home, forward, id) = if let Some(id) = raw.strip_prefix("cloud-forward:") {
            (true, true, id)
        } else if let Some(id) = raw.strip_prefix("cloud-only:") {
            (true, false, id)
        } else if let Some(id) = raw.strip_prefix("cloud:") {
            (false, false, id)
        } else {
            (false, false, raw.as_str())
        };
        if id.len() == 32 && id.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
            Ok(Self {
                id: id.to_owned(),
                skip_home,
                forward,
            })
        } else {
            Err("invalid cloud operation ID")
        }
    }
}

#[cfg(feature = "farm")]
impl CloudPermit {
    pub(crate) fn for_request(req: &Request, work: &Work) -> Option<Self> {
        let Work::Command(admitted) = work else {
            return None;
        };
        let allowed_cmd = req.cmd == "render.sequence"
            || (req.cmd == "render.frame" && admitted.params()["farm"] == true);
        if !allowed_cmd
            || admitted.cmd() != req.cmd
            || !admitted.params()["worker"].is_null()
        {
            return None;
        }
        let req_id = req.id.as_deref()?;
        if let Some(id) = req_id.strip_prefix("cloud-forward:") {
            let mut p = Self::try_from(id.to_owned()).ok()?;
            p.skip_home = true;
            p.forward = true;
            Some(p)
        } else if let Some(id) = req_id.strip_prefix("cloud-only:") {
            let mut p = Self::try_from(id.to_owned()).ok()?;
            p.skip_home = true;
            Some(p)
        } else {
            let id = req_id.strip_prefix("cloud:")?;
            Self::try_from(id.to_owned()).ok()
        }
    }

    #[allow(dead_code)]
    pub(crate) fn id_hex(&self) -> &str {
        &self.id
    }

    #[allow(dead_code)]
    pub(crate) fn id(&self) -> [u8; 16] {
        let mut out = [0u8; 16];
        for (slot, pair) in out
            .iter_mut()
            .zip(self.id.as_bytes().as_chunks::<2>().0)
        {
            *slot = (hex_nibble(pair[0]) << 4) | hex_nibble(pair[1]);
        }
        out
    }

    #[allow(dead_code)]
    pub(crate) fn parse(raw: &str) -> Option<Self> {
        Self::try_from(raw.to_owned()).ok()
    }

    #[allow(dead_code)]
    pub(crate) fn as_wire_string(&self) -> String {
        if self.forward {
            format!("cloud-forward:{}", self.id)
        } else if self.skip_home {
            format!("cloud-only:{}", self.id)
        } else {
            format!("cloud:{}", self.id)
        }
    }

    #[allow(dead_code)]
    pub(crate) fn skip_home(&self) -> bool {
        self.skip_home
    }

    #[allow(dead_code)]
    pub(crate) fn is_forward(&self) -> bool {
        self.forward
    }

    #[allow(dead_code)]
    pub(crate) fn enter_opt(permit: Option<Self>) -> CloudScope {
        Self::enter(permit)
    }

    pub(crate) fn enter(permit: impl Into<Option<Self>>) -> CloudScope {
        CloudScope {
            previous: CLOUD.replace(permit.into()),
            _thread: PhantomData,
        }
    }

    pub(crate) fn current() -> Option<Self> {
        CLOUD.with_borrow(Clone::clone)
    }
}

#[cfg(feature = "farm")]
fn hex_nibble(b: u8) -> u8 {
    match b {
        b'0'..=b'9' => b - b'0',
        b'a'..=b'f' => b - b'a' + 10,
        _ => 0,
    }
}

#[cfg(feature = "farm")]
thread_local! {
    static CLOUD: RefCell<Option<CloudPermit>> = const { RefCell::new(None) };
}

/// Both actor and replica threads outlive the request. Restore the previous
/// scope on every exit, including an unused permit (cache hit or rejection).
#[must_use]
#[cfg(feature = "farm")]
pub(crate) struct CloudScope {
    previous: Option<CloudPermit>,
    // The guard must be dropped on the thread that installed it.
    _thread: PhantomData<*const ()>,
}

#[cfg(feature = "farm")]
impl Drop for CloudScope {
    fn drop(&mut self) {
        CLOUD.set(self.previous.take());
    }
}

#[cfg(feature = "farm")]
pub(crate) fn parse_bku1_cloud_permit(raw: &str) -> Result<Option<CloudPermit>, CommandError> {
    if raw.is_empty() {
        return Ok(None);
    }
    CloudPermit::try_from(raw.to_owned())
        .map(Some)
        .map_err(|_| {
            CommandError::new(
                ErrorCode::ValidationError,
                "Invalid cloud permit on binary remote-run request",
            )
        })
}


#[cfg(feature = "farm")]
pub(crate) fn exec_remote_bin_rpc(
    engine: &ba_core::dom::NativeEngine,
    state: &mut ba_commands::SessionState,
    config: &ba_protocol::BaConfig,
    call: ba_ui_rpc::binary::Call,
) -> Result<ba_ui_rpc::binary::Response, CommandError> {
    use ba_protocol::farm::remote_run::{RemoteRunResult, hex_lower, read_input_bundle_spec};
    use ba_ui_rpc::binary::{Call, Response as BinResp};
    use std::path::Path;

    match call {
        Call::RemoteRun {
            permit,
            worker,
            bundle_path,
            result_path,
            ..
        } => {
            if !config.farm {
                return Err(CommandError::new(
                    ErrorCode::InvalidState,
                    "Remote Blood execution requires farm support enabled in host config (farm: true).",
                ));
            }
            let cloud_permit = parse_bku1_cloud_permit(&permit)?;
            if cloud_permit.is_some() && !worker.is_empty() {
                return Err(CommandError::new(
                    ErrorCode::ValidationError,
                    "Cannot combine --worker with a cloud permit.",
                ));
            }
            let _cloud = CloudPermit::enter(cloud_permit);
            let bpath = Path::new(&bundle_path);
            let spec = read_input_bundle_spec(bpath).map_err(|e| {
                CommandError::new(
                    ErrorCode::InternalError,
                    format!("Cannot read BRRB0001 input bundle {}: {e}", bpath.display()),
                )
            })?;
            let worker_opt = (!worker.is_empty()).then_some(worker.as_str());
            let result = ba_commands::render_plan::run_remote_program(
                &state.session_id,
                worker_opt,
                &spec,
                bpath,
            )?;
            let is_ok = match &result {
                RemoteRunResult::Ok(ok) => {
                    state.set_remote_scene(engine, ok.pin.clone());
                    state.command_count += 1;
                    true
                }
                RemoteRunResult::Err(_) => false,
            };
            let encoded = result.encode_le().map_err(|e| {
                CommandError::new(
                    ErrorCode::InternalError,
                    format!("Failed to encode BRRR0001 result: {e}"),
                )
            })?;
            std::fs::write(&result_path, &encoded).map_err(|e| {
                CommandError::new(
                    ErrorCode::InternalError,
                    format!("Failed to write BRRR0001 result to {result_path}: {e}"),
                )
            })?;
            Ok(BinResp::RemoteRun {
                ok: is_ok,
                result_bytes: encoded.len() as u64,
            })
        }
        Call::PullScene {
            permit, dest_path, ..
        } => {
            if !config.farm {
                return Err(CommandError::new(
                    ErrorCode::InvalidState,
                    "Remote scene pull requires farm support enabled in host config (farm: true).",
                ));
            }
            let pin = state
                .active_remote_scene(engine)
                .cloned()
                .ok_or_else(|| {
                    CommandError::new(
                        ErrorCode::InvalidState,
                        format!(
                            "Session '{}' has no active pinned remote scene to pull.",
                            state.session_id
                        ),
                    )
                })?;
            let cloud_permit = parse_bku1_cloud_permit(&permit)?;
            let _cloud = CloudPermit::enter(cloud_permit);
            let (bytes, sha) = ba_commands::render_plan::pull_remote_scene(
                &state.session_id,
                &pin,
                Path::new(&dest_path),
            )?;
            Ok(BinResp::PullScene {
                bytes,
                sha256_hex: hex_lower(&sha),
            })
        }
        Call::RemoteSceneInfo { .. } => match state.active_remote_scene(engine) {
            Some(pin) => Ok(BinResp::RemoteSceneInfo {
                pinned: true,
                provider: pin.provider.clone(),
                preset: pin.preset.clone(),
                volume_id: pin.volume_id.clone(),
                seeder_hex: pin.seeder_hex(),
                manifest_hex: pin.manifest_hex(),
                logical_bytes: pin.logical_bytes,
            }),
            None => Ok(BinResp::RemoteSceneInfo {
                pinned: false,
                provider: String::new(),
                preset: String::new(),
                volume_id: String::new(),
                seeder_hex: String::new(),
                manifest_hex: String::new(),
                logical_bytes: 0,
            }),
        },
        _ => Err(CommandError::new(
            ErrorCode::ValidationError,
            "Unsupported remote binary RPC opcode",
        )),
    }
}

static LOG_QUIET: AtomicBool = AtomicBool::new(false);

pub(crate) fn set_log_quiet(quiet: bool) {
    LOG_QUIET.store(quiet, Ordering::Relaxed);
}

/// RFC 3339 UTC timestamp with millisecond precision for daemon and worker logs.
pub(crate) fn utc_timestamp() -> String {
    let since_epoch = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    format_utc(since_epoch)
}

fn format_utc(since_epoch: Duration) -> String {
    let secs = since_epoch.as_secs() as i64;
    let millis = since_epoch.subsec_millis();
    let days = secs.div_euclid(86_400);
    let sod = secs.rem_euclid(86_400);
    // Howard Hinnant's civil_from_days (days since 1970-01-01 -> Y/M/D).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = mp + if mp < 10 { 3 } else { -9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}.{millis:03}Z",
        sod / 3_600,
        (sod % 3_600) / 60,
        sod % 60,
    )
}

pub(crate) fn log(label: &str) {
    if !LOG_QUIET.load(Ordering::Relaxed) {
        eprintln!("{} [ba-daemon] {}", utc_timestamp(), label);
    }
}


pub(crate) fn trim_heap() {
    // SAFETY: glibc releases only unused pages from its own arenas.
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    unsafe {
        libc::malloc_trim(0);
    }
}


/// The session's config, read once at start (with the --log-level override), and Cycles'
/// compute device resolved from it, so scene.cycles.device decides every Cycles render from the
/// first call. It takes no GPU slot. Runs before the socket is bound: every answer, the control
/// plane's session.ping included, then reports the resolved device.
pub(crate) fn start(
    engine: &mut NativeEngine,
    opts: &ServerOptions,
) -> (BaConfig, handlers::config::ConfigStatus) {
    // --log-level is this session's own setting, kept over config file changes.
    let mut overrides = std::collections::BTreeMap::new();
    if let Some(level) = &opts.log_level
        && let Ok(value) = serde_json::to_value(level)
    {
        overrides.insert("log_level".to_string(), value);
    }
    let (config, status) = handlers::config::live_start(overrides);
    #[cfg(feature = "farm")]
    if config.farm
        && let Err(error) = crate::farm_client::install(&opts.runtime_root, &opts.session_id)
    {
        log(&format!("farm install failed: {error}"));
    }
    LOG_QUIET.store(config.log_level == "error", Ordering::Relaxed);
    for line in handlers::config::status_warnings(&status) {
        log(&line);
    }
    handlers::render::init_cycles_device(engine, &config);
    (config, status)
}


