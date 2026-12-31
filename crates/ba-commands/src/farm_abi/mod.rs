//! Local render-lane contract. Only the normalized numbers travel off-machine;
//! session, destination, progress and cancellation belong to the caller.
use ba_core::engine_abi::CommandError;
use serde::{Deserialize, Serialize};

pub mod linked;
pub mod remote_run;
pub mod sim_bundle;

pub use ba_core::engine_abi::ext_meta as ext;
/// Shared upper bound for broker membership, invitations and a cloud batch.
pub const MAX_PEERS: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Device {
    Cpu,
    Optix,
    Cuda,
    Hip,
    Oneapi,
    Metal,
}

impl Device {
    pub fn from_backend(s: &str) -> Option<Self> {
        Some(match s {
            "CPU" => Self::Cpu,
            "OPTIX" => Self::Optix,
            "CUDA" => Self::Cuda,
            "HIP" => Self::Hip,
            "ONEAPI" => Self::Oneapi,
            "METAL" => Self::Metal,
            _ => return None,
        })
    }

    pub fn backend(self) -> &'static str {
        match self {
            Self::Cpu => "CPU",
            Self::Optix => "OPTIX",
            Self::Cuda => "CUDA",
            Self::Hip => "HIP",
            Self::Oneapi => "ONEAPI",
            Self::Metal => "METAL",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Product {
    Sequence,
    Tile,
}

/// Shared by recipe admission, result frames and the PNG decoder.
/// Blender render resolution RNA range is 4..65536 (rna_scene.cc).
pub const MAX_SIDE: u32 = 65_536;
/// Cross-platform per-file ceiling and Linux scratch volume.
pub const WORKER_FILE_BYTES: u64 = 256 << 20;
pub const WORKER_SCRATCH_BYTES: u64 = 2 << 30;

/// Effective Cycles settings, not user input. Width and height are pre-scale.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Recipe {
    pub product: Product,
    pub device: Device,
    pub width: u32,
    pub height: u32,
    pub percentage: u32,
    pub samples: u32,
}

impl Recipe {
    pub fn dimensions(self) -> Option<[u32; 2]> {
        // resolution_percentage RNA range 1..SHRT_MAX; Cycles samples max 1<<24.
        if !(1..=i16::MAX as u32).contains(&self.percentage)
            || !(1..=(1 << 24)).contains(&self.samples)
            || !(1..=MAX_SIDE).contains(&self.width)
            || !(1..=MAX_SIDE).contains(&self.height)
        {
            return None;
        }
        let w = self.width.checked_mul(self.percentage)? / 100;
        let h = self.height.checked_mul(self.percentage)? / 100;
        ((1..=MAX_SIDE).contains(&w) && (1..=MAX_SIDE).contains(&h)).then_some([w, h])
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Unit {
    pub ordinal: u32,
    pub frame: i32,
    pub recipe_index: u32,
}

/// Only the home broker decides whether to issue calibration leases.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Calibration {
    #[default]
    Default,
    Strict,
    Off,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunSpec {
    /// A resolved public ID only. Selectors never cross the scheduling fence.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worker: Option<String>,
    #[serde(default)]
    pub calibration: Calibration,
    pub session: String,
    pub job: Option<String>,
    pub recipe: Recipe,
    pub frames: Vec<i32>,
    pub chunk_size: u32,
    #[serde(default, skip_serializing_if = "ext::ExtRunSpec::is_empty")]
    pub extensions: ext::ExtRunSpec,
}

/// Synchronous callbacks on the actor thread. `verified` may arrive out of order.
pub trait RenderLane {
    /// Display filename only, never an asset path. May be unavailable for unsaved scenes.
    fn scene_label(&self) -> Option<String> {
        None
    }
    fn render(&mut self, unit: Unit) -> Result<Vec<u8>, CommandError>;
    fn verified(&mut self, unit: Unit, png: &[u8], elapsed_ms: u64) -> Result<(), CommandError>;
}

pub enum Outcome {
    /// No lease was issued. It is safe to run the ordinary local implementation.
    Local(&'static str),
    Complete,
    /// The broker already committed every unit locally. Do not repeat it.
    HomeOnly(serde_json::Value),
    /// A separately calibrated profile contributed pixels, possibly on the same backend.
    Mixed(Device),
}

/// Wire envelope: 16,384 independently verified 4 MiB leaves. The worker
/// may impose a smaller local quota; this is not a memory reservation.
pub const MAX_SCENE_BYTES: u64 = 64 << 30;

/// Live, generation-authorized workers returned by the local broker.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Worker {
    pub id: String,
    pub hostname: String,
    pub label: String,
    pub state: String,
    pub device: Device,
    #[serde(default)]
    pub target: String,
    #[serde(default)]
    pub has_blood: bool,
    #[serde(default)]
    pub extensions: Vec<ext::InstalledExt>,
}

/// Paired, generation-authorized LAN worker that is currently disconnected.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct OfflineWorker {
    pub id: String,
    #[serde(default)]
    pub hostname: String,
    #[serde(default)]
    pub label: String,
}

#[derive(Default, Debug, Serialize, Deserialize)]
pub struct Roster {
    pub workers: Vec<Worker>,
    pub aliases: std::collections::BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub offline: Vec<OfflineWorker>,
}

pub fn is_home(selector: &str) -> bool {
    selector.eq_ignore_ascii_case("home") || selector.eq_ignore_ascii_case("local")
}

impl Roster {
    /// Configured names remain reserved even when the named peer is offline.
    /// Never let a self-advertised hostname silently take over a pinned alias.
    pub fn resolve(&self, selector: &str) -> Result<Option<&Worker>, CommandError> {
        if is_home(selector) {
            return Ok(None);
        }
        let prefix = selector.len() >= 8 && selector.bytes().all(|b| b.is_ascii_hexdigit());
        let aliases: Vec<_> = self
            .aliases
            .iter()
            .filter(|(name, _)| name.eq_ignore_ascii_case(selector))
            .map(|(_, id)| id)
            .collect();
        let matches: Vec<_> = self
            .workers
            .iter()
            .filter(|w| {
                // A name must never impersonate a disconnected key or a configured alias.
                if prefix {
                    return w
                        .id
                        .get(..selector.len())
                        .is_some_and(|p| p.eq_ignore_ascii_case(selector));
                }
                if !aliases.is_empty() {
                    return aliases.iter().any(|id| id.eq_ignore_ascii_case(&w.id));
                }
                !selector.is_empty()
                    && (w.hostname.eq_ignore_ascii_case(selector)
                        || w.label.eq_ignore_ascii_case(selector))
            })
            .collect();
        match matches.as_slice() {
            [] => {
                // Distinguish a paired, session-authorized worker that is
                // momentarily disconnected/restarting from an unknown, unpaired,
                // or revoked selector so callers can wait on the former without
                // ever waiting on a typo.
                let offline_matches: Vec<_> = self
                    .offline
                    .iter()
                    .filter(|w| {
                        if prefix {
                            return w
                                .id
                                .get(..selector.len())
                                .is_some_and(|p| p.eq_ignore_ascii_case(selector));
                        }
                        if !aliases.is_empty() {
                            return aliases.iter().any(|id| id.eq_ignore_ascii_case(&w.id));
                        }
                        !selector.is_empty()
                            && (w.hostname.eq_ignore_ascii_case(selector)
                                || w.label.eq_ignore_ascii_case(selector))
                    })
                    .collect();
                match offline_matches.as_slice() {
                    [w] => Err(self.error(
                        serde_json::json!({"reason":"worker_offline","worker":w.id}),
                    )),
                    [] => Err(self.error(
                        serde_json::json!({"reason":"unknown_offline_or_unauthorized"}),
                    )),
                    _ => Err(self.error(serde_json::json!({"reason":"ambiguous_worker",
                        "matches":offline_matches.iter().map(|w|&w.id).collect::<Vec<_>>()}))),
                }
            }
            [w] if w.state == "idle" => Ok(Some(w)),
            [w] => Err(self.error(serde_json::json!({"reason":"worker_busy","worker":w.id}))),
            _ => Err(self.error(serde_json::json!({"reason":"ambiguous_worker",
                "matches":matches.iter().map(|w|&w.id).collect::<Vec<_>>()}))),
        }
    }

    /// Only public IDs and closed broker diagnostics are safe in receipts.
    pub fn error(&self, mut detail: serde_json::Value) -> CommandError {
        let mut ids = vec!["home"];
        ids.extend(self.workers.iter().map(|w| w.id.as_str()));
        detail["available_workers"] = serde_json::json!(ids);
        let reason = detail["reason"].as_str().unwrap_or("worker_unavailable");
        let message = detail["detail"].as_str().unwrap_or(match reason {
            "unknown_offline_or_unauthorized" => {
                "unknown, offline or not authorized for this session"
            }
            "ambiguous_worker" => "ambiguous worker name or ID prefix",
            "strict_requires_home_comparison" => "strict calibration would require a home frame",
            "session_not_granted" => "no worker grant for this session",
            "local_priority" => "worker yielded to local work",
            _ => reason,
        });
        CommandError::new(
            ba_core::engine_abi::ErrorCode::InvalidState,
            format!(
                "Cannot render on requested worker: {message}. Available workers: {}",
                ids.join(", ")
            ),
        )
        .with_hint(match reason {
            "asset_outside_root" => {
                "Sensitive credential, Baku state, or system paths cannot be shared with farm workers."
            }
            "library_override" => {
                "Linked library overrides require a bundled export; check the linked .blend paths."
            }
            "missing_data" => "Restore missing libraries and assets, then reopen the shot.",
            _ => "Check ba status and the session grant; use an unambiguous worker ID.",
        })
        .with_details(detail)
    }
}

pub trait FarmClient {
    fn roster(&self) -> Result<Roster, &'static str> {
        Err("broker_unavailable")
    }

    /// Like [`Self::roster`], scoped to a caller's FIFO `waiter` ticket so an
    /// idle worker reserved for the head-of-line waiter appears `idle` only to
    /// that waiter and `reserved` to everyone behind it.
    fn roster_for(&self, _waiter: Option<[u8; 16]>) -> Result<Roster, &'static str> {
        self.roster()
    }

    /// Register or refresh a FIFO admission ticket for a pinned `worker_id`,
    /// returning the caller's 0-based position (`0` = head of line).
    fn queue_worker(&self, _worker_id: &str, _waiter: [u8; 16]) -> Result<usize, &'static str> {
        Ok(0)
    }

    /// Immediately withdraw a FIFO admission ticket on completion, error, or
    /// cancellation so the next waiter is admitted without waiting for TTL.
    fn release_worker_waiter(&self, _worker_id: &str, _waiter: [u8; 16]) {}

    /// True when the active invocation renders exclusively on remote/cloud workers.
    fn skip_home(&self) -> bool {
        false
    }

    /// Fail-fast extension resolution check against live/planned worker targets.
    fn preflight_extensions(
        &self,
        _required: &[ext::ExtRequirement],
        _sources: &[ext::ExtSource],
        _targets: &[ext::ExtCaps],
    ) -> Result<(), CommandError> {
        Ok(())
    }

    /// Cheap eligibility check before exporting a scene. Never starts a broker.
    fn available(&self, session: &str) -> bool;
    fn ineligible(&self, session: &str, _product: Product) -> Option<&'static str> {
        (!self.available(session)).then_some("worker_offline")
    }
    fn local_only(&self, session: &str, reason: &'static str);
    fn run(
        &self,
        spec: &RunSpec,
        scene: &[u8],
        lane: &mut dyn RenderLane,
    ) -> Result<Outcome, CommandError>;

    /// Like [`Self::run`], presenting a pinned-worker FIFO `waiter` ticket so
    /// Home enforces strict FIFO admission and keeps the caller's arrival
    /// position across mid-batch preemptions.
    fn run_as_waiter(
        &self,
        spec: &RunSpec,
        scene: &[u8],
        lane: &mut dyn RenderLane,
        _waiter: Option<[u8; 16]>,
    ) -> Result<Outcome, CommandError> {
        self.run(spec, scene, lane)
    }

    /// Execute a packed `BRRB0001` Blood program bundle on a remote farm worker
    /// and return its pinned in-DC CAS manifest without downloading the bake.
    fn run_remote_program(
        &self,
        _session: &str,
        _worker: Option<&str>,
        _spec: &remote_run::RemoteRunSpec,
        _bundle_path: &std::path::Path,
    ) -> Result<remote_run::RemoteRunResult, CommandError> {
        Err(CommandError::new(
            ba_core::engine_abi::ErrorCode::InvalidState,
            "Remote Blood execution is unavailable: farm broker does not support remote runs.",
        ))
    }

    /// Dispatch a render run against an already-pinned remote CAS manifest so
    /// sibling workers pull directly from the producer pod or shared volume.
    fn run_pinned(
        &self,
        _spec: &RunSpec,
        _pin: &remote_run::RemoteScenePin,
        _lane: &mut dyn RenderLane,
        _waiter: Option<[u8; 16]>,
    ) -> Result<Outcome, CommandError> {
        Err(CommandError::new(
            ba_core::engine_abi::ErrorCode::InvalidState,
            "Pinned remote-scene rendering is unavailable: farm broker does not support remote-seeded runs.",
        ))
    }

    /// Explicitly stream a pinned remote scene (`.blend` + `BASIM001`) back to
    /// `dest_path` on Home (`--pull-scene`). Returns `(bytes, sha256)`.
    fn pull_remote_scene(
        &self,
        _session: &str,
        _pin: &remote_run::RemoteScenePin,
        _dest_path: &std::path::Path,
    ) -> Result<(u64, [u8; 32]), CommandError> {
        Err(CommandError::new(
            ba_core::engine_abi::ErrorCode::InvalidState,
            "Remote scene pull is unavailable: farm broker does not support --pull-scene.",
        ))
    }
}

/// Packed little-endian RunSpec codec (the BFI1 IPC wire shape).
struct Writer(Vec<u8>);

impl Writer {
    fn new() -> Self {
        Self(Vec::new())
    }
    fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    fn bool(&mut self, v: bool) {
        self.0.push(u8::from(v));
    }
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn i32(&mut self, v: i32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn bytes(&mut self, v: &[u8]) -> Result<(), String> {
        let len = u32::try_from(v.len()).map_err(|_| "BCB1 byte slice exceeds u32".to_owned())?;
        self.u32(len);
        self.0.extend_from_slice(v);
        Ok(())
    }
    fn str(&mut self, v: &str) -> Result<(), String> {
        self.bytes(v.as_bytes())
    }
    fn opt_str(&mut self, v: Option<&str>) -> Result<(), String> {
        match v {
            Some(s) => {
                self.u8(1);
                self.str(s)
            }
            None => {
                self.u8(0);
                Ok(())
            }
        }
    }
    fn len(&mut self, n: usize) -> Result<(), String> {
        let len = u32::try_from(n).map_err(|_| "BCB1 list length exceeds u32".to_owned())?;
        self.u32(len);
        Ok(())
    }
}

fn encode_device(d: Device) -> u8 {
    match d {
        Device::Cpu => 0,
        Device::Optix => 1,
        Device::Cuda => 2,
        Device::Hip => 3,
        Device::Oneapi => 4,
        Device::Metal => 5,
    }
}

fn encode_product(p: Product) -> u8 {
    match p {
        Product::Sequence => 0,
        Product::Tile => 1,
    }
}

fn encode_calibration(c: Calibration) -> u8 {
    match c {
        Calibration::Default => 0,
        Calibration::Strict => 1,
        Calibration::Off => 2,
    }
}

fn write_ext_spec(w: &mut Writer, ext: &ext::ExtRunSpec) -> Result<(), String> {
    w.bool(ext.bake_actors);
    w.len(ext.required.len())?;
    for req in &ext.required {
        w.str(&req.id)?;
        w.len(req.eval_ids.len())?;
        for eid in &req.eval_ids {
            w.str(eid)?;
        }
        match &req.provenance {
            Some(p) => {
                w.u8(1);
                let encoded = ext::encode_provenance(std::slice::from_ref(p));
                w.bytes(&encoded)?;
            }
            None => w.u8(0),
        }
    }
    w.len(ext.sources.len())?;
    for src in &ext.sources {
        w.str(&src.id)?;
        w.str(&src.source)?;
        w.opt_str(src.target.as_deref())?;
    }
    Ok(())
}

fn write_run_spec(w: &mut Writer, spec: &RunSpec) -> Result<(), String> {
    w.opt_str(spec.worker.as_deref())?;
    w.u8(encode_calibration(spec.calibration));
    w.str(&spec.session)?;
    w.opt_str(spec.job.as_deref())?;
    w.u8(encode_product(spec.recipe.product));
    w.u8(encode_device(spec.recipe.device));
    w.u32(spec.recipe.width);
    w.u32(spec.recipe.height);
    w.u32(spec.recipe.percentage);
    w.u32(spec.recipe.samples);
    w.len(spec.frames.len())?;
    for &frame in &spec.frames {
        w.i32(frame);
    }
    w.u32(spec.chunk_size);
    write_ext_spec(w, &spec.extensions)?;
    Ok(())
}

/// Encode a [RunSpec] as packed little-endian binary (shared with BFI1 IPC).
pub fn encode_run_spec_le(spec: &RunSpec) -> Result<Vec<u8>, String> {
    let mut w = Writer::new();
    write_run_spec(&mut w, spec)?;
    Ok(w.0)
}
