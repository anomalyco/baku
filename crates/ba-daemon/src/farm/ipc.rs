//! Local, owner-only broker boundary. The actor streams an exact copy and
//! receives bytes by ordinal. Neither endpoint accepts user output paths.
use crate::actor::CloudPermit;
use anyhow::{Context, Result, bail, ensure};
use ba_commands::handlers::jobs;
use ba_farm::{
    Hash, Id, Unit,
    broker::{Event, Home, RunHandle},
};
use ba_protocol::{
    CommandError, ErrorCode,
    farm::{FarmClient, Outcome, Product, RenderLane, Roster, RunSpec},
    read_frame_with_limit,
    transport::{self, Stream},
    write_frame_with_limit,
};
use ba_supervisor::{durable, farm};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::{
    cell::RefCell,
    fs,
    io::{Read, Write},
    marker::PhantomData,
    net::Shutdown,
    path::{Path, PathBuf},
    sync::{Arc, mpsc},
    thread,
    time::{Duration, Instant},
};
use tokio::{runtime::Handle, sync::Semaphore};

pub(super) const REQUEST_LIMIT: usize = 1 << 20;
const INITIAL: Duration = Duration::from_secs(10);
/// Cadence for bidirectional IPC liveness/progress heartbeats while a run is
/// actively uploading, swarming P2P chunks, or rendering a long frame.
pub(super) const HEARTBEAT: Duration = Duration::from_secs(5);
/// Idle-silence watchdog on the local broker IPC socket. Reset by every
/// received frame or heartbeat (never a wall-clock cap on active uploads or
/// renders), while still failing cleanly if the peer is genuinely wedged.
pub(super) const IDLE_TIMEOUT: Duration = Duration::from_secs(120);

thread_local! {
    static CLOUD: RefCell<Option<CloudPermit>> = const { RefCell::new(None) };
}

/// Both actor and replica threads outlive the request. Restore the previous
/// scope on every exit, including an unused permit (cache hit or rejection).
#[must_use]
pub(crate) struct CloudScope {
    previous: Option<CloudPermit>,
    // The guard must be dropped on the thread that installed it.
    _thread: PhantomData<*const ()>,
}

impl Drop for CloudScope {
    fn drop(&mut self) {
        CLOUD.set(self.previous.take());
    }
}

impl CloudPermit {
    pub(crate) fn enter(permit: Option<Self>) -> CloudScope {
        CloudScope {
            previous: CLOUD.replace(permit),
            _thread: PhantomData,
        }
    }

    pub(crate) fn current() -> Option<Self> {
        CLOUD.with_borrow(Clone::clone)
    }
}

fn cloud_sequence(spec: &RunSpec) -> bool {
    spec.recipe.product == Product::Sequence && spec.worker.is_none() && spec.job.is_none()
}

// A cloud-only session has no LAN generation to bind it to the actor's
// config, state and runtime roots. Send that binding explicitly instead.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ScopedPermit {
    scope: Hash,
    operation: CloudPermit,
}

enum Admission {
    Lan(Id),
    Cloud(CloudPermit),
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
enum Open {
    Workers {
        scope: Hash,
        session: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        waiter: Option<Id>,
    },
    QueueWorker {
        scope: Hash,
        session: String,
        worker: String,
        waiter: Id,
    },
    ReleaseWaiter {
        scope: Hash,
        session: String,
        worker: String,
        waiter: Id,
    },
    Start {
        #[serde(default)]
        actor: Option<Actor>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        scene_label: Option<String>,
        spec: Box<RunSpec>,
        generation: Option<Id>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        permit: Option<Box<ScopedPermit>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        waiter: Option<Id>,
        bytes: u64,
    },
    LocalOnly {
        reason: String,
    },
}

// The ABI binds the build, shim and colour configuration. The profile
// additionally binds native binaries, device and driver on this machine.
#[derive(Serialize, Deserialize, Clone, Copy)]
struct Actor {
    abi: Hash,
    profile: Hash,
}

impl Actor {
    fn current(device: ba_farm::Device) -> Result<Self> {
        let policy = super::Policy::load(&super::trust_dir()?)?;
        let cohort = super::launcher::cohort(device, policy.mixed(device))?;
        Ok(Self {
            abi: cohort.abi,
            profile: cohort.profile,
        })
    }
}

fn compatible(home: &Home, actor: Option<Actor>, device: ba_farm::Device) -> bool {
    actor.is_some_and(|a| {
        home.exact(
            ba_farm::broker::Cohort {
                abi: a.abi,
                profile: a.profile,
                device,
            },
            device,
        )
    })
}

#[derive(Serialize, Deserialize)]
enum Reply {
    Workers(Roster),
    Queued(Option<u64>),
    Refused(serde_json::Value),
    Local,
    DiskFull {
        required: u64,
        available: u64,
    },
    Upload,
    Render {
        attempt: Id,
        unit: Unit,
    },
    Verified {
        unit: Unit,
        bytes: u64,
        elapsed_ms: u64,
        done: u32,
    },
    /// Periodic liveness/progress tick emitted while `RunHandle::next` waits
    /// on scene upload, P2P sync, or remote rendering.
    Heartbeat {
        uploaded_bytes: u64,
        peer_bytes: u64,
        done: u32,
    },
    Complete(Option<ba_farm::Device>, Option<serde_json::Value>),
    /// Every verified frame was delivered; the invocation may publish and then confirm completion.
    Rendered(Option<ba_farm::Device>, Option<serde_json::Value>),
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Pixels {
    started_us: u64,
    ended_us: u64,
    attempt: Id,
    unit: Unit,
    bytes: u64,
    elapsed_ms: u64,
}

#[derive(Serialize, Deserialize)]
#[serde(untagged)]
enum ClientMessage {
    Pixels(Pixels),
    Published { published: bool },
    Heartbeat { alive: bool },
}

pub(super) fn read<T: DeserializeOwned>(s: &mut Stream) -> Result<T> {
    read_frame_with_limit(s, REQUEST_LIMIT)?.context("broker closed")
}
pub(super) fn write<T: Serialize>(s: &mut Stream, m: &T) -> Result<()> {
    Ok(write_frame_with_limit(s, m, REQUEST_LIMIT)?)
}
fn body(s: &mut impl Read, n: u64) -> Result<Vec<u8>> {
    ensure!(n > 0 && n <= isize::MAX as u64, "invalid bulk length");
    let mut data = Vec::new();
    s.take(n).read_to_end(&mut data)?;
    ensure!(data.len() as u64 == n, "truncated bulk body");
    Ok(data)
}

fn check_owner(s: &Stream) -> Result<()> {
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        let mut cred = std::mem::MaybeUninit::<libc::ucred>::uninit();
        let mut size = std::mem::size_of::<libc::ucred>() as libc::socklen_t;
        // SAFETY: the socket stays open and cred has exactly the reported capacity.
        let rc = unsafe {
            libc::getsockopt(
                s.as_raw_fd(),
                libc::SOL_SOCKET,
                libc::SO_PEERCRED,
                cred.as_mut_ptr().cast(),
                &mut size,
            )
        };
        ensure!(
            rc == 0 && size as usize == std::mem::size_of::<libc::ucred>(),
            "missing peer identity"
        );
        // SAFETY: SO_PEERCRED returned a complete ucred.
        ensure!(
            unsafe { cred.assume_init() }.uid == ba_supervisor::paths::effective_uid(),
            "wrong peer"
        );
    }
    #[cfg(target_os = "macos")]
    {
        use std::os::fd::AsRawFd;
        let (mut uid, mut gid) = (0, 0);
        // SAFETY: both output pointers are valid for the call.
        ensure!(
            unsafe { libc::getpeereid(s.as_raw_fd(), &mut uid, &mut gid) } == 0
                && uid == ba_supervisor::paths::effective_uid(),
            "wrong peer"
        );
    }
    s.set_read_timeout(Some(INITIAL))?;
    s.set_write_timeout(Some(INITIAL))?;
    Ok(())
}

pub(super) fn cap_path(path: &Path) -> PathBuf {
    let mut p = path.as_os_str().to_owned();
    p.push(".cap");
    p.into()
}

pub(super) fn connect(path: &Path) -> Result<Stream> {
    let mut s = transport::connect(path)?;
    check_owner(&s)?;
    let cap = fs::read(cap_path(path))?;
    ensure!(cap.len() == 32, "invalid broker capability");
    s.write_all(&cap)?;
    Ok(s)
}

pub(super) struct Listener {
    path: PathBuf,
    cap: Hash,
    inner: transport::Listener,
}

impl Listener {
    /// Caller already holds the exclusive identity and runtime locks.
    pub fn bind(path: PathBuf, cap: Hash) -> Result<Self> {
        transport::remove_endpoint(&path)?;
        let inner = transport::bind(&path)?;
        durable::write_atomic(&cap_path(&path), &cap)?;
        Ok(Self { path, cap, inner })
    }

    pub fn accept(&self) -> Result<Stream> {
        self.accept_pending()?()
    }

    /// Accept the connection now, but let a bounded handler do the blocking
    /// capability read. A partial handshake must not stall the UI listener.
    /// A caller never obtains the stream before both checks succeed.
    pub fn accept_pending(&self) -> Result<impl FnOnce() -> Result<Stream> + use<>> {
        let (mut s, _) = self.inner.accept()?;
        let cap = self.cap;
        Ok(move || {
            check_owner(&s)?;
            let mut given = [0; 32];
            s.read_exact(&mut given)?;
            ensure!(given == cap, "invalid broker capability");
            Ok(s)
        })
    }

    pub fn sessions(self, root: PathBuf, home: Home) {
        let rt = Handle::current();
        let slots = Arc::new(Semaphore::new(16));
        thread::spawn(move || {
            loop {
                let Ok(s) = self.accept() else { continue };
                let Ok(slot) = slots.clone().try_acquire_owned() else {
                    continue;
                };
                let (root, home, rt) = (root.clone(), home.clone(), rt.clone());
                thread::spawn(move || {
                    let _slot = slot;
                    let _ = session(s, &root, &home, &rt);
                });
            }
        });
    }

    /// Accept local `render.sequence` streams on a paired LAN worker that carry
    /// a one-shot cloud-forward permit, forwarding them over `baku/cloud-broker/1`
    /// to the paired Home broker.
    pub fn worker_sessions(
        self,
        root: PathBuf,
        stage_dir: PathBuf,
        network: ba_farm::endpoint::Network,
        endpoint: ba_farm::iroh::Endpoint,
        home_addr: Arc<std::sync::Mutex<Option<ba_farm::iroh::EndpointAddr>>>,
        pending: super::cloud_broker::PendingForwards,
    ) {
        let rt = Handle::current();
        let slots = Arc::new(Semaphore::new(16));
        thread::spawn(move || {
            loop {
                let Ok(s) = self.accept() else { continue };
                let Ok(slot) = slots.clone().try_acquire_owned() else {
                    continue;
                };
                let (root, stage_dir, endpoint, home_addr, pending, rt) = (
                    root.clone(),
                    stage_dir.clone(),
                    endpoint.clone(),
                    home_addr.clone(),
                    pending.clone(),
                    rt.clone(),
                );
                thread::spawn(move || {
                    let _slot = slot;
                    let _ = worker_forward_session(
                        s, &root, &stage_dir, network, &endpoint, &home_addr, &pending, &rt,
                    );
                });
            }
        });
    }
}

/// Forward one streaming `BCB1` [`ClientEvent`] onto the local actor's IPC
/// socket. `Progress`, `Accepted`, and `Diagnostic` emit `Reply::Heartbeat` so
/// `Client::run()`'s `read_reply_with_liveness` watchdog stays alive across
/// arbitrarily long uploads, pod provisioning, staging, and remote renders —
/// while a genuinely silent/dead Home stops producing heartbeats and still
/// times out cleanly after `IDLE_TIMEOUT`.
fn forward_client_event(
    s: &mut Stream,
    ev: ba_farm::cloud_broker::ClientEvent,
    diagnostics: &mut Vec<String>,
    delivered: &mut u32,
) -> std::result::Result<(), ba_farm::cloud_broker::BrokerError> {
    use ba_farm::cloud_broker::{BrokerError, BrokerErrorKind, ClientEvent};
    let send_beat = |s: &mut Stream, uploaded_bytes: u64, peer_bytes: u64, done: u32| {
        write(
            s,
            &Reply::Heartbeat {
                uploaded_bytes,
                peer_bytes,
                done,
            },
        )
        .map_err(|e| {
            BrokerError::new(
                BrokerErrorKind::Cancelled,
                format!("local session disconnected while forwarding heartbeat: {e}"),
            )
        })
    };
    match ev {
        ClientEvent::Accepted(_) => send_beat(s, 0, 0, *delivered),
        ClientEvent::Progress(info) => {
            send_beat(s, info.uploaded_bytes, info.peer_bytes, info.done)
        }
        ClientEvent::Diagnostic(msg) => {
            diagnostics.push(msg);
            send_beat(s, 0, 0, *delivered)
        }
        ClientEvent::VerifiedFrame { meta, data } => {
            write(
                s,
                &Reply::Verified {
                    unit: meta.unit,
                    bytes: data.len() as u64,
                    elapsed_ms: meta.elapsed_ms,
                    done: meta.done,
                },
            )
            .and_then(|()| s.write_all(&data).map_err(Into::into))
            .map_err(|e| {
                BrokerError::new(
                    BrokerErrorKind::Cancelled,
                    format!("local session disconnected while receiving frame: {e}"),
                )
            })?;
            *delivered = meta.done;
            Ok(())
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn worker_forward_session(
    mut s: Stream,
    root: &Path,
    stage_dir: &Path,
    network: ba_farm::endpoint::Network,
    endpoint: &ba_farm::iroh::Endpoint,
    home_addr: &std::sync::Mutex<Option<ba_farm::iroh::EndpointAddr>>,
    pending: &super::cloud_broker::PendingForwards,
    rt: &Handle,
) -> Result<()> {
    use ba_farm::cloud_broker::{SceneSource, SubmitExtBundle, SubmitRequest, submit_job};
    let open = match super::ipc_bin::read_first_frame::<Open>(&mut s)? {
        super::ipc_bin::FirstFrame::Legacy(open) => open,
        super::ipc_bin::FirstFrame::Binary { tag, body } => {
            return super::ipc_bin::handle_worker_forward_bfi1(
                s, tag, &body, root, stage_dir, network, endpoint, home_addr, pending, rt,
            );
        }
    };
    let (spec, permit, size, scene_label) = match open {
        Open::Workers { .. } => return write(&mut s, &Reply::Workers(Roster::default())),
        Open::QueueWorker { .. } | Open::ReleaseWaiter { .. } => {
            return write(&mut s, &Reply::Queued(None));
        }
        Open::LocalOnly { .. } => return Ok(()),
        Open::Start {
            spec,
            permit,
            bytes,
            scene_label,
            ..
        } => (*spec, permit, bytes, scene_label),
    };
    let Some(permit) = permit else {
        return write(&mut s, &Reply::Local);
    };
    let names = super::names(root)?;
    ensure!(permit.scope == names.scope(), "foreign broker");
    ensure!(cloud_sequence(&spec), "invalid cloud operation");
    let Some(selection) = pending.take(permit.operation.id()) else {
        return write(
            &mut s,
            &Reply::Refused(serde_json::json!({
                "reason": "invalid_permit",
                "detail": "cloud-forward permit is missing, expired, or already consumed",
            })),
        );
    };
    let Some(addr) = home_addr.lock().unwrap().clone() else {
        return write(
            &mut s,
            &Reply::Refused(serde_json::json!({
                "reason": "unauthorized",
                "detail": "this machine is not paired with a Home broker; run `ba worker join` first",
            })),
        );
    };
    fs::create_dir_all(stage_dir)?;
    let mut staged = tempfile::NamedTempFile::new_in(stage_dir)?;
    s.set_read_timeout(Some(IDLE_TIMEOUT))?;
    s.set_write_timeout(Some(IDLE_TIMEOUT))?;
    write(&mut s, &Reply::Upload)?;
    {
        let mut limited = (&mut s).take(size);
        let copied = std::io::copy(&mut limited, staged.as_file_mut())?;
        ensure!(copied == size, "truncated forwarded scene upload");
        staged.as_file_mut().flush()?;
    }

    // Pack only locally resolvable required native v2 extensions so Home can
    // distribute them via single-upload + P2P even if Home lacks the peer's
    // local extension directory. URL extension sources stay in
    // spec.extensions.sources as tiny specs and are never fetched here.
    let mut ext_bundles = Vec::new();
    if !spec.extensions.required.is_empty() && !spec.extensions.bake_actors {
        let target = std::env::var("BAKU_CLOUD_TARGET")
            .ok()
            .map(|v| v.trim().to_owned())
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| "linux-x86_64".to_owned());
        let caps = ba_protocol::farm::ext::ExtCaps {
            target,
            has_blood: true,
            installed: Vec::new(),
        };
        let opts = ba_farm::ext::ResolveOptions {
            extra_sources: spec.extensions.sources.clone(),
            ..Default::default()
        };
        if let Ok(mut plans) =
            ba_farm::ext::resolve_plan_for_targets(&spec.extensions.required, &[caps], &opts)
            && let Some(plan) = plans.pop()
        {
            for bundle in plan.local_bundles {
                ext_bundles.push(SubmitExtBundle {
                    id: bundle.id.clone(),
                    target: bundle.target.clone(),
                    bytes: bundle.bytes.clone(),
                });
            }
        }
    }

    configure_delivery(&s)?;
    let cancel = ba_farm::CancellationToken::new();
    let (pub_tx, pub_rx) = mpsc::sync_channel::<bool>(1);
    let input = Arc::new(s.try_clone()?);
    let reader = input.clone();
    let pump_cancel = cancel.clone();
    let pump = thread::spawn(move || {
        let mut reader = &*reader;
        let mut acknowledged = false;
        while let Ok(Some(message)) =
            read_frame_with_limit::<_, ClientMessage>(&mut reader, REQUEST_LIMIT)
        {
            if let ClientMessage::Published { published } = message {
                acknowledged = true;
                let _ = pub_tx.try_send(published);
                break;
            }
        }
        if !acknowledged {
            pump_cancel.cancel();
        }
    });

    let publication = spec.recipe.product == Product::Sequence;
    let total = spec.frames.len() as u32;
    let req = SubmitRequest {
        selection,
        scene_label,
        spec,
        scene: SceneSource::File(staged.path().to_path_buf()),
        ext_bundles,
    };
    let mut diagnostics = Vec::new();
    let mut delivered = 0u32;
    let outcome = rt.block_on(submit_job(
        network,
        endpoint,
        addr,
        req,
        cancel.clone(),
        |ev| forward_client_event(&mut s, ev, &mut diagnostics, &mut delivered),
    ));

    let result = match outcome {
        Ok(done) => {
            if delivered != total {
                write(
                    &mut s,
                    &Reply::Refused(serde_json::json!({
                        "reason": "render_failed",
                        "detail": format!("Home completed forwarded render with {delivered}/{total} frames"),
                    })),
                )
            } else {
                diagnostics.extend(done.complete.diagnostics);
                let detail = (!diagnostics.is_empty()).then(|| {
                    serde_json::json!({
                        "diagnostics": diagnostics,
                    })
                });
                if publication {
                    write(&mut s, &Reply::Rendered(done.complete.mixed_device, None))?;
                    let _ = pub_rx.recv_timeout(IDLE_TIMEOUT);
                }
                write(&mut s, &Reply::Complete(done.complete.mixed_device, detail))
            }
        }
        Err(err) => {
            let mut detail = err.message.clone();
            if !diagnostics.is_empty() {
                detail.push('\n');
                detail.push_str(&diagnostics.join("\n"));
            }
            write(
                &mut s,
                &Reply::Refused(serde_json::json!({
                    "reason": err.kind.as_str(),
                    "detail": detail,
                })),
            )
        }
    };
    drop(staged);
    transport::interrupt(&input, Shutdown::Both);
    let _ = pump.join();
    result
}

impl Drop for Listener {
    fn drop(&mut self) {
        let _ = transport::remove_endpoint(&self.path);
        let _ = fs::remove_file(cap_path(&self.path));
    }
}

fn session(mut s: Stream, root: &Path, home: &Home, rt: &Handle) -> Result<()> {
    let open = match super::ipc_bin::read_first_frame::<Open>(&mut s)? {
        super::ipc_bin::FirstFrame::Legacy(open) => open,
        super::ipc_bin::FirstFrame::Binary { tag, body } => {
            return super::ipc_bin::handle_home_bfi1(s, tag, &body, root, home, rt);
        }
    };
    let (actor, spec, generation, permit, waiter, size, scene_label) = match open {
        Open::Workers {
            session,
            scope,
            waiter,
        } => {
            let names = super::names(root)?;
            ensure!(names.scope() == scope, "foreign broker");
            let roster = names
                .lookup(&session)?
                .map(|g| home.roster_for(g, waiter))
                .unwrap_or_default();
            return write(&mut s, &Reply::Workers(roster));
        }
        Open::QueueWorker {
            scope,
            session,
            worker,
            waiter,
        } => {
            let names = super::names(root)?;
            ensure!(names.scope() == scope, "foreign broker");
            let pos = names
                .lookup(&session)?
                .and_then(|g| home.enqueue_waiter_for_session(g, &session, &worker, waiter))
                .map(|p| p as u64);
            return write(&mut s, &Reply::Queued(pos));
        }
        Open::ReleaseWaiter {
            scope,
            session,
            worker,
            waiter,
        } => {
            let names = super::names(root)?;
            ensure!(names.scope() == scope, "foreign broker");
            if let Some(g) = names.lookup(&session)? {
                home.release_waiter(g, &worker, waiter);
            }
            return write(&mut s, &Reply::Queued(None));
        }
        Open::LocalOnly { reason } => {
            home.local_only(&reason);
            return Ok(());
        }
        Open::Start {
            actor,
            spec,
            generation,
            permit,
            waiter,
            bytes,
            scene_label,
        } => (actor, *spec, generation, permit, waiter, bytes, scene_label),
    };
    let names = super::names(root)?;
    ensure!(
        names.lookup(&spec.session)? == generation,
        "stale generation"
    );
    let admission = if let Some(permit) = permit {
        ensure!(permit.scope == names.scope(), "foreign broker");
        ensure!(cloud_sequence(&spec), "invalid cloud operation");
        Admission::Cloud(permit.operation)
    } else {
        Admission::Lan(generation.context("missing generation")?)
    };
    let direct = spec.worker.is_some();
    if let Some(id) = &spec.worker
        && spec.calibration == ba_protocol::farm::Calibration::Strict
        && !home.exact_worker(id, spec.recipe.device)
    {
        return write(
            &mut s,
            &Reply::Refused(serde_json::json!({"reason":"strict_requires_home_comparison"})),
        );
    }
    let skip_home = match &admission {
        Admission::Cloud(p) => p.skip_home() || home.permit_skips_home(p.id()),
        Admission::Lan(_) => false,
    };
    if !skip_home && !compatible(home, actor, spec.recipe.device) {
        if direct {
            return write(
                &mut s,
                &Reply::Refused(serde_json::json!({"reason": "no_compatible_worker"})),
            );
        }
        return write(&mut s, &Reply::Local);
    }
    let cloud_refusal = match &admission {
        Admission::Cloud(p) => home.explain_cloud_refusal(&spec.session, p.id(), &spec),
        Admission::Lan(_) => None,
    };
    let ready = match &admission {
        Admission::Cloud(_) => cloud_refusal.is_none(),
        Admission::Lan(id) => home.can_start_for(*id, &spec, waiter),
    };
    if !ready {
        if skip_home {
            let detail = match cloud_refusal {
                Some(r) => cloud_only_refusal(r.reason, &r.detail, r.hint),
                None => cloud_only_refusal(
                    "no_compatible_worker",
                    "no compatible cloud worker accepted the run",
                    Some("Check `ba status` and retry the cloud-only render."),
                ),
            };
            return write(&mut s, &Reply::Refused(detail));
        }
        if let Admission::Lan(id) = &admission
            && let Some(worker_id) = &spec.worker
            && let Some(reason) = home.pinned_worker_transient_reason_for(*id, &spec, waiter)
        {
            return write(
                &mut s,
                &Reply::Refused(serde_json::json!({"reason": reason, "worker": worker_id})),
            );
        }
        if direct {
            return write(
                &mut s,
                &Reply::Refused(serde_json::json!({"reason": "no_compatible_worker"})),
            );
        }
        return write(&mut s, &Reply::Local);
    }
    let available = home.available_bytes()?;
    if size > available {
        return write(
            &mut s,
            &Reply::DiskFull {
                required: size,
                available,
            },
        );
    }
    let Some(upload) = home.reserve_upload() else {
        if skip_home {
            return write(
                &mut s,
                &Reply::Refused(cloud_only_refusal(
                    "broker_busy",
                    "Home broker upload slots are full",
                    Some("Retry the cloud-only render once the active upload finishes."),
                )),
            );
        }
        if direct {
            let reason = if home.is_upgrading() {
                "daemon_restarting"
            } else {
                "broker_busy"
            };
            return write(
                &mut s,
                &Reply::Refused(serde_json::json!({"reason": reason})),
            );
        }
        return write(&mut s, &Reply::Local);
    };
    s.set_read_timeout(Some(IDLE_TIMEOUT))?;
    s.set_write_timeout(Some(IDLE_TIMEOUT))?;
    if let (Admission::Lan(id), Some(worker_id), Some(w)) = (&admission, &spec.worker, waiter) {
        // Refresh the head-of-line claim across the local scene upload.
        let _ = home.enqueue_waiter_for_session(*id, &spec.session, worker_id, w);
    }
    write(&mut s, &Reply::Upload)?;
    let total = spec.frames.len() as u32;
    let publication = spec.recipe.product == Product::Sequence;
    let pinned_check = match &admission {
        Admission::Lan(id) if spec.worker.is_some() => Some((*id, spec.clone())),
        _ => None,
    };
    let started = match admission {
        Admission::Cloud(p) => home.start_cloud_stream(spec, generation, p.id(), size, &mut s),
        Admission::Lan(id) => home.start_stream_as_waiter(spec, id, size, &mut s, waiter),
    };
    let run = match started {
        Ok(run) => run,
        Err(err) if err.is::<ba_farm::ext::MissingExtensionsError>() => {
            let missing = err.downcast_ref::<ba_farm::ext::MissingExtensionsError>().unwrap();
            return write(
                &mut s,
                &Reply::Refused(serde_json::json!({
                    "reason": "missing_extension",
                    "detail": missing.to_string(),
                    "hint": ba_protocol::farm::ext::format_missing_hint(&missing.missing),
                })),
            );
        }
        Err(err) => return Err(err),
    };
    let Some(mut run) = run else {
        if skip_home {
            return write(
                &mut s,
                &Reply::Refused(cloud_only_refusal(
                    "worker_unavailable",
                    "no compatible cloud worker remained ready to start the run",
                    Some("Check `ba status` and retry the cloud-only render."),
                )),
            );
        }
        if let Some((id, pinned_spec)) = pinned_check
            && let Some(worker_id) = &pinned_spec.worker
            && let Some(reason) = home.pinned_worker_transient_reason_for(id, &pinned_spec, waiter)
        {
            return write(
                &mut s,
                &Reply::Refused(serde_json::json!({"reason": reason, "worker": worker_id})),
            );
        }
        if direct {
            return write(
                &mut s,
                &Reply::Refused(serde_json::json!({"reason": "worker_unavailable"})),
            );
        }
        return write(&mut s, &Reply::Local);
    };
    if publication {
        run.require_publication()?;
    }
    if let Some(name) = scene_label {
        run.set_scene_label(&name);
    }
    drop(upload);
    configure_delivery(&s)?;
    let (send, rx) = mpsc::sync_channel(1);
    let actor_beat = Arc::new(std::sync::Mutex::new(Instant::now()));
    let pump_beat = actor_beat.clone();
    let input = Arc::new(s.try_clone()?);
    let reader = input.clone();
    let (id, owner) = (run.id(), home.clone());
    // A disappearing actor cancels the run even if the broker is blocked
    // waiting for a remote frame or the local Blender call has not returned.
    let pump = thread::spawn(move || {
        let mut reader = &*reader;
        let mut acknowledged = false;
        while let Ok(Some(message)) =
            read_frame_with_limit::<_, ClientMessage>(&mut reader, REQUEST_LIMIT)
        {
            *pump_beat.lock().unwrap_or_else(|e| e.into_inner()) = Instant::now();
            match message {
                ClientMessage::Pixels(p) => {
                    let Ok(bytes) = body(&mut reader, p.bytes) else {
                        break;
                    };
                    *pump_beat.lock().unwrap_or_else(|e| e.into_inner()) = Instant::now();
                    if send.try_send((p, bytes)).is_err() {
                        break;
                    }
                }
                ClientMessage::Heartbeat { alive: true } => {}
                ClientMessage::Heartbeat { alive: false } => break,
                ClientMessage::Published { published } => {
                    acknowledged = true;
                    owner.finish_publication(id, published);
                    break;
                }
            }
        }
        if !acknowledged {
            owner.cancel(id);
        }
    });
    let mut result = drive(&mut run, &mut s, &rx, &actor_beat, rt, publication, total);
    if result.is_err()
        && let Some(detail) = refusal_reply(direct, skip_home, run.refusal())
    {
        result = write(&mut s, &Reply::Refused(detail));
    }
    drop(run);
    transport::interrupt(&input, Shutdown::Both);
    let _ = pump.join();
    result
}

fn refusal_reply(
    direct: bool,
    skip_home: bool,
    refusal: Option<serde_json::Value>,
) -> Option<serde_json::Value> {
    // Only remote-only runs (pinned worker or --cloud-only / skip_home) have no
    // local lane; a hybrid run's stored refusal may only explain why an earlier
    // remote worker was skipped while Home kept rendering.
    (direct || skip_home)
        .then(|| refusal.unwrap_or_else(|| serde_json::json!({"reason":"worker_unavailable"})))
}

fn configure_delivery(s: &Stream) -> std::io::Result<()> {
    // EOF still cancels a remote-only tail. Only drive's outstanding
    // Render request has a heartbeat-reset idle watchdog.
    s.set_read_timeout(None)?;
    s.set_write_timeout(Some(IDLE_TIMEOUT))
}

/// Wait for the next `RunHandle` event without ever dropping an in-flight
/// `next()` future (cancel-safe via pinning), emitting periodic
/// `Reply::Heartbeat` frames so the actor's idle watchdog stays alive across
/// arbitrarily long uploads, P2P syncs, and remote renders.
fn next_event_with_heartbeat(
    run: &mut RunHandle,
    s: &mut Stream,
    rt: &Handle,
    heartbeat: Duration,
) -> Result<Event> {
    let (uploaded_bytes, peer_bytes, done) = run.progress();
    rt.block_on(async {
        let mut next = std::pin::pin!(run.next());
        let mut tick = tokio::time::interval_at(tokio::time::Instant::now() + heartbeat, heartbeat);
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            tokio::select! {
                biased;
                ev = &mut next => return ev,
                _ = tick.tick() => {
                    write(
                        s,
                        &Reply::Heartbeat {
                            uploaded_bytes,
                            peer_bytes,
                            done,
                        },
                    )?;
                }
            }
        }
    })
}

/// Wait for the local actor's `Pixels` reply using a heartbeat-reset idle
/// watchdog (zero wall-clock cap on long local renders).
fn wait_for_pixels(
    rx: &mpsc::Receiver<(Pixels, Vec<u8>)>,
    actor_beat: &std::sync::Mutex<Instant>,
    poll: Duration,
    idle_timeout: Duration,
    mut renew: impl FnMut() -> bool,
) -> Result<(Pixels, Vec<u8>)> {
    *actor_beat.lock().unwrap_or_else(|e| e.into_inner()) = Instant::now();
    loop {
        match rx.recv_timeout(poll) {
            Ok(item) => return Ok(item),
            Err(mpsc::RecvTimeoutError::Timeout) => {
                let silent = actor_beat
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .elapsed();
                if silent < idle_timeout && renew() {
                    continue;
                }
                bail!("actor lost");
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => bail!("actor lost"),
        }
    }
}

/// Read the next non-heartbeat `Reply` from the broker socket. Each received
/// `Reply::Heartbeat` resets the socket's `idle_timeout` read watchdog and
/// keeps the author session's idle clock fresh; a genuinely silent broker
/// times out cleanly after `idle_timeout`.
fn read_reply_with_liveness(s: &mut Stream, idle_timeout: Duration) -> Result<Reply> {
    s.set_read_timeout(Some(idle_timeout))?;
    loop {
        match read::<Reply>(s)? {
            Reply::Heartbeat { .. } => {
                ba_commands::handlers::session::mark_work();
                if jobs::is_cancelled() {
                    bail!("cancelled");
                }
            }
            other => {
                ba_commands::handlers::session::mark_work();
                return Ok(other);
            }
        }
    }
}

fn drive(
    run: &mut RunHandle,
    s: &mut Stream,
    rx: &mpsc::Receiver<(Pixels, Vec<u8>)>,
    actor_beat: &std::sync::Mutex<Instant>,
    rt: &Handle,
    publication: bool,
    total: u32,
) -> Result<()> {
    loop {
        match next_event_with_heartbeat(run, s, rt, HEARTBEAT)? {
            Event::Render { attempt, unit } => {
                write(s, &Reply::Render { attempt, unit })?;
                let (p, data) = wait_for_pixels(
                    rx,
                    actor_beat,
                    Duration::from_secs(3),
                    IDLE_TIMEOUT,
                    || run.renew(attempt),
                )?;
                ensure!(p.attempt == attempt && p.unit == unit, "wrong local unit");
                rt.block_on(run.rendered(attempt, unit, data, p.elapsed_ms))?;
                run.local_interval(unit, p.started_us, p.ended_us);
            }
            Event::Verified {
                unit,
                png,
                elapsed_ms,
                done,
            } => {
                write(
                    s,
                    &Reply::Verified {
                        unit,
                        bytes: png.len() as u64,
                        elapsed_ms,
                        done,
                    },
                )?;
                s.write_all(&png)?;
                if publication && done == total {
                    write(s, &Reply::Rendered(run.mixed(), run.home_only()))?;
                }
            }
            Event::Complete => {
                // A recovered run may still have lost a lane. Include that
                // refusal in the receipt without relabelling mixed pixels.
                let detail = if publication {
                    run.refusal()
                } else {
                    run.home_only()
                };
                return write(s, &Reply::Complete(run.mixed(), detail));
            }
        }
    }
}

pub(super) struct Client {
    pub root: PathBuf,
    pub session: String,
}

impl Client {
    fn admission(&self, spec: &RunSpec) -> Result<(Option<Id>, Option<ScopedPermit>)> {
        let names = super::names(&self.root)?;
        let generation = names.lookup(&self.session)?;
        // Take once here; the broker independently consumes the operation
        // atomically at run start and checks the document and selected peers.
        let permit = if cloud_sequence(spec) {
            CLOUD.take().map(|operation| ScopedPermit {
                scope: names.scope(),
                operation,
            })
        } else {
            None
        };
        ensure!(
            generation.is_some() || permit.is_some(),
            "session not granted"
        );
        Ok((generation, permit))
    }
}

pub(super) fn failed(error: impl std::fmt::Display) -> CommandError {
    if jobs::is_cancelled() {
        CommandError::new(ErrorCode::JobCancelled, "Render cancelled")
    } else {
        CommandError::new(
            ErrorCode::BlenderError,
            format!("Render broker lost the run before publication: {error}"),
        )
        .with_hint("Check ba status and retry the render.")
    }
}

fn is_broker_disconnect(error: &anyhow::Error) -> bool {
    use std::io::ErrorKind;
    if error.to_string() == "broker closed" {
        return true;
    }
    error.chain().any(|cause| {
        cause.downcast_ref::<std::io::Error>().is_some_and(|io| {
            matches!(
                io.kind(),
                ErrorKind::UnexpectedEof
                    | ErrorKind::ConnectionReset
                    | ErrorKind::BrokenPipe
                    | ErrorKind::ConnectionAborted
                    | ErrorKind::ConnectionRefused
                    | ErrorKind::NotFound
            )
        })
    })
}

pub(super) fn broker_failed(error: impl Into<anyhow::Error>) -> CommandError {
    let error = error.into();
    let disconnected = is_broker_disconnect(&error);
    let err = failed(&error);
    if disconnected && err.code != ErrorCode::JobCancelled {
        err.with_details(serde_json::json!({"reason": "broker_offline"}))
    } else {
        err
    }
}

const CLOUD_ONLY_REFUSED_PREFIX: &str = "cloud-only render refused: ";

fn cloud_only_refusal(reason: &str, detail: &str, hint: Option<&str>) -> serde_json::Value {
    let message = if detail.starts_with(CLOUD_ONLY_REFUSED_PREFIX) {
        detail.to_owned()
    } else {
        format!("{CLOUD_ONLY_REFUSED_PREFIX}{detail}")
    };
    let mut obj = serde_json::json!({
        "reason": reason,
        "detail": message,
    });
    if let Some(hint) = hint {
        obj["hint"] = serde_json::Value::String(hint.to_owned());
    }
    obj
}

fn refused(detail: serde_json::Value) -> CommandError {
    let is_missing_ext =
        detail.get("reason").and_then(serde_json::Value::as_str) == Some("missing_extension");
    let is_cloud_only = detail
        .get("detail")
        .and_then(serde_json::Value::as_str)
        .is_some_and(|msg| msg.starts_with(CLOUD_ONLY_REFUSED_PREFIX));
    if (is_missing_ext || is_cloud_only)
        && let Some(msg) = detail.get("detail").and_then(serde_json::Value::as_str)
    {
        let mut err = CommandError::new(ErrorCode::InvalidState, msg.to_owned());
        if let Some(hint) = detail.get("hint").and_then(serde_json::Value::as_str) {
            err = err.with_hint(hint.to_owned());
        }
        return err.with_details(detail);
    }
    let reason = detail
        .get("reason")
        .and_then(serde_json::Value::as_str)
        .filter(|s| !s.is_empty());
    let extra = detail
        .get("detail")
        .and_then(serde_json::Value::as_str)
        .filter(|s| !s.is_empty());
    let error = match (reason, extra) {
        (Some(r), Some(d)) => failed(format!("worker refused ({r}): {d}")),
        (Some(r), None) => failed(format!("worker refused: {r}")),
        (None, Some(d)) => failed(format!("worker refused: {d}")),
        (None, None) => failed("worker refused"),
    };
    error.with_details(detail)
}

pub(super) fn publication_failed(error: impl std::fmt::Display) -> CommandError {
    if jobs::is_cancelled() {
        CommandError::new(ErrorCode::JobCancelled, "Render cancelled")
    } else {
        CommandError::new(
            ErrorCode::BlenderError,
            format!("Render output was published but the farm broker did not confirm completion: {error}"),
        )
        .with_hint("Check ba status before retrying; the verified files are already published.")
    }
}

fn complete_outcome(other: Option<ba_farm::Device>, refusal: Option<serde_json::Value>) -> Outcome {
    if let Some(detail) = refusal {
        Outcome::HomeOnly(detail)
    } else {
        other.map_or(Outcome::Complete, Outcome::Mixed)
    }
}

/// The broker owns its own lease and connection deadlines. Bound only the
/// blocking exchange by these events; a local Blender call stays timed.
pub(super) fn broker_wait<T>(exchange: impl FnOnce() -> T) -> T {
    let Some(scope) = jobs::current_scope() else {
        return exchange();
    };
    scope.emit_stage(super::WAIT_STAGE);
    let result = exchange();
    scope.emit_stage(super::RESUME_STAGE);
    result
}

impl FarmClient for Client {
    fn skip_home(&self) -> bool {
        CloudPermit::current().is_some_and(|p| p.skip_home())
    }

    fn preflight_extensions(
        &self,
        required: &[ba_protocol::farm::ext::ExtRequirement],
        sources: &[ba_protocol::farm::ext::ExtSource],
        targets: &[ba_protocol::farm::ext::ExtCaps],
    ) -> Result<(), CommandError> {
        ba_farm::ext::preflight_targets(required, sources, targets).map_err(|err| {
            let hint = ba_protocol::farm::ext::format_missing_hint(&err.missing);
            let msg = err.to_string();
            CommandError::new(ErrorCode::InvalidState, msg.clone())
                .with_hint(hint)
                .with_details(serde_json::json!({
                    "reason": "missing_extension",
                    "detail": msg,
                }))
        })
    }

    fn roster(&self) -> Result<Roster, &'static str> {
        self.roster_for(None)
    }

    fn roster_for(&self, waiter: Option<[u8; 16]>) -> Result<Roster, &'static str> {
        if !matches!(
            super::names(&self.root).and_then(|n| n.lookup(&self.session)),
            Ok(Some(_))
        ) {
            return Err("session_not_granted");
        }
        let mut s = connect(&farm::session_path(&self.root)).map_err(|_| "broker_offline")?;
        write(
            &mut s,
            &Open::Workers {
                scope: super::names(&self.root)
                    .map_err(|_| "broker_unavailable")?
                    .scope(),
                session: self.session.clone(),
                waiter,
            },
        )
        .map_err(|_| "broker_offline")?;
        match read(&mut s) {
            Ok(Reply::Workers(workers)) => Ok(workers),
            _ => Err("broker_unavailable"),
        }
    }

    fn queue_worker(&self, worker_id: &str, waiter: [u8; 16]) -> Result<usize, &'static str> {
        let names = super::names(&self.root).map_err(|_| "broker_unavailable")?;
        if !matches!(names.lookup(&self.session), Ok(Some(_))) {
            return Err("session_not_granted");
        }
        let mut s = connect(&farm::session_path(&self.root)).map_err(|_| "broker_offline")?;
        write(
            &mut s,
            &Open::QueueWorker {
                scope: names.scope(),
                session: self.session.clone(),
                worker: worker_id.to_owned(),
                waiter,
            },
        )
        .map_err(|_| "broker_offline")?;
        match read(&mut s) {
            Ok(Reply::Queued(Some(pos))) => Ok(pos as usize),
            Ok(Reply::Queued(None)) => Err("unknown_offline_or_unauthorized"),
            _ => Err("broker_unavailable"),
        }
    }

    fn release_worker_waiter(&self, worker_id: &str, waiter: [u8; 16]) {
        let Ok(names) = super::names(&self.root) else {
            return;
        };
        let Ok(mut s) = connect(&farm::session_path(&self.root)) else {
            return;
        };
        if write(
            &mut s,
            &Open::ReleaseWaiter {
                scope: names.scope(),
                session: self.session.clone(),
                worker: worker_id.to_owned(),
                waiter,
            },
        )
        .is_ok()
        {
            let _ = read::<Reply>(&mut s);
        }
    }

    fn available(&self, session: &str) -> bool {
        self.ineligible(session, Product::Tile).is_none()
    }

    fn ineligible(&self, _: &str, product: Product) -> Option<&'static str> {
        // Private participants need not appear in either the LAN name
        // index or the last published snapshot. The live broker decides.
        if product == Product::Sequence && CloudPermit::current().is_some() {
            return None;
        }
        if !matches!(
            super::names(&self.root).and_then(|n| n.lookup(&self.session)),
            Ok(Some(_))
        ) {
            return Some("session_not_granted");
        }
        snapshot_ineligible(&self.root, product)
    }

    fn local_only(&self, _: &str, reason: &'static str) {
        if let Ok(mut s) = connect(&farm::session_path(&self.root)) {
            let _ = write(
                &mut s,
                &Open::LocalOnly {
                    reason: reason.into(),
                },
            );
        }
    }

    fn run(
        &self,
        spec: &RunSpec,
        scene: &[u8],
        lane: &mut dyn RenderLane,
    ) -> Result<Outcome, CommandError> {
        self.run_as_waiter(spec, scene, lane, None)
    }

    fn run_as_waiter(
        &self,
        spec: &RunSpec,
        scene: &[u8],
        lane: &mut dyn RenderLane,
        waiter: Option<[u8; 16]>,
    ) -> Result<Outcome, CommandError> {
        let direct = spec.worker.is_some();
        let mut spec = spec.clone();
        spec.session.clone_from(&self.session);
        // A synchronous GPU replica has a private progress scope but no
        // public job ID. Background invocations carry the actor's real ID.
        if spec.job.as_deref() == Some("render") {
            spec.job = None;
        }
        let requested_skip_home = CloudPermit::current().is_some_and(|p| p.skip_home());
        let (generation, permit) = match self.admission(&spec) {
            Ok(pair) => pair,
            Err(err) if requested_skip_home => {
                return Err(refused(cloud_only_refusal(
                    "session_not_granted",
                    &format!("cloud permit admission failed: {err}"),
                    Some("Check `ba status` and retry the cloud-only render."),
                )));
            }
            Err(_) if direct => {
                return Err(refused(serde_json::json!({"reason": "session_not_granted"})));
            }
            Err(_) => return Ok(Outcome::Local("session_not_granted")),
        };
        let skip_home =
            requested_skip_home || permit.as_ref().is_some_and(|p| p.operation.skip_home());
        let requested_device = spec.recipe.device;
        let actor = match Actor::current(spec.recipe.device) {
            Ok(actor) => Some(actor),
            Err(_) if skip_home => None,
            Err(_) if direct => {
                return Err(refused(serde_json::json!({"reason": "no_compatible_worker"})));
            }
            Err(_) => return Ok(Outcome::Local("no_compatible_worker")),
        };
        let is_forward = permit.as_ref().is_some_and(|p| p.operation.is_forward());
        let socket_path = if is_forward {
            farm::cloud_forward_path(&self.root)
        } else {
            farm::session_path(&self.root)
        };
        let mut socket = match connect(&socket_path) {
            Ok(s) => s,
            Err(err) if is_forward => {
                return Err(failed(format!(
                    "paired worker cloud-forward broker is unavailable: {err}"
                )));
            }
            Err(err) if skip_home => {
                return Err(refused(cloud_only_refusal(
                    "broker_offline",
                    &format!("Home farm broker is unavailable: {err}"),
                    Some("Start the Home farm broker and retry the cloud-only render."),
                )));
            }
            Err(_) if direct => {
                return Err(refused(serde_json::json!({"reason": "broker_offline"})));
            }
            Err(_) => return Ok(Outcome::Local("broker_offline")),
        };
        let total = spec.frames.len() as i32;
        let publication = spec.recipe.product == Product::Sequence;
        let open = Open::Start {
            scene_label: lane.scene_label(),
            actor,
            spec: Box::new(spec),
            generation,
            permit: permit.map(Box::new),
            waiter,
            bytes: scene.len() as u64,
        };
        write(&mut socket, &open).map_err(broker_failed)?;
        match broker_wait(|| read::<Reply>(&mut socket)).map_err(broker_failed)? {
            Reply::Upload => (),
            Reply::Refused(detail) => return Err(refused(detail)),
            Reply::Local if skip_home => {
                let (detail, hint) = if requested_device == ba_farm::Device::Cpu {
                    (
                        "no compatible cloud worker (scene requested CPU; if targeting a GPU cloud worker, pass --device GPU)".to_owned(),
                        Some("Pass --device GPU (or set scene.cycles.device = 'GPU'), or check `ba status`."),
                    )
                } else {
                    (
                        format!(
                            "no compatible cloud worker for requested {} device",
                            requested_device.backend()
                        ),
                        Some("Check `ba status` and ensure a compatible cloud worker is idle."),
                    )
                };
                return Err(refused(cloud_only_refusal(
                    "no_compatible_worker",
                    &detail,
                    hint,
                )));
            }
            Reply::Local if direct => {
                return Err(refused(serde_json::json!({"reason": "no_compatible_worker"})));
            }
            Reply::Local => return Ok(Outcome::Local("no_compatible_worker")),
            Reply::DiskFull {
                required,
                available,
            } => return Err(CommandError::new(
                ErrorCode::InvalidState,
                format!(
                    "Cannot stage farm scene on home: need {required} bytes, {available} available"
                ),
            )
            .with_details(
                serde_json::json!({"reason":"insufficient_disk","worker":"home",
                "required_bytes":required,"available_bytes":available}),
            )
            .with_hint("Free disk space in the farm state directory and retry.")),
            _ => return Err(failed("invalid upload response")),
        }
        socket
            .set_read_timeout(Some(IDLE_TIMEOUT))
            .map_err(failed)?;
        socket
            .set_write_timeout(Some(IDLE_TIMEOUT))
            .map_err(failed)?;
        let interrupt = socket.try_clone().map_err(failed)?;
        let cancel = jobs::cancel_check();
        let (guard, signal) = mpsc::channel::<()>();
        let pump = thread::spawn(move || {
            while let Err(mpsc::RecvTimeoutError::Timeout) =
                signal.recv_timeout(Duration::from_millis(20))
            {
                if cancel() {
                    transport::interrupt(&interrupt, Shutdown::Both);
                    jobs::render_cancel_if_ready();
                    break;
                }
            }
        });
        let mut rendered = false;
        let result = (|| {
            broker_wait(|| std::io::copy(&mut &scene[..], &mut socket)).map_err(broker_failed)?;
            let mut delivered = 0;
            loop {
                if jobs::is_cancelled() {
                    return Err(failed("cancelled"));
                }
                match broker_wait(|| read_reply_with_liveness(&mut socket, IDLE_TIMEOUT))
                    .map_err(broker_failed)?
                {
                    Reply::Local if skip_home => {
                        return Err(refused(cloud_only_refusal(
                            "worker_unavailable",
                            "no compatible cloud worker remained available to start the run",
                            Some("Check `ba status` and retry the cloud-only render."),
                        )));
                    }
                    Reply::Local if direct => {
                        return Err(refused(serde_json::json!({"reason": "worker_unavailable"})));
                    }
                    Reply::Local if delivered == 0 => {
                        return Ok(Outcome::Local("worker_unavailable"));
                    }
                    Reply::Refused(detail) => {
                        return Err(refused(detail));
                    }
                    Reply::Render { .. } if skip_home => {
                        return Err(refused(cloud_only_refusal(
                            "local_render_forbidden",
                            "broker requested a local Home render during a --cloud-only run",
                            None,
                        )));
                    }
                    Reply::Render { .. } if direct => {
                        return Err(refused(serde_json::json!({
                            "reason": "local_render_forbidden",
                            "detail": "broker requested a local Home render during a pinned --worker run",
                        })));
                    }
                    Reply::Render { attempt, unit } => {
                        let start = Instant::now();
                        let started_us = super::timestamp_us();
                        // Keep the broker's idle watchdog alive during long
                        // local renders; join before writing Pixels so frames
                        // never interleave on `socket`.
                        let mut beat_sock = socket.try_clone().map_err(failed)?;
                        let (stop_tx, stop_rx) = mpsc::channel::<()>();
                        let beat_thread = thread::spawn(move || {
                            while let Err(mpsc::RecvTimeoutError::Timeout) =
                                stop_rx.recv_timeout(HEARTBEAT)
                            {
                                if write(&mut beat_sock, &ClientMessage::Heartbeat { alive: true })
                                    .is_err()
                                {
                                    break;
                                }
                            }
                        });
                        let render_res = lane.render(unit);
                        drop(stop_tx);
                        let _ = beat_thread.join();
                        let data = render_res?;
                        let frame = Pixels {
                            started_us,
                            ended_us: super::timestamp_us(),
                            attempt,
                            unit,
                            bytes: data.len() as u64,
                            elapsed_ms: start.elapsed().as_millis() as u64,
                        };
                        write(&mut socket, &frame).map_err(failed)?;
                        broker_wait(|| socket.write_all(&data)).map_err(failed)?;
                    }
                    Reply::Verified {
                        unit,
                        bytes,
                        elapsed_ms,
                        done,
                    } if done == delivered + 1 && done <= total as u32 => {
                        let png =
                            broker_wait(|| body(&mut socket, bytes)).map_err(broker_failed)?;
                        lane.verified(unit, &png, elapsed_ms)?;
                        delivered = done;
                    }
                    Reply::Rendered(other, refusal) if publication && delivered == total as u32 => {
                        rendered = true;
                        return Ok(complete_outcome(other, refusal));
                    }
                    Reply::Complete(other, refusal)
                        if !publication && delivered == total as u32 =>
                    {
                        return Ok(complete_outcome(other, refusal));
                    }
                    _ => return Err(failed("invalid local receipt")),
                }
            }
        })();
        drop(guard);
        let _ = pump.join();
        if result.is_ok() && rendered {
            let callback: ba_commands::render_plan::PublicationCallback = Box::new(move |ok| {
                let accepted = ok && !jobs::is_cancelled();
                let sent = write(
                    &mut socket,
                    &ClientMessage::Published {
                        published: accepted,
                    },
                );
                if !accepted {
                    let _ = sent;
                    return Err(publication_failed("publication aborted"));
                }
                sent.map_err(publication_failed)?;
                match read_reply_with_liveness(&mut socket, IDLE_TIMEOUT)
                    .map_err(publication_failed)?
                {
                    Reply::Complete(_, refusal) => Ok(refusal),
                    _ => Err(publication_failed("invalid publication receipt")),
                }
            });
            ba_commands::render_plan::install_publication(callback)
                .map_err(|error| publication_failed(error.message))?;
        }
        result
    }

    fn run_remote_program(
        &self,
        _session: &str,
        worker: Option<&str>,
        spec: &ba_protocol::farm::remote_run::RemoteRunSpec,
        bundle_path: &Path,
    ) -> Result<ba_protocol::farm::remote_run::RemoteRunResult, CommandError> {
        let permit = CLOUD.take();
        super::ipc_bin::client_remote_run(&self.root, &self.session, permit, worker, spec, bundle_path)
    }

    fn run_pinned(
        &self,
        spec: &RunSpec,
        pin: &ba_protocol::farm::remote_run::RemoteScenePin,
        lane: &mut dyn RenderLane,
        waiter: Option<[u8; 16]>,
    ) -> Result<Outcome, CommandError> {
        let permit = if cloud_sequence(spec) {
            CLOUD.take()
        } else {
            None
        };
        super::ipc_bin::client_run_pinned(&self.root, &self.session, permit, spec, pin, lane, waiter)
    }

    fn pull_remote_scene(
        &self,
        _session: &str,
        pin: &ba_protocol::farm::remote_run::RemoteScenePin,
        dest_path: &Path,
    ) -> Result<(u64, [u8; 32]), CommandError> {
        let permit = CLOUD.take();
        super::ipc_bin::client_pull_scene(&self.root, &self.session, permit, pin, dest_path)
    }
}

fn snapshot_ineligible(root: &Path, product: Product) -> Option<&'static str> {
    let Some(snapshot) = farm::snapshot(root, true) else {
        return Some("broker_offline");
    };
    if snapshot["role"] != "home" {
        return Some("broker_unavailable");
    }
    if snapshot["stale"] != false {
        return Some("stale_broker");
    }
    let mut reason = "worker_offline";
    for worker in snapshot["workers"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|p| p["id"] != "home")
    {
        match worker["state"].as_str() {
            Some("idle") => return None,
            Some("warming") if product == Product::Sequence && worker["reason"].is_null() => {
                return None;
            }
            Some("offline") => (),
            _ if worker["reason"] == "no_sandbox" => reason = "no_sandbox",
            _ => reason = "worker_busy",
        }
    }
    Some(reason)
}

#[test]
fn cloud_only_admission_is_private_to_one_synchronous_sequence() {
    let root = tempfile::tempdir().unwrap();
    let client = Client {
        root: root.path().into(),
        session: "film".into(),
    };
    let mut spec = RunSpec {
        session: client.session.clone(),
        recipe: ba_protocol::farm::Recipe {
            product: Product::Sequence,
            device: ba_farm::Device::Cpu,
            width: 512,
            height: 512,
            percentage: 100,
            samples: 1,
        },
        worker: None,
        job: None,
        frames: vec![1, 2],
        calibration: Default::default(),
        chunk_size: 1,
        extensions: Default::default(),
    };
    let id = "0123456789abcdef".repeat(2);
    let _request = CloudPermit::enter(Some(CloudPermit::try_from(id.clone()).unwrap()));
    // No public roster or named LAN grant; a replica's local session is "render".
    assert_eq!(client.ineligible("render", Product::Sequence), None);
    assert!(!client.available("render"));
    assert!(matches!(client.roster(), Err("session_not_granted")));
    thread::spawn(|| assert!(CloudPermit::current().is_none()))
        .join()
        .unwrap();
    {
        let _nested = CloudPermit::enter(None);
        assert!(client.admission(&spec).is_err());
    }
    spec.worker = Some("pinned".into());
    assert!(client.admission(&spec).is_err());
    spec.worker = None;
    spec.job = Some("job".into());
    assert!(client.admission(&spec).is_err());
    spec.job = None;
    spec.recipe.product = Product::Tile;
    assert!(client.admission(&spec).is_err());
    spec.recipe.product = Product::Sequence;
    let (generation, permit) = client.admission(&spec).unwrap();
    assert!(generation.is_none());
    assert!(permit.unwrap().operation.id() == id);
    assert!(client.admission(&spec).is_err());
    assert_eq!(
        client.ineligible("film", Product::Sequence),
        Some("session_not_granted")
    );
}

#[test]
fn preflight_distinguishes_grant_broker_and_worker_state() {
    let root = tempfile::tempdir().unwrap();
    let client = Client {
        root: root.path().into(),
        session: "film".into(),
    };
    assert_eq!(
        client.ineligible("film", Product::Sequence),
        Some("session_not_granted")
    );
    assert_eq!(
        snapshot_ineligible(root.path(), Product::Sequence),
        Some("broker_offline")
    );
    for (state, expected) in [
        ("offline", Some("worker_offline")),
        ("rendering", Some("worker_busy")),
        ("staging", Some("worker_busy")),
        ("warming", None),
        ("idle", None),
    ] {
        farm::publish(
            root.path(),
            &serde_json::json!({"role":"home","workers":[
                {"id":"home","state":"idle"},{"id":"remote","state":state}
            ]}),
        )
        .unwrap();
        assert_eq!(
            snapshot_ineligible(root.path(), Product::Sequence),
            expected
        );
        assert_eq!(
            snapshot_ineligible(root.path(), Product::Tile),
            if state == "warming" {
                Some("worker_busy")
            } else {
                expected
            }
        );
    }
}

#[test]
fn remote_tail_has_no_pixels_read_deadline_but_still_observes_eof() {
    let (mut broker, actor) = transport::pair().unwrap();
    broker.set_read_timeout(Some(INITIAL)).unwrap();
    configure_delivery(&broker).unwrap();
    assert_eq!(broker.read_timeout().unwrap(), None);
    drop(actor);
    assert!(read::<Pixels>(&mut broker).is_err());
}

#[test]
fn old_or_different_actors_cannot_authorize_an_upload() {
    use ba_farm::{
        Device,
        broker::Cohort,
        trust::{Role, Trust},
    };
    let dir = tempfile::tempdir().unwrap();
    let device = Device::Cpu;
    let actor = Actor {
        abi: [1; 32],
        profile: [2; 32],
    };
    let home = Home::new(
        Trust::open(dir.path(), Role::Home).unwrap(),
        dir.path().into(),
        vec![Cohort {
            abi: actor.abi,
            profile: actor.profile,
            device,
        }],
    )
    .unwrap();
    assert!(compatible(&home, Some(actor), device));
    for stale in [
        None,
        Some(Actor {
            abi: [3; 32],
            ..actor
        }),
        Some(Actor {
            profile: [4; 32],
            ..actor
        }),
    ] {
        assert!(!compatible(&home, stale, device));
    }
}

#[test]
fn publication_control_frame_is_distinct_from_pixels() {
    let pixels = Pixels {
        started_us: 1,
        ended_us: 2,
        attempt: [3; 16],
        unit: Unit {
            ordinal: 0,
            frame: 1,
            recipe_index: 0,
        },
        bytes: 4,
        elapsed_ms: 5,
    };
    let bytes = serde_json::to_vec(&pixels).unwrap();
    assert!(matches!(
        serde_json::from_slice::<ClientMessage>(&bytes).unwrap(),
        ClientMessage::Pixels(_)
    ));
    let bytes = serde_json::to_vec(&ClientMessage::Published { published: true }).unwrap();
    assert!(matches!(
        serde_json::from_slice::<ClientMessage>(&bytes).unwrap(),
        ClientMessage::Published { published: true }
    ));
    let bytes = serde_json::to_vec(&ClientMessage::Heartbeat { alive: true }).unwrap();
    assert!(matches!(
        serde_json::from_slice::<ClientMessage>(&bytes).unwrap(),
        ClientMessage::Heartbeat { alive: true }
    ));
}

#[test]
fn heartbeat_keeps_active_ipc_wait_alive_past_idle_timeout_and_silent_peer_times_out() {
    let idle = Duration::from_millis(120);
    let (mut broker, mut actor) = transport::pair().unwrap();
    let writer = thread::spawn(move || {
        // Stream heartbeats for ~360 ms (3x the idle timeout window) before
        // completing — proves there is no fixed wall-clock kill.
        for step in 1..=9 {
            thread::sleep(Duration::from_millis(40));
            write(
                &mut broker,
                &Reply::Heartbeat {
                    uploaded_bytes: step * 1024,
                    peer_bytes: 0,
                    done: 0,
                },
            )
            .unwrap();
        }
        write(&mut broker, &Reply::Complete(None, None)).unwrap();
    });
    let started = Instant::now();
    let reply = read_reply_with_liveness(&mut actor, idle).unwrap();
    assert!(matches!(reply, Reply::Complete(None, None)));
    assert!(started.elapsed() >= idle * 2);
    writer.join().unwrap();

    // A genuinely hung silent broker (socket still open, zero frames) times out cleanly.
    let (_silent_broker, mut waiting_actor) = transport::pair().unwrap();
    let Err(err) = read_reply_with_liveness(&mut waiting_actor, idle) else {
        panic!("expected silent broker to time out");
    };
    let io_kind = err.downcast_ref::<std::io::Error>().map(|e| e.kind());
    assert!(
        matches!(
            io_kind,
            Some(std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut)
        ),
        "expected timeout error, got: {err:#}"
    );
}

#[test]
fn local_render_heartbeat_keeps_broker_wait_alive_past_idle_timeout() {
    let idle = Duration::from_millis(120);
    let poll = Duration::from_millis(20);
    let (tx, rx) = mpsc::sync_channel(1);
    let beat = Arc::new(std::sync::Mutex::new(Instant::now()));
    let beat_writer = beat.clone();
    let worker = thread::spawn(move || {
        for _ in 0..8 {
            thread::sleep(Duration::from_millis(35));
            *beat_writer.lock().unwrap() = Instant::now();
        }
        let p = Pixels {
            started_us: 1,
            ended_us: 2,
            attempt: [9; 16],
            unit: Unit {
                ordinal: 0,
                frame: 1,
                recipe_index: 0,
            },
            bytes: 3,
            elapsed_ms: 280,
        };
        tx.send((p, vec![1, 2, 3])).unwrap();
    });
    let (p, data) = wait_for_pixels(&rx, &beat, poll, idle, || true).unwrap();
    assert_eq!(p.attempt, [9; 16]);
    assert_eq!(data, [1, 2, 3]);
    worker.join().unwrap();

    // Silent actor (no heartbeats, channel still open) fails cleanly.
    let (_silent_tx, silent_rx) = mpsc::sync_channel::<(Pixels, Vec<u8>)>(1);
    let silent_beat = std::sync::Mutex::new(Instant::now());
    assert!(wait_for_pixels(&silent_rx, &silent_beat, poll, idle, || true).is_err());
}

#[test]
fn skip_home_and_direct_failures_emit_refused_reply_with_reason() {
    let explicit = serde_json::json!({"reason": "calibration_failed"});
    assert_eq!(
        refusal_reply(false, true, Some(explicit.clone())),
        Some(explicit.clone())
    );
    assert_eq!(
        refusal_reply(false, true, None),
        Some(serde_json::json!({"reason": "worker_unavailable"}))
    );
    assert_eq!(
        refusal_reply(true, false, None),
        Some(serde_json::json!({"reason": "worker_unavailable"}))
    );
    // Hybrid runs retain local fallback semantics and do not turn an earlier
    // lane-skip note into a terminal Reply::Refused.
    assert_eq!(
        refusal_reply(
            false,
            false,
            Some(serde_json::json!({"reason": "transfer_slower_than_local"}))
        ),
        None
    );

    let (mut broker, mut actor) = transport::pair().unwrap();
    let detail = refusal_reply(false, true, None).unwrap();
    write(&mut broker, &Reply::Refused(detail)).unwrap();
    drop(broker);
    let Reply::Refused(received) = read::<Reply>(&mut actor).unwrap() else {
        panic!("expected Reply::Refused instead of EOF or another reply");
    };
    let err = refused(received);
    assert!(
        err.message.contains("worker_unavailable"),
        "{}",
        err.message
    );
    assert_eq!(
        err.details,
        Some(serde_json::json!({"reason": "worker_unavailable"}))
    );
}

#[test]
fn cloud_only_client_never_returns_local_or_renders_on_home() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingLane {
        renders: AtomicUsize,
    }
    impl RenderLane for CountingLane {
        fn render(&mut self, _: Unit) -> Result<Vec<u8>, CommandError> {
            self.renders.fetch_add(1, Ordering::SeqCst);
            panic!("Home lane must never render during --cloud-only");
        }
        fn verified(&mut self, _: Unit, _: &[u8], _: u64) -> Result<(), CommandError> {
            Ok(())
        }
    }

    let make_spec = || RunSpec {
        session: "film".into(),
        recipe: ba_protocol::farm::Recipe {
            product: Product::Sequence,
            device: ba_farm::Device::Cpu,
            width: 256,
            height: 256,
            percentage: 100,
            samples: 1,
        },
        worker: None,
        job: None,
        frames: vec![1, 2],
        calibration: Default::default(),
        chunk_size: 1,
        extensions: Default::default(),
    };
    let permit_str = format!("cloud-only:{}", "abcdef0123456789".repeat(2));

    // 1. Offline broker -> Err(InvalidState, broker_offline), never Outcome::Local.
    let root = tempfile::tempdir().unwrap();
    farm::private_dir(root.path()).unwrap();
    let client = Client {
        root: root.path().into(),
        session: "film".into(),
    };
    let mut lane = CountingLane {
        renders: AtomicUsize::new(0),
    };
    {
        let _scope = CloudPermit::enter(Some(CloudPermit::try_from(permit_str.clone()).unwrap()));
        let err = client.run(&make_spec(), b"BLENDER", &mut lane).err().expect("cloud-only run must return Err");
        assert_eq!(err.code, ErrorCode::InvalidState);
        assert_eq!(err.details.as_ref().unwrap()["reason"], "broker_offline");
    }

    // 2. Pre-upload Reply::Local, post-upload Reply::Local, and Reply::Render
    //    must all fail closed with Err(InvalidState) and 0 local renders.
    let cases = [
        ("pre_local", "no_compatible_worker"),
        ("post_local", "worker_unavailable"),
        ("render", "local_render_forbidden"),
    ];
    let listener = Listener::bind(farm::session_path(root.path()), [7u8; 32]).unwrap();
    let server = thread::spawn(move || {
        for (mode, _) in cases {
            let mut s = listener.accept().unwrap();
            let Open::Start { bytes, .. } = read::<Open>(&mut s).unwrap() else {
                panic!("expected Open::Start");
            };
            match mode {
                "pre_local" => write(&mut s, &Reply::Local).unwrap(),
                "post_local" => {
                    write(&mut s, &Reply::Upload).unwrap();
                    let _ = body(&mut s, bytes).unwrap();
                    write(&mut s, &Reply::Local).unwrap();
                }
                "render" => {
                    write(&mut s, &Reply::Upload).unwrap();
                    let _ = body(&mut s, bytes).unwrap();
                    write(
                        &mut s,
                        &Reply::Render {
                            attempt: [1u8; 16],
                            unit: Unit {
                                ordinal: 0,
                                frame: 1,
                                recipe_index: 0,
                            },
                        },
                    )
                    .unwrap();
                }
                _ => unreachable!(),
            }
        }
    });
    for (_, expected_reason) in cases {
        let _scope = CloudPermit::enter(Some(CloudPermit::try_from(permit_str.clone()).unwrap()));
        let err = client.run(&make_spec(), b"BLENDER", &mut lane).err().expect("cloud-only run must return Err");
        assert_eq!(err.code, ErrorCode::InvalidState, "{err:?}");
        assert_eq!(
            err.details.as_ref().unwrap()["reason"],
            expected_reason,
            "{err:?}"
        );
    }
    server.join().unwrap();
    assert_eq!(lane.renders.load(Ordering::SeqCst), 0);

    // 3. Server-side session() with a cloud-only permit that cannot start emits
    //    Reply::Refused (never Reply::Local) with exact diagnostic.
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let trust = ba_farm::trust::Trust::open(&root.path().join("trust"), ba_farm::trust::Role::Home)
        .unwrap();
    let home = Home::new(
        trust,
        root.path().join("runs"),
        vec![ba_farm::broker::Cohort {
            abi: [1; 32],
            profile: [2; 32],
            device: ba_farm::Device::Cpu,
        }],
    )
    .unwrap();
    let (srv_sock, mut cli_sock) = transport::pair().unwrap();
    let scope = super::names(root.path()).unwrap().scope();
    let open = Open::Start {
        actor: None,
        scene_label: None,
        spec: Box::new(make_spec()),
        generation: None,
        permit: Some(Box::new(ScopedPermit {
            scope,
            operation: CloudPermit::try_from(permit_str).unwrap(),
        })),
        waiter: None,
        bytes: 7,
    };
    write(&mut cli_sock, &open).unwrap();
    session(srv_sock, root.path(), &home, rt.handle()).unwrap();
    let Reply::Refused(detail) = read::<Reply>(&mut cli_sock).unwrap() else {
        panic!("cloud-only session must return Reply::Refused, never Reply::Local");
    };
    assert_eq!(detail["reason"], "invalid_permit");
    let err = refused(detail);
    assert_eq!(err.code, ErrorCode::InvalidState);
}

#[test]
fn direct_worker_session_and_client_never_return_local_or_render_on_home() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingLane {
        renders: AtomicUsize,
    }
    impl RenderLane for CountingLane {
        fn render(&mut self, _: Unit) -> Result<Vec<u8>, CommandError> {
            self.renders.fetch_add(1, Ordering::SeqCst);
            panic!("Home lane must never render during pinned --worker run");
        }
        fn verified(&mut self, _: Unit, _: &[u8], _: u64) -> Result<(), CommandError> {
            Ok(())
        }
    }

    let worker_id = "ab".repeat(32);
    let make_spec = || RunSpec {
        session: "film".into(),
        recipe: ba_protocol::farm::Recipe {
            product: Product::Sequence,
            device: ba_farm::Device::Cpu,
            width: 256,
            height: 256,
            percentage: 100,
            samples: 1,
        },
        worker: Some(worker_id.clone()),
        job: None,
        frames: vec![1, 2],
        calibration: Default::default(),
        chunk_size: 1,
        extensions: Default::default(),
    };

    // 1. Ungranted session -> Err(session_not_granted), never Outcome::Local.
    let root = tempfile::tempdir().unwrap();
    farm::private_dir(root.path()).unwrap();
    let client = Client {
        root: root.path().into(),
        session: "film".into(),
    };
    let mut lane = CountingLane {
        renders: AtomicUsize::new(0),
    };
    let err = client
        .run(&make_spec(), b"BLENDER", &mut lane)
        .err()
        .expect("ungranted pinned --worker run must return Err");
    assert_eq!(err.details.as_ref().unwrap()["reason"], "session_not_granted");

    assert_eq!(lane.renders.load(Ordering::SeqCst), 0);

    // 2. Server-side session() with a pinned worker and no compatible/ready peer
    //    emits Reply::Refused (never Reply::Local), tested in an isolated child
    //    process so BAKU_STATE_DIR and XDG_CONFIG_HOME never touch host state.
    let state_dir = root.path().join("state");
    let cfg_dir = root.path().join("cfg");
    std::fs::create_dir_all(&state_dir).unwrap();
    std::fs::create_dir_all(&cfg_dir).unwrap();
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--ignored",
            "--exact",
            "farm::ipc::direct_worker_session_refuses_instead_of_local_sentinel",
            "--test-threads=1",
        ])
        .env(ba_protocol::platform::ENV_STATE_DIR, &state_dir)
        .env("XDG_CONFIG_HOME", &cfg_dir)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "sentinel failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
#[ignore = "sentinel: only run by direct_worker_session_and_client_never_return_local_or_render_on_home"]
fn direct_worker_session_refuses_instead_of_local_sentinel() {
    let root = tempfile::tempdir().unwrap();
    farm::private_dir(root.path()).unwrap();
    let doc = farm::grant(root.path(), "film").unwrap();
    let names = super::names(root.path()).unwrap();
    let worker_trust =
        ba_farm::trust::Trust::open(&root.path().join("worker"), ba_farm::trust::Role::Worker)
            .unwrap();
    let worker_id = worker_trust.id();
    let mut trust =
        ba_farm::trust::Trust::open(&root.path().join("trust"), ba_farm::trust::Role::Home)
            .unwrap()
            .with_names(names.clone())
            .unwrap();
    let addr =
        ba_farm::iroh::EndpointAddr::new(trust.id()).with_ip_addr(([127, 0, 0, 1], 9001).into());
    trust.host_named(worker_id, "film", doc, addr).unwrap();
    let generation = names.lookup("film").unwrap().expect("named grant");

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let home = Home::new(
        trust,
        root.path().join("runs"),
        vec![ba_farm::broker::Cohort {
            abi: [1; 32],
            profile: [2; 32],
            device: ba_farm::Device::Cpu,
        }],
    )
    .unwrap();
    let make_spec = || RunSpec {
        session: "film".into(),
        recipe: ba_protocol::farm::Recipe {
            product: Product::Sequence,
            device: ba_farm::Device::Cpu,
            width: 256,
            height: 256,
            percentage: 100,
            samples: 1,
        },
        worker: Some(worker_id.to_string()),
        job: None,
        frames: vec![1, 2],
        calibration: Default::default(),
        chunk_size: 1,
        extensions: Default::default(),
    };
    for actor in [
        None,
        Some(Actor {
            abi: [1; 32],
            profile: [2; 32],
        }),
    ] {
        let (srv_sock, mut cli_sock) = transport::pair().unwrap();
        let open = Open::Start {
            actor,
            scene_label: None,
            spec: Box::new(make_spec()),
            generation: Some(generation),
            permit: None,
            waiter: None,
            bytes: 7,
        };
        write(&mut cli_sock, &open).unwrap();
        session(srv_sock, root.path(), &home, rt.handle()).unwrap();
        let Reply::Refused(detail) = read::<Reply>(&mut cli_sock).unwrap() else {
            panic!("pinned --worker session must return Reply::Refused, never Reply::Local");
        };
        assert_eq!(detail["reason"], "no_compatible_worker");
    }
}

#[test]
fn broker_failed_tags_socket_disconnects_as_broker_offline() {
    use std::io::{Error, ErrorKind};
    for kind in [
        ErrorKind::BrokenPipe,
        ErrorKind::ConnectionReset,
        ErrorKind::UnexpectedEof,
        ErrorKind::ConnectionAborted,
        ErrorKind::ConnectionRefused,
        ErrorKind::NotFound,
    ] {
        let err = broker_failed(Error::new(kind, "socket dropped"));
        assert_eq!(
            err.details.as_ref().and_then(|d| d["reason"].as_str()),
            Some("broker_offline"),
            "kind={kind:?}"
        );
    }
    let closed = broker_failed(anyhow::anyhow!("broker closed"));
    assert_eq!(
        closed.details.as_ref().and_then(|d| d["reason"].as_str()),
        Some("broker_offline")
    );
    let invalid = broker_failed(Error::new(ErrorKind::InvalidData, "bad frame"));
    assert!(invalid.details.is_none(), "got {invalid:?}");
}

#[test]
fn cloud_forward_events_keep_ipc_client_alive_past_idle_timeout() {
    use ba_farm::cloud_broker::{
        AcceptedInfo, ClientEvent, ProgressInfo, ProgressPhase, VerifiedFrameMeta,
    };
    let idle = Duration::from_millis(120);
    let step = Duration::from_millis(35);
    let (mut broker, mut actor) = transport::pair().unwrap();
    let payload = b"verified-frame-bytes".to_vec();
    let expected_payload = payload.clone();
    let unit = Unit {
        ordinal: 0,
        frame: 1,
        recipe_index: 0,
    };

    let writer = thread::spawn(move || {
        let mut diagnostics = Vec::new();
        let mut delivered = 0u32;
        let phases = [
            (ProgressPhase::Uploading, 64 * 1024, 0),
            (ProgressPhase::Uploading, 128 * 1024, 0),
            (ProgressPhase::Provisioning, 0, 0),
            (ProgressPhase::Provisioning, 0, 0),
            (ProgressPhase::Staging, 0, 0),
        ];
        for (phase, uploaded_bytes, done) in phases {
            thread::sleep(step);
            forward_client_event(
                &mut broker,
                ClientEvent::Progress(ProgressInfo {
                    phase,
                    uploaded_bytes,
                    peer_bytes: 0,
                    done,
                    total: 1,
                }),
                &mut diagnostics,
                &mut delivered,
            )
            .unwrap();
        }
        thread::sleep(step);
        forward_client_event(
            &mut broker,
            ClientEvent::Accepted(AcceptedInfo {
                job_id: [7; 16],
                image: "ghcr.io/anomalyco/baku-worker:test".into(),
                pods: 1,
                reused_pods: 0,
            }),
            &mut diagnostics,
            &mut delivered,
        )
        .unwrap();
        for i in 1..=5 {
            thread::sleep(step);
            forward_client_event(
                &mut broker,
                ClientEvent::Progress(ProgressInfo {
                    phase: ProgressPhase::Running,
                    uploaded_bytes: i * 100_000_000,
                    peer_bytes: i * 1_000_000,
                    done: 0,
                    total: 1,
                }),
                &mut diagnostics,
                &mut delivered,
            )
            .unwrap();
        }
        forward_client_event(
            &mut broker,
            ClientEvent::Diagnostic("placed in US-TX".into()),
            &mut diagnostics,
            &mut delivered,
        )
        .unwrap();
        forward_client_event(
            &mut broker,
            ClientEvent::VerifiedFrame {
                meta: VerifiedFrameMeta {
                    unit,
                    elapsed_ms: 420,
                    done: 1,
                    total: 1,
                    len: payload.len() as u64,
                    sha256: ba_farm::sha256(&payload),
                },
                data: payload,
            },
            &mut diagnostics,
            &mut delivered,
        )
        .unwrap();
        for _ in 0..4 {
            thread::sleep(step);
            forward_client_event(
                &mut broker,
                ClientEvent::Progress(ProgressInfo {
                    phase: ProgressPhase::Finishing,
                    uploaded_bytes: 500_000_000,
                    peer_bytes: 5_000_000,
                    done: 1,
                    total: 1,
                }),
                &mut diagnostics,
                &mut delivered,
            )
            .unwrap();
        }
        write(&mut broker, &Reply::Rendered(None, None)).unwrap();
        write(&mut broker, &Reply::Complete(None, None)).unwrap();
        assert_eq!(delivered, 1);
        assert_eq!(diagnostics, vec!["placed in US-TX".to_owned()]);
    });

    let started = Instant::now();
    match read_reply_with_liveness(&mut actor, idle).expect("must not hit EAGAIN during upload/boot/render") {
        Reply::Verified {
            unit: got_unit,
            bytes,
            elapsed_ms,
            done,
        } => {
            assert_eq!(got_unit, unit);
            assert_eq!(elapsed_ms, 420);
            assert_eq!(done, 1);
            let got = body(&mut actor, bytes).unwrap();
            assert_eq!(got, expected_payload);
        }
        _ => panic!("expected Reply::Verified"),
    }
    assert!(
        started.elapsed() >= idle * 3,
        "test must span multiple idle_timeout windows, elapsed={:?}",
        started.elapsed()
    );
    assert!(matches!(
        read_reply_with_liveness(&mut actor, idle).expect("must not hit EAGAIN during lease finish"),
        Reply::Rendered(None, None)
    ));
    assert!(matches!(
        read_reply_with_liveness(&mut actor, idle).unwrap(),
        Reply::Complete(None, None)
    ));
    writer.join().unwrap();
}
