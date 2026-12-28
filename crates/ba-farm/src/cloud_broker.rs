//! Authenticated paired LAN-peer cloud-broker forwarding over Home's existing
//! `iroh` QUIC trust channel (`baku/cloud-broker/1`, `BCB1` packed LE binary).
//!
//! Home holds all cloud provider configs, `BAKU_*_API_KEY` credentials, and the
//! single authoritative cloud ledger. Paired LAN peers hold zero cloud secrets
//! and zero duplicated provider configs.

pub use ba_protocol::farm::cloud_broker::*;

use crate::{
    CancellationToken, Id, Product,
    broker::{Event, Home, PullSceneEvent, RemoteRunEvent},
    endpoint::Network,
    sha256,
    transfer::MAX_SCENE,
};
use ba_protocol::farm::remote_run::{
    RemoteRunResult, RemoteScenePin, read_input_bundle_spec,
};
use anyhow::Result;
use ba_protocol::farm::{Calibration, RunSpec, ext::ExtSource};
use iroh::{
    Endpoint, EndpointAddr, EndpointId,
    endpoint::{
        Connection, ConnectionError, ReadError, ReadExactError, RecvStream, SendStream, WriteError,
    },
    protocol::{AcceptError, ProtocolHandler, RouterBuilder},
};
use sha2::{Digest, Sha256};
use std::{
    future::Future,
    io::{Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    pin::Pin,
    sync::Arc,
    time::Duration,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

const CONNECT_TIMEOUT: Duration = Duration::from_secs(15);
const OPEN_TIMEOUT: Duration = Duration::from_secs(15);
const REVOCATION_POLL: Duration = Duration::from_millis(200);
const IO_CHUNK: usize = 64 * 1024;

/// Guard representing an active cloud-pod lease reserved on Home's unified ledger.
pub trait LeaseGuard: Send + Sync {
    /// Release or keep-warm the leased pods. When `committed` is `false`
    /// (error, cancel, disconnect, or revocation), newly created pods MUST be
    /// retired and their ledger entries settled.
    fn finish(self: Box<Self>, committed: bool) -> BoxFuture<'static, Result<()>>;
}

/// Result of acquiring or reusing cloud pods on Home's unified ledger.
pub struct AcquiredLease {
    /// Home-owned session name bound to the cloud invitations.
    pub session: String,
    /// Document generation on Home authorizing `invite_ids`.
    pub document: Id,
    /// Public 32-hex invitation IDs of the ready cloud workers.
    pub invite_ids: Vec<String>,
    /// Effective worker image used for the run.
    pub image: String,
    /// Number of already-warm pods reused from Home's pool.
    pub reused_pods: u32,
    /// Full, unredacted provisioning diagnostics (if any).
    pub diagnostics: Vec<String>,
    /// Cleanup handle invoked on every exit path.
    pub guard: Box<dyn LeaseGuard>,
}

/// Home-local backend bridging `baku/cloud-broker/1` to Home's provider
/// registry, local credentials, and single authoritative cloud ledger.
pub trait CloudBrokerBackend: Send + Sync + 'static {
    /// Return strictly non-secret summaries of all locally configured providers.
    fn catalog(&self)
    -> BoxFuture<'static, std::result::Result<Vec<ProviderSummary>, BrokerError>>;

    /// Fast pre-upload validation (provider, preset, credential readiness, and
    /// ledger headroom). Must NOT allocate pods.
    fn preflight(
        &self,
        peer: EndpointId,
        selection: CloudSelection,
    ) -> BoxFuture<'static, std::result::Result<ProviderSummary, BrokerError>>;

    /// Acquire or reuse cloud pods on Home's unified ledger for `peer`.
    /// Must honour `cancel` and avoid leaking pods if cancelled mid-boot.
    fn acquire(
        &self,
        peer: EndpointId,
        selection: CloudSelection,
        cancel: CancellationToken,
    ) -> BoxFuture<'static, std::result::Result<AcquiredLease, BrokerError>>;
}

/// `iroh` protocol handler serving `baku/cloud-broker/1` on Home.
#[derive(Clone)]
pub struct CloudBrokerService {
    home: Home,
    backend: Arc<dyn CloudBrokerBackend>,
    stage_dir: PathBuf,
    heartbeat: Duration,
}

impl std::fmt::Debug for CloudBrokerService {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CloudBroker")
    }
}

impl CloudBrokerService {
    pub fn new(home: Home, backend: Arc<dyn CloudBrokerBackend>, stage_dir: PathBuf) -> Self {
        Self {
            home,
            backend,
            stage_dir,
            heartbeat: crate::link::BEAT,
        }
    }

    /// Override the `BCB1` `Progress` heartbeat cadence (defaults to [`crate::link::BEAT`]).
    pub fn with_heartbeat(mut self, interval: Duration) -> Self {
        // `tokio::time::interval_at` requires a non-zero period.
        self.heartbeat = interval.max(Duration::from_millis(1));
        self
    }

    pub fn register(self, router: RouterBuilder) -> RouterBuilder {
        router.accept(ALPN, self)
    }
}

fn heartbeat_interval(period: Duration) -> tokio::time::Interval {
    let mut tick = tokio::time::interval_at(tokio::time::Instant::now() + period, period);
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    tick
}

fn close_for_auth(conn: &Connection, err: &BrokerError) {
    let code = match err.kind {
        BrokerErrorKind::Revoked => CLOSE_REVOKED,
        BrokerErrorKind::Unauthorized => CLOSE_UNPAIRED,
        _ => CLOSE_UNAVAILABLE,
    };
    conn.close(code.into(), err.message.as_bytes());
}

fn map_conn_error(err: &ConnectionError) -> BrokerError {
    if let ConnectionError::ApplicationClosed(closed) = err {
        let reason = String::from_utf8_lossy(&closed.reason).into_owned();
        let code = closed.error_code.into_inner();
        if code == u64::from(CLOSE_REVOKED) {
            return BrokerError::new(
                BrokerErrorKind::Revoked,
                if reason.is_empty() {
                    "peer pairing was revoked on Home".to_owned()
                } else {
                    reason
                },
            );
        }
        if code == u64::from(CLOSE_UNPAIRED) {
            return BrokerError::new(
                BrokerErrorKind::Unauthorized,
                if reason.is_empty() {
                    "peer is not paired with Home".to_owned()
                } else {
                    reason
                },
            );
        }
        if code == u64::from(CLOSE_UNAVAILABLE) {
            return BrokerError::new(
                BrokerErrorKind::Unavailable,
                if reason.is_empty() {
                    "Home cloud broker is unavailable".to_owned()
                } else {
                    reason
                },
            );
        }
    }
    BrokerError::new(
        BrokerErrorKind::Unavailable,
        format!("Home cloud-broker connection closed: {err}"),
    )
}

fn map_read_exact_error(err: ReadExactError) -> BrokerError {
    match err {
        ReadExactError::ReadError(ReadError::ConnectionLost(c)) => map_conn_error(&c),
        ReadExactError::FinishedEarly(_) => BrokerError::new(
            BrokerErrorKind::Unavailable,
            "Home cloud-broker stream closed unexpectedly",
        ),
        other => BrokerError::new(
            BrokerErrorKind::Unavailable,
            format!("Home cloud-broker read failed: {other}"),
        ),
    }
}

fn map_write_error(err: WriteError) -> BrokerError {
    match err {
        WriteError::ConnectionLost(c) => map_conn_error(&c),
        other => BrokerError::new(
            BrokerErrorKind::Unavailable,
            format!("Home cloud-broker write failed: {other}"),
        ),
    }
}

async fn write_frame(send: &mut SendStream, bytes: &[u8]) -> std::result::Result<(), BrokerError> {
    send.write_all(bytes).await.map_err(map_write_error)
}

async fn read_raw_frame(recv: &mut RecvStream) -> std::result::Result<(u8, Vec<u8>), BrokerError> {
    let mut hdr = [0u8; HEADER_LEN];
    recv.read_exact(&mut hdr)
        .await
        .map_err(map_read_exact_error)?;
    let (tag, len) =
        decode_header(&hdr).map_err(|e| BrokerError::new(BrokerErrorKind::InvalidRequest, e))?;
    let n = usize::try_from(len)
        .map_err(|_| BrokerError::new(BrokerErrorKind::InvalidRequest, "BCB1 frame overflow"))?;
    let mut body = vec![0u8; n];
    if n > 0 {
        recv.read_exact(&mut body)
            .await
            .map_err(map_read_exact_error)?;
    }
    Ok((tag, body))
}

async fn send_response(
    send: &mut SendStream,
    frame: &ResponseFrame,
) -> std::result::Result<(), BrokerError> {
    let bytes = frame
        .encode()
        .map_err(|e| BrokerError::new(BrokerErrorKind::InvalidRequest, e))?;
    write_frame(send, &bytes).await
}

async fn send_request(
    send: &mut SendStream,
    frame: &RequestFrame,
) -> std::result::Result<(), BrokerError> {
    let bytes = frame
        .encode()
        .map_err(|e| BrokerError::new(BrokerErrorKind::InvalidRequest, e))?;
    write_frame(send, &bytes).await
}

impl ProtocolHandler for CloudBrokerService {
    async fn accept(&self, conn: Connection) -> std::result::Result<(), AcceptError> {
        let peer = conn.remote_id();
        if let Err(err) = self.home.lan_peer_auth(peer) {
            close_for_auth(&conn, &err);
            return Ok(());
        }
        let Ok(Ok((mut send, mut recv))) =
            tokio::time::timeout(OPEN_TIMEOUT, conn.accept_bi()).await
        else {
            conn.close(CLOSE_OK.into(), b"end");
            return Ok(());
        };
        let req = match read_raw_frame(&mut recv).await.and_then(|(tag, body)| {
            RequestFrame::decode_body(tag, &body)
                .map_err(|e| BrokerError::new(BrokerErrorKind::InvalidRequest, e))
        }) {
            Ok(req) => req,
            Err(err) => {
                let _ = send_response(&mut send, &ResponseFrame::Error(err)).await;
                let _ = send.finish();
                let _ = tokio::time::timeout(Duration::from_secs(5), send.stopped()).await;
                return Ok(());
            }
        };
        if let Err(err) = self.home.lan_peer_auth(peer) {
            let _ = send_response(&mut send, &ResponseFrame::Error(err.clone())).await;
            let _ = send.finish();
            close_for_auth(&conn, &err);
            return Ok(());
        }
        match req {
            RequestFrame::ListProviders => {
                let resp = match self.backend.catalog().await {
                    Ok(providers) => ResponseFrame::Catalog(ProviderCatalog {
                        home_id: *self.home.id().as_bytes(),
                        providers,
                    }),
                    Err(err) => ResponseFrame::Error(err),
                };
                let _ = send_response(&mut send, &resp).await;
                let _ = send.finish();
                let _ = send.stopped().await;
            }
            RequestFrame::SubmitJob(header) => {
                if let Err(err) = self
                    .handle_submit(&conn, peer, *header, &mut send, recv)
                    .await
                {
                    let _ = send_response(&mut send, &ResponseFrame::Error(err)).await;
                }
                let _ = send.finish();
                let _ = tokio::time::timeout(Duration::from_secs(5), send.stopped()).await;
            }
            RequestFrame::SubmitRemoteRun(header) => {
                if let Err(err) = self
                    .handle_submit_remote_run(&conn, peer, *header, &mut send, recv)
                    .await
                {
                    let _ = send_response(&mut send, &ResponseFrame::Error(err)).await;
                }
                let _ = send.finish();
                let _ = tokio::time::timeout(Duration::from_secs(5), send.stopped()).await;
            }
            RequestFrame::SubmitRemoteJob(header) => {
                if let Err(err) = self
                    .handle_submit_remote_job(&conn, peer, *header, &mut send, recv)
                    .await
                {
                    let _ = send_response(&mut send, &ResponseFrame::Error(err)).await;
                }
                let _ = send.finish();
                let _ = tokio::time::timeout(Duration::from_secs(5), send.stopped()).await;
            }
            RequestFrame::PullScene(header) => {
                if let Err(err) = self
                    .handle_pull_scene_broker(&conn, peer, *header, &mut send, recv)
                    .await
                {
                    let _ = send_response(&mut send, &ResponseFrame::Error(err)).await;
                }
                let _ = send.finish();
                let _ = tokio::time::timeout(Duration::from_secs(5), send.stopped()).await;
            }
            RequestFrame::Cancel => {
                let _ = send.finish();
            }
        }
        Ok(())
    }
}

fn validate_submit(header: &SubmitHeader) -> std::result::Result<(), BrokerError> {
    let bad = |msg: &str| BrokerError::new(BrokerErrorKind::InvalidRequest, msg);
    if header.selection.provider.is_empty() || header.selection.preset.is_empty() {
        return Err(bad("provider and preset are required"));
    }
    if header.selection.count == 0 || header.selection.count > ba_protocol::farm::MAX_PEERS as u32 {
        return Err(BrokerError::new(
            BrokerErrorKind::InvalidRequest,
            format!(
                "expected 1 to {} cloud machines, got {}",
                ba_protocol::farm::MAX_PEERS,
                header.selection.count
            ),
        ));
    }
    if header.spec.recipe.product != Product::Sequence {
        return Err(bad("forwarded cloud renders require render.sequence"));
    }
    if header.spec.worker.is_some() {
        return Err(bad("forwarded cloud renders cannot pin --worker"));
    }
    if header.spec.recipe.dimensions().is_none() {
        return Err(bad("invalid render recipe dimensions or samples"));
    }
    if header.spec.frames.is_empty() {
        return Err(bad("render job must include at least one frame"));
    }
    if header.spec.calibration == Calibration::Strict && header.selection.count < 2 {
        return Err(bad(
            "strict calibration on a forwarded cloud render requires at least 2 cloud workers for cross-checking",
        ));
    }
    if header.scene_len == 0 || header.scene_len > MAX_SCENE as u64 {
        return Err(BrokerError::new(
            BrokerErrorKind::InvalidRequest,
            format!("invalid scene payload length {}", header.scene_len),
        ));
    }
    Ok(())
}

async fn recv_to_file_hashed(
    recv: &mut RecvStream,
    file: &mut std::fs::File,
    mut remaining: u64,
) -> std::result::Result<[u8; 32], BrokerError> {
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; IO_CHUNK];
    while remaining > 0 {
        let want = usize::try_from(remaining.min(buf.len() as u64)).unwrap_or(buf.len());
        recv.read_exact(&mut buf[..want])
            .await
            .map_err(map_read_exact_error)?;
        hasher.update(&buf[..want]);
        file.write_all(&buf[..want]).map_err(|e| {
            BrokerError::new(
                BrokerErrorKind::Unavailable,
                format!("failed to stage forwarded scene on Home: {e}"),
            )
        })?;
        remaining -= want as u64;
    }
    file.flush().map_err(|e| {
        BrokerError::new(
            BrokerErrorKind::Unavailable,
            format!("failed to flush staged scene on Home: {e}"),
        )
    })?;
    file.seek(SeekFrom::Start(0)).map_err(|e| {
        BrokerError::new(
            BrokerErrorKind::Unavailable,
            format!("failed to rewind staged scene on Home: {e}"),
        )
    })?;
    Ok(hasher.finalize().into())
}

async fn recv_bytes_hashed(
    recv: &mut RecvStream,
    len: u64,
) -> std::result::Result<(Vec<u8>, [u8; 32]), BrokerError> {
    let n = usize::try_from(len)
        .map_err(|_| BrokerError::new(BrokerErrorKind::InvalidRequest, "payload size overflow"))?;
    let mut out = vec![0u8; n];
    if n > 0 {
        recv.read_exact(&mut out)
            .await
            .map_err(map_read_exact_error)?;
    }
    let digest = sha256(&out);
    Ok((out, digest))
}

fn validate_remote_selection(selection: &CloudSelection) -> std::result::Result<(), BrokerError> {
    let bad = |msg: &str| BrokerError::new(BrokerErrorKind::InvalidRequest, msg);
    if selection.provider.is_empty() || selection.preset.is_empty() {
        return Err(bad("provider and preset are required"));
    }
    if selection.count == 0 || selection.count > ba_protocol::farm::MAX_PEERS as u32 {
        return Err(BrokerError::new(
            BrokerErrorKind::InvalidRequest,
            format!(
                "expected 1 to {} cloud machines, got {}",
                ba_protocol::farm::MAX_PEERS,
                selection.count
            ),
        ));
    }
    Ok(())
}

fn map_start_error(context: &str, err: anyhow::Error) -> BrokerError {
    if let Some(missing) = err.downcast_ref::<crate::ext::MissingExtensionsError>() {
        let hint = ba_protocol::farm::ext::format_missing_hint(&missing.missing);
        return BrokerError::new(
            BrokerErrorKind::MissingExtension,
            format!("{missing}\n{hint}"),
        );
    }
    BrokerError::new(
        BrokerErrorKind::RenderFailed,
        format!("Home failed to start {context}: {err:#}"),
    )
}

fn spawn_cancel_watcher(
    conn: &Connection,
    home: &Home,
    peer: EndpointId,
    mut recv: RecvStream,
    cancel: CancellationToken,
) -> (
    tokio::task::JoinHandle<()>,
    Arc<std::sync::Mutex<Option<BrokerError>>>,
) {
    let revoked_err: Arc<std::sync::Mutex<Option<BrokerError>>> = Arc::default();
    let watcher = {
        let cancel = cancel.clone();
        let conn = conn.clone();
        let home = home.clone();
        let revoked_err = revoked_err.clone();
        tokio::spawn(async move {
            let mut tick = tokio::time::interval(REVOCATION_POLL);
            loop {
                tokio::select! {
                    _ = cancel.cancelled() => break,
                    _ = conn.closed() => {
                        cancel.cancel();
                        break;
                    }
                    frame = read_raw_frame(&mut recv) => {
                        let _ = frame;
                        cancel.cancel();
                        break;
                    }
                    _ = tick.tick() => {
                        if let Err(err) = home.lan_peer_auth(peer) {
                            *revoked_err.lock().unwrap() = Some(err);
                            cancel.cancel();
                            break;
                        }
                    }
                }
            }
        })
    };
    (watcher, revoked_err)
}

impl CloudBrokerService {
    async fn acquire_lease_heartbeat(
        &self,
        peer: EndpointId,
        selection: CloudSelection,
        send: &mut SendStream,
        cancel: &CancellationToken,
        total: u32,
    ) -> std::result::Result<AcquiredLease, BrokerError> {
        let mut acquire_fut = std::pin::pin!(self.backend.acquire(
            peer,
            selection,
            cancel.clone(),
        ));
        let mut tick = heartbeat_interval(self.heartbeat);
        let mut send_err = None;
        let res = loop {
            tokio::select! {
                biased;
                res = &mut acquire_fut => break res,
                _ = tick.tick() => {
                    let beat = ResponseFrame::Progress(ProgressInfo {
                        phase: ProgressPhase::Provisioning,
                        uploaded_bytes: 0,
                        peer_bytes: 0,
                        done: 0,
                        total,
                    });
                    if let Err(err) = send_response(send, &beat).await {
                        cancel.cancel();
                        send_err = Some(err);
                        break acquire_fut.await;
                    }
                }
            }
        };
        if let Some(err) = send_err {
            if let Ok(lease) = res {
                let _ = lease.guard.finish(false).await;
            }
            return Err(err);
        }
        res
    }

    async fn finish_lease_guard(
        &self,
        guard: Box<dyn LeaseGuard>,
        committed: bool,
        send: &mut SendStream,
        last_progress: (u64, u64, u32),
        total: u32,
    ) -> std::result::Result<(), BrokerError> {
        let mut finish_fut = std::pin::pin!(guard.finish(committed));
        let mut tick = heartbeat_interval(self.heartbeat);
        let mut stream_open = true;
        let cleanup_res = loop {
            tokio::select! {
                biased;
                res = &mut finish_fut => break res,
                _ = tick.tick(), if stream_open => {
                    let beat = ResponseFrame::Progress(ProgressInfo {
                        phase: ProgressPhase::Finishing,
                        uploaded_bytes: last_progress.0,
                        peer_bytes: last_progress.1,
                        done: last_progress.2,
                        total,
                    });
                    if send_response(send, &beat).await.is_err() {
                        stream_open = false;
                    }
                }
            }
        };
        if let Err(cleanup_err) = cleanup_res {
            eprintln!("ba-farm: cloud-broker lease cleanup failed: {cleanup_err:#}");
            if committed {
                return Err(BrokerError::new(
                    BrokerErrorKind::Unavailable,
                    format!("cloud lease cleanup failed on Home: {cleanup_err:#}"),
                ));
            }
        }
        Ok(())
    }

    async fn handle_submit(
        &self,
        conn: &Connection,
        peer: EndpointId,
        header: SubmitHeader,
        send: &mut SendStream,
        mut recv: RecvStream,
    ) -> std::result::Result<(), BrokerError> {
        validate_submit(&header)?;

        let mut total_bytes = header.scene_len;
        for ext in &header.ext_bundles {
            total_bytes = total_bytes.checked_add(ext.len).ok_or_else(|| {
                BrokerError::new(BrokerErrorKind::InvalidRequest, "bundle length overflow")
            })?;
        }
        let available = self.home.available_bytes().map_err(|e| {
            BrokerError::new(
                BrokerErrorKind::Unavailable,
                format!("cannot inspect Home disk space: {e}"),
            )
        })?;
        if total_bytes > available {
            return Err(BrokerError::new(
                BrokerErrorKind::DiskFull,
                format!(
                    "insufficient disk space on Home to stage forwarded render: need {total_bytes} bytes, {available} available"
                ),
            ));
        }

        // Preflight provider, preset, credential readiness, and unified ledger
        // headroom BEFORE the peer uploads the scene over the LAN.
        let _summary = self
            .backend
            .preflight(peer, header.selection.clone())
            .await?;

        std::fs::create_dir_all(&self.stage_dir).map_err(|e| {
            BrokerError::new(
                BrokerErrorKind::Unavailable,
                format!("cannot create Home staging directory: {e}"),
            )
        })?;
        let mut scene_file = tempfile::tempfile_in(&self.stage_dir).map_err(|e| {
            BrokerError::new(
                BrokerErrorKind::Unavailable,
                format!("cannot create Home staging file: {e}"),
            )
        })?;

        send_response(send, &ResponseFrame::UploadReady).await?;

        let actual_scene_sha =
            recv_to_file_hashed(&mut recv, &mut scene_file, header.scene_len).await?;
        if actual_scene_sha != header.scene_sha256 {
            return Err(BrokerError::new(
                BrokerErrorKind::InvalidRequest,
                format!(
                    "forwarded scene SHA-256 mismatch: expected {}, got {}",
                    hex::encode(header.scene_sha256),
                    hex::encode(actual_scene_sha)
                ),
            ));
        }

        // Stage any peer-shipped BAEXTB01 extension bundles into a private
        // per-job directory so Home distributes them via its existing
        // single-upload + P2P swarm path.
        let mut spec = header.spec;
        let _ext_tempdir = if !header.ext_bundles.is_empty() {
            let dir = tempfile::Builder::new()
                .prefix("peer-ext-")
                .tempdir_in(&self.stage_dir)
                .map_err(|e| {
                    BrokerError::new(
                        BrokerErrorKind::Unavailable,
                        format!("cannot create extension staging dir on Home: {e}"),
                    )
                })?;
            for meta in &header.ext_bundles {
                let (bytes, actual_sha) = recv_bytes_hashed(&mut recv, meta.len).await?;
                if actual_sha != meta.sha256 {
                    return Err(BrokerError::new(
                        BrokerErrorKind::InvalidRequest,
                        format!(
                            "forwarded extension '{}' SHA-256 mismatch: expected {}, got {}",
                            meta.id,
                            hex::encode(meta.sha256),
                            hex::encode(actual_sha)
                        ),
                    ));
                }
                let parsed = crate::ext::parse_bundle(bytes).map_err(|e| {
                    BrokerError::new(
                        BrokerErrorKind::InvalidRequest,
                        format!("invalid forwarded extension bundle '{}': {e:#}", meta.id),
                    )
                })?;
                if parsed.id != meta.id {
                    return Err(BrokerError::new(
                        BrokerErrorKind::InvalidRequest,
                        format!(
                            "forwarded extension bundle ID mismatch: header '{}', bundle '{}'",
                            meta.id, parsed.id
                        ),
                    ));
                }
                let unpacked = crate::ext::unpack_and_cache(
                    dir.path(),
                    &parsed.id,
                    parsed.blake3,
                    &parsed.bytes,
                )
                .map_err(|e| {
                    BrokerError::new(
                        BrokerErrorKind::InvalidRequest,
                        format!("failed to unpack forwarded extension '{}': {e:#}", meta.id),
                    )
                })?;
                spec.extensions.sources.insert(
                    0,
                    ExtSource {
                        id: parsed.id,
                        source: unpacked.to_string_lossy().into_owned(),
                        target: (!parsed.target.is_empty()).then_some(parsed.target),
                    },
                );
            }
            Some(dir)
        } else {
            None
        };

        // Re-check peer trust after the upload completes.
        self.home.lan_peer_auth(peer)?;

        // Watch for explicit Cancel frame, stream close/reset, QUIC disconnect,
        // or mid-job revocation of the requesting peer.
        let cancel = CancellationToken::new();
        let revoked_err: Arc<std::sync::Mutex<Option<BrokerError>>> = Arc::default();
        let watcher = {
            let cancel = cancel.clone();
            let conn = conn.clone();
            let home = self.home.clone();
            let revoked_err = revoked_err.clone();
            tokio::spawn(async move {
                let mut tick = tokio::time::interval(REVOCATION_POLL);
                loop {
                    tokio::select! {
                        _ = cancel.cancelled() => break,
                        _ = conn.closed() => {
                            cancel.cancel();
                            break;
                        }
                        frame = read_raw_frame(&mut recv) => {
                            let _ = frame;
                            cancel.cancel();
                            break;
                        }
                        _ = tick.tick() => {
                            if let Err(err) = home.lan_peer_auth(peer) {
                                *revoked_err.lock().unwrap() = Some(err);
                                cancel.cancel();
                                break;
                            }
                        }
                    }
                }
            })
        };

        let cancel_reason = || {
            revoked_err.lock().unwrap().clone().unwrap_or_else(|| {
                BrokerError::new(
                    BrokerErrorKind::Cancelled,
                    "forwarded cloud render cancelled",
                )
            })
        };

        let total = spec.frames.len() as u32;
        let heartbeat = self.heartbeat;

        // Stream periodic `Progress(Provisioning)` heartbeats while acquiring or
        // warming cloud pods; keep `acquire_fut` pinned so a tick never drops an
        // in-flight lease, and settle any acquired lease if the peer disconnects.
        let acquire_res = {
            let mut acquire_fut = std::pin::pin!(self.backend.acquire(
                peer,
                header.selection.clone(),
                cancel.clone(),
            ));
            let mut tick = heartbeat_interval(heartbeat);
            let mut send_err = None;
            let res = loop {
                tokio::select! {
                    biased;
                    res = &mut acquire_fut => break res,
                    _ = tick.tick() => {
                        let beat = ResponseFrame::Progress(ProgressInfo {
                            phase: ProgressPhase::Provisioning,
                            uploaded_bytes: 0,
                            peer_bytes: 0,
                            done: 0,
                            total,
                        });
                        if let Err(err) = send_response(send, &beat).await {
                            cancel.cancel();
                            send_err = Some(err);
                            break acquire_fut.await;
                        }
                    }
                }
            };
            if let Some(err) = send_err {
                if let Ok(lease) = res {
                    let _ = lease.guard.finish(false).await;
                }
                let _ = watcher.await;
                return Err(err);
            }
            res
        };

        let lease = match acquire_res {
            Ok(lease) => lease,
            Err(err) => {
                cancel.cancel();
                let _ = watcher.await;
                return Err(if err.kind == BrokerErrorKind::Cancelled {
                    cancel_reason()
                } else {
                    err
                });
            }
        };

        if cancel.is_cancelled() {
            let _ = lease.guard.finish(false).await;
            let _ = watcher.await;
            return Err(cancel_reason());
        }

        let AcquiredLease {
            session,
            document,
            invite_ids,
            image,
            reused_pods,
            diagnostics,
            guard,
        } = lease;

        let mut last_progress = (0u64, 0u64, 0u32);
        let run_result: std::result::Result<CompleteInfo, BrokerError> = async {
            self.home.lan_peer_auth(peer)?;
            // Forwarded jobs always run with skip_home = true because there is
            // no local Blender actor on Home for the peer's session.
            let permit = self
                .home
                .permit_with_options(&session, document, &invite_ids, true)
                .map_err(|e| {
                    BrokerError::new(
                        BrokerErrorKind::Unavailable,
                        format!("Home could not issue cloud render permit: {e:#}"),
                    )
                })?;

            spec.session = session;
            spec.job = None;
            spec.worker = None;
            let scene_len = header.scene_len;
            let home_for_start = self.home.clone();
            let mut stage_fut = tokio::task::spawn_blocking(move || {
                home_for_start.start_cloud_stream(spec, None, &permit, scene_len, scene_file)
            });
            let mut stage_tick = heartbeat_interval(heartbeat);
            let started = loop {
                tokio::select! {
                    biased;
                    joined = &mut stage_fut => {
                        break joined.map_err(|e| {
                            BrokerError::new(
                                BrokerErrorKind::Unavailable,
                                format!("Home scene staging task failed: {e}"),
                            )
                        })?;
                    }
                    _ = stage_tick.tick() => {
                        let beat = ResponseFrame::Progress(ProgressInfo {
                            phase: ProgressPhase::Staging,
                            uploaded_bytes: 0,
                            peer_bytes: 0,
                            done: 0,
                            total,
                        });
                        if let Err(err) = send_response(send, &beat).await {
                            if let Ok(Ok(Some(run))) = stage_fut.await {
                                self.home.cancel(run.id());
                            }
                            return Err(err);
                        }
                    }
                }
            };

            let mut run = match started {
                Ok(Some(run)) => run,
                Ok(None) => {
                    return Err(BrokerError::new(
                        BrokerErrorKind::Unavailable,
                        "Home could not start forwarded cloud run: leased cloud workers were not ready or compatible",
                    ));
                }
                Err(err) if err.is::<crate::ext::MissingExtensionsError>() => {
                    let missing = err.downcast_ref::<crate::ext::MissingExtensionsError>().unwrap();
                    let hint = ba_protocol::farm::ext::format_missing_hint(&missing.missing);
                    return Err(BrokerError::new(
                        BrokerErrorKind::MissingExtension,
                        format!("{missing}\n{hint}"),
                    ));
                }
                Err(err) => {
                    return Err(BrokerError::new(
                        BrokerErrorKind::RenderFailed,
                        format!("Home failed to start forwarded cloud run: {err:#}"),
                    ));
                }
            };

            if let Some(label) = &header.scene_label {
                run.set_scene_label(label);
            }
            let run_id = run.id();

            send_response(
                send,
                &ResponseFrame::Accepted(AcceptedInfo {
                    job_id: run_id,
                    image,
                    pods: invite_ids.len() as u32,
                    reused_pods,
                }),
            )
            .await?;

            for diag in &diagnostics {
                send_response(send, &ResponseFrame::Diagnostic(diag.clone())).await?;
            }

            let mut delivered = 0u32;
            loop {
                // Pin `run.next()` so heartbeat ticks never drop an in-flight
                // event, and read live transfer counters from `self.home` while
                // Home uploads the scene to cloud pods or renders long frames.
                let ev = {
                    let mut next = std::pin::pin!(run.next());
                    let mut tick = heartbeat_interval(heartbeat);
                    loop {
                        tokio::select! {
                            biased;
                            _ = cancel.cancelled() => {
                                self.home.cancel(run_id);
                                return Err(cancel_reason());
                            }
                            ev = &mut next => break ev,
                            _ = tick.tick() => {
                                let (uploaded_bytes, peer_bytes) = self.home.run_progress(run_id);
                                last_progress = (uploaded_bytes, peer_bytes, delivered);
                                let beat = ResponseFrame::Progress(ProgressInfo {
                                    phase: ProgressPhase::Running,
                                    uploaded_bytes,
                                    peer_bytes,
                                    done: delivered,
                                    total,
                                });
                                if let Err(err) = send_response(send, &beat).await {
                                    self.home.cancel(run_id);
                                    return Err(err);
                                }
                            }
                        }
                    }
                };
                match ev {
                    Ok(Event::Verified { unit, png, elapsed_ms, done }) => {
                        let meta = VerifiedFrameMeta {
                            unit,
                            elapsed_ms,
                            done,
                            total,
                            len: png.len() as u64,
                            sha256: sha256(&png),
                        };
                        if let Err(err) = send_response(send, &ResponseFrame::VerifiedFrame(meta)).await {
                            self.home.cancel(run_id);
                            return Err(err);
                        }
                        if let Err(err) = write_frame(send, &png).await {
                            self.home.cancel(run_id);
                            return Err(err);
                        }
                        delivered = done;
                        let (uploaded_bytes, peer_bytes) = self.home.run_progress(run_id);
                        last_progress = (uploaded_bytes, peer_bytes, delivered);
                    }
                    Ok(Event::Complete) => {
                        let mut out_diags = diagnostics.clone();
                        if let Some(refusal) = run.refusal() {
                            out_diags.push(refusal.to_string());
                        }
                        return Ok(CompleteInfo {
                            mixed_device: run.mixed(),
                            verified_frames: delivered,
                            diagnostics: out_diags,
                        });
                    }
                    Ok(Event::Render { .. }) => {
                        self.home.cancel(run_id);
                        return Err(BrokerError::new(
                            BrokerErrorKind::RenderFailed,
                            "unexpected local render request on forwarded cloud-only run",
                        ));
                    }
                    Err(err) => {
                        let refusal = run.refusal();
                        self.home.cancel(run_id);
                        let msg = match refusal {
                            Some(detail) => format!("{err:#} (detail: {detail})"),
                            None => format!("{err:#}"),
                        };
                        return Err(BrokerError::new(BrokerErrorKind::RenderFailed, msg));
                    }
                }
            }
        }
        .await;

        let committed = run_result.is_ok();
        cancel.cancel();
        let _ = watcher.await;
        let cleanup_res = {
            let mut finish_fut = std::pin::pin!(guard.finish(committed));
            let mut tick = heartbeat_interval(heartbeat);
            let mut stream_open = true;
            loop {
                tokio::select! {
                    biased;
                    res = &mut finish_fut => break res,
                    _ = tick.tick(), if stream_open => {
                        let beat = ResponseFrame::Progress(ProgressInfo {
                            phase: ProgressPhase::Finishing,
                            uploaded_bytes: last_progress.0,
                            peer_bytes: last_progress.1,
                            done: last_progress.2,
                            total,
                        });
                        if send_response(send, &beat).await.is_err() {
                            stream_open = false;
                        }
                    }
                }
            }
        };
        if let Err(cleanup_err) = cleanup_res {
            eprintln!("ba-farm: cloud-broker lease cleanup failed: {cleanup_err:#}");
            if committed {
                return Err(BrokerError::new(
                    BrokerErrorKind::Unavailable,
                    format!("cloud lease cleanup failed on Home: {cleanup_err:#}"),
                ));
            }
        }
        let complete = run_result?;
        send_response(send, &ResponseFrame::Complete(complete)).await
    }

    async fn handle_submit_remote_run(
        &self,
        conn: &Connection,
        peer: EndpointId,
        header: SubmitRemoteRunHeader,
        send: &mut SendStream,
        mut recv: RecvStream,
    ) -> std::result::Result<(), BrokerError> {
        validate_remote_selection(&header.selection)?;
        if header.session.is_empty() {
            return Err(BrokerError::new(
                BrokerErrorKind::InvalidRequest,
                "session is required",
            ));
        }
        if header.bundle_len == 0 {
            return Err(BrokerError::new(
                BrokerErrorKind::InvalidRequest,
                "remote-run bundle is empty",
            ));
        }
        let mut total_bytes = header.bundle_len;
        for ext in &header.ext_bundles {
            total_bytes = total_bytes.checked_add(ext.len).ok_or_else(|| {
                BrokerError::new(BrokerErrorKind::InvalidRequest, "bundle length overflow")
            })?;
        }
        let available = self.home.available_bytes().map_err(|e| {
            BrokerError::new(
                BrokerErrorKind::Unavailable,
                format!("cannot inspect Home disk space: {e}"),
            )
        })?;
        if total_bytes > available {
            return Err(BrokerError::new(
                BrokerErrorKind::DiskFull,
                format!(
                    "insufficient disk space on Home to stage remote-run bundle: need {total_bytes} bytes, {available} available"
                ),
            ));
        }
        let _summary = self
            .backend
            .preflight(peer, header.selection.clone())
            .await?;
        std::fs::create_dir_all(&self.stage_dir).map_err(|e| {
            BrokerError::new(
                BrokerErrorKind::Unavailable,
                format!("cannot create Home staging directory: {e}"),
            )
        })?;
        let mut temp = tempfile::Builder::new()
            .prefix("remote-run-")
            .suffix(".brrb")
            .tempfile_in(&self.stage_dir)
            .map_err(|e| {
                BrokerError::new(
                    BrokerErrorKind::Unavailable,
                    format!("cannot create Home staging file: {e}"),
                )
            })?;
        send_response(send, &ResponseFrame::UploadReady).await?;
        let actual_sha =
            recv_to_file_hashed(&mut recv, temp.as_file_mut(), header.bundle_len).await?;
        if actual_sha != header.bundle_sha256 {
            return Err(BrokerError::new(
                BrokerErrorKind::InvalidRequest,
                format!(
                    "remote-run bundle SHA-256 mismatch: expected {}, got {}",
                    hex::encode(header.bundle_sha256),
                    hex::encode(actual_sha)
                ),
            ));
        }
        temp.as_file().sync_data().map_err(|e| {
            BrokerError::new(
                BrokerErrorKind::Unavailable,
                format!("cannot sync Home staging file: {e}"),
            )
        })?;
        let mut spec = read_input_bundle_spec(temp.path()).map_err(|e| {
            BrokerError::new(
                BrokerErrorKind::InvalidRequest,
                format!("invalid BRRB0001 remote-run bundle: {e}"),
            )
        })?;
        let _ext_tempdir = if !header.ext_bundles.is_empty() {
            let dir = tempfile::Builder::new()
                .prefix("peer-ext-")
                .tempdir_in(&self.stage_dir)
                .map_err(|e| {
                    BrokerError::new(
                        BrokerErrorKind::Unavailable,
                        format!("cannot create extension staging dir on Home: {e}"),
                    )
                })?;
            for meta in &header.ext_bundles {
                let (bytes, actual_sha) = recv_bytes_hashed(&mut recv, meta.len).await?;
                if actual_sha != meta.sha256 {
                    return Err(BrokerError::new(
                        BrokerErrorKind::InvalidRequest,
                        format!(
                            "forwarded extension '{}' SHA-256 mismatch: expected {}, got {}",
                            meta.id,
                            hex::encode(meta.sha256),
                            hex::encode(actual_sha)
                        ),
                    ));
                }
                let parsed = crate::ext::parse_bundle(bytes).map_err(|e| {
                    BrokerError::new(
                        BrokerErrorKind::InvalidRequest,
                        format!("invalid forwarded extension bundle '{}': {e:#}", meta.id),
                    )
                })?;
                if parsed.id != meta.id {
                    return Err(BrokerError::new(
                        BrokerErrorKind::InvalidRequest,
                        format!(
                            "forwarded extension bundle ID mismatch: header '{}', bundle '{}'",
                            meta.id, parsed.id
                        ),
                    ));
                }
                let unpacked = crate::ext::unpack_and_cache(
                    dir.path(),
                    &parsed.id,
                    parsed.blake3,
                    &parsed.bytes,
                )
                .map_err(|e| {
                    BrokerError::new(
                        BrokerErrorKind::InvalidRequest,
                        format!("failed to unpack forwarded extension '{}': {e:#}", meta.id),
                    )
                })?;
                spec.extensions.sources.insert(
                    0,
                    ExtSource {
                        id: parsed.id,
                        source: unpacked.to_string_lossy().into_owned(),
                        target: (!parsed.target.is_empty()).then_some(parsed.target),
                    },
                );
            }
            Some(dir)
        } else {
            None
        };
        self.home.lan_peer_auth(peer)?;
        let cancel = CancellationToken::new();
        let (watcher, revoked_err) = spawn_cancel_watcher(
            conn,
            &self.home,
            peer,
            recv,
            cancel.clone(),
        );
        let cancel_reason = || {
            revoked_err.lock().unwrap().clone().unwrap_or_else(|| {
                BrokerError::new(
                    BrokerErrorKind::Cancelled,
                    "forwarded remote run cancelled",
                )
            })
        };
        let lease = match self
            .acquire_lease_heartbeat(peer, header.selection.clone(), send, &cancel, 0)
            .await
        {
            Ok(lease) => {
                if cancel.is_cancelled() {
                    let _ = lease.guard.finish(false).await;
                    let _ = watcher.await;
                    return Err(cancel_reason());
                }
                lease
            }
            Err(err) => {
                cancel.cancel();
                let _ = watcher.await;
                return Err(if err.kind == BrokerErrorKind::Cancelled {
                    cancel_reason()
                } else {
                    err
                });
            }
        };
        let AcquiredLease {
            session,
            document,
            invite_ids,
            image: _,
            reused_pods: _,
            diagnostics,
            guard,
        } = lease;
        let run_result: std::result::Result<RemoteRunResult, BrokerError> = async {
            self.home.lan_peer_auth(peer)?;
            let permit = self
                .home
                .permit_with_options(&session, document, &invite_ids, true)
                .map_err(|e| {
                    BrokerError::new(
                        BrokerErrorKind::Unavailable,
                        format!("Home could not issue cloud remote-run permit: {e:#}"),
                    )
                })?;
            let mut handle = self
                .home
                .start_cloud_remote_run(
                    &session,
                    None,
                    &permit,
                    &spec,
                    temp.path(),
                )
                .map_err(|e| map_start_error("remote run", e))?;
            for diag in &diagnostics {
                send_response(send, &ResponseFrame::Diagnostic(diag.clone())).await?;
            }
            loop {
                let ev = {
                    let mut next = std::pin::pin!(handle.next());
                    let mut tick = heartbeat_interval(self.heartbeat);
                    loop {
                        tokio::select! {
                            biased;
                            _ = cancel.cancelled() => {
                                return Err(cancel_reason());
                            }
                            ev = &mut next => break ev,
                            _ = tick.tick() => {
                                let beat = ResponseFrame::Progress(ProgressInfo {
                                    phase: ProgressPhase::Running,
                                    uploaded_bytes: 0,
                                    peer_bytes: 0,
                                    done: 0,
                                    total: 0,
                                });
                                send_response(send, &beat).await?;
                            }
                        }
                    }
                };
                match ev {
                    Some(RemoteRunEvent::Progress {
                        stage,
                        uploaded_bytes,
                        elapsed_ms: _,
                    }) => {
                        let phase = if stage <= 1 {
                            ProgressPhase::Staging
                        } else {
                            ProgressPhase::Running
                        };
                        send_response(
                            send,
                            &ResponseFrame::Progress(ProgressInfo {
                                phase,
                                uploaded_bytes,
                                peer_bytes: 0,
                                done: 0,
                                total: 0,
                            }),
                        )
                        .await?;
                    }
                    Some(RemoteRunEvent::Done(result)) => return Ok(result),
                    Some(RemoteRunEvent::Failed(msg)) => {
                        return Err(BrokerError::new(BrokerErrorKind::RenderFailed, msg));
                    }
                    None => {
                        return Err(BrokerError::new(
                            BrokerErrorKind::RenderFailed,
                            "remote run ended without a result",
                        ));
                    }
                }
            }
        }
        .await;
        let committed = run_result.is_ok();
        cancel.cancel();
        let _ = watcher.await;
        if let Err(err) = self
            .finish_lease_guard(guard, committed, send, (0, 0, 0), 0)
            .await
            && committed
        {
            return Err(err);
        }
        let result = run_result?;
        let bytes = result.encode_le().map_err(|e| {
            BrokerError::new(
                BrokerErrorKind::RenderFailed,
                format!("failed to encode remote run result: {e}"),
            )
        })?;
        let _ = temp;
        send_response(
            send,
            &ResponseFrame::RemoteRunDone {
                len: bytes.len() as u64,
                sha256: sha256(&bytes),
            },
        )
        .await?;
        write_frame(send, &bytes).await?;
        Ok(())
    }

    async fn handle_submit_remote_job(
        &self,
        conn: &Connection,
        peer: EndpointId,
        header: SubmitRemoteJobHeader,
        send: &mut SendStream,
        recv: RecvStream,
    ) -> std::result::Result<(), BrokerError> {
        let SubmitRemoteJobHeader {
            selection,
            scene_label,
            mut spec,
            pin_bytes,
        } = header;
        validate_remote_selection(&selection)?;
        if spec.recipe.product != Product::Sequence {
            return Err(BrokerError::new(
                BrokerErrorKind::InvalidRequest,
                "forwarded cloud renders require render.sequence",
            ));
        }
        if spec.worker.is_some() {
            return Err(BrokerError::new(
                BrokerErrorKind::InvalidRequest,
                "forwarded cloud renders cannot pin --worker",
            ));
        }
        if spec.recipe.dimensions().is_none() {
            return Err(BrokerError::new(
                BrokerErrorKind::InvalidRequest,
                "invalid render recipe dimensions or samples",
            ));
        }
        if spec.frames.is_empty() {
            return Err(BrokerError::new(
                BrokerErrorKind::InvalidRequest,
                "render job must include at least one frame",
            ));
        }
        if spec.calibration == Calibration::Strict && selection.count < 2 {
            return Err(BrokerError::new(
                BrokerErrorKind::InvalidRequest,
                "strict calibration on a forwarded cloud render requires at least 2 cloud workers for cross-checking",
            ));
        }
        let pin = RemoteScenePin::decode_le(&pin_bytes).map_err(|e| {
            BrokerError::new(
                BrokerErrorKind::InvalidRequest,
                format!("invalid BRSP0001 scene pin: {e}"),
            )
        })?;
        let total = spec.frames.len() as u32;
        let _summary = self.backend.preflight(peer, selection.clone()).await?;
        self.home.lan_peer_auth(peer)?;
        let cancel = CancellationToken::new();
        let (watcher, revoked_err) =
            spawn_cancel_watcher(conn, &self.home, peer, recv, cancel.clone());
        let cancel_reason = || {
            revoked_err.lock().unwrap().clone().unwrap_or_else(|| {
                BrokerError::new(
                    BrokerErrorKind::Cancelled,
                    "forwarded remote-seeded render cancelled",
                )
            })
        };
        let lease = match self
            .acquire_lease_heartbeat(peer, selection, send, &cancel, total)
            .await
        {
            Ok(lease) => {
                if cancel.is_cancelled() {
                    let _ = lease.guard.finish(false).await;
                    let _ = watcher.await;
                    return Err(cancel_reason());
                }
                lease
            }
            Err(err) => {
                cancel.cancel();
                let _ = watcher.await;
                return Err(if err.kind == BrokerErrorKind::Cancelled {
                    cancel_reason()
                } else {
                    err
                });
            }
        };
        let AcquiredLease {
            session,
            document,
            invite_ids,
            image,
            reused_pods,
            diagnostics,
            guard,
        } = lease;
        let mut last_progress = (0u64, 0u64, 0u32);
        let run_result: std::result::Result<CompleteInfo, BrokerError> = async {
            self.home.lan_peer_auth(peer)?;
            let permit = self
                .home
                .permit_with_options(&session, document, &invite_ids, true)
                .map_err(|e| {
                    BrokerError::new(
                        BrokerErrorKind::Unavailable,
                        format!("Home could not issue cloud render permit: {e:#}"),
                    )
                })?;
            spec.session = session;
            spec.job = None;
            spec.worker = None;
            let mut run = self
                .home
                .start_cloud_remote(spec, None, &permit, &pin)
                .map_err(|e| map_start_error("remote-seeded render", e))?;
            if let Some(label) = &scene_label {
                run.set_scene_label(label);
            }
            let run_id = run.id();
            send_response(
                send,
                &ResponseFrame::Accepted(AcceptedInfo {
                    job_id: run_id,
                    image,
                    pods: invite_ids.len() as u32,
                    reused_pods,
                }),
            )
            .await?;
            for diag in &diagnostics {
                send_response(send, &ResponseFrame::Diagnostic(diag.clone())).await?;
            }
            let mut delivered = 0u32;
            loop {
                let ev = {
                    let mut next = std::pin::pin!(run.next());
                    let mut tick = heartbeat_interval(self.heartbeat);
                    loop {
                        tokio::select! {
                            biased;
                            _ = cancel.cancelled() => {
                                self.home.cancel(run_id);
                                return Err(cancel_reason());
                            }
                            ev = &mut next => break ev,
                            _ = tick.tick() => {
                                let (uploaded_bytes, peer_bytes) = self.home.run_progress(run_id);
                                last_progress = (uploaded_bytes, peer_bytes, delivered);
                                let beat = ResponseFrame::Progress(ProgressInfo {
                                    phase: ProgressPhase::Running,
                                    uploaded_bytes,
                                    peer_bytes,
                                    done: delivered,
                                    total,
                                });
                                if let Err(err) = send_response(send, &beat).await {
                                    self.home.cancel(run_id);
                                    return Err(err);
                                }
                            }
                        }
                    }
                };
                match ev {
                    Ok(Event::Verified {
                        unit,
                        png,
                        elapsed_ms,
                        done,
                    }) => {
                        let meta = VerifiedFrameMeta {
                            unit,
                            elapsed_ms,
                            done,
                            total,
                            len: png.len() as u64,
                            sha256: sha256(&png),
                        };
                        if let Err(err) =
                            send_response(send, &ResponseFrame::VerifiedFrame(meta)).await
                        {
                            self.home.cancel(run_id);
                            return Err(err);
                        }
                        if let Err(err) = write_frame(send, &png).await {
                            self.home.cancel(run_id);
                            return Err(err);
                        }
                        delivered = done;
                        let (uploaded_bytes, peer_bytes) =
                            self.home.run_progress(run_id);
                        last_progress = (uploaded_bytes, peer_bytes, delivered);
                    }
                    Ok(Event::Complete) => {
                        let mut out_diags = diagnostics.clone();
                        if let Some(refusal) = run.refusal() {
                            out_diags.push(refusal.to_string());
                        }
                        return Ok(CompleteInfo {
                            mixed_device: run.mixed(),
                            verified_frames: delivered,
                            diagnostics: out_diags,
                        });
                    }
                    Ok(Event::Render { .. }) => {
                        self.home.cancel(run_id);
                        return Err(BrokerError::new(
                            BrokerErrorKind::RenderFailed,
                            "unexpected local render request on forwarded cloud-only run",
                        ));
                    }
                    Err(err) => {
                        let refusal = run.refusal();
                        self.home.cancel(run_id);
                        let msg = match refusal {
                            Some(detail) => format!("{err:#} (detail: {detail})"),
                            None => format!("{err:#}"),
                        };
                        return Err(BrokerError::new(BrokerErrorKind::RenderFailed, msg));
                    }
                }
            }
        }
        .await;
        let committed = run_result.is_ok();
        cancel.cancel();
        let _ = watcher.await;
        if let Err(err) = self
            .finish_lease_guard(guard, committed, send, last_progress, total)
            .await
            && committed
        {
            return Err(err);
        }
        let complete = run_result?;
        send_response(send, &ResponseFrame::Complete(complete)).await
    }

    async fn handle_pull_scene_broker(
        &self,
        conn: &Connection,
        peer: EndpointId,
        header: PullSceneHeader,
        send: &mut SendStream,
        recv: RecvStream,
    ) -> std::result::Result<(), BrokerError> {
        let PullSceneHeader {
            selection,
            session,
            pin_bytes,
        } = header;
        validate_remote_selection(&selection)?;
        if session.is_empty() {
            return Err(BrokerError::new(
                BrokerErrorKind::InvalidRequest,
                "session is required",
            ));
        }
        let pin = RemoteScenePin::decode_le(&pin_bytes).map_err(|e| {
            BrokerError::new(
                BrokerErrorKind::InvalidRequest,
                format!("invalid BRSP0001 scene pin: {e}"),
            )
        })?;
        let _summary = self.backend.preflight(peer, selection.clone()).await?;
        std::fs::create_dir_all(&self.stage_dir).map_err(|e| {
            BrokerError::new(
                BrokerErrorKind::Unavailable,
                format!("cannot create Home staging directory: {e}"),
            )
        })?;
        let dest_path = self
            .stage_dir
            .join(format!("pull-{}.scene", hex::encode(crate::random::<16>())));
        self.home.lan_peer_auth(peer)?;
        let cancel = CancellationToken::new();
        let (watcher, revoked_err) =
            spawn_cancel_watcher(conn, &self.home, peer, recv, cancel.clone());
        let cancel_reason = || {
            revoked_err.lock().unwrap().clone().unwrap_or_else(|| {
                BrokerError::new(BrokerErrorKind::Cancelled, "forwarded pull-scene cancelled")
            })
        };
        let lease = match self
            .acquire_lease_heartbeat(peer, selection, send, &cancel, 0)
            .await
        {
            Ok(lease) => {
                if cancel.is_cancelled() {
                    let _ = lease.guard.finish(false).await;
                    let _ = watcher.await;
                    return Err(cancel_reason());
                }
                lease
            }
            Err(err) => {
                cancel.cancel();
                let _ = watcher.await;
                return Err(if err.kind == BrokerErrorKind::Cancelled {
                    cancel_reason()
                } else {
                    err
                });
            }
        };
        let AcquiredLease {
            session: lease_session,
            document,
            invite_ids,
            image: _,
            reused_pods: _,
            diagnostics,
            guard,
        } = lease;
        let pull_result: std::result::Result<(u64, [u8; 32]), BrokerError> = async {
            self.home.lan_peer_auth(peer)?;
            let permit = self
                .home
                .permit_with_options(&lease_session, document, &invite_ids, true)
                .map_err(|e| {
                    BrokerError::new(
                        BrokerErrorKind::Unavailable,
                        format!("Home could not issue pull-scene permit: {e:#}"),
                    )
                })?;
            let _ = &session;
            let mut handle = self
                .home
                .start_cloud_pull_scene(
                    &lease_session,
                    None,
                    &permit,
                    &pin,
                    dest_path.clone(),
                )
                .map_err(|e| map_start_error("pull-scene", e))?;
            loop {
                let ev = {
                    let mut next = std::pin::pin!(handle.next());
                    let mut tick = heartbeat_interval(self.heartbeat);
                    loop {
                        tokio::select! {
                            biased;
                            _ = cancel.cancelled() => {
                                return Err(cancel_reason());
                            }
                            ev = &mut next => break ev,
                            _ = tick.tick() => {
                                let beat = ResponseFrame::Progress(ProgressInfo {
                                    phase: ProgressPhase::Running,
                                    uploaded_bytes: 0,
                                    peer_bytes: 0,
                                    done: 0,
                                    total: 0,
                                });
                                send_response(send, &beat).await?;
                            }
                        }
                    }
                };
                match ev {
                    Some(PullSceneEvent::Progress {
                        received_bytes,
                        total_bytes,
                        elapsed_ms: _,
                    }) => {
                        send_response(
                            send,
                            &ResponseFrame::Progress(ProgressInfo {
                                phase: ProgressPhase::Running,
                                uploaded_bytes: received_bytes,
                                peer_bytes: total_bytes,
                                done: 0,
                                total: 0,
                            }),
                        )
                        .await?;
                    }
                    Some(PullSceneEvent::Done { bytes, sha256 }) => {
                        return Ok((bytes, sha256));
                    }
                    Some(PullSceneEvent::Failed(msg)) => {
                        return Err(BrokerError::new(BrokerErrorKind::RenderFailed, msg));
                    }
                    None => {
                        return Err(BrokerError::new(
                            BrokerErrorKind::RenderFailed,
                            "pull-scene ended without a result",
                        ));
                    }
                }
            }
        }
        .await;
        let committed = pull_result.is_ok();
        cancel.cancel();
        let _ = watcher.await;
        if let Err(err) = self
            .finish_lease_guard(guard, committed, send, (0, 0, 0), 0)
            .await
            && committed
        {
            return Err(err);
        }
        let (bytes, _sha256) = match pull_result {
            Ok(v) => v,
            Err(err) => {
                let _ = std::fs::remove_file(&dest_path);
                return Err(err);
            }
        };
        if let Err(err) = self
            .stream_download_file(send, &dest_path)
            .await
        {
            let _ = std::fs::remove_file(&dest_path);
            return Err(err);
        }
        let _ = std::fs::remove_file(&dest_path);
        let _ = bytes;
        send_response(send, &ResponseFrame::SceneChunk { len: 0 }).await?;
        send_response(
            send,
            &ResponseFrame::Complete(CompleteInfo {
                mixed_device: None,
                verified_frames: 0,
                diagnostics,
            }),
        )
        .await
    }

    async fn stream_download_file(
        &self,
        send: &mut SendStream,
        path: &Path,
    ) -> std::result::Result<(), BrokerError> {
        const PULL_CHUNK: usize = 256 * 1024;
        let mut file = tokio::fs::File::open(path).await.map_err(|e| {
            BrokerError::new(
                BrokerErrorKind::Unavailable,
                format!("cannot open pulled scene file: {e}"),
            )
        })?;
        let mut buf = vec![0u8; PULL_CHUNK];
        loop {
            let n = file.read(&mut buf).await.map_err(|e| {
                BrokerError::new(
                    BrokerErrorKind::Unavailable,
                    format!("cannot read pulled scene file: {e}"),
                )
            })?;
            if n == 0 {
                break;
            }
            send_response(send, &ResponseFrame::SceneChunk { len: n as u32 }).await?;
            write_frame(send, &buf[..n]).await?;
        }
        Ok(())
    }
}

/// Dial Home's `baku/cloud-broker/1` ALPN using the peer's existing `iroh`
/// endpoint and route policy.
pub async fn connect(
    network: Network,
    ep: &Endpoint,
    mut home_addr: EndpointAddr,
    wait: Duration,
) -> std::result::Result<Connection, BrokerError> {
    if home_addr.addrs.len() > 16 || ep.id() == home_addr.id {
        return Err(BrokerError::new(
            BrokerErrorKind::InvalidRequest,
            "invalid paired Home endpoint address",
        ));
    }
    #[cfg(feature = "test-hooks")]
    if crate::endpoint::is_direct_blocked(ep.id(), home_addr.id) {
        return Err(BrokerError::new(
            BrokerErrorKind::Unavailable,
            "direct link to paired Home is partitioned",
        ));
    }
    home_addr.addrs.retain(|a| network.permitted(a));
    if home_addr.is_empty() && !network.mdns {
        return Err(BrokerError::new(
            BrokerErrorKind::Unavailable,
            "no permitted route to paired Home",
        ));
    }
    let expected = home_addr.id;
    let conn = tokio::time::timeout(wait, ep.connect(home_addr, ALPN))
        .await
        .map_err(|_| {
            BrokerError::new(
                BrokerErrorKind::Unavailable,
                format!("timed out connecting to paired Home {expected}"),
            )
        })?
        .map_err(|err| {
            if let iroh::endpoint::ConnectError::Connection { source, .. } = &err {
                return map_conn_error(source);
            }
            BrokerError::new(
                BrokerErrorKind::Unavailable,
                format!("cannot connect to paired Home {expected}: {err}"),
            )
        })?;
    if conn.remote_id() != expected {
        conn.close(CLOSE_UNPAIRED.into(), b"identity mismatch");
        return Err(BrokerError::new(
            BrokerErrorKind::Unauthorized,
            "paired Home identity mismatch",
        ));
    }
    Ok(conn)
}

/// Query a paired Home's strictly non-secret cloud provider catalog.
pub async fn list_providers(
    network: Network,
    ep: &Endpoint,
    home_addr: EndpointAddr,
) -> std::result::Result<ProviderCatalog, BrokerError> {
    let conn = connect(network, ep, home_addr, CONNECT_TIMEOUT).await?;
    let (mut send, mut recv) = conn.open_bi().await.map_err(|e| map_conn_error(&e))?;
    send_request(&mut send, &RequestFrame::ListProviders).await?;
    let _ = send.finish();
    let (tag, body) = read_raw_frame(&mut recv).await?;
    let resp = ResponseFrame::decode_body(tag, &body)
        .map_err(|e| BrokerError::new(BrokerErrorKind::InvalidRequest, e))?;
    conn.close(CLOSE_OK.into(), b"end");
    match resp {
        ResponseFrame::Catalog(cat) => Ok(cat),
        ResponseFrame::Error(err) => Err(err),
        other => Err(BrokerError::new(
            BrokerErrorKind::InvalidRequest,
            format!("unexpected response to ListProviders: {other:?}"),
        )),
    }
}

/// Scene payload supplied to [`submit_job`].
pub enum SceneSource {
    Bytes(Vec<u8>),
    File(PathBuf),
}

/// One packed `BAEXTB01` extension bundle supplied to [`submit_job`].
#[derive(Clone, Debug)]
pub struct SubmitExtBundle {
    pub id: String,
    pub target: String,
    pub bytes: Arc<Vec<u8>>,
}

/// Request passed to [`submit_job`].
pub struct SubmitRequest {
    pub selection: CloudSelection,
    pub scene_label: Option<String>,
    pub spec: RunSpec,
    pub scene: SceneSource,
    pub ext_bundles: Vec<SubmitExtBundle>,
}

/// Request passed to [`submit_remote_run`].
pub struct SubmitRemoteRunRequest {
    pub selection: CloudSelection,
    pub session: String,
    pub bundle: SceneSource,
    pub ext_bundles: Vec<SubmitExtBundle>,
}

/// Request passed to [`submit_remote_job`].
pub struct SubmitRemoteJobRequest {
    pub selection: CloudSelection,
    pub scene_label: Option<String>,
    pub spec: RunSpec,
    pub pin: RemoteScenePin,
}

/// Request passed to [`pull_remote_scene`].
pub struct PullSceneRequest {
    pub selection: CloudSelection,
    pub session: String,
    pub pin: RemoteScenePin,
    pub dest: PathBuf,
}

/// Result of [`pull_remote_scene`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PullSceneOutcome {
    pub bytes: u64,
    pub sha256: [u8; 32],
}

/// Streaming events delivered to the caller of [`submit_job`].
#[derive(Debug)]
pub enum ClientEvent {
    Accepted(AcceptedInfo),
    Progress(ProgressInfo),
    VerifiedFrame {
        meta: VerifiedFrameMeta,
        data: Vec<u8>,
    },
    Diagnostic(String),
}

/// Final outcome of [`submit_job`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SubmitOutcome {
    pub accepted: AcceptedInfo,
    pub complete: CompleteInfo,
}

async fn hash_scene(
    scene: &SceneSource,
    mut on_progress: impl FnMut() -> std::result::Result<(), BrokerError>,
) -> std::result::Result<(u64, [u8; 32]), BrokerError> {
    match scene {
        SceneSource::Bytes(b) => Ok((b.len() as u64, sha256(b))),
        SceneSource::File(path) => {
            let mut file = tokio::fs::File::open(path).await.map_err(|e| {
                BrokerError::new(
                    BrokerErrorKind::InvalidRequest,
                    format!("cannot open scene file {}: {e}", path.display()),
                )
            })?;
            let mut hasher = Sha256::new();
            let mut buf = vec![0u8; IO_CHUNK];
            let mut total = 0u64;
            let mut last_beat = std::time::Instant::now();
            loop {
                let n = file.read(&mut buf).await.map_err(|e| {
                    BrokerError::new(
                        BrokerErrorKind::InvalidRequest,
                        format!("cannot read scene file {}: {e}", path.display()),
                    )
                })?;
                if n == 0 {
                    break;
                }
                hasher.update(&buf[..n]);
                total = total.checked_add(n as u64).ok_or_else(|| {
                    BrokerError::new(BrokerErrorKind::InvalidRequest, "scene size overflow")
                })?;
                if last_beat.elapsed() >= crate::link::BEAT {
                    on_progress()?;
                    last_beat = std::time::Instant::now();
                }
            }
            Ok((total, hasher.finalize().into()))
        }
    }
}

async fn write_bytes_with_progress(
    send: &mut SendStream,
    bytes: &[u8],
    sent: &mut u64,
    last_beat: &mut std::time::Instant,
    on_progress: &mut impl FnMut(u64) -> std::result::Result<(), BrokerError>,
) -> std::result::Result<(), BrokerError> {
    for chunk in bytes.chunks(IO_CHUNK) {
        write_frame(send, chunk).await?;
        *sent += chunk.len() as u64;
        if last_beat.elapsed() >= crate::link::BEAT {
            on_progress(*sent)?;
            *last_beat = std::time::Instant::now();
        }
    }
    Ok(())
}

async fn write_scene(
    send: &mut SendStream,
    scene: &SceneSource,
    expected_len: u64,
    sent: &mut u64,
    last_beat: &mut std::time::Instant,
    on_progress: &mut impl FnMut(u64) -> std::result::Result<(), BrokerError>,
) -> std::result::Result<(), BrokerError> {
    match scene {
        SceneSource::Bytes(b) => {
            write_bytes_with_progress(send, b, sent, last_beat, on_progress).await
        }
        SceneSource::File(path) => {
            let mut file = tokio::fs::File::open(path).await.map_err(|e| {
                BrokerError::new(
                    BrokerErrorKind::InvalidRequest,
                    format!("cannot open scene file {}: {e}", path.display()),
                )
            })?;
            let mut buf = vec![0u8; IO_CHUNK];
            let mut file_sent = 0u64;
            loop {
                let n = file.read(&mut buf).await.map_err(|e| {
                    BrokerError::new(
                        BrokerErrorKind::InvalidRequest,
                        format!("cannot read scene file {}: {e}", path.display()),
                    )
                })?;
                if n == 0 {
                    break;
                }
                write_frame(send, &buf[..n]).await?;
                file_sent += n as u64;
                *sent += n as u64;
                if last_beat.elapsed() >= crate::link::BEAT {
                    on_progress(*sent)?;
                    *last_beat = std::time::Instant::now();
                }
            }
            if file_sent != expected_len {
                return Err(BrokerError::new(
                    BrokerErrorKind::InvalidRequest,
                    format!(
                        "scene file changed size during upload: expected {expected_len}, sent {file_sent}"
                    ),
                ));
            }
            let _ = send.flush().await;
            Ok(())
        }
    }
}

/// Submit a cloud render job from a paired LAN peer to Home's cloud broker.
///
/// Every returned frame is SHA-256 verified against Home's `VerifiedFrameMeta`
/// before `on_event` is called. Cancelling `cancel` sends a `Cancel` frame and
/// closes the connection so Home cancels the run and retires leased pods.
pub async fn submit_job<F>(
    network: Network,
    ep: &Endpoint,
    home_addr: EndpointAddr,
    req: SubmitRequest,
    cancel: CancellationToken,
    mut on_event: F,
) -> std::result::Result<SubmitOutcome, BrokerError>
where
    F: FnMut(ClientEvent) -> std::result::Result<(), BrokerError>,
{
    let total_frames = req.spec.frames.len() as u32;
    let (scene_len, scene_sha256) = hash_scene(&req.scene, || {
        on_event(ClientEvent::Progress(ProgressInfo {
            phase: ProgressPhase::Uploading,
            uploaded_bytes: 0,
            peer_bytes: 0,
            done: 0,
            total: total_frames,
        }))
    })
    .await?;
    let ext_meta: Vec<PackedExtMeta> = req
        .ext_bundles
        .iter()
        .map(|b| PackedExtMeta {
            id: b.id.clone(),
            target: b.target.clone(),
            len: b.bytes.len() as u64,
            sha256: sha256(&b.bytes),
        })
        .collect();
    let header = SubmitHeader {
        selection: req.selection,
        scene_label: req.scene_label,
        spec: req.spec,
        scene_len,
        scene_sha256,
        ext_bundles: ext_meta,
    };
    let conn = connect(network, ep, home_addr, CONNECT_TIMEOUT).await?;
    let (mut send, mut recv) = conn.open_bi().await.map_err(|e| map_conn_error(&e))?;
    send_request(&mut send, &RequestFrame::SubmitJob(Box::new(header))).await?;

    // Wait for Home's pre-upload admission (auth, provider, preset, budget, disk).
    let (tag, body) = tokio::select! {
        _ = cancel.cancelled() => {
            let _ = send_request(&mut send, &RequestFrame::Cancel).await;
            conn.close(CLOSE_OK.into(), b"cancelled");
            return Err(BrokerError::new(BrokerErrorKind::Cancelled, "forwarded cloud render cancelled"));
        }
        res = read_raw_frame(&mut recv) => res?,
    };
    match ResponseFrame::decode_body(tag, &body)
        .map_err(|e| BrokerError::new(BrokerErrorKind::InvalidRequest, e))?
    {
        ResponseFrame::UploadReady => {}
        ResponseFrame::Error(err) => {
            conn.close(CLOSE_OK.into(), b"end");
            return Err(err);
        }
        other => {
            conn.close(CLOSE_OK.into(), b"end");
            return Err(BrokerError::new(
                BrokerErrorKind::InvalidRequest,
                format!("expected UploadReady from Home, got {other:?}"),
            ));
        }
    }

    // Stream scene bytes + extension bundles (keep `send` open for Cancel).
    // Emit `Progress(Uploading)` only as chunks actually complete so a truly
    // wedged link never fabricates liveness.
    {
        let mut sent = 0u64;
        let mut last_beat = std::time::Instant::now();
        let mut emit_upload = |uploaded_bytes: u64| {
            on_event(ClientEvent::Progress(ProgressInfo {
                phase: ProgressPhase::Uploading,
                uploaded_bytes,
                peer_bytes: 0,
                done: 0,
                total: total_frames,
            }))
        };
        let upload = async {
            write_scene(
                &mut send,
                &req.scene,
                scene_len,
                &mut sent,
                &mut last_beat,
                &mut emit_upload,
            )
            .await?;
            for ext in &req.ext_bundles {
                write_bytes_with_progress(
                    &mut send,
                    &ext.bytes,
                    &mut sent,
                    &mut last_beat,
                    &mut emit_upload,
                )
                .await?;
            }
            Ok::<(), BrokerError>(())
        };
        tokio::select! {
            _ = cancel.cancelled() => {
                conn.close(CLOSE_OK.into(), b"cancelled");
                return Err(BrokerError::new(BrokerErrorKind::Cancelled, "forwarded cloud render cancelled during upload"));
            }
            res = upload => res?,
        }
    }

    let mut accepted: Option<AcceptedInfo> = None;
    loop {
        let (tag, body) = tokio::select! {
            _ = cancel.cancelled() => {
                let _ = send_request(&mut send, &RequestFrame::Cancel).await;
                let _ = send.finish();
                conn.close(CLOSE_OK.into(), b"cancelled");
                return Err(BrokerError::new(BrokerErrorKind::Cancelled, "forwarded cloud render cancelled"));
            }
            res = read_raw_frame(&mut recv) => res?,
        };
        let frame = ResponseFrame::decode_body(tag, &body)
            .map_err(|e| BrokerError::new(BrokerErrorKind::InvalidRequest, e))?;
        match frame {
            ResponseFrame::Accepted(info) => {
                accepted = Some(info.clone());
                if let Err(err) = on_event(ClientEvent::Accepted(info)) {
                    let _ = send_request(&mut send, &RequestFrame::Cancel).await;
                    conn.close(CLOSE_OK.into(), b"client error");
                    return Err(err);
                }
            }
            ResponseFrame::Progress(info) => {
                if let Err(err) = on_event(ClientEvent::Progress(info)) {
                    let _ = send_request(&mut send, &RequestFrame::Cancel).await;
                    conn.close(CLOSE_OK.into(), b"client error");
                    return Err(err);
                }
            }
            ResponseFrame::Diagnostic(msg) => {
                if let Err(err) = on_event(ClientEvent::Diagnostic(msg)) {
                    let _ = send_request(&mut send, &RequestFrame::Cancel).await;
                    conn.close(CLOSE_OK.into(), b"client error");
                    return Err(err);
                }
            }
            ResponseFrame::VerifiedFrame(meta) => {
                let (data, actual_sha) = tokio::select! {
                    _ = cancel.cancelled() => {
                        let _ = send_request(&mut send, &RequestFrame::Cancel).await;
                        conn.close(CLOSE_OK.into(), b"cancelled");
                        return Err(BrokerError::new(BrokerErrorKind::Cancelled, "forwarded cloud render cancelled"));
                    }
                    res = recv_bytes_hashed(&mut recv, meta.len) => res?,
                };
                if actual_sha != meta.sha256 {
                    let _ = send_request(&mut send, &RequestFrame::Cancel).await;
                    conn.close(CLOSE_OK.into(), b"corrupt frame");
                    return Err(BrokerError::new(
                        BrokerErrorKind::RenderFailed,
                        format!(
                            "verified frame {} SHA-256 mismatch: expected {}, got {}",
                            meta.unit.frame,
                            hex::encode(meta.sha256),
                            hex::encode(actual_sha)
                        ),
                    ));
                }
                if let Err(err) = on_event(ClientEvent::VerifiedFrame { meta, data }) {
                    let _ = send_request(&mut send, &RequestFrame::Cancel).await;
                    conn.close(CLOSE_OK.into(), b"client error");
                    return Err(err);
                }
            }
            ResponseFrame::Complete(complete) => {
                let _ = send.finish();
                conn.close(CLOSE_OK.into(), b"end");
                let accepted = accepted.ok_or_else(|| {
                    BrokerError::new(
                        BrokerErrorKind::InvalidRequest,
                        "Home sent Complete before Accepted",
                    )
                })?;
                return Ok(SubmitOutcome { accepted, complete });
            }
            ResponseFrame::Error(err) => {
                let _ = send.finish();
                conn.close(CLOSE_OK.into(), b"end");
                return Err(err);
            }
            other => {
                conn.close(CLOSE_OK.into(), b"protocol");
                return Err(BrokerError::new(
                    BrokerErrorKind::InvalidRequest,
                    format!("unexpected frame from Home: {other:?}"),
                ));
            }
        }
    }
}

/// Submit an in-DC remote `ba run` bundle to Home's cloud broker.
///
/// Streams ``BRRB0001`` input bytes after ``UploadReady``, then returns the
/// verified ``BRRR0001`` result decoded after ``RemoteRunDone``.
pub async fn submit_remote_run<F>(
    network: Network,
    ep: &Endpoint,
    home_addr: EndpointAddr,
    req: SubmitRemoteRunRequest,
    cancel: CancellationToken,
    mut on_event: F,
) -> std::result::Result<RemoteRunResult, BrokerError>
where
    F: FnMut(ClientEvent) -> std::result::Result<(), BrokerError>,
{
    let (bundle_len, bundle_sha256) = hash_scene(&req.bundle, || {
        on_event(ClientEvent::Progress(ProgressInfo {
            phase: ProgressPhase::Uploading,
            uploaded_bytes: 0,
            peer_bytes: 0,
            done: 0,
            total: 0,
        }))
    })
    .await?;
    let ext_meta: Vec<PackedExtMeta> = req
        .ext_bundles
        .iter()
        .map(|b| PackedExtMeta {
            id: b.id.clone(),
            target: b.target.clone(),
            len: b.bytes.len() as u64,
            sha256: sha256(&b.bytes),
        })
        .collect();
    let header = SubmitRemoteRunHeader {
        selection: req.selection,
        session: req.session,
        bundle_len,
        bundle_sha256,
        ext_bundles: ext_meta,
    };
    let conn = connect(network, ep, home_addr, CONNECT_TIMEOUT).await?;
    let (mut send, mut recv) = conn.open_bi().await.map_err(|e| map_conn_error(&e))?;
    send_request(
        &mut send,
        &RequestFrame::SubmitRemoteRun(Box::new(header)),
    )
    .await?;
    let (tag, body) = tokio::select! {
        _ = cancel.cancelled() => {
            let _ = send_request(&mut send, &RequestFrame::Cancel).await;
            conn.close(CLOSE_OK.into(), b"cancelled");
            return Err(BrokerError::new(BrokerErrorKind::Cancelled, "forwarded remote run cancelled"));
        }
        res = read_raw_frame(&mut recv) => res?,
    };
    match ResponseFrame::decode_body(tag, &body)
        .map_err(|e| BrokerError::new(BrokerErrorKind::InvalidRequest, e))?
    {
        ResponseFrame::UploadReady => {}
        ResponseFrame::Error(err) => {
            conn.close(CLOSE_OK.into(), b"end");
            return Err(err);
        }
        other => {
            conn.close(CLOSE_OK.into(), b"end");
            return Err(BrokerError::new(
                BrokerErrorKind::InvalidRequest,
                format!("expected UploadReady from Home, got {other:?}"),
            ));
        }
    }
    {
        let mut sent = 0u64;
        let mut last_beat = std::time::Instant::now();
        let mut emit_upload = |uploaded_bytes: u64| {
            on_event(ClientEvent::Progress(ProgressInfo {
                phase: ProgressPhase::Uploading,
                uploaded_bytes,
                peer_bytes: 0,
                done: 0,
                total: 0,
            }))
        };
        let upload = async {
            write_scene(
                &mut send,
                &req.bundle,
                bundle_len,
                &mut sent,
                &mut last_beat,
                &mut emit_upload,
            )
            .await?;
            for ext in &req.ext_bundles {
                write_bytes_with_progress(
                    &mut send,
                    &ext.bytes,
                    &mut sent,
                    &mut last_beat,
                    &mut emit_upload,
                )
                .await?;
            }
            Ok::<(), BrokerError>(())
        };
        tokio::select! {
            _ = cancel.cancelled() => {
                conn.close(CLOSE_OK.into(), b"cancelled");
                return Err(BrokerError::new(BrokerErrorKind::Cancelled, "forwarded remote run cancelled during upload"));
            }
            res = upload => res?,
        }
    }
    loop {
        let (tag, body) = tokio::select! {
            _ = cancel.cancelled() => {
                let _ = send_request(&mut send, &RequestFrame::Cancel).await;
                let _ = send.finish();
                conn.close(CLOSE_OK.into(), b"cancelled");
                return Err(BrokerError::new(BrokerErrorKind::Cancelled, "forwarded remote run cancelled"));
            }
            res = read_raw_frame(&mut recv) => res?,
        };
        let frame = ResponseFrame::decode_body(tag, &body)
            .map_err(|e| BrokerError::new(BrokerErrorKind::InvalidRequest, e))?;
        match frame {
            ResponseFrame::Accepted(info) => {
                if let Err(err) = on_event(ClientEvent::Accepted(info)) {
                    let _ = send_request(&mut send, &RequestFrame::Cancel).await;
                    conn.close(CLOSE_OK.into(), b"client error");
                    return Err(err);
                }
            }
            ResponseFrame::Progress(info) => {
                if let Err(err) = on_event(ClientEvent::Progress(info)) {
                    let _ = send_request(&mut send, &RequestFrame::Cancel).await;
                    conn.close(CLOSE_OK.into(), b"client error");
                    return Err(err);
                }
            }
            ResponseFrame::Diagnostic(msg) => {
                if let Err(err) = on_event(ClientEvent::Diagnostic(msg)) {
                    let _ = send_request(&mut send, &RequestFrame::Cancel).await;
                    conn.close(CLOSE_OK.into(), b"client error");
                    return Err(err);
                }
            }
            ResponseFrame::RemoteRunDone { len, sha256: expected } => {
                let (data, actual_sha) = tokio::select! {
                    _ = cancel.cancelled() => {
                        let _ = send_request(&mut send, &RequestFrame::Cancel).await;
                        conn.close(CLOSE_OK.into(), b"cancelled");
                        return Err(BrokerError::new(BrokerErrorKind::Cancelled, "forwarded remote run cancelled"));
                    }
                    res = recv_bytes_hashed(&mut recv, len) => res?,
                };
                if actual_sha != expected {
                    conn.close(CLOSE_OK.into(), b"corrupt result");
                    return Err(BrokerError::new(
                        BrokerErrorKind::RenderFailed,
                        format!(
                            "remote run result SHA-256 mismatch: expected {}, got {}",
                            hex::encode(expected),
                            hex::encode(actual_sha)
                        ),
                    ));
                }
                let result = RemoteRunResult::decode_le(&data).map_err(|e| {
                    BrokerError::new(
                        BrokerErrorKind::RenderFailed,
                        format!("invalid BRRR0001 remote run result: {e}"),
                    )
                })?;
                let _ = send.finish();
                conn.close(CLOSE_OK.into(), b"end");
                return Ok(result);
            }
            ResponseFrame::Error(err) => {
                let _ = send.finish();
                conn.close(CLOSE_OK.into(), b"end");
                return Err(err);
            }
            other => {
                conn.close(CLOSE_OK.into(), b"protocol");
                return Err(BrokerError::new(
                    BrokerErrorKind::InvalidRequest,
                    format!("unexpected frame from Home for remote run: {other:?}"),
                ));
            }
        }
    }
}

/// Submit a render against a pinned remote ``BRSP0001`` scene manifest with
/// zero scene bytes uploaded to Home.
pub async fn submit_remote_job<F>(
    network: Network,
    ep: &Endpoint,
    home_addr: EndpointAddr,
    req: SubmitRemoteJobRequest,
    cancel: CancellationToken,
    mut on_event: F,
) -> std::result::Result<SubmitOutcome, BrokerError>
where
    F: FnMut(ClientEvent) -> std::result::Result<(), BrokerError>,
{
    let pin_bytes = req.pin.encode_le().map_err(|e| {
        BrokerError::new(
            BrokerErrorKind::InvalidRequest,
            format!("cannot encode scene pin: {e}"),
        )
    })?;
    let header = SubmitRemoteJobHeader {
        selection: req.selection,
        scene_label: req.scene_label,
        spec: req.spec,
        pin_bytes,
    };
    let conn = connect(network, ep, home_addr, CONNECT_TIMEOUT).await?;
    let (mut send, mut recv) = conn.open_bi().await.map_err(|e| map_conn_error(&e))?;
    send_request(
        &mut send,
        &RequestFrame::SubmitRemoteJob(Box::new(header)),
    )
    .await?;
    let mut accepted: Option<AcceptedInfo> = None;
    loop {
        let (tag, body) = tokio::select! {
            _ = cancel.cancelled() => {
                let _ = send_request(&mut send, &RequestFrame::Cancel).await;
                let _ = send.finish();
                conn.close(CLOSE_OK.into(), b"cancelled");
                return Err(BrokerError::new(BrokerErrorKind::Cancelled, "forwarded remote-seeded render cancelled"));
            }
            res = read_raw_frame(&mut recv) => res?,
        };
        let frame = ResponseFrame::decode_body(tag, &body)
            .map_err(|e| BrokerError::new(BrokerErrorKind::InvalidRequest, e))?;
        match frame {
            ResponseFrame::Accepted(info) => {
                accepted = Some(info.clone());
                if let Err(err) = on_event(ClientEvent::Accepted(info)) {
                    let _ = send_request(&mut send, &RequestFrame::Cancel).await;
                    conn.close(CLOSE_OK.into(), b"client error");
                    return Err(err);
                }
            }
            ResponseFrame::Progress(info) => {
                if let Err(err) = on_event(ClientEvent::Progress(info)) {
                    let _ = send_request(&mut send, &RequestFrame::Cancel).await;
                    conn.close(CLOSE_OK.into(), b"client error");
                    return Err(err);
                }
            }
            ResponseFrame::Diagnostic(msg) => {
                if let Err(err) = on_event(ClientEvent::Diagnostic(msg)) {
                    let _ = send_request(&mut send, &RequestFrame::Cancel).await;
                    conn.close(CLOSE_OK.into(), b"client error");
                    return Err(err);
                }
            }
            ResponseFrame::VerifiedFrame(meta) => {
                let (data, actual_sha) = tokio::select! {
                    _ = cancel.cancelled() => {
                        let _ = send_request(&mut send, &RequestFrame::Cancel).await;
                        conn.close(CLOSE_OK.into(), b"cancelled");
                        return Err(BrokerError::new(BrokerErrorKind::Cancelled, "forwarded remote-seeded render cancelled"));
                    }
                    res = recv_bytes_hashed(&mut recv, meta.len) => res?,
                };
                if actual_sha != meta.sha256 {
                    let _ = send_request(&mut send, &RequestFrame::Cancel).await;
                    conn.close(CLOSE_OK.into(), b"corrupt frame");
                    return Err(BrokerError::new(
                        BrokerErrorKind::RenderFailed,
                        format!(
                            "verified frame {} SHA-256 mismatch: expected {}, got {}",
                            meta.unit.frame,
                            hex::encode(meta.sha256),
                            hex::encode(actual_sha)
                        ),
                    ));
                }
                if let Err(err) = on_event(ClientEvent::VerifiedFrame { meta, data }) {
                    let _ = send_request(&mut send, &RequestFrame::Cancel).await;
                    conn.close(CLOSE_OK.into(), b"client error");
                    return Err(err);
                }
            }
            ResponseFrame::Complete(complete) => {
                let _ = send.finish();
                conn.close(CLOSE_OK.into(), b"end");
                let accepted = accepted.ok_or_else(|| {
                    BrokerError::new(
                        BrokerErrorKind::InvalidRequest,
                        "Home sent Complete before Accepted",
                    )
                })?;
                return Ok(SubmitOutcome { accepted, complete });
            }
            ResponseFrame::Error(err) => {
                let _ = send.finish();
                conn.close(CLOSE_OK.into(), b"end");
                return Err(err);
            }
            other => {
                conn.close(CLOSE_OK.into(), b"protocol");
                return Err(BrokerError::new(
                    BrokerErrorKind::InvalidRequest,
                    format!("unexpected frame from Home: {other:?}"),
                ));
            }
        }
    }
}

/// Explicitly pull a pinned remote scene from Home's cloud broker to ``dest``.
pub async fn pull_remote_scene<F>(
    network: Network,
    ep: &Endpoint,
    home_addr: EndpointAddr,
    req: PullSceneRequest,
    cancel: CancellationToken,
    mut on_event: F,
) -> std::result::Result<PullSceneOutcome, BrokerError>
where
    F: FnMut(ClientEvent) -> std::result::Result<(), BrokerError>,
{
    let pin_bytes = req.pin.encode_le().map_err(|e| {
        BrokerError::new(
            BrokerErrorKind::InvalidRequest,
            format!("cannot encode scene pin: {e}"),
        )
    })?;
    let header = PullSceneHeader {
        selection: req.selection,
        session: req.session,
        pin_bytes,
    };
    let parent = req
        .dest
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    std::fs::create_dir_all(&parent).map_err(|e| {
        BrokerError::new(
            BrokerErrorKind::InvalidRequest,
            format!("cannot create destination directory: {e}"),
        )
    })?;
    let temp = tempfile::Builder::new()
        .prefix(".ba-pull-scene-")
        .tempfile_in(&parent)
        .map_err(|e| {
            BrokerError::new(
                BrokerErrorKind::Unavailable,
                format!("cannot create destination file: {e}"),
            )
        })?;
    let conn = connect(network, ep, home_addr, CONNECT_TIMEOUT).await?;
    let (mut send, mut recv) = conn.open_bi().await.map_err(|e| map_conn_error(&e))?;
    send_request(&mut send, &RequestFrame::PullScene(Box::new(header))).await?;
    let mut hasher = Sha256::new();
    let mut bytes = 0u64;
    let mut saw_end = false;
    loop {
        let (tag, body) = tokio::select! {
            _ = cancel.cancelled() => {
                let _ = send_request(&mut send, &RequestFrame::Cancel).await;
                let _ = send.finish();
                conn.close(CLOSE_OK.into(), b"cancelled");
                return Err(BrokerError::new(BrokerErrorKind::Cancelled, "pull-scene cancelled"));
            }
            res = read_raw_frame(&mut recv) => res?,
        };
        let frame = ResponseFrame::decode_body(tag, &body)
            .map_err(|e| BrokerError::new(BrokerErrorKind::InvalidRequest, e))?;
        match frame {
            ResponseFrame::Progress(info) => {
                if let Err(err) = on_event(ClientEvent::Progress(info)) {
                    let _ = send_request(&mut send, &RequestFrame::Cancel).await;
                    conn.close(CLOSE_OK.into(), b"client error");
                    return Err(err);
                }
            }
            ResponseFrame::SceneChunk { len } => {
                if len == 0 {
                    saw_end = true;
                    continue;
                }
                let (data, _sha) = tokio::select! {
                    _ = cancel.cancelled() => {
                        let _ = send_request(&mut send, &RequestFrame::Cancel).await;
                        conn.close(CLOSE_OK.into(), b"cancelled");
                        return Err(BrokerError::new(BrokerErrorKind::Cancelled, "pull-scene cancelled"));
                    }
                    res = recv_bytes_hashed(&mut recv, u64::from(len)) => res?,
                };
                hasher.update(&data);
                temp.as_file()
                    .write_all(&data)
                    .map_err(|e| {
                        BrokerError::new(
                            BrokerErrorKind::Unavailable,
                            format!("cannot write pulled scene: {e}"),
                        )
                    })?;
                bytes = bytes.checked_add(u64::from(len)).ok_or_else(|| {
                    BrokerError::new(BrokerErrorKind::InvalidRequest, "pull-scene size overflow")
                })?;
                if let Err(err) = on_event(ClientEvent::Progress(ProgressInfo {
                    phase: ProgressPhase::Running,
                    uploaded_bytes: bytes,
                    peer_bytes: 0,
                    done: 0,
                    total: 0,
                })) {
                    let _ = send_request(&mut send, &RequestFrame::Cancel).await;
                    conn.close(CLOSE_OK.into(), b"client error");
                    return Err(err);
                }
            }
            ResponseFrame::Complete(complete) => {
                let _ = send.finish();
                conn.close(CLOSE_OK.into(), b"end");
                if !saw_end && bytes == 0 {
                    return Err(BrokerError::new(
                        BrokerErrorKind::InvalidRequest,
                        "Home sent Complete before SceneChunk end marker",
                    ));
                }
                let _ = complete;
                let digest: [u8; 32] = hasher.finalize().into();
                if digest != req.pin.meta.raw_scene_sha256 {
                    return Err(BrokerError::new(
                        BrokerErrorKind::RenderFailed,
                        format!(
                            "pulled scene SHA-256 mismatch: expected {}, got {}",
                            hex::encode(req.pin.meta.raw_scene_sha256),
                            hex::encode(digest)
                        ),
                    ));
                }
                temp.as_file().sync_all().map_err(|e| {
                    BrokerError::new(
                        BrokerErrorKind::Unavailable,
                        format!("cannot sync pulled scene: {e}"),
                    )
                })?;
                temp.persist(&req.dest).map_err(|e| {
                    BrokerError::new(
                        BrokerErrorKind::Unavailable,
                        format!("cannot persist pulled scene: {}", e.error),
                    )
                })?;
                return Ok(PullSceneOutcome {
                    bytes,
                    sha256: digest,
                });
            }
            ResponseFrame::Error(err) => {
                let _ = send.finish();
                conn.close(CLOSE_OK.into(), b"end");
                return Err(err);
            }
            other => {
                conn.close(CLOSE_OK.into(), b"protocol");
                return Err(BrokerError::new(
                    BrokerErrorKind::InvalidRequest,
                    format!("unexpected frame from Home for pull-scene: {other:?}"),
                ));
            }
        }
    }
}
