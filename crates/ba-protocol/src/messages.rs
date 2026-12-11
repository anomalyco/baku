//! Request, response and progress envelopes used by the v2 wire protocol.

use crate::error::ErrorBody;
use crate::wire::deserialize_object;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;

/// The wire format's version, sent in every request as `protocol`. Bumped when the wire
/// changes (a new frame kind, error code or envelope shape), never for a release that leaves it
/// alone; a daemon refuses a request with another (or no) version, before running it
/// (`tests/wire_version.rs` fails until a wire change bumps it).
pub const PROTOCOL_VERSION: u32 = 4;

/// How often a daemon writes [`keepalive`] on a connection whose request it is still working on.
/// Clients therefore never bound how long a command runs (commands bound themselves: script.run's
/// timeout_ms, job.wait's); they only notice a daemon that went silent ([`SILENCE_LIMIT`]).
pub const KEEPALIVE_INTERVAL: std::time::Duration = std::time::Duration::from_millis(200);

/// How long a client waits for any frame before it takes the daemon for stopped (hung, killed,
/// or the socket half-dead). Keepalives come from the connection's own thread, which runs
/// whatever the daemon's Blender thread does, so 150 missed in a row (30 s) means the process is
/// not running; the margin covers a heavily loaded, niced machine stalling a thread for seconds.
/// Internal: no setting changes it.
pub const SILENCE_LIMIT: std::time::Duration =
    std::time::Duration::from_millis(KEEPALIVE_INTERVAL.as_millis() as u64 * 150);

/// The keepalive frame: `{"keepalive": true}`. [`Response::read`] skips it.
pub fn keepalive() -> Value {
    serde_json::json!({"keepalive": true})
}

#[derive(Debug, Clone, Serialize)]
pub struct Request {
    pub id: Option<String>,
    pub cmd: String,
    pub params: Value,
    pub token: Option<String>,
    /// The sender's [`PROTOCOL_VERSION`]; 0 when the request carried none.
    pub protocol: u32,
}

/// Mirror of `Request` used to derive field parsing; `Deserialize` below only
/// accepts a JSON object, not serde's struct-from-array form.
#[derive(Deserialize)]
struct RequestRepr {
    #[serde(default)]
    id: Option<String>,
    cmd: String,
    #[serde(default)]
    params: Value,
    #[serde(default)]
    token: Option<String>,
    #[serde(default)]
    protocol: u32,
}

impl From<RequestRepr> for Request {
    fn from(repr: RequestRepr) -> Self {
        Self {
            id: repr.id,
            cmd: repr.cmd,
            params: repr.params,
            token: repr.token,
            protocol: repr.protocol,
        }
    }
}

impl<'de> Deserialize<'de> for Request {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserialize_object::<D, Self, RequestRepr>(deserializer, "request")
    }
}

impl Request {
    pub fn new(cmd: impl Into<String>, params: Value) -> Self {
        Self {
            id: None,
            cmd: cmd.into(),
            params,
            token: None,
            protocol: PROTOCOL_VERSION,
        }
    }

    pub fn with_id(mut self, id: impl Into<String>) -> Self {
        self.id = Some(id.into());
        self
    }

    pub fn with_token(mut self, token: impl Into<String>) -> Self {
        self.token = Some(token.into());
        self
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Response {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    pub ok: bool,
    pub ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<ErrorBody>,
    /// Commit of the daemon build that answered; absent from daemons older than the field,
    /// which clients report as a stale daemon instead of blocking.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub build: Option<String>,
}

/// Mirror of `Response` for field parsing; see `RequestRepr`.
#[derive(Deserialize)]
struct ResponseRepr {
    #[serde(default)]
    id: Option<String>,
    ok: bool,
    ms: f64,
    #[serde(default)]
    result: Option<Value>,
    #[serde(default)]
    error: Option<ErrorBody>,
    #[serde(default)]
    build: Option<String>,
}

impl From<ResponseRepr> for Response {
    fn from(repr: ResponseRepr) -> Self {
        Self {
            id: repr.id,
            ok: repr.ok,
            ms: repr.ms,
            result: repr.result,
            error: repr.error,
            build: repr.build,
        }
    }
}

impl<'de> Deserialize<'de> for Response {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserialize_object::<D, Self, ResponseRepr>(deserializer, "response")
    }
}

impl Response {
    /// Read the response to a request just written: keepalive frames before it are skipped,
    /// other frames without `ok` are ProgressEvents (job.wait stream_progress) and go to
    /// `progress`. `Ok(None)` when the peer closed the stream cleanly before responding.
    pub fn read<R: std::io::Read>(
        r: &mut R,
        progress: &mut dyn FnMut(Value),
    ) -> std::io::Result<Option<Self>> {
        Self::read_heard(r, progress, &mut || {})
    }

    /// [`Response::read`], also calling `heard` on each keepalive: the daemon is still working.
    pub fn read_heard<R: std::io::Read>(
        r: &mut R,
        progress: &mut dyn FnMut(Value),
        heard: &mut dyn FnMut(),
    ) -> std::io::Result<Option<Self>> {
        loop {
            let Some(frame) = crate::framing::read_frame::<_, Value>(r)? else {
                return Ok(None);
            };
            if frame.get("ok").is_none() {
                if frame.get("keepalive").is_some() {
                    heard();
                } else {
                    progress(frame);
                }
                continue;
            }
            return serde_json::from_value(frame)
                .map(Some)
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e));
        }
    }

    pub fn ok(id: Option<String>, result: Value, ms: f64) -> Self {
        Self {
            id,
            ok: true,
            ms: round_ms(ms),
            result: Some(result),
            error: None,
            build: None,
        }
    }

    pub fn err(id: Option<String>, error: ErrorBody, ms: f64) -> Self {
        Self {
            id,
            ok: false,
            ms: round_ms(ms),
            result: None,
            error: Some(error),
            build: None,
        }
    }

    /// The same response carrying the build of the daemon that produced it.
    pub fn with_build(mut self, build: impl Into<String>) -> Self {
        self.build = Some(build.into());
        self
    }

    /// True for a successful response.
    pub fn is_ok(&self) -> bool {
        self.ok && self.error.is_none()
    }

    /// Error code if this response is an error.
    pub fn error_code(&self) -> Option<crate::error::ErrorCode> {
        self.error.as_ref().map(|e| e.code)
    }
}

fn round_ms(ms: f64) -> f64 {
    if ms.is_finite() {
        (ms * 1000.0).round() / 1000.0
    } else {
        0.0
    }
}

/// Lifecycle of a daemon background job.
///
/// Serialized as lowercase snake_case: queued, running, succeeded, failed,
/// cancelled, timed_out. Completed is accepted as an alias for succeeded when
/// deserializing older records.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobStatus {
    #[default]
    Queued,
    Running,
    #[serde(alias = "completed", alias = "done")]
    Succeeded,
    Failed,
    Cancelled,
    TimedOut,
}

impl JobStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Running => "running",
            Self::Succeeded => "succeeded",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
            Self::TimedOut => "timed_out",
        }
    }

    /// True when the job will not change state again.
    pub fn is_terminal(self) -> bool {
        matches!(
            self,
            Self::Succeeded | Self::Failed | Self::Cancelled | Self::TimedOut
        )
    }

    /// True while the job is queued or actively running.
    pub fn is_active(self) -> bool {
        matches!(self, Self::Queued | Self::Running)
    }
}

impl std::fmt::Display for JobStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Live per-frame progress for a long-running job.
///
/// progress is a 0.0..=1.0 fraction; frames_done/total_frames are authoritative
/// counters and frame is the Blender frame currently being rendered.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ProgressEvent {
    pub job_id: String,
    pub frame: i32,
    pub frames_done: i32,
    pub total_frames: i32,
    pub progress: f32,
    pub stage: String,
}

/// Mirror of `ProgressEvent` for field parsing; see `RequestRepr`.
#[derive(Deserialize)]
struct ProgressEventRepr {
    job_id: String,
    frame: i32,
    frames_done: i32,
    total_frames: i32,
    progress: f32,
    stage: String,
}

impl From<ProgressEventRepr> for ProgressEvent {
    fn from(repr: ProgressEventRepr) -> Self {
        Self {
            job_id: repr.job_id,
            frame: repr.frame,
            frames_done: repr.frames_done,
            total_frames: repr.total_frames,
            progress: repr.progress,
            stage: repr.stage,
        }
    }
}

impl<'de> Deserialize<'de> for ProgressEvent {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserialize_object::<D, Self, ProgressEventRepr>(deserializer, "progress event")
    }
}

impl ProgressEvent {
    /// Build an event, deriving and clamping progress from the frame counters.
    pub fn new(
        job_id: impl Into<String>,
        frame: i32,
        frames_done: i32,
        total_frames: i32,
        stage: impl Into<String>,
    ) -> Self {
        let progress = if total_frames > 0 {
            (frames_done as f32 / total_frames as f32).clamp(0.0, 1.0)
        } else {
            0.0
        };
        Self {
            job_id: job_id.into(),
            frame,
            frames_done,
            total_frames,
            progress,
            stage: stage.into(),
        }
    }

    /// Progress as a percentage in 0.0..=100.0.
    pub fn percent(&self) -> f32 {
        (self.progress * 100.0).clamp(0.0, 100.0)
    }

    /// True once every frame in the range has been processed.
    pub fn is_complete(&self) -> bool {
        self.total_frames > 0 && self.frames_done >= self.total_frames
    }
}
