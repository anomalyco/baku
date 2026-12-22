//! Zero-JSON binary flight recorder (`BPRF` v1 `.bperf`).
//!
//! Each process (`baku-ui`, `ba-daemon`, `ba-cycles-worker`, `ba-farm`) keeps an
//! in-memory 4 MiB lock-free ring buffer (`65,536` fixed 64-byte binary span
//! records, zero syscalls and zero allocations on the hot path) and flushes raw
//! binary `BPRF\x01\x00\x00\x00` batches to
//! `<runtime>/logs/perf-<role>-<session>-<pid>.bperf` on:
//! 1. Clean shutdown (`FlushTrigger::Shutdown`),
//! 2. Explicit diagnostic dump (`FlushTrigger::Explicit`), or
//! 3. Automatic anomaly trigger (`ui.frame > 33 ms`, input-to-photon `> 50 ms`,
//!    or daemon action `> 100 ms`), dumping the last 5 seconds of raw spans.

use std::fs::{self, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// Magic bytes of a `.bperf` binary flight-recorder stream.
pub const BPRF_MAGIC: [u8; 4] = *b"BPRF";

/// Format version (`1` -> `BPRF\x01\x00\x00\x00`).
pub const BPRF_VERSION: u32 = 1;

/// Fixed byte width of every `BperfHeader` and every `PerfSpan`.
pub const RECORD_BYTES: usize = 64;

/// Number of spans in the per-process 4 MiB ring (`65,536 * 64 == 4,194,304` bytes).
pub const RING_CAPACITY: usize = 65_536;
const RING_MASK: u64 = (RING_CAPACITY as u64) - 1;

/// Anomaly lookback window flushed automatically (`5` seconds in nanoseconds).
pub const ANOMALY_WINDOW_NS: u64 = 5_000_000_000;

/// Minimum cooldown between automatic anomaly disk dumps (`1` second in nanoseconds).
const ANOMALY_COOLDOWN_NS: u64 = 1_000_000_000;

/// Anomaly thresholds in microseconds.
pub const THRESHOLD_FRAME_US: u32 = 33_000;
pub const THRESHOLD_INPUT_PHOTON_US: u32 = 50_000;
pub const THRESHOLD_ACTION_US: u32 = 100_000;

/// Span flags (`PerfSpan::flags`).
pub const FLAG_ANOMALY: u8 = 1 << 0;
pub const FLAG_CACHE_HIT: u8 = 1 << 1;
pub const FLAG_ERROR: u8 = 1 << 2;
pub const FLAG_COALESCED: u8 = 1 << 3;
pub const FLAG_REGION_FD: u8 = 1 << 4;
pub const FLAG_POOL_SLOT: u8 = 1 << 5;

/// Canonical process roles (`PerfSpan::role` and `BperfHeader::role`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum PerfRole {
    Ui = 1,
    Daemon = 2,
    CyclesWorker = 3,
    Farm = 4,
}

impl PerfRole {
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            1 => Some(Self::Ui),
            2 => Some(Self::Daemon),
            3 => Some(Self::CyclesWorker),
            4 => Some(Self::Farm),
            _ => None,
        }
    }

    pub const fn slug(self) -> &'static str {
        match self {
            Self::Ui => "ui",
            Self::Daemon => "daemon",
            Self::CyclesWorker => "cycles-worker",
            Self::Farm => "farm",
        }
    }
}

/// Reason a `.bperf` batch was flushed to disk.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FlushTrigger {
    Shutdown = 0,
    Explicit = 1,
    AnomalyFrame33Ms = 2,
    AnomalyInput50Ms = 3,
    AnomalyAction100Ms = 4,
}

impl FlushTrigger {
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Shutdown),
            1 => Some(Self::Explicit),
            2 => Some(Self::AnomalyFrame33Ms),
            3 => Some(Self::AnomalyInput50Ms),
            4 => Some(Self::AnomalyAction100Ms),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Shutdown => "shutdown",
            Self::Explicit => "explicit",
            Self::AnomalyFrame33Ms => "anomaly_frame_gt_33ms",
            Self::AnomalyInput50Ms => "anomaly_input_gt_50ms",
            Self::AnomalyAction100Ms => "anomaly_action_gt_100ms",
        }
    }
}

/// Canonical `u16` span kind identifiers shared across Rust and Blood (`baku-ui`).
pub mod kinds {
    pub const UI_FRAME: u16 = 0x0101;
    pub const UI_MODE_SWITCH: u16 = 0x0102;
    pub const UI_CLIP_SELECT: u16 = 0x0103;
    pub const UI_PLAYBACK_FRAME: u16 = 0x0104;
    pub const UI_DRAG_HANDLE: u16 = 0x0105;
    pub const UI_BKU2_RX: u16 = 0x0106;
    pub const UI_BKU2_TX: u16 = 0x0107;
    pub const UI_GPU_UPLOAD: u16 = 0x0108;
    pub const UI_BMOT_DECODE: u16 = 0x0109;

    pub const DAEMON_ACTION: u16 = 0x0201;
    pub const DAEMON_IK_SOLVE: u16 = 0x0202;
    pub const DAEMON_BMOT_CHUNK: u16 = 0x0203;
    pub const DAEMON_BSG1_PUBLISH: u16 = 0x0204;
    pub const DAEMON_GET_BLOBS: u16 = 0x0205;
    pub const DAEMON_EXT_PANEL: u16 = 0x0206;
    pub const DAEMON_EXT_OVERLAY: u16 = 0x0207;
    pub const DAEMON_EXT_INVOKE: u16 = 0x0208;
    pub const DAEMON_CLIP_SELECT: u16 = 0x0209;

    pub const CYCLES_PROGRESSIVE_PASS: u16 = 0x0301;
    pub const FARM_QUIC_STREAM: u16 = 0x0401;

    pub fn name(kind: u16) -> &'static str {
        match kind {
            UI_FRAME => "ui.frame",
            UI_MODE_SWITCH => "ui.mode_switch",
            UI_CLIP_SELECT => "ui.clip_select",
            UI_PLAYBACK_FRAME => "ui.playback_frame",
            UI_DRAG_HANDLE => "ui.drag_handle",
            UI_BKU2_RX => "ui.bku2_rx",
            UI_BKU2_TX => "ui.bku2_tx",
            UI_GPU_UPLOAD => "ui.gpu_upload",
            UI_BMOT_DECODE => "ui.bmot_decode",
            DAEMON_ACTION => "daemon.action",
            DAEMON_IK_SOLVE => "daemon.ik_solve",
            DAEMON_BMOT_CHUNK => "daemon.bmot_chunk",
            DAEMON_BSG1_PUBLISH => "daemon.bsg1_publish",
            DAEMON_GET_BLOBS => "daemon.get_blobs",
            DAEMON_EXT_PANEL => "daemon.ext_panel",
            DAEMON_EXT_OVERLAY => "daemon.ext_overlay",
            DAEMON_EXT_INVOKE => "daemon.ext_invoke",
            DAEMON_CLIP_SELECT => "daemon.clip_select",
            CYCLES_PROGRESSIVE_PASS => "cycles.progressive_pass",
            FARM_QUIC_STREAM => "farm.quic_stream",
            _ => "custom.span",
        }
    }

    pub const fn anomaly_threshold_us(kind: u16) -> Option<(u32, super::FlushTrigger)> {
        match kind {
            UI_FRAME | UI_PLAYBACK_FRAME => {
                Some((super::THRESHOLD_FRAME_US, super::FlushTrigger::AnomalyFrame33Ms))
            }
            UI_DRAG_HANDLE => Some((
                super::THRESHOLD_INPUT_PHOTON_US,
                super::FlushTrigger::AnomalyInput50Ms,
            )),
            DAEMON_ACTION | DAEMON_EXT_INVOKE | DAEMON_CLIP_SELECT => Some((
                super::THRESHOLD_ACTION_US,
                super::FlushTrigger::AnomalyAction100Ms,
            )),
            _ => None,
        }
    }
}

/// Fixed 64-byte binary span struct (`size_of::<PerfSpan>() == 64`).
///
/// Exact packed little-endian byte layout:
/// - `[0..8]`   `trace_id: u64`
/// - `[8..16]`  `req_id: u64`
/// - `[16..24]` `start_mono_ns: u64`
/// - `[24..28]` `dur_us: u32`
/// - `[28..32]` `bytes: u32`
/// - `[32..34]` `kind: u16`
/// - `[34]`     `role: u8`
/// - `[35]`     `flags: u8`
/// - `[36..40]` `arg0: u32`
/// - `[40..44]` `arg1: u32`
/// - `[44..64]` `aux: [u8; 20]` (20-byte tail padding total struct to exact 64 bytes)
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PerfSpan {
    pub trace_id: u64,
    pub req_id: u64,
    pub start_mono_ns: u64,
    pub dur_us: u32,
    pub bytes: u32,
    pub kind: u16,
    pub role: u8,
    pub flags: u8,
    pub arg0: u32,
    pub arg1: u32,
    pub aux: [u8; 20],
}

const _: () = assert!(std::mem::size_of::<PerfSpan>() == RECORD_BYTES);

impl Default for PerfSpan {
    fn default() -> Self {
        Self {
            trace_id: 0,
            req_id: 0,
            start_mono_ns: 0,
            dur_us: 0,
            bytes: 0,
            kind: 0,
            role: PerfRole::Daemon.as_u8(),
            flags: 0,
            arg0: 0,
            arg1: 0,
            aux: [0u8; 20],
        }
    }
}

impl PerfSpan {
    pub fn with_aux_str(mut self, label: &str) -> Self {
        self.aux = encode_fixed_str::<20>(label);
        self
    }

    pub fn aux_str(&self) -> &str {
        decode_fixed_str(&self.aux)
    }

    pub fn to_bytes(&self) -> [u8; RECORD_BYTES] {
        let mut out = [0u8; RECORD_BYTES];
        out[0..8].copy_from_slice(&self.trace_id.to_le_bytes());
        out[8..16].copy_from_slice(&self.req_id.to_le_bytes());
        out[16..24].copy_from_slice(&self.start_mono_ns.to_le_bytes());
        out[24..28].copy_from_slice(&self.dur_us.to_le_bytes());
        out[28..32].copy_from_slice(&self.bytes.to_le_bytes());
        out[32..34].copy_from_slice(&self.kind.to_le_bytes());
        out[34] = self.role;
        out[35] = self.flags;
        out[36..40].copy_from_slice(&self.arg0.to_le_bytes());
        out[40..44].copy_from_slice(&self.arg1.to_le_bytes());
        out[44..64].copy_from_slice(&self.aux);
        out
    }

    pub fn from_bytes(b: &[u8; RECORD_BYTES]) -> Self {
        let mut aux = [0u8; 20];
        aux.copy_from_slice(&b[44..64]);
        Self {
            trace_id: u64::from_le_bytes(b[0..8].try_into().unwrap()),
            req_id: u64::from_le_bytes(b[8..16].try_into().unwrap()),
            start_mono_ns: u64::from_le_bytes(b[16..24].try_into().unwrap()),
            dur_us: u32::from_le_bytes(b[24..28].try_into().unwrap()),
            bytes: u32::from_le_bytes(b[28..32].try_into().unwrap()),
            kind: u16::from_le_bytes(b[32..34].try_into().unwrap()),
            role: b[34],
            flags: b[35],
            arg0: u32::from_le_bytes(b[36..40].try_into().unwrap()),
            arg1: u32::from_le_bytes(b[40..44].try_into().unwrap()),
            aux,
        }
    }

    fn to_words(self) -> [u64; 8] {
        let b = self.to_bytes();
        [
            u64::from_le_bytes(b[0..8].try_into().unwrap()),
            u64::from_le_bytes(b[8..16].try_into().unwrap()),
            u64::from_le_bytes(b[16..24].try_into().unwrap()),
            u64::from_le_bytes(b[24..32].try_into().unwrap()),
            u64::from_le_bytes(b[32..40].try_into().unwrap()),
            u64::from_le_bytes(b[40..48].try_into().unwrap()),
            u64::from_le_bytes(b[48..56].try_into().unwrap()),
            u64::from_le_bytes(b[56..64].try_into().unwrap()),
        ]
    }

    fn from_words(w: [u64; 8]) -> Self {
        let mut b = [0u8; RECORD_BYTES];
        for (i, word) in w.into_iter().enumerate() {
            b[i * 8..(i + 1) * 8].copy_from_slice(&word.to_le_bytes());
        }
        Self::from_bytes(&b)
    }
}

/// Fixed 64-byte batch header preceding a slice of `span_count` 64-byte `PerfSpan`s.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BperfHeader {
    pub version: u32,
    pub role: PerfRole,
    pub trigger: FlushTrigger,
    pub pid: u32,
    pub wall_epoch_ns: u64,
    pub mono_base_ns: u64,
    pub span_count: u64,
    pub dropped_spans: u64,
    pub session_tag: [u8; 16],
}

impl BperfHeader {
    pub fn session_str(&self) -> &str {
        decode_fixed_str(&self.session_tag)
    }

    pub fn to_bytes(&self) -> [u8; RECORD_BYTES] {
        let mut out = [0u8; RECORD_BYTES];
        out[0..4].copy_from_slice(&BPRF_MAGIC);
        out[4..8].copy_from_slice(&self.version.to_le_bytes());
        out[8] = self.role.as_u8();
        out[9] = self.trigger.as_u8();
        out[10..12].copy_from_slice(&0u16.to_le_bytes());
        out[12..16].copy_from_slice(&self.pid.to_le_bytes());
        out[16..24].copy_from_slice(&self.wall_epoch_ns.to_le_bytes());
        out[24..32].copy_from_slice(&self.mono_base_ns.to_le_bytes());
        out[32..40].copy_from_slice(&self.span_count.to_le_bytes());
        out[40..48].copy_from_slice(&self.dropped_spans.to_le_bytes());
        out[48..64].copy_from_slice(&self.session_tag);
        out
    }

    pub fn from_bytes(b: &[u8; RECORD_BYTES]) -> io::Result<Self> {
        if b[0..4] != BPRF_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid BPRF magic",
            ));
        }
        let version = u32::from_le_bytes(b[4..8].try_into().unwrap());
        if version != BPRF_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported BPRF version {version}"),
            ));
        }
        let role = PerfRole::from_u8(b[8]).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unknown BPRF role {}", b[8]),
            )
        })?;
        let trigger = FlushTrigger::from_u8(b[9]).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unknown BPRF trigger {}", b[9]),
            )
        })?;
        if u16::from_le_bytes(b[10..12].try_into().unwrap()) != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "non-zero BPRF header reserved bytes",
            ));
        }
        let mut session_tag = [0u8; 16];
        session_tag.copy_from_slice(&b[48..64]);
        Ok(Self {
            version,
            role,
            trigger,
            pid: u32::from_le_bytes(b[12..16].try_into().unwrap()),
            wall_epoch_ns: u64::from_le_bytes(b[16..24].try_into().unwrap()),
            mono_base_ns: u64::from_le_bytes(b[24..32].try_into().unwrap()),
            span_count: u64::from_le_bytes(b[32..40].try_into().unwrap()),
            dropped_spans: u64::from_le_bytes(b[40..48].try_into().unwrap()),
            session_tag,
        })
    }
}

/// Decoded batch from a `.bperf` file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BperfBatch {
    pub header: BperfHeader,
    pub spans: Vec<PerfSpan>,
}

struct Slot {
    stamp: AtomicU64,
    words: [AtomicU64; 8],
}

impl Slot {
    fn empty() -> Self {
        Self {
            stamp: AtomicU64::new(0),
            words: [
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
            ],
        }
    }
}

struct OutputConfig {
    runtime_dir: PathBuf,
    session: String,
}

/// Lock-free 65,536-entry (4 MiB payload) binary span ring buffer.
pub struct PerfRing {
    origin: Instant,
    wall_origin_ns: u64,
    role: AtomicU8,
    write_seq: AtomicU64,
    flushed_seq: AtomicU64,
    last_anomaly_ns: AtomicU64,
    dumping: AtomicBool,
    slots: Box<[Slot]>,
    config: Mutex<Option<OutputConfig>>,
    flush_lock: Mutex<()>,
}

impl PerfRing {
    pub fn new(role: PerfRole) -> Self {
        let mut vec = Vec::with_capacity(RING_CAPACITY);
        for _ in 0..RING_CAPACITY {
            vec.push(Slot::empty());
        }
        let wall_origin_ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos().min(u128::from(u64::MAX)) as u64);
        Self {
            origin: Instant::now(),
            wall_origin_ns,
            role: AtomicU8::new(role.as_u8()),
            write_seq: AtomicU64::new(0),
            flushed_seq: AtomicU64::new(0),
            last_anomaly_ns: AtomicU64::new(0),
            dumping: AtomicBool::new(false),
            slots: vec.into_boxed_slice(),
            config: Mutex::new(None),
            flush_lock: Mutex::new(()),
        }
    }

    /// Monotonic nanoseconds since process ring creation.
    #[inline]
    pub fn mono_ns(&self) -> u64 {
        self.origin.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64
    }

    /// Configure the `<runtime>/logs/perf-<role>-<session>-<pid>.bperf` destination.
    pub fn configure(&self, role: PerfRole, runtime_dir: impl Into<PathBuf>, session: &str) {
        self.role.store(role.as_u8(), Ordering::Relaxed);
        let clean = sanitize_session(session);
        let mut guard = self.config.lock().unwrap_or_else(|e| e.into_inner());
        *guard = Some(OutputConfig {
            runtime_dir: runtime_dir.into(),
            session: clean,
        });
    }

    pub fn role(&self) -> PerfRole {
        PerfRole::from_u8(self.role.load(Ordering::Relaxed)).unwrap_or(PerfRole::Daemon)
    }

    pub fn output_path(&self) -> Option<PathBuf> {
        let guard = self.config.lock().unwrap_or_else(|e| e.into_inner());
        let cfg = guard.as_ref()?;
        let role = self.role();
        let pid = std::process::id();
        Some(
            cfg.runtime_dir
                .join("logs")
                .join(format!("perf-{}-{}-{pid}.bperf", role.slug(), cfg.session)),
        )
    }

    /// Record a span into the lock-free ring (`~30-50 ns`, zero syscalls on normal path).
    /// Automatically triggers a rate-limited 5-second raw `.bperf` dump on latency anomalies.
    #[inline]
    pub fn record(&self, mut span: PerfSpan) {
        if span.role == 0 {
            span.role = self.role.load(Ordering::Relaxed);
        }
        if span.start_mono_ns == 0 {
            let now = self.mono_ns();
            span.start_mono_ns = now.saturating_sub(u64::from(span.dur_us) * 1_000);
        }
        let anomaly_trigger = kinds::anomaly_threshold_us(span.kind).and_then(|(limit, trig)| {
            if span.dur_us > limit {
                span.flags |= FLAG_ANOMALY;
                Some(trig)
            } else {
                None
            }
        });

        let seq = self.write_seq.fetch_add(1, Ordering::Relaxed);
        let slot = &self.slots[(seq & RING_MASK) as usize];
        let odd = (seq << 1) | 1;
        let even = (seq + 1) << 1;
        slot.stamp.store(odd, Ordering::Release);
        let words = span.to_words();
        for (dst, val) in slot.words.iter().zip(words) {
            dst.store(val, Ordering::Relaxed);
        }
        slot.stamp.store(even, Ordering::Release);

        if let Some(trigger) = anomaly_trigger {
            self.maybe_flush_anomaly(trigger);
        }
    }

    fn maybe_flush_anomaly(&self, trigger: FlushTrigger) {
        let now = self.mono_ns();
        let prev = self.last_anomaly_ns.load(Ordering::Relaxed);
        if prev != 0 && now.saturating_sub(prev) < ANOMALY_COOLDOWN_NS {
            return;
        }
        if self
            .dumping
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
            .is_err()
        {
            return;
        }
        self.last_anomaly_ns.store(now, Ordering::Relaxed);
        let cutoff = now.saturating_sub(ANOMALY_WINDOW_NS);
        let _ = self.flush_window(trigger, Some(cutoff));
        self.dumping.store(false, Ordering::Release);
    }

    /// Snapshot consistent spans currently in the ring since `flushed_seq` (or within `min_mono_ns`).
    pub fn drain_snapshot(&self, min_mono_ns: Option<u64>, advance_cursor: bool) -> (Vec<PerfSpan>, u64) {
        let head = self.write_seq.load(Ordering::Acquire);
        let oldest_available = head.saturating_sub(RING_CAPACITY as u64);
        let prev_flushed = self.flushed_seq.load(Ordering::Acquire);
        let start_seq = if min_mono_ns.is_some() {
            oldest_available
        } else {
            prev_flushed.max(oldest_available)
        };
        let dropped = if prev_flushed < oldest_available {
            oldest_available - prev_flushed
        } else {
            0
        };
        if advance_cursor {
            let _ = self.flushed_seq.fetch_max(head, Ordering::AcqRel);
        }
        let mut out = Vec::with_capacity((head.saturating_sub(start_seq)) as usize);
        for seq in start_seq..head {
            let slot = &self.slots[(seq & RING_MASK) as usize];
            let expected_even = (seq + 1) << 1;
            let s1 = slot.stamp.load(Ordering::Acquire);
            if s1 != expected_even {
                continue;
            }
            let mut words = [0u64; 8];
            for (i, w) in slot.words.iter().enumerate() {
                words[i] = w.load(Ordering::Relaxed);
            }
            let s2 = slot.stamp.load(Ordering::Acquire);
            if s2 != expected_even {
                continue;
            }
            let span = PerfSpan::from_words(words);
            if let Some(min_ns) = min_mono_ns
                && span.start_mono_ns < min_ns
            {
                continue;
            }
            out.push(span);
        }
        (out, dropped)
    }

    /// Flush unread spans (or 5 s anomaly window) to the configured `.bperf` file.
    pub fn flush(&self, trigger: FlushTrigger) -> io::Result<Option<PathBuf>> {
        self.flush_window(trigger, None)
    }

    pub fn flush_window(
        &self,
        trigger: FlushTrigger,
        min_mono_ns: Option<u64>,
    ) -> io::Result<Option<PathBuf>> {
        let _serialize = self.flush_lock.lock().unwrap_or_else(|e| e.into_inner());
        let (path, session) = {
            let guard = self.config.lock().unwrap_or_else(|e| e.into_inner());
            let Some(cfg) = guard.as_ref() else {
                return Ok(None);
            };
            let role = self.role();
            let pid = std::process::id();
            (
                cfg.runtime_dir
                    .join("logs")
                    .join(format!("perf-{}-{}-{pid}.bperf", role.slug(), cfg.session)),
                cfg.session.clone(),
            )
        };
        let advance = min_mono_ns.is_none();
        let (spans, dropped) = self.drain_snapshot(min_mono_ns, advance);
        if spans.is_empty() && trigger != FlushTrigger::Explicit && trigger != FlushTrigger::Shutdown {
            return Ok(Some(path));
        }
        write_batch_to_path(
            &path,
            self.role(),
            trigger,
            &session,
            self.wall_origin_ns,
            0,
            dropped,
            &spans,
        )?;
        Ok(Some(path))
    }
}

/// Append one `BPRF` v1 batch header + raw 64-byte spans to `path`.
#[allow(clippy::too_many_arguments)]
pub fn write_batch_to_path(
    path: &Path,
    role: PerfRole,
    trigger: FlushTrigger,
    session: &str,
    wall_epoch_ns: u64,
    mono_base_ns: u64,
    dropped_spans: u64,
    spans: &[PerfSpan],
) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let header = BperfHeader {
        version: BPRF_VERSION,
        role,
        trigger,
        pid: std::process::id(),
        wall_epoch_ns,
        mono_base_ns,
        span_count: spans.len() as u64,
        dropped_spans,
        session_tag: encode_fixed_str::<16>(session),
    };
    let mut buf = Vec::with_capacity(RECORD_BYTES * (1 + spans.len()));
    buf.extend_from_slice(&header.to_bytes());
    for span in spans {
        buf.extend_from_slice(&span.to_bytes());
    }
    let mut file = OpenOptions::new().create(true).append(true).open(path)?;
    file.write_all(&buf)?;
    file.flush()
}

/// Read all `BPRF` v1 batches from a `.bperf` byte slice.
pub fn decode_bperf_bytes(mut bytes: &[u8]) -> io::Result<Vec<BperfBatch>> {
    if !bytes.len().is_multiple_of(RECORD_BYTES) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "corrupt .bperf length {} (not a multiple of 64 bytes)",
                bytes.len()
            ),
        ));
    }
    let mut batches = Vec::new();
    while !bytes.is_empty() {
        let hdr_bytes: &[u8; RECORD_BYTES] = bytes[..RECORD_BYTES].try_into().unwrap();
        let header = BperfHeader::from_bytes(hdr_bytes)?;
        bytes = &bytes[RECORD_BYTES..];
        let count = usize::try_from(header.span_count).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidData, "BPRF span_count overflow")
        })?;
        let need = count.checked_mul(RECORD_BYTES).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "BPRF span byte overflow")
        })?;
        if bytes.len() < need {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated BPRF span slice",
            ));
        }
        let mut spans = Vec::with_capacity(count);
        for chunk in bytes[..need].chunks_exact(RECORD_BYTES) {
            let arr: &[u8; RECORD_BYTES] = chunk.try_into().unwrap();
            spans.push(PerfSpan::from_bytes(arr));
        }
        bytes = &bytes[need..];
        batches.push(BperfBatch { header, spans });
    }
    Ok(batches)
}

/// Read all `BPRF` v1 batches from a `.bperf` file on disk.
pub fn read_bperf_file(path: &Path) -> io::Result<Vec<BperfBatch>> {
    let mut file = fs::File::open(path)?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;
    decode_bperf_bytes(&bytes)
}

/// Process-global 4 MiB flight recorder.
pub fn global() -> &'static PerfRing {
    static GLOBAL: OnceLock<PerfRing> = OnceLock::new();
    GLOBAL.get_or_init(|| PerfRing::new(PerfRole::Daemon))
}

/// RAII span timer that records into [`global()`] on drop.
pub struct SpanGuard {
    trace_id: u64,
    req_id: u64,
    start_mono_ns: u64,
    kind: u16,
    flags: u8,
    bytes: u32,
    arg0: u32,
    arg1: u32,
    aux: [u8; 20],
}

impl SpanGuard {
    #[inline]
    pub fn start(kind: u16, trace_id: u64, req_id: u64) -> Self {
        Self {
            trace_id,
            req_id,
            start_mono_ns: global().mono_ns(),
            kind,
            flags: 0,
            bytes: 0,
            arg0: 0,
            arg1: 0,
            aux: [0u8; 20],
        }
    }

    #[inline]
    pub fn set_bytes(&mut self, bytes: u32) {
        self.bytes = bytes;
    }

    #[inline]
    pub fn add_flags(&mut self, flags: u8) {
        self.flags |= flags;
    }

    #[inline]
    pub fn set_args(&mut self, arg0: u32, arg1: u32) {
        self.arg0 = arg0;
        self.arg1 = arg1;
    }

    #[inline]
    pub fn set_label(&mut self, label: &str) {
        self.aux = encode_fixed_str::<20>(label);
    }
}

impl Drop for SpanGuard {
    fn drop(&mut self) {
        let end = global().mono_ns();
        let dur_ns = end.saturating_sub(self.start_mono_ns);
        let dur_us = (dur_ns / 1_000).min(u64::from(u32::MAX)) as u32;
        global().record(PerfSpan {
            trace_id: self.trace_id,
            req_id: self.req_id,
            start_mono_ns: self.start_mono_ns,
            dur_us,
            bytes: self.bytes,
            kind: self.kind,
            role: 0,
            flags: self.flags,
            arg0: self.arg0,
            arg1: self.arg1,
            aux: self.aux,
        });
    }
}

/// Generate a fresh non-zero 64-bit `trace_id`.
pub fn next_trace_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let seed = NEXT.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
    let pid = u64::from(std::process::id());
    let mixed = seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(pid << 32);
    if mixed == 0 { 1 } else { mixed }
}

fn sanitize_session(raw: &str) -> String {
    let s: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .take(32)
        .collect();
    if s.is_empty() {
        "default".to_string()
    } else {
        s
    }
}

pub fn encode_fixed_str<const N: usize>(s: &str) -> [u8; N] {
    let mut out = [0u8; N];
    let bytes = s.as_bytes();
    let mut n = bytes.len().min(N);
    while n > 0 && std::str::from_utf8(&bytes[..n]).is_err() {
        n -= 1;
    }
    out[..n].copy_from_slice(&bytes[..n]);
    out
}

pub fn decode_fixed_str(bytes: &[u8]) -> &str {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    std::str::from_utf8(&bytes[..end]).unwrap_or("")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn span_is_exact_64_bytes_and_roundtrips_cleanly() {
        assert_eq!(std::mem::size_of::<PerfSpan>(), 64);
        let span = PerfSpan {
            trace_id: 0x1122_3344_5566_7788,
            req_id: 42,
            start_mono_ns: 1_234_567_890,
            dur_us: 850,
            bytes: 196_608,
            kind: kinds::DAEMON_BMOT_CHUNK,
            role: PerfRole::Daemon.as_u8(),
            flags: FLAG_CACHE_HIT | FLAG_REGION_FD,
            arg0: 1,
            arg1: 96,
            aux: [0u8; 20],
        }
        .with_aux_str("fight-stance");

        let raw = span.to_bytes();
        assert_eq!(raw.len(), 64);
        let decoded = PerfSpan::from_bytes(&raw);
        assert_eq!(decoded, span);
        assert_eq!(decoded.aux_str(), "fight-stance");
    }

    #[test]
    fn ring_flushes_bprf_v1_header_and_auto_dumps_5s_anomaly_window() {
        let dir = tempfile::tempdir().unwrap();
        let ring = PerfRing::new(PerfRole::Ui);
        ring.configure(PerfRole::Ui, dir.path(), "studio-demo");

        // Record an older span outside the 5s window (at 1s) and recent spans around 10s.
        ring.record(
            PerfSpan {
                trace_id: 100,
                req_id: 1,
                start_mono_ns: 1_000_000_000,
                dur_us: 500,
                bytes: 0,
                kind: kinds::UI_MODE_SWITCH,
                role: PerfRole::Ui.as_u8(),
                flags: 0,
                arg0: 0x0001,
                arg1: 0,
                aux: [0; 20],
            }
            .with_aux_str("Edit->Scene"),
        );

        let now = ring.mono_ns();
        ring.record(
            PerfSpan {
                trace_id: 200,
                req_id: 2,
                start_mono_ns: now,
                dur_us: 42_000, // > 33,000 us -> automatic anomaly dump!
                bytes: 0,
                kind: kinds::UI_FRAME,
                role: PerfRole::Ui.as_u8(),
                flags: 0,
                arg0: 12,
                arg1: 0,
                aux: [0; 20],
            }
            .with_aux_str("slow-frame"),
        );

        let path = ring.output_path().unwrap();
        assert!(path.exists(), "anomaly should auto-flush .bperf to {path:?}");
        let raw = fs::read(&path).unwrap();
        assert_eq!(&raw[0..8], b"BPRF\x01\x00\x00\x00");
        let batches = decode_bperf_bytes(&raw).unwrap();
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].header.trigger, FlushTrigger::AnomalyFrame33Ms);
        assert_eq!(batches[0].header.session_str(), "studio-demo");
        assert!(
            batches[0]
                .spans
                .iter()
                .any(|s| s.trace_id == 200 && (s.flags & FLAG_ANOMALY) != 0)
        );

        // Clean shutdown flush appends remaining spans cleanly.
        ring.flush(FlushTrigger::Shutdown).unwrap();
        let all = read_bperf_file(&path).unwrap();
        assert_eq!(all.len(), 2);
        assert_eq!(all[1].header.trigger, FlushTrigger::Shutdown);
    }
}