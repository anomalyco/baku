//! Liveness is not progress. The renderer's writer thread heartbeats whatever Blender does, so
//! a worker stuck inside a GPU wait (a Cycles Metal kernel that is never built) stays "alive"
//! forever. This is the separate deadline on what a multi-frame render produces.
//!
//! Only what reports progress is timed: once a render has written its first frame, every later
//! frame, and each frame's stats after the last, must come within
//! `max(floor, MULTIPLE x the slowest frame of this render)`, the floor being
//! config.render_stall_secs (default 0, disabled; opt-in). What reports nothing until it ends is not timed:
//! everything before the first frame (loading, kernel compiles, the frame itself, so a single
//! frame never is: a slow 8K still and a hang look the same) and the MP4 encode. Time queued for
//! GPU admission or waiting for farm commits never counts. Heartbeats and cancel still apply throughout.
use super::worker_log::Destination;
use ba_commands::handlers::render::{CACHE_HIT_STAGE, ENCODE_STAGE, PUBLISH_STAGE};
use ba_core::engine_abi::{CommandError, ErrorCode, ProgressEvent};
use serde_json::json;
use std::time::Duration;

/// A frame may take this many times the slowest one before it: frames of one shot differ, a
/// close-up or heavy motion blur can cost several times a wide shot.
const MULTIPLE: u32 = 10;

/// What the author measures progress with: wall time, or in tests heartbeats, so a stall is
/// a count of frames on the wire rather than a duration.
#[derive(Clone, Copy)]
pub(super) enum Clock {
    Wall(std::time::Instant),
    #[cfg(test)]
    #[allow(dead_code)]
    Beats(u32, Duration),
}
impl Clock {
    pub(super) fn wall() -> Self {
        Self::Wall(std::time::Instant::now())
    }
    pub(super) fn now(&self) -> Duration {
        match self {
            Self::Wall(start) => start.elapsed(),
            #[cfg(test)]
            Self::Beats(count, unit) => *unit * *count,
        }
    }
    pub(super) fn beat(&mut self) {
        #[cfg(test)]
        if let Self::Beats(count, _) = self {
            *count += 1
        }
    }
}

/// One render's progress deadline.
pub struct Watch {
    floor: Duration,
    frames: Option<(i32, i32)>,
    /// After source lookup the renderer, not the author, knows which
    /// frames remain. A fresh list replaces the first one on a retry.
    pending: Option<std::vec::IntoIter<i32>>,
    started: Duration,
    since: Duration,
    /// Queued for GPU admission or encoding: nothing to time until the next stage.
    paused: bool,
    #[cfg(feature = "farm")]
    farm_wait: Option<Duration>,
    /// The slowest interval up to a written frame, the first (with setup) included.
    slowest: Duration,
    last: Option<ProgressEvent>,
}
impl Watch {
    /// `floor` zero disables the deadline.
    pub fn new(floor: Duration, frames: Option<(i32, i32)>) -> Self {
        Self {
            floor,
            frames,
            pending: None,
            started: Duration::ZERO,
            since: Duration::ZERO,
            paused: false,
            #[cfg(feature = "farm")]
            farm_wait: None,
            slowest: Duration::ZERO,
            last: None,
        }
    }
    /// The render was sent at `now`.
    pub fn begin(&mut self, now: Duration) {
        self.started = now;
        self.since = now;
    }
    pub fn plan(&mut self, frames: Vec<i32>) {
        self.pending = Some(frames.into_iter());
    }
    /// A progress event from the renderer; `queued` while it waits for GPU admission. Admission
    /// and the encode pause the clock; a written frame sets the pace; any other step resets the
    /// clock without changing it.
    pub fn progress(&mut self, now: Duration, event: &ProgressEvent, queued: bool) {
        #[cfg(feature = "farm")]
        match event.stage.as_str() {
            crate::support::WAIT_STAGE => {
                self.farm_wait.get_or_insert(now);
                return;
            }
            crate::support::RESUME_STAGE => {
                if let Some(start) = self.farm_wait.take() {
                    // Preserve local work already timed and exclude only the
                    // broker wait, including from the slowest-frame estimate.
                    self.since += now.saturating_sub(start);
                }
                return;
            }
            _ => {}
        }
        if queued || matches!(event.stage.as_str(), ENCODE_STAGE | PUBLISH_STAGE) {
            self.paused = true;
            return;
        }
        self.paused = false;
        if event.stage == "render" {
            if let Some(plan) = self.pending.as_mut()
                && let Ok(i) = plan.as_slice().binary_search(&event.frame)
            {
                // A failed native write may have skipped a callback.
                plan.nth(i);
            }
            self.slowest = self.slowest.max(now.saturating_sub(self.since));
            self.last = Some(event.clone());
        } else if event.stage == CACHE_HIT_STAGE
            && event.total_frames > 0
            && event.frames_done >= event.total_frames
        {
            // A hit cannot start the first real frame's deadline or set its
            // pace. A fully cached job can still stall in post-processing.
            self.last = Some(event.clone());
        }
        self.since = now;
    }
    fn limit(&self) -> Duration {
        self.floor.max(self.slowest * MULTIPLE)
    }
    /// Whether the render, past its first frame, has gone over its limit without progress.
    pub fn expired(&self, now: Duration) -> bool {
        #[cfg(feature = "farm")]
        if self.farm_wait.is_some() {
            return false;
        }
        !self.floor.is_zero()
            && self.last.is_some()
            && !self.paused
            && now.saturating_sub(self.since) > self.limit()
    }
    /// Prefer the actual pending list, including a known-empty one.
    pub fn frame(&self) -> Option<i32> {
        if let Some(plan) = &self.pending {
            return plan.as_slice().first().copied();
        }
        let last = self.last.as_ref()?;
        if last.total_frames > 0 && last.frames_done >= last.total_frames {
            return None;
        }
        let (_, step) = self.frames?;
        Some(last.frame.saturating_add(step))
    }
    /// The TIMEOUT a stalled render ends with.
    pub(super) fn stalled(
        &self,
        now: Duration,
        pid: u32,
        log: Option<&Destination>,
    ) -> CommandError {
        let secs = |d: Duration| (d.as_secs_f64() * 10.0).round() / 10.0;
        let quiet = now.saturating_sub(self.since);
        let frame = self.frame();
        let done = self
            .last
            .as_ref()
            .is_some_and(|e| e.total_frames > 0 && e.frames_done >= e.total_frames);
        let mut message = match frame {
            Some(frame) => format!("GPU render stalled on frame {frame}"),
            None if done => "GPU render stalled after its last frame".to_owned(),
            None => "GPU render stalled".to_owned(),
        };
        message += &format!(
            ": no progress for {} s (limit {} s)",
            secs(quiet),
            secs(self.limit())
        );
        if let Some(last) = &self.last {
            let action = if last.stage == CACHE_HIT_STAGE {
                "verified"
            } else {
                "written"
            };
            message += &format!(
                "; last frame {action}: {} ({} of {})",
                last.frame, last.frames_done, last.total_frames
            );
        }
        message += &format!(
            ", {} s into the render. Stopped renderer {pid}",
            secs(now.saturating_sub(self.started))
        );
        let file = match log {
            Some(Destination::File(path)) => {
                message += &format!("; its log: {}", path.display());
                Some(path)
            }
            Some(Destination::DaemonLog) => {
                message += &format!(
                    "; its stderr lines went to the daemon log, prefixed \"renderer {pid}:\""
                );
                None
            }
            None => None,
        };
        CommandError::new(ErrorCode::Timeout, message)
            .with_hint("The authoring scene is intact; a retry starts a fresh renderer. If its frames need longer, raise config render_stall_secs (0 disables).")
            .with_details(json!({
                "stalled": true,
                "frame": frame,
                "last_frame": self.last.as_ref().map(|e| e.frame),
                "frames_done": self.last.as_ref().map_or(0, |e| e.frames_done),
                "total_frames": self.last.as_ref().map(|e| e.total_frames),
                "no_progress_secs": secs(quiet),
                "limit_secs": secs(self.limit()),
                "elapsed_secs": secs(now.saturating_sub(self.started)),
                "worker_pid": pid,
                "worker_log": file,
                "stderr": match log {
                    Some(Destination::File(_)) => "worker_log",
                    Some(Destination::DaemonLog) => "daemon_log",
                    None => "inherited",
                },
            }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn secs(s: u64) -> Duration {
        Duration::from_secs(s)
    }
    fn event(stage: &str, frame: i32, done: i32) -> ProgressEvent {
        ProgressEvent {
            job_id: "render".into(),
            frame,
            frames_done: done,
            total_frames: 10,
            progress: done as f32 / 10.,
            stage: stage.into(),
        }
    }
    fn written(frame: i32, done: i32) -> ProgressEvent {
        event("render", frame, done)
    }

    #[test]
    fn nothing_before_the_first_frame_is_timed() {
        let mut w = Watch::new(secs(300), Some((255, 1)));
        w.begin(secs(0));
        // Loading, kernel compiles and an 8K first frame: no limit at all.
        assert!(!w.expired(secs(86_400)));
        w.progress(secs(100), &event("running", 0, 0), false);
        assert!(!w.expired(secs(86_400)));
    }

    #[test]
    fn after_the_first_frame_the_floor_or_ten_slowest_frames() {
        let mut w = Watch::new(secs(300), Some((255, 1)));
        w.begin(secs(0));
        // The first interval holds setup: it only lengthens the limit, to 1000 s.
        w.progress(secs(100), &written(255, 1), false);
        assert!(!w.expired(secs(1100)));
        assert!(w.expired(secs(1101)));
        let mut now = 100;
        for i in 0..8 {
            now += 4;
            w.progress(secs(now), &written(256 + i, 2 + i), false);
        }
        assert!(w.expired(secs(now + 1001)));
        let err = w.stalled(
            secs(now + 1001),
            42,
            Some(&Destination::File("/logs/s.renderer-42.log".into())),
        );
        assert_eq!(err.code, ErrorCode::Timeout);
        assert!(
            err.message.starts_with("GPU render stalled on frame 264:"),
            "{}",
            err.message
        );
        assert!(
            err.message.contains("last frame written: 263 (9 of 10)"),
            "{}",
            err.message
        );
        assert!(err.message.contains("/logs/s.renderer-42.log"));
        let details = err.details.unwrap();
        assert_eq!(details["frame"], 264);
        assert_eq!(details["worker_pid"], 42);
        assert_eq!(details["limit_secs"], 1000.0);
        assert_eq!(details["stderr"], "worker_log");
        // Its file could not be made: the message says where the lines went instead.
        let err = w.stalled(secs(now + 1001), 42, Some(&Destination::DaemonLog));
        assert!(
            err.message
                .ends_with("its stderr lines went to the daemon log, prefixed \"renderer 42:\""),
            "{}",
            err.message
        );
        let details = err.details.unwrap();
        assert_eq!(details["worker_log"], Value::Null);
        assert_eq!(details["stderr"], "daemon_log");
        // Cheap frames give the floor.
        let mut fast = Watch::new(secs(300), Some((1, 1)));
        fast.begin(secs(0));
        fast.progress(secs(2), &written(1, 1), false);
        assert!(!fast.expired(secs(2 + 300)));
        assert!(fast.expired(secs(2 + 301)));
    }

    #[test]
    fn farm_delivery_after_last_cache_hit_is_not_frame_time() {
        let mut w = Watch::new(secs(2), Some((1, 1)));
        w.progress(secs(1), &event(CACHE_HIT_STAGE, 10, 10), false);
        assert!(w.expired(secs(5)));
        w.progress(secs(2), &event(PUBLISH_STAGE, 1, 1), false);
        assert!(!w.expired(secs(500)));
    }

    #[test]
    fn work_after_the_last_frame_is_progress_without_setting_the_pace() {
        let mut w = Watch::new(secs(300), Some((1, 1)));
        w.begin(secs(0));
        w.progress(secs(10), &written(1, 9), false);
        w.progress(secs(20), &written(2, 10), false);
        // Frame stats far apart in total, each within the limit (300 s).
        let mut now = 20;
        for _ in 0..4 {
            now += 290;
            assert!(!w.expired(secs(now)));
            w.progress(secs(now), &event("stats", 2, 10), false);
        }
        assert_eq!(w.limit(), secs(300));
        // The encode reports nothing until it returns: a day of it is not timed.
        w.progress(secs(now), &event(ENCODE_STAGE, 2, 10), false);
        assert!(!w.expired(secs(now + 86_400)));
        now += 86_400;
        w.progress(secs(now), &event("encoded", 2, 10), false);
        assert!(!w.expired(secs(now + 300)));
        // Stuck after the encode: past the last frame, so no frame number.
        let err = w.stalled(secs(now + 301), 1, None);
        assert!(w.expired(secs(now + 301)));
        assert!(
            err.message
                .starts_with("GPU render stalled after its last frame:"),
            "{}",
            err.message
        );
    }

    #[test]
    #[cfg(feature = "farm")]
    fn remote_commits_pause_only_the_wait_not_local_rendering() {
        let mut w = Watch::new(secs(300), Some((1, 1)));
        w.begin(secs(0));
        w.progress(secs(5), &written(1, 1), false);
        w.progress(secs(25), &event(crate::support::WAIT_STAGE, 1, 1), false);
        assert!(!w.expired(secs(86_425)));
        w.progress(
            secs(86_425),
            &event(crate::support::RESUME_STAGE, 1, 1),
            false,
        );
        assert!(!w.expired(secs(86_705)));
        assert!(w.expired(secs(86_706)));
        w.progress(secs(86_445), &written(2, 2), false);
        assert_eq!(w.limit(), secs(400));
    }

    #[test]
    fn zero_floor_never_expires() {
        let mut w = Watch::new(Duration::ZERO, None);
        w.begin(secs(0));
        w.progress(secs(1), &written(1, 1), false);
        assert!(!w.expired(secs(1_000_000)));
    }

    #[test]
    fn admission_waits_never_count_and_zero_disables() {
        let mut w = Watch::new(secs(300), Some((1, 2)));
        w.begin(secs(0));
        w.progress(secs(10), &written(1, 1), false);
        w.progress(secs(20), &event("gpu_wait", 1, 1), true);
        assert!(!w.expired(secs(20 + 86_400)));
        w.progress(secs(90_000), &event("running", 1, 1), false);
        assert!(!w.expired(secs(90_000 + 300)));
        assert!(w.expired(secs(90_000 + 301)));
        assert_eq!(w.frame(), Some(3));
        let mut off = Watch::new(Duration::ZERO, None);
        off.begin(secs(0));
        off.progress(secs(1), &written(1, 1), false);
        assert!(!off.expired(secs(u32::MAX as u64)));
    }
}
