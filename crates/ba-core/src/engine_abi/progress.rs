//! Wire progress, keepalive cadence and session-watch constants.

use super::error::deserialize_object;
use serde::{Deserialize, Deserializer, Serialize};

/// The wire format's version, sent in every request as `protocol`.
pub const PROTOCOL_VERSION: u32 = 6;

/// How often a daemon writes a keepalive on a connection whose request it is still working on.
pub const KEEPALIVE_INTERVAL: std::time::Duration = std::time::Duration::from_millis(200);

/// How long a client waits for any frame before it takes the daemon for stopped.
pub const SILENCE_LIMIT: std::time::Duration =
    std::time::Duration::from_millis(KEEPALIVE_INTERVAL.as_millis() as u64 * 150);

/// Only debug test children opt into a shorter wait.
pub fn silence_limit() -> std::time::Duration {
    if cfg!(debug_assertions) && std::env::var("BA_TEST_SHORT_SILENCE").as_deref() == Ok("1") {
        std::time::Duration::from_secs(3)
    } else {
        SILENCE_LIMIT
    }
}

/// Live per-frame progress for a long-running job.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ProgressEvent {
    pub job_id: String,
    pub frame: i32,
    pub frames_done: i32,
    pub total_frames: i32,
    pub progress: f32,
    pub stage: String,
}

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

pub mod watch {
    //! Typed session protocol constants. A frame is a length-prefixed JSON header followed
    //! by the raw buffers in descriptor order.
    pub mod playback {
    //! One contiguous, little-endian playback buffer. All offsets are byte offsets
    //! from its beginning. The only padding is after the visibility bytes.
    use super::TOTAL;
    use serde::{Deserialize, Serialize};
    use serde_json::Value;

    pub const SCHEMA: &str = "baku.playback-pack/1";

    #[derive(Clone, Copy, Debug, Default)]
    pub struct Range {
        pub frame_start: Option<i32>,
        pub frame_end: Option<i32>,
        pub include_skin: Option<bool>,
    }

    impl Range {
        pub fn valid(self) -> bool {
            [self.frame_start, self.frame_end]
                .into_iter()
                .flatten()
                .all(|f| (-1_048_574..=1_048_574).contains(&f))
                && self
                    .frame_start
                    .zip(self.frame_end)
                    .is_none_or(|(a, b)| count(a, b).is_some())
        }

        pub fn resolve(self, first: i32, last: i32) -> Option<(i32, i32, bool)> {
            let a = self.frame_start.unwrap_or(first);
            let b = self.frame_end.unwrap_or(last);
            (self.valid() && a >= first && b <= last && count(a, b).is_some()).then_some((
                a,
                b,
                self.include_skin.unwrap_or(a == first),
            ))
        }
    }

    fn count(a: i32, b: i32) -> Option<usize> {
        usize::try_from(i64::from(b) - i64::from(a) + 1)
            .ok()
            .filter(|&n| n >= 1)
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
    pub struct Layout {
        pub transforms: usize,
        pub visibility: usize,
        pub camera_lenses: usize,
        pub bone_palettes: usize,
        pub skin_joints: usize,
        pub skin_weights: usize,
        pub rest_positions: usize,
        pub rest_normals: usize,
        pub bytes: usize,
    }

    impl Layout {
        pub fn new(
            frames: usize,
            objects: usize,
            cameras: usize,
            bones: usize,
            vertices: usize,
        ) -> Option<Self> {
            if frames == 0 || cameras > objects {
                return None;
            }
            let rows = frames.checked_mul(objects)?;
            let visibility = rows.checked_mul(64)?;
            let camera_lenses = visibility.checked_add(rows)?.checked_next_multiple_of(4)?;
            let bone_palettes =
                camera_lenses.checked_add(frames.checked_mul(cameras)?.checked_mul(8)?)?;
            let skin_joints = bone_palettes.checked_add(frames.checked_mul(bones)?.checked_mul(64)?)?;
            let skin_weights = skin_joints.checked_add(vertices.checked_mul(8)?)?;
            let rest_positions = skin_weights.checked_add(vertices.checked_mul(16)?)?;
            let rest_normals = rest_positions.checked_add(vertices.checked_mul(12)?)?;
            let bytes = rest_normals.checked_add(vertices.checked_mul(12)?)?;
            (bytes <= TOTAL).then_some(Self {
                transforms: 0,
                visibility,
                camera_lenses,
                bone_palettes,
                skin_joints,
                skin_weights,
                rest_positions,
                rest_normals,
                bytes,
            })
        }

        /// The relay verifies section sizes and per-mesh offsets before it forwards a byte.
        pub fn from_header(h: &Value) -> Option<Self> {
            fn size(n: &Value) -> Option<usize> {
                usize::try_from(n.as_u64()?).ok()
            }
            let frames = count(
                h["frame_start"].as_i64()?.try_into().ok()?,
                h["frame_end"].as_i64()?.try_into().ok()?,
            )?;
            let objects = h["animated_objects"].as_array()?;
            let cameras = h["animated_cameras"].as_array()?;
            let bones = h["armatures"].as_array()?.iter().try_fold(0usize, |n, a| {
                let len = a["bone_names"].as_array()?.len();
                (size(&a["bone_count"])? == len).then_some(n + len)
            })?;
            let meshes = h["skinned_meshes"].as_array()?;
            let vertices = meshes
                .iter()
                .try_fold(0usize, |n, m| n.checked_add(size(&m["vertex_count"])?))?;
            let layout = Self::new(frames, objects.len(), cameras.len(), bones, vertices)?;
            if h["schema"] != SCHEMA
                || size(&h["frame_count"])? != frames
                || size(&h["binary_bytes"])? != layout.bytes
                || serde_json::from_value::<Self>(h["offsets"].clone()).ok()? != layout
            {
                return None;
            }
            let mut v = 0;
            for m in meshes {
                if size(&m["armature_index"])? >= h["armatures"].as_array()?.len()
                    || size(&m["joints_offset"])? != layout.skin_joints + v * 8
                    || size(&m["weights_offset"])? != layout.skin_weights + v * 16
                    || size(&m["positions_offset"])? != layout.rest_positions + v * 12
                    || size(&m["normals_offset"])? != layout.rest_normals + v * 12
                {
                    return None;
                }
                v += size(&m["vertex_count"])?;
            }
            Some(layout)
        }
    }
    }

    pub const ALPN: &[u8] = b"baku/session-watch/1";
    pub const SCHEMA: &str = "baku.scene-delta/1";
    pub const HEADER: usize = 4 << 20;
    pub const CHUNK: usize = 64 << 20;
    pub const TOTAL: usize = 128 << 20;
    pub const PNG: usize = TOTAL;
}

#[cfg(test)]
mod tests {
    use super::watch::{TOTAL, playback::Layout};

    #[test]
    fn playback_layout_allows_more_than_4096_frames_within_total() {
        let layout = Layout::new(5000, 1, 0, 0, 0).expect("5000 single-object frames fit");
        assert_eq!(layout.visibility, 5000 * 64);
        assert!(layout.bytes <= TOTAL);
        assert!(Layout::new(0, 1, 0, 0, 0).is_none());
        assert!(Layout::new(1, 1, 0, 0, 0).is_some());
        assert!(Layout::new(1, 1, 0, 0, TOTAL).is_none());
    }
}
