//! One contiguous, little-endian playback buffer. All offsets are byte offsets
//! from its beginning. The only padding is after the visibility bytes.
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::TOTAL;

pub const SCHEMA: &str = "baku.playback-pack/1";
pub const MAX_FRAMES: usize = 4096;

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
        .filter(|n| (1..=MAX_FRAMES).contains(n))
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
        if !(1..=MAX_FRAMES).contains(&frames) || cameras > objects {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::watch::{Frame, Query};
    use serde_json::json;

    #[test]
    fn closed_read_and_scene_bounds() {
        let (_, q) = Query::parse(
            crate::Request::new("scene.playback_pack", json!({})),
            Some("local"),
        )
        .unwrap();
        assert_eq!(q.session(), Some("local"));
        assert!(!q.requires_control() && !q.continuous());
        assert_eq!(Range::default().resolve(4, 24), Some((4, 24, true)));
        assert_eq!(
            Range {
                frame_start: Some(5),
                ..Default::default()
            }
            .resolve(4, 24),
            Some((5, 24, false))
        );
        assert_eq!(
            Range {
                frame_start: Some(5),
                include_skin: Some(true),
                ..Default::default()
            }
            .resolve(4, 24),
            Some((5, 24, true))
        );
        assert!(
            Range {
                frame_start: Some(2),
                ..Default::default()
            }
            .resolve(4, 24)
            .is_none()
        );
        for bad in [
            json!({"frame_start":10,"frame_end":4}),
            json!({"frame_start":0,"frame_end":MAX_FRAMES}),
            json!({"path":"x"}),
            json!({"include_skin":1}),
        ] {
            assert!(
                Query::parse(
                    crate::Request::new("scene.playback_pack", bad),
                    Some("local")
                )
                .is_err()
            );
        }
    }

    #[test]
    fn empty_and_malformed_packs() {
        assert!(Layout::new(1, usize::MAX, 0, 0, 0).is_none());
        assert!(Layout::new(1, 0, 0, 0, TOTAL / 48 + 1).is_none());
        let mut h = json!({"schema":SCHEMA,"frame_start":1,"frame_end":1,"frame_count":1,
            "animated_objects":[],"animated_cameras":[],"armatures":[],"skinned_meshes":[],
            "offsets":Layout::new(1,0,0,0,0).unwrap(),"binary_bytes":0});
        assert_eq!(Frame::lengths(&h).unwrap(), vec![0]);
        for key in ["meshes", "png_bytes", "idle", "error"] {
            h[key] = json!([]);
            assert!(Frame::lengths(&h).is_err());
            h.as_object_mut().unwrap().remove(key);
        }
        h["binary_bytes"] = json!(TOTAL + 1);
        assert!(Frame::lengths(&h).is_err());
    }
}
