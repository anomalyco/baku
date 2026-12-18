//! Timeline markers, the shots they define, and the session's per-shot contact-sheet tile
//! cache.
//!
//! Shots follow Blender's own camera switching (`BKE_scene_camera_switch_find`, run by every
//! render for every frame): at a frame the camera of the marker with the highest frame at or
//! before it wins, the first one in `scene.timeline_markers` order when several share that
//! frame; before the first such marker the left-most marker's camera is used. Only markers
//! with a camera bound that is not hidden for render take part. Marker frames compare with
//! the scene time, so time remapping (frame_map_old/new) is applied as Blender does.

use crate::blend_digest::{SceneDigest, digest_blend};
use ba_protocol::{CommandError, ErrorCode};
use blender_sys::BlenderEngine;
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::{Path, PathBuf};

/// Largest frame Blender accepts (MAXFRAME).
pub const MAX_FRAME: i32 = 1_048_574;
/// Upper bound on cached tile pixels kept per session (RGBA bytes).
pub const TILE_CACHE_MAX_BYTES: usize = 256 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Marker {
    /// Position in scene.timeline_markers.
    pub index: usize,
    pub name: String,
    pub frame: i32,
    pub camera: Option<String>,
}

impl Marker {
    pub fn to_json(&self) -> Value {
        json!({"index": self.index, "name": self.name, "frame": self.frame, "camera": self.camera})
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Shot {
    pub index: usize,
    pub name: String,
    pub marker_frame: i32,
    pub start: i32,
    pub end: i32,
    pub camera: String,
}

impl Shot {
    pub fn to_json(&self) -> Value {
        json!({
            "name": self.name,
            "index": self.index,
            "marker_frame": self.marker_frame,
            "frame_start": self.start,
            "frame_end": self.end,
            "frame_count": self.end - self.start + 1,
            "camera": self.camera,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Skipped {
    pub marker: Marker,
    pub reason: &'static str,
}

pub fn rna_value(eng: &BlenderEngine, path: &str) -> Option<Value> {
    eng.rna_get_json(path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
}

/// RNA path of a datablock collection item by name (quoted and escaped).
pub fn data_item(collection: &str, name: &str) -> String {
    format!("data.{collection}[{}]", Value::String(name.to_string()))
}

/// Every timeline marker of the scene, in scene.timeline_markers order.
pub fn read_markers(eng: &BlenderEngine) -> Vec<Marker> {
    let mut out = Vec::new();
    for index in 0.. {
        let base = format!("scene.timeline_markers[{index}]");
        let Some(frame) = rna_value(eng, &format!("{base}.frame")).and_then(|v| v.as_i64()) else {
            break;
        };
        out.push(Marker {
            index,
            name: rna_value(eng, &format!("{base}.name"))
                .and_then(|v| v.as_str().map(str::to_string))
                .unwrap_or_default(),
            frame: frame as i32,
            camera: rna_value(eng, &format!("{base}.camera"))
                .and_then(|v| v.as_str().map(str::to_string)),
        });
    }
    out
}

/// Blender's scene-time factor (frame_map_new / frame_map_old, float as in RenderData).
pub fn frame_len(eng: &BlenderEngine) -> f32 {
    let get = |p: &str| rna_value(eng, p).and_then(|v| v.as_f64());
    match (
        get("scene.render.frame_map_new"),
        get("scene.render.frame_map_old"),
    ) {
        (Some(new), Some(old)) if old > 0.0 => new as f32 / old as f32,
        _ => 1.0,
    }
}

/// Resolve shots over `start..=end` (see the module docs). `hidden_for_render` tells
/// whether a camera object is hidden for render (or missing).
pub fn resolve_shots(
    markers: &[Marker],
    hidden_for_render: impl Fn(&str) -> bool,
    start: i32,
    end: i32,
    frame_len: f32,
) -> (Vec<Shot>, Vec<Skipped>) {
    let mut skipped = Vec::new();
    // Candidates sorted by frame, list order within a frame; only the first per frame counts.
    let mut eligible: Vec<&Marker> = Vec::new();
    for m in markers {
        match &m.camera {
            None => skipped.push(Skipped {
                marker: m.clone(),
                reason: "no camera bound",
            }),
            Some(cam) if hidden_for_render(cam) => skipped.push(Skipped {
                marker: m.clone(),
                reason: "camera hidden for render",
            }),
            Some(_) => eligible.push(m),
        }
    }
    eligible.sort_by_key(|m| (m.frame, m.index));
    let mut active: Vec<&Marker> = Vec::new();
    for m in eligible {
        if active.last().is_some_and(|prev| prev.frame == m.frame) {
            skipped.push(Skipped {
                marker: m.clone(),
                reason: "an earlier marker in timeline_markers order has the same frame",
            });
        } else {
            active.push(m);
        }
    }

    let mut shots: Vec<Shot> = Vec::new();
    if !active.is_empty() && start <= end {
        for frame in start..=end {
            let time = (frame as f32 * frame_len) as i32;
            let winner = match active.partition_point(|m| m.frame <= time) {
                0 => active[0],
                n => active[n - 1],
            };
            match shots.last_mut() {
                Some(shot) if shot.index == winner.index => shot.end = frame,
                _ => shots.push(Shot {
                    index: winner.index,
                    name: winner.name.clone(),
                    marker_frame: winner.frame,
                    start: frame,
                    end: frame,
                    camera: winner.camera.clone().unwrap_or_default(),
                }),
            }
        }
    }
    for m in active {
        if !shots.iter().any(|s| s.index == m.index) {
            skipped.push(Skipped {
                marker: m.clone(),
                reason: "never active inside the frame range",
            });
        }
    }
    skipped.sort_by_key(|s| s.marker.index);
    (shots, skipped)
}

/// Shots of the live scene over `start..=end`.
pub fn scene_shots(eng: &BlenderEngine, start: i32, end: i32) -> (Vec<Shot>, Vec<Skipped>) {
    let markers = read_markers(eng);
    let hidden = |cam: &str| {
        rna_value(eng, &format!("{}.hide_render", data_item("objects", cam)))
            .and_then(|v| v.as_bool())
            .unwrap_or(true)
    };
    resolve_shots(&markers, hidden, start, end, frame_len(eng))
}

/// `n` frames per shot: the centres of `n` equal parts of the shot (the middle frame for
/// n = 1), without duplicates on short shots.
pub fn shot_frames(shot: &Shot, n: usize) -> Vec<i32> {
    let len = (shot.end - shot.start + 1) as i64;
    let n = n.max(1) as i64;
    let mut out: Vec<i32> = Vec::new();
    for k in 0..n {
        let frame = shot.start + ((2 * k + 1) * len / (2 * n)) as i32;
        if out.last() != Some(&frame) {
            out.push(frame);
        }
    }
    out
}

// --------------------------------------------------------------------------- //
// Scene digest + external files
// --------------------------------------------------------------------------- //

/// Collections whose items name files that a render reads from disk.
const FILE_COLLECTIONS: [&str; 6] = [
    "images",
    "libraries",
    "volumes",
    "cache_files",
    "fonts",
    "movieclips",
];

fn stamp_file(h: &mut DefaultHasher, path: &Path) {
    path.hash(h);
    match std::fs::metadata(path) {
        Ok(meta) => {
            meta.len().hash(h);
            meta.modified().ok().hash(h);
        }
        Err(_) => "missing".hash(h),
    }
}

/// Hash of the size and modification time of every file the scene's images, libraries,
/// volumes, cache files, fonts and movie clips point at. Paths with frame or UDIM tokens
/// stamp every file in their directory.
pub fn external_files_stamp(eng: &BlenderEngine) -> u64 {
    let blend_dir = rna_value(eng, "data.filepath")
        .and_then(|v| v.as_str().map(PathBuf::from))
        .and_then(|p| p.parent().map(Path::to_path_buf));
    let mut h = DefaultHasher::new();
    for collection in FILE_COLLECTIONS {
        for index in 0.. {
            let Some(raw) = rna_value(eng, &format!("data.{collection}[{index}].filepath")) else {
                break;
            };
            let raw = raw.as_str().unwrap_or("");
            if raw.is_empty() {
                continue;
            }
            let path = match (raw.strip_prefix("//"), &blend_dir) {
                (Some(rel), Some(dir)) => dir.join(rel),
                _ => PathBuf::from(raw),
            };
            if raw.contains('#') || raw.contains('<') {
                let dir = path.parent().unwrap_or(Path::new("."));
                let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)
                    .map(|rd| rd.flatten().map(|e| e.path()).collect())
                    .unwrap_or_default();
                entries.sort();
                dir.hash(&mut h);
                for entry in entries {
                    stamp_file(&mut h, &entry);
                }
            } else {
                stamp_file(&mut h, &path);
            }
        }
    }
    // Linked images can live beside a transitive library rather than the
    // shot. Include Blender's owner-resolved paths as well as token patterns.
    if let Ok(paths) = eng.external_paths_json()
        && let Ok(paths) = serde_json::from_str::<Vec<PathBuf>>(&paths)
    {
        for path in paths {
            stamp_file(&mut h, &path);
        }
    }
    h.finish()
}

/// Digest an exact save of the scene, as placed in the session scratch dir, kept in memory.
pub fn scene_digest(
    eng: &BlenderEngine,
    scratch: &Path,
    cameras: &[String],
) -> Result<SceneDigest, String> {
    let bytes = eng
        .file_save_exact_bytes(scratch.join("shot-cache-digest.blend"))
        .map_err(|e| format!("could not save the scene for the digest: {}", e.message))?;
    digest_blend(&bytes, cameras)
}

// --------------------------------------------------------------------------- //
// Tile cache
// --------------------------------------------------------------------------- //

/// One cached tile: top-down RGBA8.
#[derive(Debug, Clone)]
pub struct CachedTile {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// Session-scoped LRU of rendered shot tiles, bounded by `TILE_CACHE_MAX_BYTES`.
#[derive(Debug, Default)]
pub struct TileCache {
    entries: VecDeque<(u64, CachedTile)>,
    bytes: usize,
}

impl TileCache {
    pub fn get(&mut self, key: u64) -> Option<CachedTile> {
        let at = self.entries.iter().position(|(k, _)| *k == key)?;
        let entry = self.entries.remove(at)?;
        let tile = entry.1.clone();
        self.entries.push_back(entry);
        Some(tile)
    }

    pub fn insert(&mut self, key: u64, tile: CachedTile) {
        if let Some(at) = self.entries.iter().position(|(k, _)| *k == key)
            && let Some((_, old)) = self.entries.remove(at)
        {
            self.bytes -= old.rgba.len();
        }
        self.bytes += tile.rgba.len();
        self.entries.push_back((key, tile));
        while self.bytes > TILE_CACHE_MAX_BYTES
            && let Some((_, old)) = self.entries.pop_front()
        {
            self.bytes -= old.rgba.len();
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

/// Hash any key parts into a tile-cache key.
pub fn tile_key(parts: &impl Hash) -> u64 {
    let mut h = DefaultHasher::new();
    parts.hash(&mut h);
    h.finish()
}

pub fn not_found(what: &str, hint: impl Into<String>) -> CommandError {
    CommandError::new(ErrorCode::NotFound, what.to_string()).with_hint(hint)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn m(index: usize, name: &str, frame: i32, camera: Option<&str>) -> Marker {
        Marker {
            index,
            name: name.into(),
            frame,
            camera: camera.map(str::to_string),
        }
    }

    fn spans(shots: &[Shot]) -> Vec<(&str, i32, i32, &str)> {
        shots
            .iter()
            .map(|s| (s.name.as_str(), s.start, s.end, s.camera.as_str()))
            .collect()
    }

    #[test]
    fn shots_follow_blender_camera_switching() {
        let markers = [
            m(0, "b", 20, Some("CamB")),
            m(1, "a", 5, Some("CamA")),
            m(2, "note", 10, None),
            m(3, "tie-loser", 20, Some("CamC")),
            m(4, "c", 30, Some("CamC")),
            m(5, "hidden", 25, Some("Hidden")),
            m(6, "late", 200, Some("CamA")),
            m(7, "early", -50, Some("CamE")),
        ];
        let (shots, skipped) = resolve_shots(&markers, |c| c == "Hidden", 1, 40, 1.0);
        // "early" (-50) is the active marker until frame 4; the first shot starts at frame_start.
        assert_eq!(
            spans(&shots),
            vec![
                ("early", 1, 4, "CamE"),
                ("a", 5, 19, "CamA"),
                ("b", 20, 29, "CamB"),
                ("c", 30, 40, "CamC"),
            ]
        );
        let reasons: Vec<(&str, &str)> = skipped
            .iter()
            .map(|s| (s.marker.name.as_str(), s.reason))
            .collect();
        assert_eq!(
            reasons,
            vec![
                ("note", "no camera bound"),
                (
                    "tie-loser",
                    "an earlier marker in timeline_markers order has the same frame"
                ),
                ("hidden", "camera hidden for render"),
                ("late", "never active inside the frame range"),
            ]
        );
    }

    #[test]
    fn before_the_first_marker_its_camera_is_used() {
        let markers = [m(0, "x", 10, Some("CamX")), m(1, "y", 12, Some("CamY"))];
        let (shots, _) = resolve_shots(&markers, |_| false, 1, 12, 1.0);
        assert_eq!(
            spans(&shots),
            vec![("x", 1, 11, "CamX"), ("y", 12, 12, "CamY")]
        );
        let (none, skipped) = resolve_shots(&[m(0, "n", 1, None)], |_| false, 1, 10, 1.0);
        assert!(none.is_empty());
        assert_eq!(skipped.len(), 1);
    }

    #[test]
    fn time_remapping_scales_marker_comparisons() {
        // frame_map 100 -> 200: frame f is scene time 2f, so a marker at 20 starts at frame 10.
        let markers = [m(0, "a", 1, Some("A")), m(1, "b", 20, Some("B"))];
        let (shots, _) = resolve_shots(&markers, |_| false, 1, 15, 2.0);
        assert_eq!(spans(&shots), vec![("a", 1, 9, "A"), ("b", 10, 15, "B")]);
    }

    #[test]
    fn shot_frames_sample_part_centres() {
        let shot = Shot {
            index: 0,
            name: "s".into(),
            marker_frame: 1,
            start: 1,
            end: 10,
            camera: "C".into(),
        };
        assert_eq!(shot_frames(&shot, 1), vec![6]);
        assert_eq!(shot_frames(&shot, 2), vec![3, 8]);
        assert_eq!(shot_frames(&shot, 5), vec![2, 4, 6, 8, 10]);
        let short = Shot {
            end: 2,
            ..shot.clone()
        };
        assert_eq!(shot_frames(&short, 4), vec![1, 2]);
    }

    #[test]
    fn tile_cache_is_lru_and_bounded() {
        let tile = |n: usize| CachedTile {
            width: 1,
            height: 1,
            rgba: vec![0; n],
        };
        let mut cache = TileCache::default();
        cache.insert(1, tile(TILE_CACHE_MAX_BYTES / 2));
        cache.insert(2, tile(TILE_CACHE_MAX_BYTES / 2));
        assert!(cache.get(1).is_some());
        cache.insert(3, tile(10));
        assert!(
            cache.get(2).is_none(),
            "least recently used entry is evicted first"
        );
        assert!(cache.get(1).is_some() && cache.get(3).is_some());
        assert!(cache.bytes() <= TILE_CACHE_MAX_BYTES);
        assert_eq!(cache.len(), 2);
    }
}
