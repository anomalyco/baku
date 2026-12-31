//! Which objects a lint scans, through which camera and in which units.
use crate::native_core_ops::geom::capture::{self, CameraView, ObjectInfo};
use crate::native_core_ops::geom::select::GEOMETRY_TYPES;
use crate::native_core_ops::support::not_found;
use crate::shots::{Marker, Shot, resolve_shots};
use ba_data_abi::blend::Value as Record;
use ba_core::dom::NativeEngine;
use ba_core::engine_abi::CommandError;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};

/// One object of the document: what the scene knows of it, and its record.
#[derive(Clone)]
pub(super) struct Entry {
    pub info: ObjectInfo,
    /// The address of the object's record.
    pub old: u64,
}

/// The objects of the document, one for each name, in the document's order.
/// An override and the linked object it stands for carry one name: the
/// object the scene holds is the one meant, then one of this file rather
/// than a linked one, then the first.
pub(super) fn canonical(engine: &NativeEngine) -> Result<Vec<Entry>, CommandError> {
    let file = engine.document();
    let mut out: Vec<(Entry, [bool; 2])> = vec![];
    let mut place: HashMap<String, usize> = HashMap::new();
    // Objects and their records are both in the document's order.
    for (record, info) in file.objects().zip(capture::objects(engine)?) {
        if record.name != info.name {
            continue;
        }
        let linked = file
            .get(record.old)
            .is_some_and(|record| record.ptr("id.lib") != 0);
        // Smaller is better.
        let rank = [!info.in_scene, linked];
        let entry = Entry {
            info,
            old: record.old,
        };
        match place.get(&entry.info.name) {
            Some(&at) if out[at].1 <= rank => {}
            Some(&at) => out[at] = (entry, rank),
            None => {
                place.insert(entry.info.name.clone(), out.len());
                out.push((entry, rank));
            }
        }
    }
    Ok(out.into_iter().map(|(entry, _)| entry).collect())
}

/// The objects a request lists, or every geometry object that renders.
pub(super) fn objects(all: &[Entry], params: &Value) -> Result<Vec<Entry>, CommandError> {
    let Some(names) = params["objects"].as_array() else {
        return Ok(all
            .iter()
            .filter(|o| o.info.renders && GEOMETRY_TYPES.contains(&o.info.kind.as_str()))
            .cloned()
            .collect());
    };
    let mut out: Vec<Entry> = vec![];
    let mut missing = vec![];
    for name in names.iter().filter_map(Value::as_str) {
        match all.iter().find(|o| o.info.name == name) {
            Some(_) if out.iter().any(|o| o.info.name == name) => {}
            Some(object) => out.push(object.clone()),
            None => missing.push(name),
        }
    }
    if !missing.is_empty() {
        return Err(
            not_found(format!("Object(s) not found: {}", missing.join(", ")))
                .with_hint("Run `scene.inspect` to list object names.")
                .with_details(json!({"missing": missing})),
        );
    }
    Ok(out)
}

fn scene(engine: &NativeEngine) -> Option<Record<'_>> {
    engine
        .active_scene()
        .ok()
        .and_then(|scene| engine.value(scene).ok())
}

/// Metres per scene unit: the unit scale, or 1 without a unit system.
pub(super) fn metres(engine: &NativeEngine) -> f64 {
    scene(engine)
        .filter(|scene| scene.int("unit.system") != 0)
        .map(|scene| f64::from(scene.float("unit.scale_length")))
        .filter(|scale| scale.is_finite() && *scale > 0.)
        .unwrap_or(1.)
}

// At a frame the camera of the marker with the highest frame at or before
// it renders; only markers that bind a camera shown in renders take part.
fn shots(engine: &NativeEngine, all: &[Entry], start: i64, end: i64) -> Vec<Shot> {
    let Some(scene) = scene(engine) else {
        return vec![];
    };
    let markers: Vec<_> = scene
        .list("markers")
        .enumerate()
        .map(|(index, marker)| Marker {
            index,
            name: marker.string("name").to_owned(),
            frame: marker.int("frame") as i32,
            camera: marker
                .follow("camera")
                .map(|camera| camera.id_name().to_owned()),
        })
        .collect();
    if markers.is_empty() {
        return vec![];
    }
    // A marker's camera counts by the object's own flag, as a render switches cameras.
    let shown: HashSet<&str> = all
        .iter()
        .filter(|object| !object.info.hide_render)
        .map(|object| object.info.name.as_str())
        .collect();
    let hidden = |name: &str| !shown.contains(name);
    let length = Some(scene.float("r.framelen"))
        .filter(|length| length.is_finite() && *length > 0.)
        .unwrap_or(1.);
    resolve_shots(&markers, hidden, start as i32, end as i32, length).0
}

/// The camera each sampled frame is seen through.
pub(super) struct Cameras {
    named: Option<String>,
    shots: Vec<Shot>,
}

impl Cameras {
    pub fn new(
        engine: &NativeEngine,
        all: &[Entry],
        params: &Value,
        frames: &[i64],
    ) -> Result<Self, CommandError> {
        let named = params["camera"].as_str().map(str::to_owned);
        if let Some(name) = &named {
            capture::camera(engine, Some(name))?;
        }
        let shots = match (&named, frames.iter().min(), frames.iter().max()) {
            (None, Some(&start), Some(&end)) => shots(engine, all, start, end),
            _ => vec![],
        };
        Ok(Self { named, shots })
    }

    /// The named camera, else the one a timeline marker binds at `frame`,
    /// else the scene's; `None` when that is missing or not a camera.
    pub fn at(&self, engine: &NativeEngine, frame: i64) -> Option<CameraView> {
        let name = self.named.as_deref().or_else(|| {
            self.shots
                .iter()
                .find(|shot| (i64::from(shot.start)..=i64::from(shot.end)).contains(&frame))
                .map(|shot| shot.camera.as_str())
        });
        capture::camera(engine, name).ok()
    }
}
