//! The scene's record of native bakes, so `bake.clear` can undo them.
//!
//! A GPU cloth, soft-body or hair bake plays back through a mesh-cache modifier and a cache
//! file instead of a Blender point cache. Each bake appends one record to a scene custom
//! property; the record names what the bake added and what it switched off.

use super::scene;
use ba_core::dom::NativeEngine;
use ba_protocol::CommandError;
use serde::{Deserialize, Serialize};

type Result<T> = std::result::Result<T, CommandError>;

/// Scene custom property that holds the records as one JSON document.
pub(crate) const PROPERTY: &str = "ba_native_bakes";

/// A modifier a bake switched off, with the visibility it had.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Disabled {
    pub object: String,
    pub modifier: String,
    pub show_viewport: bool,
    pub show_render: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct BakeRecord {
    /// The spec's kind: CLOTH, SOFT_BODY or PARTICLE.
    pub kind: String,
    /// The simulated object.
    pub object: String,
    pub frame_start: i64,
    pub frame_end: i64,
    /// Playback modifiers the bake added to `object`, by name.
    #[serde(default)]
    pub modifiers: Vec<String>,
    /// Cache files the bake wrote, as file names inside the cache's folder. A name with a
    /// path in it is ignored when the record is read back.
    #[serde(default)]
    pub files: Vec<String>,
    #[serde(default)]
    pub disabled: Vec<Disabled>,
}

/// Every record on the active scene; an unreadable property reads as none.
pub(crate) fn records(engine: &NativeEngine) -> Vec<BakeRecord> {
    let Ok(scene) = engine.active_scene() else {
        return Vec::new();
    };
    engine
        .idprop_get(scene, PROPERTY)
        .ok()
        .and_then(|value| value.as_str().map(str::to_owned))
        .and_then(|text| serde_json::from_str(&text).ok())
        .unwrap_or_default()
}

/// Replace the scene's records; an empty list removes the property.
pub(crate) fn store(engine: &mut NativeEngine, records: &[BakeRecord]) -> Result<()> {
    let scene_handle = engine
        .active_scene()
        .map_err(|error| scene::shim("reading the active scene", error))?;
    if records.is_empty() {
        // By key, so a property that no longer reads as records is removed as well.
        let present = engine
            .idprop_keys(scene_handle)
            .is_ok_and(|keys| keys.iter().any(|key| key == PROPERTY));
        if present {
            engine
                .idprop_remove(scene_handle, PROPERTY)
                .map_err(|error| scene::shim("removing the bake records", error))?;
        }
        return Ok(());
    }
    let text = serde_json::to_string(records)
        .map_err(|error| scene::internal(format!("Encoding the bake records: {error}")))?;
    engine
        .idprop_set(scene_handle, PROPERTY, serde_json::Value::String(text))
        .map_err(|error| scene::shim("storing the bake records", error))
}

/// Add `record`, replacing an earlier record of the same kind and object.
pub(crate) fn record(engine: &mut NativeEngine, record: BakeRecord) -> Result<()> {
    let mut all = records(engine);
    all.retain(|other| other.kind != record.kind || other.object != record.object);
    all.push(record);
    store(engine, &all)
}

#[cfg(test)]
mod tests {
    use super::super::testing;
    use super::*;

    #[test]
    fn records_survive_a_save_and_replace_by_kind_and_object() {
        let mut engine = testing::factory();
        assert!(records(&engine).is_empty());
        let first = BakeRecord {
            kind: "CLOTH".into(),
            object: "Cube".into(),
            frame_start: 1,
            frame_end: 8,
            modifiers: vec!["ClothCache".into()],
            files: vec!["/tmp/cube.pc2".into()],
            disabled: vec![Disabled {
                object: "Cube".into(),
                modifier: "Cloth".into(),
                show_viewport: true,
                show_render: false,
            }],
        };
        record(&mut engine, first.clone()).unwrap();
        record(
            &mut engine,
            BakeRecord {
                frame_end: 12,
                ..first.clone()
            },
        )
        .unwrap();
        record(
            &mut engine,
            BakeRecord {
                kind: "SOFT_BODY".into(),
                ..first.clone()
            },
        )
        .unwrap();
        let reopened = NativeEngine::from_bytes(engine.exact_save()).unwrap();
        let all = records(&reopened);
        assert_eq!(all.len(), 2);
        assert_eq!(all[0].frame_end, 12);
        assert_eq!(all[0].disabled, first.disabled);
        store(&mut engine, &[]).unwrap();
        assert!(records(&engine).is_empty());
        store(&mut engine, &[]).unwrap();
    }
}
