//! What a run changed: every data-block of the document hashed before and after, by kind and
//! name. Objects and materials are reported with counts and a few names; other kinds under
//! `datablocks`.

use ba_blend::Blend;
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;

/// By ID code, name and library: two kinds, or two libraries, may share a name.
type Digests = BTreeMap<(String, String, u64), blake3::Hash>;

fn category(code: &str) -> Option<&'static str> {
    Some(match code {
        "OB" => "objects",
        "MA" => "materials",
        "LA" => "lights",
        "CA" => "cameras",
        "SC" => "scenes",
        "ME" => "meshes",
        "AC" => "actions",
        "WO" => "worlds",
        "NT" => "node_trees",
        "GR" => "collections",
        "AR" => "armatures",
        // Window, screen and workspace state is not the scene's.
        "WM" | "WS" | "SR" | "SN" => return None,
        _ => "other",
    })
}

/// A hash per data-block: its own record and every record it owns.
fn digests(file: &Blend<'_>) -> Digests {
    let mut out = Digests::new();
    let mut current: Option<((String, String, u64), blake3::Hasher)> = None;
    for block in file.blocks() {
        if block.code != *b"DATA" {
            if let Some((key, hasher)) = current.take() {
                out.insert(key, hasher.finalize());
            }
            let named = file
                .get(block.old)
                .filter(|value| value.field("id.name").is_some());
            if let Some(value) = named {
                // The kind is the name's own prefix: a linked placeholder's block code is not.
                let code: String = value.string("id.name").chars().take(2).collect();
                if category(&code).is_some() {
                    let key = (code, value.id_name().to_owned(), value.ptr("id.lib"));
                    current = Some((key, blake3::Hasher::new()));
                }
            }
        }
        if let Some((_, hasher)) = &mut current {
            hasher.update(file.payload(block));
        }
    }
    if let Some((key, hasher)) = current {
        out.insert(key, hasher.finalize());
    }
    out
}

fn shown(key: &(String, String, u64)) -> String {
    if key.2 == 0 {
        key.1.clone()
    } else {
        format!("{} (linked)", key.1)
    }
}

fn section(added: &[String], removed: &[String], changed: &[String], cap: usize) -> Value {
    let listed = |values: &[String]| json!(values.iter().take(cap).collect::<Vec<_>>());
    let mut block = Map::new();
    block.insert("added".into(), json!(added.len()));
    block.insert("removed".into(), json!(removed.len()));
    block.insert("changed".into(), json!(changed.len()));
    for (key, names) in [
        ("added_names", added),
        ("removed_names", removed),
        ("changed_names", changed),
    ] {
        if !names.is_empty() {
            block.insert(key.into(), listed(names));
        }
    }
    Value::Object(block)
}

/// The compact `changed` block of a run's result, or None when no data-block differs.
pub fn describe(before: &Blend<'_>, after: &Blend<'_>, cap: usize) -> Option<Value> {
    if before.as_bytes() == after.as_bytes() {
        return None;
    }
    let (old, new) = (digests(before), digests(after));
    let mut kinds: BTreeMap<&'static str, [Vec<String>; 3]> = BTreeMap::new();
    let kind = |key: &(String, String, u64)| category(&key.0).unwrap_or("other");
    for (key, hash) in &new {
        match old.get(key) {
            None => kinds.entry(kind(key)).or_default()[0].push(shown(key)),
            Some(previous) if previous != hash => {
                kinds.entry(kind(key)).or_default()[2].push(shown(key))
            }
            Some(_) => {}
        }
    }
    for key in old.keys().filter(|key| !new.contains_key(*key)) {
        kinds.entry(kind(key)).or_default()[1].push(shown(key));
    }
    if kinds.is_empty() {
        return None;
    }
    let of = |kind: &str| {
        let empty = Default::default();
        let [added, removed, changed] = kinds.get(kind).unwrap_or(&empty);
        section(added, removed, changed, cap)
    };
    let mut changed = json!({"objects": of("objects"), "materials": of("materials")});
    let mut datablocks = Map::new();
    for (kind, [added, removed, changed]) in &kinds {
        if !matches!(*kind, "objects" | "materials") {
            datablocks.insert((*kind).into(), section(added, removed, changed, cap));
        }
    }
    if !datablocks.is_empty() {
        changed["datablocks"] = Value::Object(datablocks);
    }
    Some(changed)
}
#[cfg(test)]
mod tests {
    use super::*;
    use ba_core::dom::{Kind, NativeEngine, ResetSpec};

    #[test]
    fn a_change_is_reported_by_kind_and_name() {
        let bytes = ResetSpec {
            factory: true,
            ..Default::default()
        }
        .encode()
        .unwrap();
        let before = NativeEngine::from_bytes(&bytes).unwrap();
        let mut after = NativeEngine::from_bytes(&bytes).unwrap();
        assert_eq!(describe(before.document(), after.document(), 10), None);
        let cube = after.find(Kind::Object, "Cube").unwrap();
        after.set_vec(cube, "location", &[1., 2., 3.]).unwrap();
        after.create(Kind::Material, "Paint").unwrap();
        let light = after.find(Kind::Object, "Light").unwrap();
        after.remove(light).unwrap();
        let changed = describe(before.document(), after.document(), 10).unwrap();
        assert_eq!(
            changed["objects"],
            json!({"added": 0, "removed": 1, "changed": 1, "removed_names": ["Light"], "changed_names": ["Cube"]})
        );
        assert_eq!(
            changed["materials"],
            json!({"added": 1, "removed": 0, "changed": 0, "added_names": ["Paint"]})
        );
        // The names are capped; the counts are not.
        let capped = describe(before.document(), after.document(), 0).unwrap();
        assert_eq!(capped["objects"]["changed"], 1);
        assert_eq!(capped["objects"]["changed_names"], json!([]));
    }
}
