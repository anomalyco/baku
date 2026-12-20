//! Cycles uses geometric normals for entirely flat surfaces. A custom
//! split-normal layer takes precedence even when all faces are sharp.
use ba_blend::{Blend, Value};
use ba_scene_graph::{Scene, wire};
use std::collections::HashSet;

fn split(mesh: Value<'_>) -> bool {
    if mesh
        .array("attribute_storage.dna_attributes")
        .take(65536)
        .any(|a| a.string("name") == "custom_normal" && a.int("domain") == 3)
    {
        return true;
    }
    ["corner_data", "ldata"]
        .into_iter()
        .filter_map(|key| mesh.field(key))
        .any(|layer| {
            layer
                .array("layers")
                .take(65536)
                .any(|a| matches!(a.int("type"), 8 | 41) || a.string("name") == "custom_normal")
        })
}

pub(super) fn stage(file: &Blend<'_>, scene: &mut Scene) {
    let custom: HashSet<_> = file
        .ids("ME")
        .filter(|&m| split(m))
        .map(Value::old)
        .collect();
    if custom.is_empty() {
        return;
    }
    let mut data = b"BACNR001".to_vec();
    for obj in file.ids("OB").take(65536) {
        let name = obj.id_name();
        if custom.contains(&obj.ptr("data")) && !name.is_empty() && name.len() <= 255 {
            data.extend((name.len() as u32).to_le_bytes());
            data.extend(name.as_bytes());
        }
    }
    if data.len() > 8 {
        let hash = wire::slab_hash(13, 1, 1, data.len() as u64, &data);
        scene.assets.0.insert(hash[..16].try_into().unwrap(), data);
    }
}
