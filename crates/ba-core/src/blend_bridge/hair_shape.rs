//! Cycles chooses the intersection basis per Curves data-block. As in
//! BlenderSync::sync_hair the first curve determines the poly override.
use super::light_settings::{number, properties};
use ba_blend::{Blend, Value};
use ba_scene_graph::{Scene, wire};
use std::collections::BTreeMap;

fn poly(cv: Value<'_>) -> bool {
    cv.array("geometry.attribute_storage.dna_attributes")
        .find(|v| {
            v.string("name") == "curve_type"
                && v.int("domain") == 4
                && v.int("data_type") == 1
                && v.int("storage_type") == 0
        })
        .and_then(|a| a.follow("data"))
        .filter(|v| v.ty() == "AttributeArray" && v.int("size") > 0)
        .and_then(|v| v.data("data"))
        .and_then(|bytes| bytes.first())
        == Some(&1)
}

pub(crate) fn shape(file: &Blend<'_>) -> u8 {
    let settings = file
        .ids("GLOB")
        .next()
        .and_then(|v| v.follow("curscene"))
        .or_else(|| file.ids("SC").next())
        .and_then(|sc| properties(sc, "cycles_curves"));
    number(settings, "shape").unwrap_or(0.).clamp(0., 2.) as u8
}

pub(super) fn stage(file: &Blend<'_>, scene: &mut Scene) {
    let settings = file
        .ids("GLOB")
        .next()
        .and_then(|v| v.follow("curscene"))
        .or_else(|| file.ids("SC").next())
        .and_then(|sc| properties(sc, "cycles_curves"));
    let shape = shape(file);
    let subdivisions = number(settings, "subdivisions")
        .unwrap_or(2.)
        .clamp(0., 24.) as u8;
    let mut record = b"BAHAIR02".to_vec();
    record.extend([shape, subdivisions]);
    let mut curves = BTreeMap::new();
    for cv in file.ids("CV") {
        curves.insert(cv.old(), poly(cv));
    }
    for object in file.ids("OB") {
        let name = object.id_name();
        if !name.is_empty() && curves.get(&object.ptr("data")) == Some(&true) {
            record.extend((name.len() as u32).to_le_bytes());
            record.extend(name.as_bytes());
        }
    }
    let has_hair = file
        .objects()
        .any(|o| o.modifiers.iter().any(|m| m.kind == "PARTICLE_SYSTEM"));
    if has_hair || file.ids("CV").next().is_some() || shape != 0 || subdivisions != 2 {
        let hash = wire::slab_hash(13, 1, 1, record.len() as u64, &record);
        scene
            .assets
            .0
            .insert(hash[..16].try_into().unwrap(), record);
    }
}
