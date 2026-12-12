//! Variant assignments are material references, not copies of the material.
//! Read Blender's dynamic property groups when available. In installations
//! without those UI properties, store named references on the mesh instead.
use super::{Doc, R, Result, material, rna::Arg};
use blender_sys::rna;
use serde_json::{Value, json};

const EXT: &str = "KHR_materials_variants";
const NAMES: &str = "gltf_variant_names";
fn assignment(slot: usize, variant: usize) -> String {
    format!("gltf_variant_{slot}_{variant}")
}

pub(super) fn import(root: &Value, mesh: &Value, data: R, materials: &[R]) -> Result<()> {
    let Some(variants) = root["extensions"][EXT]["variants"].as_array() else {
        return Ok(());
    };
    let names = variants
        .iter()
        .map(|v| v["name"].as_str().ok_or("variant name missing"))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    data.custom(NAMES, Arg::Str(&json!(names).to_string()))?;
    for (slot, primitive) in mesh["primitives"]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
    {
        for mapping in primitive["extensions"][EXT]["mappings"]
            .as_array()
            .into_iter()
            .flatten()
        {
            let material = mapping["material"]
                .as_u64()
                .and_then(|i| materials.get(i as usize))
                .ok_or("invalid variant material")?;
            for variant in mapping["variants"].as_array().into_iter().flatten() {
                let i = variant
                    .as_u64()
                    .filter(|&i| i < names.len() as u64)
                    .ok_or("variant index out of range")?;
                data.custom(&assignment(slot, i as usize), Arg::Ptr(*material))?;
            }
        }
    }
    Ok(())
}

fn group(id: R, key: &str) -> Option<R> {
    let v = rna::path_resolve(id.0, &format!("[\"{key}\"]"), true).ok()?;
    (v.tag == rna::HANDLE).then_some(R(v.num))
}
fn prop(id: R, key: &str) -> Option<rna::Value> {
    rna::idprop_get(id.0, key)
        .ok()
        .filter(|v| !matches!(v.tag, rna::UNSET | rna::NONE))
}

pub(super) fn export(doc: &mut Doc, data: R, slot: usize, prim: &mut Value) -> Result<()> {
    let mut entries = Vec::new();
    if let Some(saved) = prop(data, NAMES).filter(|v| v.tag == rna::STRING) {
        let names: Vec<String> = serde_json::from_str(&saved.text()).map_err(|e| e.to_string())?;
        for (i, name) in names.into_iter().enumerate() {
            if let Some(v) = prop(data, &assignment(slot, i)).filter(|v| v.tag == rna::HANDLE) {
                entries.push((R(v.num), name));
            }
        }
    } else if let Some(records) = group(data, "gltf2_variant_mesh_data") {
        let scene = R::context()?.ptr("scene")?;
        let Some(variants) = group(scene, "gltf2_KHR_materials_variants_variants") else {
            return Ok(());
        };
        for record in records.items()? {
            if prop(record, "material_slot_index").map_or(0, |v| v.num as usize) != slot {
                continue;
            }
            let Some(mat) = prop(record, "material").filter(|v| v.tag == rna::HANDLE) else {
                continue;
            };
            let Some(groups) = group(record, "variants") else {
                continue;
            };
            for item in groups.items()? {
                let Some(variant) = group(item, "variant") else {
                    continue;
                };
                let index = prop(variant, "variant_idx").map_or(0, |v| v.num as usize);
                if let Some(name) = prop(variants.at(index)?, "name") {
                    entries.push((R(mat.num), name.text().into_owned()));
                }
            }
        }
    }
    let mut mappings: Vec<Value> = vec![];
    for (mat, name) in entries {
        doc.extension(EXT);
        let list = &mut doc.root["extensions"][EXT]["variants"];
        if list.is_null() {
            *list = json!([]);
        }
        let variants = list.as_array_mut().unwrap();
        let idx = variants
            .iter()
            .position(|v| v["name"] == name)
            .unwrap_or_else(|| {
                variants.push(json!({"name":name}));
                variants.len() - 1
            });
        let material = material::write(doc, mat)?;
        if let Some(item) = mappings.iter_mut().find(|m| m["material"] == material) {
            item["variants"].as_array_mut().unwrap().push(json!(idx));
        } else {
            mappings.push(json!({"material":material,"variants":[idx]}));
        }
    }
    if !mappings.is_empty() {
        prim["extensions"][EXT] = json!({"mappings":mappings});
    }
    Ok(())
}
