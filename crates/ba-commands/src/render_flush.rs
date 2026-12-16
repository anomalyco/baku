//! The exact-save shim flushes Edit Mode without changing the author's
//! mode. Check unsupported modes and record live library overrides before
//! taking the copy; do not auto-pack or mutate the author's filepath.
use crate::mirror::{descriptor, index, prop};
use ba_protocol::{CommandError, ErrorCode};
use blender_sys::{BlenderEngine, rna};
use serde_json::json;

fn invalid(e: impl std::fmt::Display) -> CommandError {
    CommandError::new(
        ErrorCode::InvalidState,
        format!("Cannot prepare render scene: {e}"),
    )
}

fn text(h: f64, field: &str) -> Result<String, CommandError> {
    let i = prop(h, field).ok_or_else(|| invalid(field))?;
    Ok(rna::get(h, i).map_err(invalid)?.text().into_owned())
}

fn call(h: f64, name: &str) -> Result<rna::Value, CommandError> {
    let ty = descriptor(h).ok_or_else(|| invalid(name))?;
    let func = index(&ty, "funcs", name).ok_or_else(|| invalid(name))?;
    rna::call(h, func, &[]).map_err(invalid)
}

fn check_mode(object: f64) -> Result<(), CommandError> {
    let mode = text(object, "mode")?;
    // Weight painting edits deform weights on the mesh itself; the
    // active brush is UI state, not a separate unsaved geometry buffer.
    if matches!(mode.as_str(), "OBJECT" | "POSE" | "EDIT" | "WEIGHT_PAINT") {
        return Ok(());
    }
    let name = text(object, "name")?;
    Err(invalid(format!(
        "'{name}' has {mode} buffers not verified for isolated rendering"
    ))
    .with_hint("Switch to Object mode before rendering.")
    .with_details(json!({"object":name,"mode":mode})))
}

pub fn prepare(_engine: &BlenderEngine) -> Result<(), CommandError> {
    crate::mirror::with_scope(|| {
        let data = rna::root(0).map_err(invalid)?;
        let ty = descriptor(data).ok_or_else(|| invalid("bpy.data"))?;
        let props = ty["props"]
            .as_array()
            .ok_or_else(|| invalid("bpy.data properties"))?;
        let libraries = rna::get(
            data,
            prop(data, "libraries").ok_or_else(|| invalid("libraries"))?,
        )
        .map_err(invalid)?;
        let linked = rna::coll_len(libraries.num).map_err(invalid)? > 0;
        let mut overrides = vec![];
        for (i, property) in props.iter().enumerate() {
            let objects = property[0] == "objects";
            if property[1] != "c" || (!objects && !linked) {
                continue;
            }
            let collection = rna::get(data, i as u32).map_err(invalid)?;
            if collection.tag != rna::HANDLE {
                return Err(invalid("unreadable datablock collection"));
            }
            let handles =
                rna::coll_items(collection.num, |items| items.to_vec()).map_err(invalid)?;
            for id in handles {
                if objects {
                    check_mode(id)?
                }
                if linked && let Some(i) = prop(id, "override_library") {
                    let library = rna::get(id, i).map_err(invalid)?;
                    if library.tag == rna::HANDLE {
                        overrides.push(library.num)
                    }
                }
            }
        }
        for library in overrides {
            call(library, "operations_update")?;
        }
        Ok(())
    })
}
