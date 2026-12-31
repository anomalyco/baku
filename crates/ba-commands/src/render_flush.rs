//! Prepare the native scene document before copying or hashing it for a render.
//!
//! `NativeEngine` commits every edit straight to the SDNA document with no
//! separate unsaved Edit Mode geometry buffer; this check rejects any object
//! left in an unsupported interactive paint/sculpt mode before staging.
use ba_core::dom::{Kind, NativeEngine};
use ba_core::engine_abi::{CommandError, ErrorCode};
use serde_json::json;

/// Blender `eObjectMode` bitmask values (`DNA_object_enums.h`).
const OB_MODE_OBJECT: i64 = 0;
const OB_MODE_EDIT: i64 = 1 << 0;
const OB_MODE_SCULPT: i64 = 1 << 1;
const OB_MODE_VERTEX_PAINT: i64 = 1 << 2;
const OB_MODE_WEIGHT_PAINT: i64 = 1 << 3;
const OB_MODE_TEXTURE_PAINT: i64 = 1 << 4;
const OB_MODE_PARTICLE_EDIT: i64 = 1 << 5;
const OB_MODE_POSE: i64 = 1 << 6;
const OB_MODE_EDIT_GPENCIL: i64 = 1 << 7;
const OB_MODE_PAINT_GPENCIL: i64 = 1 << 8;
const OB_MODE_SCULPT_GPENCIL: i64 = 1 << 9;
const OB_MODE_WEIGHT_GPENCIL: i64 = 1 << 10;
const OB_MODE_VERTEX_GPENCIL: i64 = 1 << 11;
const OB_MODE_SCULPT_CURVES: i64 = 1 << 12;
const OB_MODE_PAINT_GREASE_PENCIL: i64 = 1 << 13;

fn mode_name(bits: i64) -> &'static str {
    match bits {
        OB_MODE_OBJECT => "OBJECT",
        OB_MODE_EDIT => "EDIT",
        OB_MODE_POSE => "POSE",
        OB_MODE_WEIGHT_PAINT => "WEIGHT_PAINT",
        OB_MODE_SCULPT => "SCULPT",
        OB_MODE_VERTEX_PAINT => "VERTEX_PAINT",
        OB_MODE_TEXTURE_PAINT => "TEXTURE_PAINT",
        OB_MODE_PARTICLE_EDIT => "PARTICLE_EDIT",
        OB_MODE_EDIT_GPENCIL => "EDIT_GPENCIL",
        OB_MODE_PAINT_GPENCIL => "PAINT_GPENCIL",
        OB_MODE_SCULPT_GPENCIL => "SCULPT_GPENCIL",
        OB_MODE_WEIGHT_GPENCIL => "WEIGHT_GPENCIL",
        OB_MODE_VERTEX_GPENCIL => "VERTEX_GPENCIL",
        OB_MODE_SCULPT_CURVES => "SCULPT_CURVES",
        OB_MODE_PAINT_GREASE_PENCIL => "PAINT_GREASE_PENCIL",
        _ => "UNKNOWN",
    }
}

pub fn prepare(engine: &NativeEngine) -> Result<(), CommandError> {
    for handle in engine.items(Kind::Object) {
        let Ok(value) = engine.value(handle) else {
            continue;
        };
        let bits = value.int("mode");
        let mode = mode_name(bits);
        if matches!(mode, "OBJECT" | "POSE" | "EDIT" | "WEIGHT_PAINT") {
            continue;
        }
        let name = value.id_name();
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            format!(
                "Cannot prepare render scene: '{name}' has {mode} buffers not verified for \
                 isolated rendering"
            ),
        )
        .with_hint("Switch to Object mode before rendering.")
        .with_details(json!({"object": name, "mode": mode})));
    }
    Ok(())
}