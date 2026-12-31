//! scene.inspect and scene.object_inspect.
//!
//! scene.inspect answers in two shapes. A call that selects no objects gets the overview: the
//! scene's facts and the engine's structural walk of the file (counts, the collection tree,
//! the parent forest, rigs, actions, cameras, lights, materials), with the scene's output
//! settings, markers and shots. A call with `detail`, a filter, a limit or `include_bounds`
//! gets one row per object instead.
//!
//! scene.object_inspect reports one object in depth, or evaluated rows of many objects at many
//! frames. Another frame is read on a private copy of the session, so a read never moves the
//! scene.
//!
//! A file is untrusted: every number read from it is bounded before it is used, and a value
//! that is not a number never reaches a result where the schema asks for one.

pub(super) mod drivers;
mod overview;
pub(super) mod props;
mod rows;
#[cfg(test)]
mod untrusted;

use crate::native_core_ops::geom::capture::{self, ObjectInfo};
use crate::native_core_ops::geom::math::{M4, translation};
use crate::native_core_ops::support::{
    bool_param, i64_param, not_found, round, shim, str_list, str_param, validation,
};
use crate::native_core_ops::{NativeCommandContext, NativeRegistry};
use ba_data_abi::blend::Value as Record;
use ba_core::dom::{Kind, NativeEngine, ShimError};
use ba_core::engine_abi::{CommandError, ErrorCode};
use serde_json::{Map, Value, json};

/// Largest frame a scene accepts, either side of zero.
pub(super) const MAX_FRAME: i64 = 1_048_574;

pub(super) fn internal(message: impl Into<String>) -> CommandError {
    CommandError::new(ErrorCode::InternalError, message)
}

/// Five decimals, the precision results carry; a non-finite number reads as zero.
pub(super) fn r5(x: f64) -> f64 {
    if x.is_finite() { round(x, 5) } else { 0.0 }
}

pub(super) fn round_vec3(v: impl IntoIterator<Item = f64>) -> Value {
    Value::Array(v.into_iter().map(|x| json!(r5(x))).collect())
}

/// Round every float in `value` to five decimals; a non-finite one becomes null.
pub(super) fn round_json_value(value: &mut Value) {
    match value {
        Value::Number(number) => {
            if number.is_f64()
                && let Some(f) = number.as_f64()
            {
                *value = if f.is_finite() {
                    json!(r5(f))
                } else {
                    Value::Null
                };
            }
        }
        Value::Array(items) => items.iter_mut().for_each(round_json_value),
        Value::Object(map) => map.values_mut().for_each(round_json_value),
        _ => {}
    }
}

/// Three numbers; one the engine could not report as a number (it was not finite) is zero.
pub(super) fn as_vec3(v: &Value) -> Option<[f64; 3]> {
    let arr = v.as_array().filter(|arr| arr.len() == 3)?;
    let number = |v: &Value| match v {
        Value::Null => Some(0.0),
        other => other.as_f64(),
    };
    Some([number(&arr[0])?, number(&arr[1])?, number(&arr[2])?])
}

/// A list of numbers has no place for "not a number": the engine's nulls in lists become
/// zeros, at any depth.
pub(super) fn zero_null_elements(value: &mut Value) {
    match value {
        Value::Array(items) => {
            for item in items {
                if item.is_null() {
                    *item = json!(0.0);
                } else {
                    zero_null_elements(item);
                }
            }
        }
        Value::Object(map) => map.values_mut().for_each(zero_null_elements),
        _ => {}
    }
}

/// Every setting of a camera's or light's data is a number or a name: one the engine could
/// not report as a number is zero, at any depth.
fn zero_nulls(value: &mut Value) {
    match value {
        Value::Null => *value = json!(0.0),
        Value::Array(items) => items.iter_mut().for_each(zero_nulls),
        Value::Object(map) => map.values_mut().for_each(zero_nulls),
        _ => {}
    }
}

/// A row-major world matrix as four rows, rounded.
pub(super) fn matrix_rows(m: &M4) -> Value {
    Value::Array(
        m.iter()
            .map(|row| round_vec3(row.iter().copied()))
            .collect(),
    )
}

/// The world-space box of an object's bounds, rounded; None without geometry.
pub(super) fn world_bbox(info: &ObjectInfo) -> Option<Value> {
    let (min, max) = info.bounds_world()?;
    Some(json!({"min": round_vec3(min), "max": round_vec3(max)}))
}

/// The active scene's record in the document.
pub(super) fn scene_record(engine: &NativeEngine) -> Result<Record<'_>, CommandError> {
    let scene = engine.active_scene().map_err(shim)?;
    engine.value(scene).map_err(shim)
}

/// The scene's facts with one basic row per object.
pub(super) fn scene_facts(engine: &NativeEngine) -> Result<Value, CommandError> {
    let raw = engine.scene_inspect_json().map_err(shim)?;
    serde_json::from_str(&raw).map_err(|e| internal(format!("scene inspect JSON: {e}")))
}

/// One of the engine's inspect walks, parsed.
pub(super) fn inspect_op(
    engine: &NativeEngine,
    op: &str,
    payload: Value,
) -> Result<Value, CommandError> {
    let raw = engine
        .inspect_op_json(op, &payload.to_string())
        .map_err(shim)?;
    serde_json::from_str(&raw).map_err(|e| internal(format!("Invalid {op} JSON: {e}")))
}

/// Cycles' sample count: the add-on keeps its settings in a property group on the scene, and
/// a scene that never set one renders with the add-on's default. The count is read as the
/// number it is, whichever numeric type stores it.
fn cycles_samples(scene: Record<'_>) -> i64 {
    const DEFAULT: i64 = 4096;
    ["id.system_properties", "id.properties"]
        .into_iter()
        .filter_map(|path| scene.follow(path))
        .filter(|root| root.ty() == "IDProperty")
        .find_map(|root| props::child(props::child(root, "cycles")?, "samples"))
        .and_then(props::scalar)
        // A float-to-integer cast saturates, and reads "not a number" as zero.
        .map_or(DEFAULT, |samples| samples as i64)
}

/// Render samples of the scene's engine: Cycles samples for CYCLES, EEVEE's otherwise. A
/// file from before EEVEE has no such setting, which is not a setting of zero: it renders
/// with what a new scene has.
pub(super) fn scene_samples(engine: &NativeEngine, engine_id: &str) -> i64 {
    const DEFAULT: i64 = 16;
    let Ok(scene) = scene_record(engine) else {
        return DEFAULT;
    };
    if engine_id == "CYCLES" {
        return cycles_samples(scene);
    }
    scene
        .field("eevee.taa_render_samples")
        .map_or(DEFAULT, |_| scene.int("eevee.taa_render_samples"))
}

/// Names of the objects in the file, bounded for error details.
fn available_objects(engine: &NativeEngine) -> Vec<String> {
    let mut out: Vec<String> = engine
        .document()
        .ids("OB")
        .map(|object| object.id_name().to_string())
        .collect();
    out.sort();
    out.truncate(50);
    out
}

/// The object's record, or the error an unknown name gets.
pub(super) fn require_object<'a>(
    engine: &'a NativeEngine,
    name: &str,
) -> Result<Record<'a>, CommandError> {
    engine
        .find(Kind::Object, name)
        .ok()
        .and_then(|handle| engine.value(handle).ok())
        .ok_or_else(|| {
            not_found(format!("Object '{name}' not found"))
                .with_hint("Run `scene.inspect` to list object names.")
                .with_details(json!({"object": name, "available": available_objects(engine)}))
        })
}

/// Run `read` on a private copy of the session and drop the copy: frames it seeks never reach
/// the scene or anything watching it.
pub(super) fn on_scratch<T>(
    engine: &mut NativeEngine,
    read: impl FnOnce(&mut NativeEngine) -> Result<T, CommandError>,
) -> Result<T, CommandError> {
    let mut out = None;
    // An error is how a transaction discards its candidate.
    let _ = engine.transaction(|scratch| -> Result<(), ShimError> {
        out = Some(read(scratch));
        Err(ShimError::invalid("read-only"))
    });
    out.unwrap_or_else(|| Err(internal("the session could not be copied for a read")))
}

/// The scene's current frame with its subframe.
pub(super) fn current_frame(engine: &NativeEngine) -> Result<f64, CommandError> {
    let scene = scene_record(engine)?;
    let subframe = f64::from(scene.float("r.subframe"));
    Ok(scene.int("r.cfra") as f64 + if subframe.is_finite() { subframe } else { 0.0 })
}

// ---------------------------------------------------------------------------
// scene.inspect
// ---------------------------------------------------------------------------

/// Parameters that pick objects, so the result lists object rows instead of the overview.
const ROW_PARAMS: [&str; 3] = ["type_filter", "name_prefix", "limit"];

fn filter_object_rows(rows: &mut Vec<Value>, params: &Value) {
    if let Some(types) = str_list(params, "type_filter") {
        rows.retain(|row| {
            row.get("type")
                .and_then(Value::as_str)
                .is_some_and(|t| types.iter().any(|wanted| wanted.eq_ignore_ascii_case(t)))
        });
    }
    if let Some(prefix) = str_param(params, "name_prefix") {
        rows.retain(|row| {
            row.get("name")
                .and_then(Value::as_str)
                .is_some_and(|n| n.starts_with(prefix))
        });
    }
    if let Some(limit) = i64_param(params, "limit") {
        rows.truncate(usize::try_from(limit).unwrap_or(0));
    }
}

/// The engine's rows with what it gets wrong or cannot say put right: the world matrix and
/// bounds of an object as the scene evaluates it (one scaled to nothing included), and zeros
/// where a transform or a camera's or light's setting is not a number.
fn correct_rows(
    engine: &NativeEngine,
    rows: &mut [Value],
    include_bounds: bool,
) -> Result<(), CommandError> {
    // The rows and the scene's objects are both in the document's order.
    let infos = capture::objects(engine)?;
    for (index, row) in rows.iter_mut().enumerate() {
        let Some(row) = row.as_object_mut() else {
            continue;
        };
        let info = infos.get(index).filter(|info| row["name"] == info.name);
        for (key, value) in row.iter_mut() {
            if key != "materials" && key != "custom_props" {
                zero_null_elements(value);
            }
        }
        if let Some(data) = row.get_mut("data") {
            if let Some(dof) = data.get_mut("dof").and_then(Value::as_object_mut)
                && dof.get("focus_object").is_some_and(Value::is_null)
            {
                dof.remove("focus_object");
            }
            zero_nulls(data);
        }
        row.remove("world_bbox");
        let Some(info) = info else {
            row.remove("matrix_world");
            continue;
        };
        if row.contains_key("matrix_world") {
            row.insert("matrix_world".into(), matrix_rows(&info.matrix_world));
        }
        if include_bounds && let Some(bbox) = world_bbox(info) {
            row.insert("world_bbox".into(), bbox);
        }
    }
    Ok(())
}

fn handle_inspect(
    ctx: &mut NativeCommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    let engine = &*ctx.engine;
    let include_bounds = bool_param(params, "include_bounds", false);
    let selects = ROW_PARAMS.iter().any(|key| params.get(*key).is_some());
    // Rows are what the call asks for with detail, a filter or bounds to attach; a call that
    // selects no objects gets the overview.
    if !(crate::compact::wants_detail(params) || include_bounds || selects) {
        let base = scene_facts(engine)?;
        let mut out = Map::new();
        for key in [
            "scene_name",
            "frame_current",
            "frame_start",
            "frame_end",
            "fps",
            "engine",
            "resolution",
        ] {
            if let Some(value) = base.get(key) {
                out.insert(key.to_string(), value.clone());
            }
        }
        if let Some(camera) = base.get("camera").filter(|v| !v.is_null()) {
            out.insert("camera".into(), camera.clone());
        }
        let engine_id = out.get("engine").and_then(Value::as_str).unwrap_or("");
        out.insert("samples".into(), json!(scene_samples(engine, engine_id)));
        let objects = base["objects"]
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or_default();
        overview::sections(engine, &mut out, objects, true)?;
        return Ok(Value::Object(out));
    }

    let mut out = inspect_op(engine, "scene_full", json!({"include_bounds": false}))?;
    let Value::Array(mut rows) = out["objects"].take() else {
        return Err(internal("Missing scene objects"));
    };
    correct_rows(engine, &mut rows, include_bounds)?;
    rows.iter_mut().for_each(round_json_value);
    filter_object_rows(&mut rows, params);
    if let Some(world) = out.get_mut("world") {
        round_json_value(world);
        overview::drop_unset_deep(world);
        zero_null_elements(world);
    }
    let Some(obj) = out.as_object_mut() else {
        return Err(internal("Scene facts are not an object"));
    };
    // The scene's collections are reported as the overview's tree, which a whole-scene call
    // gets below; the flat per-collection object lists are not a second shape.
    obj.remove("collections");
    obj.entry("objects_total").or_insert(json!(0));
    // The walk's scene facts carry EEVEE samples whatever the engine.
    let engine_id = obj.get("engine").and_then(Value::as_str).unwrap_or("");
    let samples = scene_samples(engine, engine_id);
    obj.insert("samples".into(), json!(samples));
    // detail on the whole scene is everything: the overview's grouped sections next to the
    // rows. A call that already picked objects stays the rows it asked for.
    if !include_bounds && !selects {
        overview::sections(engine, obj, &rows, false)?;
    }
    obj.insert("objects".into(), Value::Array(rows));
    Ok(out)
}

// ---------------------------------------------------------------------------
// scene.object_inspect
// ---------------------------------------------------------------------------

/// The `frame` parameter: a whole frame on the timeline, however the number is written.
fn frame_param(params: &Value) -> Result<Option<i32>, CommandError> {
    let Some(value) = params.get("frame").filter(|value| !value.is_null()) else {
        return Ok(None);
    };
    let limit = MAX_FRAME as f64;
    // A float that is a whole number in range is that frame; an integer too large for any
    // integer type reads as a float here, and is out of range.
    let frame = value.as_i64().or_else(|| {
        value
            .as_f64()
            .filter(|f| f.fract() == 0.0 && (-limit..=limit).contains(f))
            .map(|f| f as i64)
    });
    match frame {
        Some(frame) if (-MAX_FRAME..=MAX_FRAME).contains(&frame) => Ok(Some(frame as i32)),
        _ => Err(validation(format!(
            "'frame' must be a whole frame between -{MAX_FRAME} and {MAX_FRAME}, got {value}"
        ))
        .with_hint("Pass a frame inside the scene's limits.")),
    }
}

/// One name for each mesh count, whichever the walk used.
fn canonical_mesh_counts(mesh: &mut Value) {
    let Some(mesh) = mesh.as_object_mut() else {
        return;
    };
    for (old, canonical) in [("verts", "vertices"), ("polys", "polygons")] {
        if let Some(count) = mesh.remove(old) {
            mesh.insert(canonical.to_string(), count);
        }
    }
}

/// Numbers the schema requires of each entry of a list: one that is not a number is zero.
pub(super) fn require_numbers(list: Option<&mut Value>, keys: &[&str]) {
    for entry in list
        .and_then(Value::as_array_mut)
        .into_iter()
        .flatten()
        .filter_map(Value::as_object_mut)
    {
        for key in keys {
            if entry.get(*key).is_some_and(Value::is_null) {
                entry.insert((*key).to_string(), json!(0.0));
            }
        }
    }
}

/// One object in depth, at the engine's current frame.
fn object_detail(engine: &NativeEngine, name: &str) -> Result<Value, CommandError> {
    let record = require_object(engine, name)?;
    let evaluated = engine
        .evaluated_document()
        .get(record.old())
        .unwrap_or(record);
    let mut out = engine.object_inspect(name).map_err(shim)?;
    let info = capture::object(engine, name)?;
    let Some(obj) = out.as_object_mut() else {
        return Err(internal("Object facts are not an object"));
    };
    obj.insert(
        "custom_props".into(),
        Value::Object(props::detailed(evaluated)),
    );
    if let Some(mesh) = obj.get_mut("mesh") {
        canonical_mesh_counts(mesh);
    }
    // The evaluated matrix, with the collapse a zero scale gives it, and the box of the
    // object's bounds under it. An object without geometry (a camera, a light, an empty) has
    // no extent: its box is the point it sits at.
    obj.insert("world_matrix".into(), matrix_rows(&info.matrix_world));
    let origin = round_vec3(translation(&info.matrix_world));
    obj.insert(
        "world_bbox".into(),
        world_bbox(&info).unwrap_or_else(|| json!({"min": origin.clone(), "max": origin})),
    );
    let tr = obj.get("transform").cloned().unwrap_or(Value::Null);
    let vector = |key: &str, default: [f64; 3]| tr.get(key).and_then(as_vec3).unwrap_or(default);
    let rotation = vector("rotation_euler", [0.0; 3]);
    obj.insert(
        "transform".into(),
        json!({
            "location": round_vec3(vector("location", [0.0; 3])),
            "rotation_euler": round_vec3(rotation),
            "rotation_degrees": round_vec3(rotation.map(f64::to_degrees)),
            "rotation_mode": tr.get("rotation_mode").cloned().unwrap_or(json!("XYZ")),
            "scale": round_vec3(vector("scale", [1.0; 3])),
        }),
    );
    // Drivers and F-curves as the document holds them: the object's own, its data's and its
    // shape keys' drivers, and the curves of the object's action slot.
    let data = record.follow("data");
    let paths = &drivers::Paths::new(engine);
    let mut driven = drivers::summaries(paths, Some(record), "object");
    driven.extend(drivers::summaries(paths, data, "data"));
    driven.extend(drivers::summaries(
        paths,
        data.and_then(|data| data.follow("key")),
        "shape_keys",
    ));
    obj.insert("drivers".into(), Value::Array(driven));
    obj.insert(
        "fcurves".into(),
        Value::Array(drivers::fcurves(engine.document(), record)),
    );
    require_numbers(
        obj.get_mut("key_blocks"),
        &["value", "slider_min", "slider_max"],
    );
    require_numbers(obj.get_mut("constraints"), &["influence"]);
    round_json_value(&mut out);
    Ok(out)
}

fn handle_object_inspect(
    ctx: &mut NativeCommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    let many = params.get("objects").is_some()
        || params.get("frames").is_some()
        || bool_param(params, "bones", false);
    if many || params.get("name").is_none() {
        return rows::evaluated(ctx.engine, params);
    }
    let name = str_param(params, "name").ok_or_else(|| {
        validation("scene.object_inspect requires 'name'")
            .with_hint("Pass the exact object name, for example \"HeroHead\".")
    })?;
    require_object(ctx.engine, name)?;
    let frame = frame_param(params)?.map(f64::from);
    match frame.filter(|frame| current_frame(ctx.engine).ok() != Some(*frame)) {
        // Another frame is evaluated on a copy: the scene stays on its frame.
        Some(frame) => on_scratch(ctx.engine, |scratch| {
            scratch.frame_set(frame as i32).map_err(shim)?;
            scratch.flush_deferred_eval().map_err(shim)?;
            object_detail(scratch, name)
        }),
        None => object_detail(ctx.engine, name),
    }
}

pub fn register(reg: &mut NativeRegistry) {
    reg.register("scene.inspect", handle_inspect);
    reg.register("scene.object_inspect", handle_object_inspect);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_core_ops::testkit::Harness;
    use ba_data_abi::blend::Blend;
    use ba_core::dom::Handle;

    /// A unit square in the XY plane, as an object's mesh.
    fn add_plane(h: &mut Harness, name: &str) -> Handle {
        let mesh = h.engine.create(Kind::Mesh, name).expect("mesh");
        let object = h.engine.create_object(name, Some(mesh)).expect("object");
        h.engine
            .mesh_upload(
                name,
                &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0],
                &[0, 1, 2, 3],
                &[4],
                false,
            )
            .expect("upload");
        object
    }

    fn set_location(h: &mut Harness, name: &str, location: [f32; 3]) {
        h.engine
            .rna_set_f32_array(&format!("objects[\"{name}\"].location"), &location)
            .expect("location");
    }

    /// Rig (empty) > Arm (empty) > Hand (mesh), with Hand also in a child collection.
    fn hierarchy() -> Harness {
        let mut h = Harness::factory();
        let rig = h.engine.create_object("Rig", None).expect("rig");
        let arm = h.engine.create_object("Arm", None).expect("arm");
        let hand = add_plane(&mut h, "Hand");
        h.engine.set_ptr(arm, "parent", Some(rig)).expect("parent");
        h.engine.set_ptr(hand, "parent", Some(arm)).expect("parent");
        set_location(&mut h, "Rig", [1.0, 2.0, 3.0]);
        set_location(&mut h, "Hand", [0.0, 0.0, 1.0]);
        let scene = h.engine.active_scene().expect("scene");
        let master = h
            .engine
            .ptr(scene, "master_collection")
            .expect("master")
            .expect("master collection");
        let props = h.engine.create(Kind::Collection, "Props").expect("props");
        h.engine.link_child(master, props).expect("child");
        h.engine.link_object(props, hand).expect("link");
        h
    }

    fn names(rows: &Value) -> Vec<&str> {
        rows.as_array()
            .expect("rows")
            .iter()
            .filter_map(|row| row["name"].as_str())
            .collect()
    }

    #[test]
    fn the_overview_groups_the_factory_scene() {
        let mut h = Harness::factory();
        let out = h.ok("scene.inspect", json!({}));
        assert_eq!(out["scene_name"], "Scene");
        assert_eq!(out["engine"], "BLENDER_EEVEE");
        assert_eq!(out["resolution"], json!([1920, 1080, 100]));
        assert_eq!(out["fps"], 24);
        assert_eq!(out["samples"], 16);
        assert_eq!(out["frame_current"], 1);
        assert_eq!(out["camera"], "Camera");
        assert_eq!(out["objects_total"], 3);
        assert_eq!(out["counts"], json!({"CAMERA": 1, "LIGHT": 1, "MESH": 1}));
        assert!(out.get("objects").is_none(), "the overview lists no rows");
        let root = &out["collections"][0];
        assert_eq!(root["name"], "Scene Collection");
        assert_eq!(root["objects"], 3);
        assert_eq!(root["names"]["MESH"], json!(["Cube"]));
        assert_eq!(out["cameras"][0]["name"], "Camera");
        assert_eq!(out["cameras"][0]["location"], json!([0.0, 0.0, 6.0]));
        assert_eq!(out["cameras"][0]["lens"], 50.0);
        assert_eq!(out["lights"][0]["type"], "POINT");
        assert_eq!(out["lights"][0]["energy"], 1000.0);
        assert_eq!(out["lights"][0]["location"], json!([2.0, -2.0, 4.0]));
        assert_eq!(out["view_settings"]["view_transform"], "AgX");
        assert_eq!(out["output"]["format"], "PNG");
        assert!(out.get("markers").is_none() && out.get("shots").is_none());
        assert_eq!(out["more"]["command"], "scene.inspect");
        assert_eq!(out["more"]["params"], json!({"detail": true}));
    }

    #[test]
    fn detail_adds_every_row_to_the_sections() {
        let mut h = Harness::factory();
        let out = h.ok("scene.inspect", json!({"detail": true}));
        assert_eq!(names(&out["objects"]), ["Camera", "Light", "Cube"]);
        assert_eq!(out["counts"]["MESH"], 1);
        assert_eq!(out["collections"][0]["name"], "Scene Collection");
        assert!(out.get("more").is_none(), "detail is not compacted");
        let cube = &out["objects"][2];
        assert_eq!(cube["type"], "MESH");
        assert_eq!(cube["location"], json!([0.0, 0.0, 0.0]));
        assert_eq!(cube["scale"], json!([1.0, 1.0, 1.0]));
        assert_eq!(cube["parent"], Value::Null);
        assert_eq!(cube["hide_render"], false);
        assert!(cube.get("world_bbox").is_none());
        assert_eq!(out["objects"][0]["data"]["type"], "PERSP");
        assert_eq!(out["objects"][1]["data"]["energy"], 1000.0);
    }

    #[test]
    fn filters_and_limit_select_rows() {
        let mut h = hierarchy();
        let meshes = h.ok("scene.inspect", json!({"type_filter": "mesh"}));
        assert_eq!(names(&meshes["objects"]), ["Cube", "Hand"]);
        assert_eq!(meshes["objects_total"], 6);
        assert!(meshes.get("counts").is_none(), "a selection is rows only");
        // Compact rows drop unset fields and default transforms.
        assert!(meshes["objects"][0].get("location").is_none());
        assert_eq!(meshes["objects"][1]["location"], json!([0.0, 0.0, 1.0]));
        assert_eq!(meshes["objects"][1]["parent"], "Arm");

        let listed = h.ok(
            "scene.inspect",
            json!({"type_filter": ["EMPTY", "Light"], "detail": true}),
        );
        assert_eq!(names(&listed["objects"]), ["Light", "Rig", "Arm"]);
        assert_eq!(listed["objects"][1]["location"], json!([1.0, 2.0, 3.0]));

        let prefixed = h.ok("scene.inspect", json!({"name_prefix": "Ca"}));
        assert_eq!(names(&prefixed["objects"]), ["Camera"]);
        let none = h.ok("scene.inspect", json!({"name_prefix": "ca"}));
        assert_eq!(names(&none["objects"]), [""; 0]);

        let two = h.ok("scene.inspect", json!({"limit": 2}));
        assert_eq!(names(&two["objects"]), ["Camera", "Light"]);
        let empty = h.ok("scene.inspect", json!({"limit": 0, "detail": true}));
        assert_eq!(names(&empty["objects"]), [""; 0]);
        assert_eq!(empty["objects_total"], 6);
        let combined = h.ok(
            "scene.inspect",
            json!({"type_filter": ["MESH", "EMPTY"], "name_prefix": "A", "limit": 5}),
        );
        assert_eq!(names(&combined["objects"]), ["Arm"]);
    }

    #[test]
    fn include_bounds_attaches_world_boxes() {
        let mut h = hierarchy();
        let out = h.ok("scene.inspect", json!({"include_bounds": true}));
        let row = |name: &str| {
            out["objects"]
                .as_array()
                .expect("rows")
                .iter()
                .find(|row| row["name"] == name)
                .expect("row")
        };
        assert_eq!(
            row("Cube")["world_bbox"],
            json!({"min": [-1.0, -1.0, -1.0], "max": [1.0, 1.0, 1.0]})
        );
        // The plane sits under two parents: (1, 2, 3) + (0, 0, 1).
        assert_eq!(
            row("Hand")["world_bbox"],
            json!({"min": [1.0, 2.0, 4.0], "max": [2.0, 3.0, 4.0]})
        );
        assert!(row("Camera").get("world_bbox").is_none());
        assert!(out.get("counts").is_none());
    }

    #[test]
    fn the_overview_nests_collections_and_parents() {
        let mut h = hierarchy();
        let out = h.ok("scene.inspect", json!({}));
        assert_eq!(out["objects_total"], 6);
        assert_eq!(
            out["counts"],
            json!({"CAMERA": 1, "EMPTY": 2, "LIGHT": 1, "MESH": 2})
        );
        let root = &out["collections"][0];
        assert_eq!(root["objects"], 6);
        assert_eq!(root["names"]["EMPTY"], json!(["Rig", "Arm"]));
        let child = &root["children"][0];
        assert_eq!(child["name"], "Props");
        assert_eq!(child["objects"], 1);
        assert_eq!(child["names"], json!({"MESH": ["Hand"]}));
        assert_eq!(
            out["parents"],
            json!([
                {"name": "Arm", "children": ["Hand"]},
                {"name": "Rig", "children": ["Arm"]},
            ])
        );
        assert!(out.get("collections_unlinked").is_none());
    }

    #[test]
    fn an_unlinked_object_and_collection_are_listed() {
        let mut h = hierarchy();
        let scene = h.engine.active_scene().expect("scene");
        let master = h
            .engine
            .ptr(scene, "master_collection")
            .expect("master")
            .expect("master collection");
        let rig = h.engine.find(Kind::Object, "Rig").expect("rig");
        h.engine.unlink_object(master, rig).expect("unlink");
        h.engine.create(Kind::Collection, "Spare").expect("spare");
        let out = h.ok("scene.inspect", json!({}));
        assert_eq!(out["objects_unlinked"], json!(["Rig"]));
        assert_eq!(out["collections_unlinked"], json!(["Spare"]));
    }

    #[test]
    fn a_large_scene_is_bounded_and_says_what_it_left_out() {
        let mut h = Harness::empty();
        for index in 0..104 {
            h.engine
                .create_object(&format!("Marker.{index:03}"), None)
                .expect("empty");
        }
        let overview = h.ok("scene.inspect", json!({}));
        assert_eq!(overview["counts"]["EMPTY"], 104);
        assert_eq!(
            overview["collections"][0]["names"]["EMPTY"]
                .as_array()
                .expect("names")
                .len(),
            24
        );
        assert_eq!(overview["names_omitted"], 80);
        let rows = h.ok("scene.inspect", json!({"type_filter": "EMPTY"}));
        assert_eq!(rows["objects"].as_array().expect("rows").len(), 100);
        assert_eq!(rows["objects_omitted"], 4);
        assert_eq!(
            rows["more"]["params"],
            json!({"type_filter": "EMPTY", "detail": true})
        );
        let all = h.ok(
            "scene.inspect",
            json!({"type_filter": "EMPTY", "detail": true}),
        );
        assert_eq!(all["objects"].as_array().expect("rows").len(), 104);
    }

    #[test]
    fn cycles_reports_its_own_samples() {
        let mut h = Harness::factory();
        h.engine
            .rna_set_str("scene.render.engine", "CYCLES")
            .expect("engine");
        let out = h.ok("scene.inspect", json!({}));
        assert_eq!(out["engine"], "CYCLES");
        assert_eq!(out["samples"], 4096);
        let rows = h.ok("scene.inspect", json!({"detail": true}));
        assert_eq!(rows["samples"], 4096);
    }

    #[test]
    fn object_inspect_reports_the_cube() {
        let mut h = Harness::factory();
        let out = h.ok("scene.object_inspect", json!({"name": "Cube"}));
        assert_eq!(out["name"], "Cube");
        assert_eq!(out["type"], "MESH");
        assert_eq!(out["frame"], 1);
        assert_eq!(out["parent"], Value::Null);
        assert_eq!(
            out["transform"],
            json!({
                "location": [0.0, 0.0, 0.0],
                "rotation_euler": [0.0, 0.0, 0.0],
                "rotation_degrees": [0.0, 0.0, 0.0],
                "rotation_mode": "XYZ",
                "scale": [1.0, 1.0, 1.0],
            })
        );
        assert_eq!(
            out["world_matrix"],
            json!([
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ])
        );
        assert_eq!(
            out["world_bbox"],
            json!({"min": [-1.0, -1.0, -1.0], "max": [1.0, 1.0, 1.0]})
        );
        let mesh = &out["mesh"];
        assert_eq!(mesh["vertices"], 8);
        assert_eq!(mesh["edges"], 12);
        assert_eq!(mesh["polygons"], 6);
        assert!(mesh.get("verts").is_none() && mesh.get("polys").is_none());
        for key in [
            "modifiers",
            "constraints",
            "materials",
            "drivers",
            "fcurves",
        ] {
            assert_eq!(out[key], json!([]), "{key}");
        }
        assert_eq!(out["custom_props"], json!({}));
    }

    #[test]
    fn object_inspect_reports_camera_and_light() {
        let mut h = Harness::factory();
        let camera = h.ok("scene.object_inspect", json!({"name": "Camera"}));
        assert_eq!(camera["type"], "CAMERA");
        assert_eq!(camera["mesh"], Value::Null);
        assert_eq!(camera["transform"]["location"], json!([0.0, 0.0, 6.0]));
        assert_eq!(camera["world_matrix"][2], json!([0.0, 0.0, 1.0, 6.0]));
        assert_eq!(
            camera["world_bbox"],
            json!({"min": [0.0, 0.0, 6.0], "max": [0.0, 0.0, 6.0]})
        );
        let light = h.ok("scene.object_inspect", json!({"name": "Light"}));
        assert_eq!(light["type"], "LIGHT");
        assert_eq!(light["mesh"], Value::Null);
        assert_eq!(light["transform"]["location"], json!([2.0, -2.0, 4.0]));
        assert_eq!(light["world_matrix"][0][3], 2.0);
        assert_eq!(light["world_matrix"][1][3], -2.0);
    }

    #[test]
    fn object_inspect_follows_parents_and_custom_properties() {
        let mut h = hierarchy();
        let hand = h.engine.find(Kind::Object, "Hand").expect("hand");
        h.engine
            .idprop_set(hand, "grip", json!(0.25))
            .expect("property");
        h.engine
            .rna_set_f32_array(
                "objects[\"Hand\"].rotation_euler",
                &[0.0, 0.0, std::f32::consts::FRAC_PI_2],
            )
            .expect("rotation");
        let out = h.ok("scene.object_inspect", json!({"name": "Hand"}));
        assert_eq!(out["parent"], "Arm");
        assert_eq!(out["transform"]["location"], json!([0.0, 0.0, 1.0]));
        assert_eq!(
            out["transform"]["rotation_euler"],
            json!([0.0, 0.0, r5(std::f64::consts::FRAC_PI_2)])
        );
        assert_eq!(
            out["transform"]["rotation_degrees"],
            json!([0.0, 0.0, 90.0])
        );
        assert_eq!(out["world_matrix"][0][3], 1.0);
        assert_eq!(out["world_matrix"][1][3], 2.0);
        assert_eq!(out["world_matrix"][2][3], 4.0);
        // A quarter turn about Z swings the unit square onto negative X.
        assert_eq!(
            out["world_bbox"],
            json!({"min": [0.0, 2.0, 4.0], "max": [1.0, 3.0, 4.0]})
        );
        assert_eq!(out["mesh"]["vertices"], 4);
        assert_eq!(out["mesh"]["polygons"], 1);
        assert_eq!(out["custom_props"]["grip"]["value"], 0.25);
        assert_eq!(out["collections"], json!(["Scene Collection", "Props"]));
    }

    #[test]
    fn object_inspect_at_a_frame_leaves_the_scene_alone() {
        let mut h = Harness::factory();
        let bytes = h.engine.document().as_bytes().to_vec();
        let at = h.ok("scene.object_inspect", json!({"name": "Cube", "frame": 48}));
        assert_eq!(at["frame"], 48);
        assert_eq!(at["mesh"]["vertices"], 8);
        let here = h.ok("scene.object_inspect", json!({"name": "Cube", "frame": 1}));
        assert_eq!(here["frame"], 1);
        h.ok("scene.inspect", json!({"include_bounds": true}));
        h.ok("scene.object_inspect", json!({"frames": [3, 7.5]}));
        assert_eq!(h.engine.frame(), 1);
        assert_eq!(h.engine.document().as_bytes(), bytes.as_slice());
        assert!(!h.state.dirty, "reads leave the session clean");
    }

    #[test]
    fn an_unknown_object_is_not_found() {
        let mut h = Harness::factory();
        let err = h.err("scene.object_inspect", json!({"name": "Nope"}));
        assert_eq!(err.code, ErrorCode::NotFound);
        assert_eq!(err.message, "Object 'Nope' not found");
        assert_eq!(
            err.fix_hint.as_deref(),
            Some("Run `scene.inspect` to list object names.")
        );
        let details = err.details.expect("details");
        assert_eq!(details["object"], "Nope");
        assert_eq!(details["available"], json!(["Camera", "Cube", "Light"]));

        let err = h.err("scene.object_inspect", json!({"objects": ["Cube", "Nope"]}));
        assert_eq!(err.code, ErrorCode::NotFound);
        assert_eq!(err.message, "Object not found: Nope");
        let err = h.err(
            "scene.object_inspect",
            json!({"name": "Cube", "frame": 2_000_000}),
        );
        assert_eq!(err.code, ErrorCode::ValidationError);
    }

    #[test]
    fn evaluated_rows_cover_objects_and_frames() {
        let mut h = hierarchy();
        let all = h.ok("scene.object_inspect", json!({}));
        let frames = all["frames"].as_array().expect("frames");
        assert_eq!(frames.len(), 1);
        assert_eq!(frames[0]["frame"], 1);
        assert_eq!(
            names(&frames[0]["objects"]),
            ["Arm", "Camera", "Cube", "Hand", "Light", "Rig"]
        );

        let out = h.ok(
            "scene.object_inspect",
            json!({"objects": ["Hand", "Cube"], "frames": [1, 12.5, 24]}),
        );
        let frames = out["frames"].as_array().expect("frames");
        assert_eq!(
            frames
                .iter()
                .map(|f| f["frame"].clone())
                .collect::<Vec<_>>(),
            [json!(1), json!(12.5), json!(24)]
        );
        for frame in frames {
            assert_eq!(names(&frame["objects"]), ["Cube", "Hand"]);
            let hand = &frame["objects"][1];
            assert_eq!(hand["type"], "MESH");
            assert_eq!(hand["location"], json!([1.0, 2.0, 4.0]));
            assert_eq!(hand["local_location"], json!([0.0, 0.0, 1.0]));
            assert_eq!(hand["scale"], json!([1.0, 1.0, 1.0]));
            assert_eq!(hand["rotation_euler"], json!([0.0, 0.0, 0.0]));
            assert_eq!(hand["matrix_world"][2], json!([0.0, 0.0, 1.0, 4.0]));
            assert_eq!(
                hand["world_bbox"],
                json!({"min": [1.0, 2.0, 4.0], "max": [2.0, 3.0, 4.0]})
            );
            assert_eq!(hand["custom_props"], json!({}));
        }
        let one = h.ok(
            "scene.object_inspect",
            json!({"name": "Camera", "frames": [5]}),
        );
        assert_eq!(names(&one["frames"][0]["objects"]), ["Camera"]);
        assert_eq!(one["frames"][0]["objects"][0]["world_bbox"], Value::Null);
        // bones adds nothing to objects that are not armatures.
        let plain = h.ok(
            "scene.object_inspect",
            json!({"objects": ["Cube"], "bones": true}),
        );
        assert!(plain["frames"][0]["objects"][0].get("bones").is_none());
    }

    #[test]
    fn evaluated_rows_refuse_contradicting_parameters() {
        let mut h = Harness::factory();
        let err = h.err(
            "scene.object_inspect",
            json!({"name": "Cube", "objects": ["Light"]}),
        );
        assert_eq!(err.code, ErrorCode::ValidationError);
        assert_eq!(
            err.message,
            "Pass either 'name' (one object) or 'objects', not both"
        );
        let err = h.err("scene.object_inspect", json!({"frame": 2, "frames": [3]}));
        assert_eq!(err.code, ErrorCode::ValidationError);
        assert_eq!(err.message, "Pass either 'frame' or 'frames', not both");
        let err = h.err("scene.object_inspect", json!({"frames": [1e9]}));
        assert_eq!(err.code, ErrorCode::ValidationError);
    }

    #[test]
    fn bones_on_an_armature_are_evaluated_in_world_space() {
        let mut h = Harness::factory();
        let armature = h.engine.create(Kind::Armature, "Rig").expect("armature");
        h.engine
            .create_bone(armature, "Root", [0.0, 0.0, 0.0], [0.0, 0.0, 2.0], None)
            .expect("bone");
        let rig = h
            .engine
            .create_object("Rig", Some(armature))
            .expect("object");
        let _ = h.engine.ensure_object_pose(rig).expect("pose");
        let rows = h.ok(
            "scene.object_inspect",
            json!({"objects": ["Rig"], "bones": true}),
        );
        let obj = &rows["frames"][0]["objects"][0];
        assert_eq!(obj["type"], "ARMATURE");
        assert_eq!(obj["bones"][0]["name"], "Root");
        assert_eq!(obj["bones"][0]["head"], json!([0.0, 0.0, 0.0]));
        assert_eq!(obj["bones"][0]["tail"], json!([0.0, 0.0, 2.0]));
        // Without bones the rig omits the bones array.
        let plain = h.ok("scene.object_inspect", json!({"objects": ["Rig"]}));
        assert!(plain["frames"][0]["objects"][0].get("bones").is_none());
    }

    #[test]
    fn a_mirrored_matrix_decomposes_to_a_negative_scale() {
        let mut m = [[0.0; 4]; 4];
        m[0][0] = 2.0;
        m[1][1] = -3.0;
        m[2][2] = 4.0;
        m[0][3] = 5.0;
        m[3][3] = 1.0;
        let (location, rotation, scale) = rows::decompose(&m);
        assert_eq!(location, [5.0, 0.0, 0.0]);
        assert_eq!(scale, [-2.0, -3.0, -4.0]);
        // The flip that remains is a half turn about Y.
        assert!((rotation[1].abs() - std::f64::consts::PI).abs() < 1e-9 || rotation[1] == 0.0);
    }

    /// Overwrite the start of a field in the stream itself: a file can carry values the
    /// engine's properties refuse to write.
    fn patch(h: &mut Harness, field: for<'a> fn(&'a Blend<'static>) -> &'a [u8], value: &[u8]) {
        let file = h.engine.document();
        let at = field(file).as_ptr() as usize - file.as_bytes().as_ptr() as usize;
        let mut stream = file.as_bytes().to_vec();
        stream[at..at + value.len()].copy_from_slice(value);
        h.engine = NativeEngine::from_bytes(&stream).expect("engine");
    }

    fn object_record<'a>(file: &'a Blend<'static>, name: &str) -> Record<'a> {
        file.ids("OB")
            .find(|object| object.id_name() == name)
            .expect("object")
    }

    /// The first target of the first variable of the object's driver at `position`.
    fn driver_target<'a>(file: &'a Blend<'static>, name: &str, position: usize) -> Record<'a> {
        let (_, _, driver) = drivers::drivers(object_record(file, name))
            .nth(position)
            .expect("driver");
        drivers::targets(drivers::variables(driver)[0])[0]
    }

    fn set_vector(h: &mut Harness, name: &str, property: &str, value: [f32; 3]) {
        h.engine
            .rna_set_f32_array(&format!("objects[\"{name}\"].{property}"), &value)
            .expect("vector");
    }

    #[test]
    fn a_frame_is_bounded_however_it_is_written() {
        let mut h = Harness::factory();
        for frame in [
            json!(i64::MIN),
            json!(i64::MAX),
            json!(u64::MAX),
            json!(1e9),
            json!(-1_048_575),
        ] {
            let err = h.err(
                "scene.object_inspect",
                json!({"name": "Cube", "frame": frame}),
            );
            assert_eq!(err.code, ErrorCode::ValidationError, "{frame}");
            let err = h.err(
                "scene.object_inspect",
                json!({"objects": ["Cube"], "frame": frame}),
            );
            assert_eq!(err.code, ErrorCode::ValidationError, "{frame}");
            let err = h.err("scene.object_inspect", json!({"frames": [1, frame]}));
            assert_eq!(err.code, ErrorCode::ValidationError, "{frame}");
        }
        let err = h.err(
            "scene.object_inspect",
            json!({"name": "Cube", "frame": 48.5}),
        );
        assert_eq!(err.code, ErrorCode::ValidationError);
        // A whole number written as a float is that frame, and the ends of the timeline are
        // frames like any other.
        let at = h.ok(
            "scene.object_inspect",
            json!({"name": "Cube", "frame": 48.0}),
        );
        assert_eq!(at["frame"], 48);
        let first = h.ok(
            "scene.object_inspect",
            json!({"name": "Cube", "frame": -MAX_FRAME}),
        );
        assert_eq!(first["frame"], -MAX_FRAME);
        let last = h.ok("scene.object_inspect", json!({"frames": [MAX_FRAME]}));
        assert_eq!(last["frames"][0]["frame"], MAX_FRAME);
        assert_eq!(h.engine.frame(), 1);
    }

    #[test]
    fn an_empty_pointer_property_keeps_its_null_value() {
        let mut h = Harness::factory();
        let cube = h.engine.find(Kind::Object, "Cube").expect("cube");
        h.engine
            .idprop_set(cube, "empty", Value::Null)
            .expect("property");
        h.engine
            .idprop_set(cube, "grip", json!(0.25))
            .expect("property");
        let pin = h.engine.create_object("Pin", None).expect("pin");
        h.engine
            .idprop_set(pin, "anchor", Value::Null)
            .expect("property");
        for params in [json!({}), json!({"detail": true})] {
            let out = h.ok("scene.inspect", params);
            assert_eq!(
                out["custom_props"],
                json!([{"object": "Cube", "props": {
                    "empty": {"value": null, "type": "ID"},
                    "grip": {"value": 0.25},
                }}])
            );
            assert_eq!(
                out["anchors"],
                json!([{"name": "Pin", "value": null, "type": "ID"}])
            );
        }
        let rows = h.ok("scene.inspect", json!({"name_prefix": "Cube"}));
        assert_eq!(
            rows["objects"][0]["custom_props"],
            json!({"empty": null, "grip": 0.25})
        );
        let one = h.ok("scene.object_inspect", json!({"name": "Cube"}));
        assert_eq!(
            one["custom_props"],
            json!({
                "empty": {"value": null, "type": "ID"},
                "grip": {"value": 0.25, "type": "FLOAT"},
            })
        );
        let evaluated = h.ok("scene.object_inspect", json!({"objects": ["Cube"]}));
        assert_eq!(
            evaluated["frames"][0]["objects"][0]["custom_props"],
            json!({"empty": null, "grip": 0.25})
        );
    }

    #[test]
    fn a_keyed_object_lists_the_curves_of_its_own_slot() {
        let mut h = Harness::factory();
        let cube = h.engine.find(Kind::Object, "Cube").expect("cube");
        let light = h.engine.find(Kind::Object, "Light").expect("light");
        h.engine
            .keyframe_insert(cube, "location", 0, Some(1.0))
            .expect("key");
        h.engine
            .keyframe_insert(cube, "location", 0, Some(9.0))
            .expect("key");
        h.engine
            .keyframe_insert(light, "location", 1, Some(1.0))
            .expect("key");
        let out = h.ok("scene.object_inspect", json!({"name": "Cube"}));
        assert_eq!(
            out["fcurves"],
            json!([{"data_path": "location", "index": 0, "keyframe_count": 2, "modifiers": []}])
        );
        // The light takes the cube's action without a slot of its own in it: the cube's
        // curves do not animate the light.
        fn light_action<'a>(file: &'a Blend<'static>) -> &'a [u8] {
            let adt = object_record(file, "Light").follow("adt").expect("adt");
            adt.field("action").expect("action").bytes()
        }
        fn light_slot<'a>(file: &'a Blend<'static>) -> &'a [u8] {
            let adt = object_record(file, "Light").follow("adt").expect("adt");
            adt.field("slot_handle").expect("slot").bytes()
        }
        let action = object_record(h.engine.document(), "Cube")
            .follow("adt")
            .and_then(|adt| adt.field("action"))
            .expect("action")
            .bytes()
            .to_vec();
        patch(&mut h, light_action, &action);
        patch(&mut h, light_slot, &99i32.to_le_bytes());
        let out = h.ok("scene.object_inspect", json!({"name": "Light"}));
        assert_eq!(out["fcurves"], json!([]));
        let out = h.ok("scene.object_inspect", json!({"name": "Cube"}));
        assert_eq!(out["fcurves"][0]["keyframe_count"], 2);
    }

    #[test]
    fn drivers_are_listed_as_the_document_holds_them() {
        let mut h = Harness::factory();
        let cube = h.engine.find(Kind::Object, "Cube").expect("cube");
        h.engine
            .idprop_set(cube, "lift", json!(0.5))
            .expect("property");
        let lift = h.engine.driver_add(cube, "location", 2).expect("driver")[0];
        let variable = h
            .engine
            .driver_variable_add(lift, "lift")
            .expect("variable");
        h.engine
            .driver_set_target(variable, 0, Some(cube), "[\"lfit\"]")
            .expect("target");
        h.engine
            .driver_set_expression(lift, "lift * 2 + 1")
            .expect("expression");
        let turn = h
            .engine
            .driver_add(cube, "rotation_euler", 2)
            .expect("driver")[0];
        let variable = h.engine.driver_variable_add(turn, "rx").expect("variable");
        h.engine
            .driver_set_variable_type(variable, drivers::TRANSFORMS as i32)
            .expect("type");
        h.engine
            .driver_set_target_id(variable, 0, Some(cube))
            .expect("target");
        h.engine
            .driver_set_expression(turn, "rx")
            .expect("expression");

        let out = h.ok("scene.object_inspect", json!({"name": "Cube"}));
        let listed = out["drivers"].as_array().expect("drivers");
        assert_eq!(listed.len(), 2);
        assert_eq!(
            listed[0],
            json!({
                "source": "object",
                "data_path": "location",
                "index": 2,
                "rna_path": "objects[\"Cube\"].animation_data.drivers[0]",
                "expression": "lift * 2 + 1",
                "is_simple_expression": true,
                "is_valid": false,
                "variables": [{"name": "lift", "type": "SINGLE_PROP", "is_valid": true, "targets": [
                    {"id_type": "OBJECT", "id": "Cube", "data_path": "[\"lfit\"]", "is_valid": false}
                ]}],
            })
        );
        assert_eq!(listed[1]["is_valid"], true);
        assert_eq!(
            listed[1]["variables"],
            json!([{"name": "rx", "type": "TRANSFORMS", "is_valid": true, "targets": [{
                "id_type": "OBJECT",
                "id": "Cube",
                "bone_target": "",
                "transform_type": "LOC_X",
                "transform_space": "WORLD_SPACE",
                "is_valid": true,
            }]}])
        );

        // The repaired path resolves. A local-space rotation channel is as valid as any, and
        // says how its rotation is read.
        fn lift_path<'a>(file: &'a Blend<'static>) -> &'a [u8] {
            driver_target(file, "Cube", 0)
                .data("rna_path")
                .expect("path")
        }
        patch(&mut h, lift_path, b"[\"lift\"]");
        fn turn_channel<'a>(file: &'a Blend<'static>) -> &'a [u8] {
            let target = driver_target(file, "Cube", 1);
            target.field("transChan").expect("channel").bytes()
        }
        fn turn_flag<'a>(file: &'a Blend<'static>) -> &'a [u8] {
            let target = driver_target(file, "Cube", 1);
            target.field("flag").expect("flag").bytes()
        }
        patch(&mut h, turn_channel, &3i16.to_le_bytes());
        patch(&mut h, turn_flag, &12i16.to_le_bytes());
        let out = h.ok("scene.object_inspect", json!({"name": "Cube"}));
        assert_eq!(out["drivers"][0]["is_valid"], true);
        assert_eq!(
            out["drivers"][0]["variables"][0]["targets"][0]["is_valid"],
            true
        );
        let target = &out["drivers"][1]["variables"][0]["targets"][0];
        assert_eq!(target["transform_type"], "ROT_X");
        assert_eq!(target["transform_space"], "LOCAL_SPACE");
        assert_eq!(target["rotation_mode"], "AUTO");
        assert_eq!(target["is_valid"], true);
        assert!(target.get("data_path").is_none());

        // An expression that needs an interpreter cannot run here, and is not a simple one.
        fn turn_expression<'a>(file: &'a Blend<'static>) -> &'a [u8] {
            let (_, _, driver) = drivers::drivers(object_record(file, "Cube"))
                .nth(1)
                .expect("driver");
            driver.field("expression").expect("expression").bytes()
        }
        patch(&mut h, turn_expression, b"len([1, 2])\0");
        let out = h.ok("scene.object_inspect", json!({"name": "Cube"}));
        assert_eq!(out["drivers"][1]["is_valid"], false);
        assert_eq!(out["drivers"][1]["is_simple_expression"], false);
        assert_eq!(out["drivers"][1]["expression"], "len([1, 2])");
    }

    #[test]
    fn an_object_scaled_to_nothing_collapses_to_its_origin() {
        let mut h = Harness::factory();
        set_vector(&mut h, "Cube", "location", [5.0, 0.0, 0.0]);
        set_vector(&mut h, "Cube", "rotation_euler", [0.0, 0.0, 1.0]);
        set_vector(&mut h, "Cube", "scale", [0.0, 0.0, 0.0]);
        let collapsed = json!([
            [0.0, 0.0, 0.0, 5.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]);
        let point = json!({"min": [5.0, 0.0, 0.0], "max": [5.0, 0.0, 0.0]});
        let rows = h.ok("scene.object_inspect", json!({"objects": ["Cube"]}));
        let row = &rows["frames"][0]["objects"][0];
        assert_eq!(row["location"], json!([5.0, 0.0, 0.0]));
        assert_eq!(row["scale"], json!([0.0, 0.0, 0.0]));
        assert_eq!(row["rotation_euler"], json!([0.0, 0.0, 0.0]));
        assert_eq!(row["local_scale"], json!([0.0, 0.0, 0.0]));
        assert_eq!(row["local_rotation_euler"], json!([0.0, 0.0, 1.0]));
        assert_eq!(row["matrix_world"], collapsed);
        assert_eq!(row["world_bbox"], point);
        let one = h.ok("scene.object_inspect", json!({"name": "Cube"}));
        assert_eq!(one["world_matrix"], collapsed);
        assert_eq!(one["world_bbox"], point);
        assert_eq!(one["transform"]["scale"], json!([0.0, 0.0, 0.0]));
        let listed = h.ok(
            "scene.inspect",
            json!({"include_bounds": true, "name_prefix": "Cube"}),
        );
        assert_eq!(listed["objects"][0]["world_bbox"], point);
    }

    #[test]
    fn cycles_samples_are_read_as_the_number_they_are() {
        let mut h = Harness::factory();
        h.engine
            .rna_set_str("scene.render.engine", "CYCLES")
            .expect("engine");
        let scene = h.engine.active_scene().expect("scene");
        for (stored, samples) in [
            (json!({"samples": 64.0}), 64),
            (json!({"samples": 32}), 32),
            (json!({"other": 1}), 4096),
            (json!(7), 4096),
        ] {
            h.engine
                .idprop_set(scene, "cycles", stored.clone())
                .expect("property");
            let out = h.ok("scene.inspect", json!({}));
            assert_eq!(out["samples"], samples, "{stored}");
            let rows = h.ok("scene.inspect", json!({"limit": 0}));
            assert_eq!(rows["samples"], samples, "{stored}");
        }
    }

    #[test]
    fn rows_follow_animation_and_leave_the_document_alone() {
        let mut h = Harness::factory();
        let cube = h.engine.find(Kind::Object, "Cube").expect("cube");
        h.engine
            .keyframe_insert(cube, "location", 0, Some(1.0))
            .expect("key");
        set_vector(&mut h, "Cube", "location", [10.0, 0.0, 0.0]);
        h.engine
            .keyframe_insert(cube, "location", 0, Some(11.0))
            .expect("key");
        let bytes = h.engine.document().as_bytes().to_vec();
        let out = h.ok(
            "scene.object_inspect",
            json!({"objects": ["Cube", "Light"], "frames": [1, 6, 11]}),
        );
        let x = |frame: usize, key: &str| {
            out["frames"][frame]["objects"][0][key][0]
                .as_f64()
                .expect("number")
        };
        assert_eq!(x(0, "local_location"), 0.0);
        assert_eq!(x(2, "local_location"), 10.0);
        assert!((x(1, "local_location") - 5.0).abs() < 0.5);
        for frame in 0..3 {
            assert_eq!(x(frame, "location"), x(frame, "local_location"));
            // The light is not animated: its row is the document's, at every frame.
            let light = &out["frames"][frame]["objects"][1];
            assert_eq!(light["name"], "Light");
            assert_eq!(light["local_location"], json!([2.0, -2.0, 4.0]));
            assert_eq!(light["location"], json!([2.0, -2.0, 4.0]));
        }
        assert_eq!(h.engine.document().as_bytes(), bytes.as_slice());
        assert_eq!(h.engine.frame(), 1);
    }

    #[test]
    fn a_transform_that_is_not_a_number_stays_out_of_results() {
        let mut h = Harness::factory();
        fn cube_x<'a>(file: &'a Blend<'static>) -> &'a [u8] {
            object_record(file, "Cube")
                .field("loc")
                .expect("location")
                .bytes()
        }
        patch(&mut h, cube_x, &f32::NAN.to_le_bytes());
        // Each result is checked against its schema: no null stands where a number must.
        h.ok("scene.inspect", json!({}));
        let rows = h.ok(
            "scene.inspect",
            json!({"detail": true, "include_bounds": true}),
        );
        let cube = rows["objects"]
            .as_array()
            .expect("rows")
            .iter()
            .find(|row| row["name"] == "Cube")
            .expect("cube");
        assert_eq!(cube["location"], json!([0.0, 0.0, 0.0]));
        let one = h.ok("scene.object_inspect", json!({"name": "Cube"}));
        assert_eq!(one["transform"]["location"][0], 0.0);
        h.ok("scene.object_inspect", json!({}));
        h.ok("scene.object_inspect", json!({"name": "Cube", "frame": 5}));
    }

    #[test]
    fn a_large_number_keeps_its_value() {
        let mut h = Harness::factory();
        let cube = h.engine.find(Kind::Object, "Cube").expect("cube");
        h.engine
            .idprop_set(cube, "big", json!(1e305))
            .expect("property");
        h.engine
            .idprop_set(cube, "arr", json!([1e305, -1e305]))
            .expect("property");
        let pin = h.engine.create_object("Pin", None).expect("pin");
        h.engine
            .idprop_set(pin, "anchor", json!(-1e305))
            .expect("property");
        let one = h.ok("scene.object_inspect", json!({"name": "Cube"}));
        assert_eq!(one["custom_props"]["big"]["value"], 1e305);
        assert_eq!(one["custom_props"]["arr"]["value"], json!([1e305, -1e305]));
        for params in [json!({}), json!({"detail": true})] {
            let out = h.ok("scene.inspect", params);
            assert_eq!(out["custom_props"][0]["props"]["big"]["value"], 1e305);
            assert_eq!(
                out["custom_props"][0]["props"]["arr"]["value"],
                json!([1e305, -1e305])
            );
            assert_eq!(out["anchors"][0]["value"], -1e305);
        }
        let rows = h.ok("scene.inspect", json!({"name_prefix": "Cube"}));
        assert_eq!(
            rows["objects"][0]["custom_props"],
            json!({"big": 1e305, "arr": [1e305, -1e305]})
        );
        // Rounding never leaves the numbers: the largest one is itself at five decimals.
        assert_eq!(r5(f64::MAX), f64::MAX);
        assert_eq!(r5(-f64::MAX), -f64::MAX);
        assert_eq!(r5(1.234_567_89), 1.23457);
        assert_eq!(r5(-0.000_001), 0.0);
        assert_eq!(r5(f64::NAN), 0.0);
        let mut bounds = json!({"min": -f64::MAX, "max": f64::MAX, "step": 0.123_456_789});
        round_json_value(&mut bounds);
        assert_eq!(
            bounds,
            json!({"min": -f64::MAX, "max": f64::MAX, "step": 0.12346})
        );
    }

    #[test]
    fn a_frame_rate_base_is_reported_only_when_it_divides() {
        fn base<'a>(file: &'a Blend<'static>) -> &'a [u8] {
            let scene = file.ids("SC").next().expect("scene");
            scene.field("r.frs_sec_base").expect("base").bytes()
        }
        for (stored, reported) in [
            (1.001f32, Some(1.001)),
            (1.0, None),
            (0.0, None),
            (-2.0, None),
            (f32::INFINITY, None),
            (f32::NAN, None),
        ] {
            let mut h = Harness::factory();
            patch(&mut h, base, &stored.to_le_bytes());
            let out = h.ok("scene.inspect", json!({}));
            assert_eq!(
                out.get("fps_base").and_then(Value::as_f64),
                reported,
                "{stored}"
            );
        }
    }

    #[test]
    fn an_action_range_that_is_not_a_number_is_still_two_numbers() {
        let mut h = Harness::factory();
        let cube = h.engine.find(Kind::Object, "Cube").expect("cube");
        h.engine
            .keyframe_insert(cube, "location", 0, Some(1.0))
            .expect("key");
        fn key_frame<'a>(file: &'a Blend<'static>) -> &'a [u8] {
            let action = file.ids("AC").next().expect("action");
            let curve = ba_data_abi::blend::rig::action(action)
                .and_then(|action| action.all_fcurves().next().map(|curve| curve.old))
                .and_then(|old| action.get(old))
                .expect("curve");
            // The key's own point: the middle of its three.
            let points = curve.follow("bezt").expect("keys").field("vec");
            &points.expect("points").bytes()[12..]
        }
        for frame in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            patch(&mut h, key_frame, &frame.to_le_bytes());
            for params in [json!({}), json!({"detail": true})] {
                let out = h.ok("scene.inspect", params);
                let action = &out["actions"][0];
                assert_eq!(action["name"], "CubeAction");
                assert_eq!(action["frame_start"], 0.0, "{frame}");
                assert_eq!(action["frame_end"], 0.0, "{frame}");
            }
        }
    }

    #[test]
    fn a_camera_s_focus_is_a_number_or_the_file_does_not_open() {
        fn enabled<'a>(file: &'a Blend<'static>) -> &'a [u8] {
            let camera = file.ids("CA").next().expect("camera");
            camera.field("dof.flag").expect("flag").bytes()
        }
        fn focus<'a>(file: &'a Blend<'static>) -> &'a [u8] {
            let camera = file.ids("CA").next().expect("camera");
            camera.field("dof.focus_distance").expect("focus").bytes()
        }
        fn fstop<'a>(file: &'a Blend<'static>) -> &'a [u8] {
            let camera = file.ids("CA").next().expect("camera");
            camera.field("dof.aperture_fstop").expect("fstop").bytes()
        }
        type Field = for<'a> fn(&'a Blend<'static>) -> &'a [u8];
        let opened = |field: Field, value: f32| {
            let mut h = Harness::factory();
            patch(&mut h, enabled, &[1]);
            let file = h.engine.document();
            let at = field(file).as_ptr() as usize - file.as_bytes().as_ptr() as usize;
            let mut stream = file.as_bytes().to_vec();
            stream[at..at + 4].copy_from_slice(&value.to_le_bytes());
            NativeEngine::from_bytes(&stream).ok().map(|engine| {
                h.engine = engine;
                h
            })
        };
        // The engine opens no file whose depth of field is not a pair of positive numbers,
        // so a row never has one to report.
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1.0] {
            assert!(opened(focus, bad).is_none(), "focus {bad}");
            assert!(opened(fstop, bad).is_none(), "f-stop {bad}");
        }
        let mut h = opened(focus, f32::MAX).expect("a far focus is a focus");
        for params in [
            json!({"type_filter": "CAMERA"}),
            json!({"type_filter": "CAMERA", "detail": true}),
        ] {
            let out = h.ok("scene.inspect", params);
            let dof = &out["objects"][0]["data"]["dof"];
            assert_eq!(dof["focus_distance"], f64::from(f32::MAX));
            assert_eq!(dof["aperture_fstop"], 2.8);
        }
        // Whatever a setting holds, what is not a number in it reads as zero at any depth.
        let mut data =
            json!({"lens": null, "dof": {"focus_distance": null, "aperture_fstop": 2.8}});
        zero_nulls(&mut data);
        assert_eq!(
            data,
            json!({"lens": 0.0, "dof": {"focus_distance": 0.0, "aperture_fstop": 2.8}})
        );
    }
}
