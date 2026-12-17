//! Mesh editing helpers: the ordered bmesh pipeline (`mesh.bmesh_ops`) and the vertex-group
//! and smooth-shading primitives shared with `script.run`'s bulk.* calls.
//!
//! `mesh.bmesh_ops` validates the pipeline in Rust (command/op names, op count, each op's
//! parameters) and runs it in the shim (`ba_bmesh_ops_json`) on one temporary BMesh, each op's
//! selection resolved against the geometry the earlier ones made; a failing op leaves the mesh
//! unchanged.

use crate::{CommandContext, HandlerRegistry};
use ba_protocol::{CommandError, ErrorCode};
use blender_sys::BlenderEngine;
use serde_json::{Value, json};

use super::scene::{as_vec3, round_vec3, shim_err};

const MAX_BMESH_OPS: usize = 128;

fn validation(message: impl Into<String>) -> CommandError {
    CommandError::new(ErrorCode::ValidationError, message)
        .with_hint("Run `ba describe <command>` to inspect the expected mesh fields.")
}

/// Set smooth/flat shading on every polygon.
#[allow(dead_code)]
pub(crate) fn set_smooth(
    engine: &BlenderEngine,
    object: &str,
    smooth: bool,
) -> Result<(), CommandError> {
    engine.mesh_set_smooth(object, smooth).map_err(shim_err)
}

fn require_mesh(engine: &BlenderEngine, object: &str) -> Result<(), CommandError> {
    match super::scene::object_type(engine, object) {
        None => Err(
            CommandError::new(ErrorCode::NotFound, format!("Object '{object}' not found"))
                .with_hint("Run scene.inspect to list object names."),
        ),
        Some(found) if found != "MESH" => Err(CommandError::new(
            ErrorCode::InvalidState,
            format!("Object '{object}' is a {found} object, not a mesh"),
        )
        .with_hint("Use a mesh object, or build geometry from script.run.")
        .with_details(json!({"object": object, "type": found}))),
        Some(_) => Ok(()),
    }
}

/// One group's weights for [`apply_vertex_groups`].
pub struct GroupWeights {
    pub name: String,
    pub indices: Vec<i32>,
    pub weights: Vec<f32>,
    pub mode: i32,
}

/// Apply groups, removals and clear to a mesh object and return the vertex-group listing.
pub fn apply_vertex_groups(
    engine: &BlenderEngine,
    object: &str,
    groups: &[GroupWeights],
    remove: &[String],
    clear: bool,
) -> Result<Value, CommandError> {
    require_mesh(engine, object)?;
    let fail = |e: blender_sys::ShimError, group: &str| {
        shim_err(e).with_details(json!({"object": object, "group": group}))
    };
    if clear {
        engine
            .rig_op_json("vgroup_clear", &json!({"object": object}).to_string())
            .map_err(shim_err)?;
    }
    for name in remove {
        engine
            .rig_op_json(
                "vgroup_remove",
                &json!({"object": object, "group": name}).to_string(),
            )
            .map_err(|e| fail(e, name))?;
    }
    for group in groups {
        if group.name.is_empty() {
            return Err(validation("Every vertex group needs a name"));
        }
        engine
            .vertex_group_assign(
                object,
                &group.name,
                &group.indices,
                &group.weights,
                group.mode,
            )
            .map_err(|e| fail(e, &group.name))?;
    }
    let raw = engine
        .rig_op_json("vgroup_list", &json!({"object": object}).to_string())
        .map_err(shim_err)?;
    let mut out: Value = serde_json::from_str(&raw).unwrap_or(json!({}));
    out["object"] = json!(object);
    out["removed"] = json!(remove);
    Ok(out)
}

// ---------------------------------------------------------------------------
// mesh.bmesh_ops
// ---------------------------------------------------------------------------

/// Validate the ordered op list in Rust before touching geometry.
fn validate_ops(params: &Value) -> Result<Vec<Value>, CommandError> {
    let ops = params
        .get("ops")
        .and_then(Value::as_array)
        .ok_or_else(|| validation("mesh.bmesh_ops requires an 'ops' array"))?;
    if ops.is_empty() {
        return Err(validation("'ops' must contain at least one operation"));
    }
    if ops.len() > MAX_BMESH_OPS {
        return Err(validation(format!(
            "Too many ops ({}); maximum is {MAX_BMESH_OPS}",
            ops.len()
        ))
        .with_details(json!({"count": ops.len(), "max": MAX_BMESH_OPS})));
    }
    for (index, op) in ops.iter().enumerate() {
        let map = op
            .as_object()
            .ok_or_else(|| validation(format!("ops[{index}] must be an object")))?;
        let name = map.get("op").and_then(Value::as_str);
        match name.map(|name| (name, ba_spec::specs::mesh::op_schema(name))) {
            Some((name, Some(schema))) => check_op(index, name, op, &schema)?,
            Some((name, None)) => {
                let mut available = ba_spec::specs::mesh::op_names();
                available.sort_unstable();
                return Err(validation(format!("Unknown bmesh op '{name}'"))
                    .with_hint("Use one of the documented bmesh operations.")
                    .with_details(json!({
                        "op": name,
                        "available": available,
                        "index": index,
                    })));
            }
            None => {
                return Err(
                    validation(format!("ops[{index}] requires an 'op' discriminator"))
                        .with_details(json!({"index": index})),
                );
            }
        }
    }
    Ok(ops.clone())
}

/// Check one `ops` entry against its op's own schema (the command schema lists only op names),
/// naming the entry and the parameters its op takes.
fn check_op(index: usize, name: &str, op: &Value, schema: &Value) -> Result<(), CommandError> {
    let errors: Vec<String> = ba_spec::validate_params(op, schema)
        .into_iter()
        .map(|error| match error.strip_prefix("params") {
            Some(rest) => format!("params.ops[{index}]{rest}"),
            None => error,
        })
        .collect();
    if errors.is_empty() {
        return Ok(());
    }
    let accepted: Vec<&String> = schema["properties"]
        .as_object()
        .into_iter()
        .flat_map(|props| props.keys())
        .filter(|key| *key != "op")
        .collect();
    let names: Vec<&str> = accepted.iter().map(|key| key.as_str()).collect();
    Err(CommandError::new(
        ErrorCode::ValidationError,
        format!("Invalid ops[{index}] ({name}): {}", errors.join("; ")),
    )
    .with_hint(format!(
        "{name} takes {}; every op's parameters are in the full form of `ba describe mesh.bmesh_ops`.",
        names.join(", ")
    ))
    .with_details(json!({"index": index, "op": name, "errors": errors, "accepted": names})))
}

/// Execute the bmesh pipeline and write geometry back atomically.
fn apply_bmesh_ops(
    engine: &BlenderEngine,
    object: &str,
    ops: &[Value],
) -> Result<Value, CommandError> {
    let raw = engine
        .bmesh_ops_json(object, &Value::Array(ops.to_vec()).to_string())
        .map_err(shim_err)?;
    let mut val: Value = serde_json::from_str(&raw).map_err(|e| {
        CommandError::new(
            ErrorCode::InternalError,
            format!("Invalid ba_bmesh_ops_json: {e}"),
        )
    })?;
    let names: Vec<Value> = ops
        .iter()
        .filter_map(|o| o.get("op").and_then(Value::as_str))
        .map(|s| json!(s))
        .collect();
    if let Some(obj) = val.as_object_mut() {
        obj.insert("ops_applied".into(), Value::Array(names));
    }
    super::canonical_mesh_counts(&mut val);
    Ok(val)
}

pub fn handle_bmesh_ops(
    ctx: &mut CommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    let name = params
        .get("object")
        .and_then(Value::as_str)
        .ok_or_else(|| validation("mesh.bmesh_ops requires 'object'"))?;
    require_mesh(ctx.engine, name)?;
    let ops = validate_ops(params)?;
    // For position-only operations transfer Blender's resulting vertices,
    // not the operation or the caller's selection. Topology edits fence.
    let id = if ctx.state.mirror.active()
        && ops.iter().all(|op| {
            matches!(
                op["op"].as_str(),
                Some("scale_verts" | "translate_verts" | "smooth" | "gaussian_deform")
            )
        }) {
        crate::mirror::with_scope(|| Ok(ctx.state.mirror.deform(name)))?
    } else {
        None
    };
    if id.is_none() {
        ctx.state.mirror.invalidate()
    }
    let mut out = apply_bmesh_ops(ctx.engine, name, &ops)?;
    if let Some(id) = id {
        crate::mirror::with_scope(|| {
            ctx.state
                .mirror
                .finish(ctx.engine, &std::collections::BTreeSet::from([id]));
            Ok(())
        })?;
    }
    if let Some(obj) = out.as_object_mut()
        && let Some(bbox) = obj.get("bbox").cloned()
    {
        let rounded = round_bbox(&bbox);
        obj.insert("bbox".into(), rounded);
    }
    crate::eval::mark(ctx.state, crate::eval::Pending::Tagged);
    Ok(out)
}

fn round_bbox(bbox: &Value) -> Value {
    let mut out = serde_json::Map::new();
    for key in ["min", "max", "center", "dimensions"] {
        let rounded = bbox
            .get(key)
            .and_then(as_vec3)
            .map(round_vec3)
            .unwrap_or_else(|| json!([0.0, 0.0, 0.0]));
        out.insert(key.to_string(), rounded);
    }
    Value::Object(out)
}

pub fn register(reg: &mut HandlerRegistry) {
    reg.register("mesh.bmesh_ops", handle_bmesh_ops);
    reg.register("mesh.from_buffers", super::mesh_buffers::handle);
    reg.register("mesh.sculpt_strokes", super::mesh_sculpt::handle);
}
