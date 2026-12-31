//! Object, transform, hierarchy, material-slot, modifier, shape-key, constraint and
//! animation-curve operations on an engine-backed scene.

use super::{
    BA_INVALID_ID, BaBounds, EngineCtx, check_finite, check_finite3, object_kind_code, shim_err,
};
use crate::{Result, invalid};
use ba_core::dom::{FieldEdits, Handle, Kind, NativeEngine};
use glam::{Mat4, Vec3};

fn zero_scale(scale: [f32; 3]) -> crate::Failure {
    invalid(&format!(
        "scale is {scale:?} | fix: use a number other than 0 on every axis; call .hide() to remove an object from view"
    ))
}

fn vec3_from_json(value: serde_json::Value, what: &str) -> Result<[f32; 3]> {
    let array = value.as_array().ok_or_else(|| invalid(what))?;
    if array.len() != 3 {
        return Err(invalid(what));
    }
    let mut xyz = [0.0f32; 3];
    for (slot, item) in xyz.iter_mut().zip(array) {
        let number = item
            .as_f64()
            .filter(|number| number.is_finite())
            .ok_or_else(|| invalid(what))?;
        *slot = number as f32;
    }
    check_finite3(xyz, what)?;
    Ok(xyz)
}

fn read_vec3(
    engine: &NativeEngine,
    object: Handle,
    property: &str,
    what: &str,
) -> Result<[f32; 3]> {
    let value = engine.get_json(object, property).map_err(shim_err)?;
    vec3_from_json(value, what)
}

fn write_vec3(
    ctx: &mut EngineCtx<'_>,
    object: Handle,
    property: &str,
    value: [f32; 3],
    what: &str,
) -> Result<()> {
    check_finite3(value, what)?;
    ctx.engine
        .set_vec(object, property, &value)
        .map_err(shim_err)
}

/// The authored inverse-parent matrix of an Object (identity when unset).
fn parent_inverse(engine: &NativeEngine, object: Handle) -> Result<Mat4> {
    let value = engine.value(object).map_err(shim_err)?;
    if value.field("parentinv").is_none() {
        return Ok(Mat4::IDENTITY);
    }
    let values = value.floats::<16>("parentinv");
    if values.iter().all(|component| *component == 0.0) {
        return Ok(Mat4::IDENTITY);
    }
    if values.iter().any(|component| !component.is_finite()) {
        return Err(invalid("non-finite parent inverse"));
    }
    Ok(Mat4::from_cols_array(&values))
}

/// Translate an Object by a world-space delta while preserving its rotation,
/// scale and parent relationship.
fn translate_world(ctx: &mut EngineCtx<'_>, object: Handle, delta: [f32; 3]) -> Result<()> {
    check_finite3(delta, "translation")?;
    let world_delta = Vec3::from_array(delta);
    let local_delta = if let Some(parent) = ctx.engine.ptr(object, "parent").map_err(shim_err)? {
        let parent_world = ctx.world_matrix(parent);
        let inverse = parent_inverse(ctx.engine, object)?;
        let basis = parent_world * inverse;
        let determinant = basis.determinant();
        if !determinant.is_finite() || determinant.abs() <= 1e-30 {
            return Err(invalid("the parent's scale is 0 on an axis | fix: give the parent a scale other than 0 first"));
        }
        basis.inverse().transform_vector3(world_delta)
    } else {
        world_delta
    };
    let current = read_vec3(ctx.engine, object, "location", "object location")?;
    let next = Vec3::from_array(current) + local_delta;
    write_vec3(ctx, object, "location", next.to_array(), "object location")
}

fn object_data(ctx: &EngineCtx<'_>, object: Handle) -> Result<Option<Handle>> {
    ctx.engine.ptr(object, "data").map_err(shim_err)
}

fn mesh_data(ctx: &EngineCtx<'_>, object: Handle) -> Result<Option<Handle>> {
    let Some(data) = object_data(ctx, object)? else {
        return Ok(None);
    };
    if ctx.engine.kind(data).map_err(shim_err)? != Kind::Mesh {
        return Ok(None);
    }
    Ok(Some(data))
}

pub(crate) fn name(ctx: &mut EngineCtx<'_>, id: u32) -> Result<String> {
    let object = ctx.resolve_object(id)?;
    Ok(ctx.object_name_str(object))
}

pub(crate) fn kind(ctx: &mut EngineCtx<'_>, id: u32) -> Result<u32> {
    let object = ctx.resolve_object(id)?;
    Ok(object_kind_code(ctx.engine, object))
}

pub(crate) fn bounds(ctx: &mut EngineCtx<'_>, id: u32, evaluated: bool) -> Result<BaBounds> {
    let object = ctx.resolve_object(id)?;
    ctx.world_bounds(object, evaluated)
}

pub(crate) fn get_pos(ctx: &mut EngineCtx<'_>, id: u32) -> Result<[f32; 3]> {
    let object = ctx.resolve_object(id)?;
    read_vec3(ctx.engine, object, "location", "object location")
}

pub(crate) fn get_rot(ctx: &mut EngineCtx<'_>, id: u32) -> Result<[f32; 3]> {
    let object = ctx.resolve_object(id)?;
    read_vec3(ctx.engine, object, "rotation_euler", "object rotation")
}

pub(crate) fn get_scale(ctx: &mut EngineCtx<'_>, id: u32) -> Result<[f32; 3]> {
    let object = ctx.resolve_object(id)?;
    read_vec3(ctx.engine, object, "scale", "object scale")
}

pub(crate) fn set_pose(
    ctx: &mut EngineCtx<'_>,
    id: u32,
    channel: u32,
    frame: u32,
    x: f32,
    y: f32,
    z: f32,
) -> Result {
    let value = [x, y, z];
    check_finite3(value, "pose")?;
    let object = ctx.resolve_object(id)?;
    match channel {
        0 => {
            write_vec3(ctx, object, "location", value, "object location")?;
        }
        1 => {
            write_vec3(ctx, object, "rotation_euler", value, "object rotation")?;
        }
        2 => {
            if value.contains(&0.0) {
                return Err(zero_scale(value));
            }
            write_vec3(ctx, object, "scale", value, "object scale")?;
        }
        3 => {
            ctx.engine
                .keyframes_insert(object, "location", &[(f64::from(frame), value.to_vec())])
                .map_err(shim_err)?;
        }
        4 => {
            ctx.engine
                .keyframes_insert(
                    object,
                    "rotation_euler",
                    &[(f64::from(frame), value.to_vec())],
                )
                .map_err(shim_err)?;
        }
        5 => {
            if value.contains(&0.0) {
                return Err(zero_scale(value));
            }
            ctx.engine
                .keyframes_insert(object, "scale", &[(f64::from(frame), value.to_vec())])
                .map_err(shim_err)?;
        }
        _ => return Err(invalid("unknown pose channel")),
    }
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn move_by(ctx: &mut EngineCtx<'_>, id: u32, dx: f32, dy: f32, dz: f32) -> Result {
    let delta = [dx, dy, dz];
    check_finite3(delta, "translation")?;
    let object = ctx.resolve_object(id)?;
    translate_world(ctx, object, delta)?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn rotate_by(ctx: &mut EngineCtx<'_>, id: u32, drx: f32, dry: f32, drz: f32) -> Result {
    let delta = [drx, dry, drz];
    check_finite3(delta, "rotation")?;
    let object = ctx.resolve_object(id)?;
    let current = read_vec3(ctx.engine, object, "rotation_euler", "object rotation")?;
    let next = [
        current[0] + delta[0],
        current[1] + delta[1],
        current[2] + delta[2],
    ];
    write_vec3(ctx, object, "rotation_euler", next, "object rotation")?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn set_transform(ctx: &mut EngineCtx<'_>, id: u32, trs: &[f32]) -> Result {
    if trs.len() != 9 {
        return Err(invalid(&format!("got {} transform numbers | fix: pass 9: location xyz, rotation xyz in radians, scale xyz", trs.len())));
    }
    let location = [trs[0], trs[1], trs[2]];
    let rotation = [trs[3], trs[4], trs[5]];
    let scale = [trs[6], trs[7], trs[8]];
    check_finite3(location, "object location")?;
    check_finite3(rotation, "object rotation")?;
    check_finite3(scale, "object scale")?;
    if scale.contains(&0.0) {
        return Err(zero_scale(scale));
    }
    let object = ctx.resolve_object(id)?;
    write_vec3(ctx, object, "location", location, "object location")?;
    write_vec3(ctx, object, "rotation_euler", rotation, "object rotation")?;
    write_vec3(ctx, object, "scale", scale, "object scale")?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn get_parent(ctx: &mut EngineCtx<'_>, id: u32) -> Result<Option<u32>> {
    let object = ctx.resolve_object(id)?;
    let parent = ctx.engine.ptr(object, "parent").map_err(shim_err)?;
    Ok(parent.map(|parent| ctx.intern_object(parent)))
}

pub(crate) fn set_parent(ctx: &mut EngineCtx<'_>, child_id: u32, parent_id: u32) -> Result {
    if child_id == parent_id {
        return Err(invalid("the parent is the object itself | fix: pass another object as the parent"));
    }
    let child = ctx.resolve_object(child_id)?;
    let parent = ctx.resolve_object(parent_id)?;
    ctx.engine
        .set_ptr(child, "parent", Some(parent))
        .map_err(shim_err)?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn unparent(ctx: &mut EngineCtx<'_>, id: u32) -> Result {
    let object = ctx.resolve_object(id)?;
    ctx.engine
        .set_ptr(object, "parent", None)
        .map_err(shim_err)?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn children(ctx: &mut EngineCtx<'_>, id: u32) -> Result<Vec<u32>> {
    let object = ctx.resolve_object(id)?;
    let old = object.old();
    let mut found = Vec::new();
    for candidate in ctx.engine.items(Kind::Object) {
        let parent = ctx.engine.value(candidate).map_err(shim_err)?.ptr("parent");
        if parent == old {
            found.push(candidate);
        }
    }
    Ok(found
        .into_iter()
        .map(|child| ctx.intern_object(child))
        .collect())
}

pub(crate) fn duplicate(
    ctx: &mut EngineCtx<'_>,
    id: u32,
    new_name: Option<&str>,
    linked_data: bool,
) -> Result<u32> {
    if let Some(name) = new_name
        && (name.is_empty() || name.contains('\0'))
    {
        return Err(invalid("the new object name is empty | fix: pass a non-empty name"));
    }
    let source = ctx.resolve_object(id)?;
    let source_data = object_data(ctx, source)?;
    let copy = ctx.engine.copy_id(source).map_err(shim_err)?;
    let mut data_copy = None;
    let outcome = (|| -> Result<()> {
        if !linked_data && let Some(data) = source_data {
            let created = ctx.engine.copy_id(data).map_err(shim_err)?;
            data_copy = Some(created);
            ctx.engine
                .set_ptr(copy, "data", Some(created))
                .map_err(shim_err)?;
        }
        if let Some(name) = new_name {
            ctx.engine
                .set_json(copy, "name", serde_json::Value::String(name.to_owned()))
                .map_err(shim_err)?;
        }
        let scene = ctx.engine.active_scene().map_err(shim_err)?;
        let master = ctx
            .engine
            .ptr(scene, "master_collection")
            .map_err(shim_err)?
            .ok_or_else(|| invalid("active scene has no master collection"))?;
        let src_old = source.old();
        let mut linked_any = false;
        let in_master = ctx
            .engine
            .value(master)
            .map_err(shim_err)?
            .list("gobject")
            .any(|g| g.ptr("object") == src_old);
        if in_master {
            ctx.engine.link_object(master, copy).map_err(shim_err)?;
            linked_any = true;
        }
        let col_names: Vec<String> = ctx
            .engine
            .document()
            .ids("GR")
            .filter(|c| c.list("gobject").any(|g| g.ptr("object") == src_old))
            .map(|c| c.id_name().to_owned())
            .collect();
        for col_name in col_names {
            if let Ok(col) = ctx.engine.find(Kind::Collection, &col_name) {
                ctx.engine.link_object(col, copy).map_err(shim_err)?;
                linked_any = true;
            }
        }
        if !linked_any {
            ctx.engine.link_object(master, copy).map_err(shim_err)?;
        }
        Ok(())
    })();
    if let Err(error) = outcome {
        let _ = ctx.engine.remove_object_unlinking(copy);
        if let Some(data) = data_copy {
            let _ = ctx.engine.remove(data);
        }
        return Err(error);
    }
    let out = ctx.intern_object(copy);
    ctx.mark_edited();
    Ok(out)
}

pub(crate) fn delete(ctx: &mut EngineCtx<'_>, id: u32) -> Result {
    let object = ctx.resolve_object(id)?;
    if !crate::actor::delete_object(ctx.engine, object).map_err(shim_err)? {
        ctx.engine
            .remove_object_unlinking(object)
            .map_err(shim_err)?;
    }
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn set_hidden(ctx: &mut EngineCtx<'_>, id: u32, hidden: bool) -> Result {
    let object = ctx.resolve_object(id)?;
    crate::actor::set_object_hidden(ctx.engine, object, hidden).map_err(shim_err)?;
    ctx.mark_edited();
    Ok(())
}

/// Key `hide_render` and `hide_viewport` at `frame`, so the object shows or hides from that
/// frame on. The keys hold (constant interpolation) until the next visibility key. The
/// object's static flags are left as they were.
pub(crate) fn key_hidden(ctx: &mut EngineCtx<'_>, id: u32, frame: u32, hidden: bool) -> Result {
    let object = ctx.resolve_object(id)?;
    let frame = f64::from(frame);
    for path in ["hide_render", "hide_viewport"] {
        let previous = ctx.engine.get_json(object, path).map_err(shim_err)?;
        ctx.engine
            .set_json(object, path, serde_json::Value::Bool(hidden))
            .map_err(shim_err)?;
        let keyed = ctx.engine.keyframe_insert(object, path, -1, Some(frame));
        ctx.engine.set_json(object, path, previous).map_err(shim_err)?;
        keyed.map_err(shim_err)?;
    }
    let mut edits = ctx.engine.field_edits();
    if stage_interpolation(ctx.engine, object, 7, 0, &mut edits)? {
        ctx.engine.apply_fields(edits).map_err(shim_err)?;
    }
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn is_hidden(ctx: &mut EngineCtx<'_>, id: u32) -> Result<bool> {
    let object = ctx.resolve_object(id)?;
    let render = ctx
        .engine
        .get_json(object, "hide_render")
        .map_err(shim_err)?;
    let render = render
        .as_bool()
        .ok_or_else(|| invalid("invalid hide_render value"))?;
    if render {
        return Ok(true);
    }
    let viewport = ctx
        .engine
        .get_json(object, "hide_viewport")
        .map_err(shim_err)?;
    viewport
        .as_bool()
        .ok_or_else(|| invalid("invalid hide_viewport value"))
}

pub(crate) fn set_visibility(
    ctx: &mut EngineCtx<'_>,
    id: u32,
    mask: u32,
    holdout: bool,
    catcher: bool,
) -> Result {
    if mask > 63 {
        return Err(invalid(&format!("ray mask is {mask} | fix: add up RAY_CAMERA, RAY_DIFFUSE, RAY_GLOSSY, RAY_TRANSMISSION, RAY_VOLUME and RAY_SHADOW, or use RAY_ALL")));
    }
    let object = ctx.resolve_object(id)?;
    let flags = [
        ("visible_camera", mask & 1 != 0),
        ("visible_diffuse", mask & 2 != 0),
        ("visible_glossy", mask & 4 != 0),
        ("visible_transmission", mask & 8 != 0),
        ("visible_volume_scatter", mask & 16 != 0),
        ("visible_shadow", mask & 32 != 0),
    ];
    for (property, value) in flags {
        ctx.engine
            .set_json(object, property, serde_json::Value::Bool(value))
            .map_err(shim_err)?;
    }
    ctx.engine
        .set_json(object, "is_holdout", serde_json::Value::Bool(holdout))
        .map_err(shim_err)?;
    ctx.engine
        .set_json(
            object,
            "is_shadow_catcher",
            serde_json::Value::Bool(catcher),
        )
        .map_err(shim_err)?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn place_on(ctx: &mut EngineCtx<'_>, id: u32, target_id: u32, gap: f32) -> Result {
    check_finite(gap, "gap")?;
    if id == target_id {
        return Err(invalid("the target is the object itself | fix: pass the object it should rest on"));
    }
    let object = ctx.resolve_object(id)?;
    let target = ctx.resolve_object(target_id)?;
    let source_bounds = ctx.world_bounds(object, true)?;
    let target_bounds = ctx.world_bounds(target, true)?;
    let dz = target_bounds.max[2] + gap - source_bounds.min[2];
    let delta = [0.0, 0.0, dz];
    check_finite3(delta, "placement")?;
    translate_world(ctx, object, delta)?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn align_to(
    ctx: &mut EngineCtx<'_>,
    id: u32,
    target_id: u32,
    axis_mask: u32,
    mode: u32,
) -> Result {
    if axis_mask == 0 || axis_mask > 7 {
        return Err(invalid(&format!(
            "axis_mask is {axis_mask} | fix: add up the axes to align: X is 1, Y is 2, Z is 4"
        )));
    }
    if mode > 4 {
        return Err(invalid("unknown align mode"));
    }
    if id == target_id {
        return Err(invalid("the target is the object itself | fix: pass the object to align with"));
    }
    let object = ctx.resolve_object(id)?;
    let target = ctx.resolve_object(target_id)?;
    let source_bounds = ctx.world_bounds(object, true)?;
    let target_bounds = ctx.world_bounds(target, true)?;
    let mut delta = [0.0f32; 3];
    for (axis, slot) in delta.iter_mut().enumerate() {
        if axis_mask & (1 << axis) == 0 {
            continue;
        }
        let source_min = source_bounds.min[axis];
        let source_max = source_bounds.max[axis];
        let target_min = target_bounds.min[axis];
        let target_max = target_bounds.max[axis];
        *slot = match mode {
            0 => (target_min + target_max) * 0.5 - (source_min + source_max) * 0.5,
            1 => target_min - source_min,
            2 => target_max - source_max,
            3 => target_max - source_min,
            4 => target_min - source_max,
            _ => return Err(invalid("unknown align mode")),
        };
    }
    check_finite3(delta, "alignment")?;
    translate_world(ctx, object, delta)?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn material_slots(ctx: &mut EngineCtx<'_>, id: u32) -> Result<Vec<u32>> {
    let object = ctx.resolve_object(id)?;
    let slots = ctx.engine.material_slots(object).map_err(shim_err)?;
    Ok(slots
        .into_iter()
        .map(|slot| match slot {
            Some(material) => ctx.intern_material(material),
            None => BA_INVALID_ID,
        })
        .collect())
}

pub(crate) fn assign_material(ctx: &mut EngineCtx<'_>, id: u32, mat_id: u32) -> Result {
    let object = ctx.resolve_object(id)?;
    let material = ctx.resolve_material(mat_id)?;
    let slots = ctx.engine.material_slots(object).map_err(shim_err)?;
    if slots.is_empty() {
        ctx.engine
            .append_material(object, material)
            .map_err(shim_err)?;
    } else {
        ctx.engine
            .set_material_slot(object, 0, Some(material))
            .map_err(shim_err)?;
    }
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn modifiers(ctx: &mut EngineCtx<'_>, id: u32) -> Result<Vec<String>> {
    let object = ctx.resolve_object(id)?;
    let list = ctx.engine.modifiers(object).map_err(shim_err)?;
    let mut names = Vec::with_capacity(list.len());
    for modifier in list {
        let value = ctx.engine.value(modifier).map_err(shim_err)?;
        let name = value.string("modifier.name");
        names.push(if name.is_empty() {
            value.string("name").to_owned()
        } else {
            name.to_owned()
        });
    }
    Ok(names)
}

pub(crate) fn shape_keys(ctx: &mut EngineCtx<'_>, id: u32) -> Result<Vec<String>> {
    let object = ctx.resolve_object(id)?;
    let Some(data) = object_data(ctx, object)? else {
        return Ok(Vec::new());
    };
    let value = ctx.engine.value(data).map_err(shim_err)?;
    if value.ptr("key") == 0 {
        return Ok(Vec::new());
    }
    let Some(keys) = value.follow("key") else {
        return Err(invalid("missing shape key data"));
    };
    if keys.ty() != "Key" {
        return Err(invalid("invalid shape key data"));
    }
    Ok(keys
        .list("block")
        .filter(|block| block.ty() == "KeyBlock")
        .map(|block| block.string("name").to_owned())
        .collect())
}

pub(crate) fn attributes(ctx: &mut EngineCtx<'_>, id: u32) -> Result<Vec<String>> {
    let object = ctx.resolve_object(id)?;
    let Some(mesh) = mesh_data(ctx, object)? else {
        return Ok(Vec::new());
    };
    let list = ctx.engine.mesh_generic_attributes(mesh).map_err(shim_err)?;
    Ok(list.into_iter().map(|attribute| attribute.name).collect())
}

pub(crate) fn add_constraint(
    ctx: &mut EngineCtx<'_>,
    id: u32,
    kind: u32,
    target_id: u32,
    influence: f32,
    track_axis: u32,
    up_axis: u32,
) -> Result {
    if id == target_id
        || kind > 2
        || !influence.is_finite()
        || !(0.0..=1.0).contains(&influence)
        || track_axis > 5
        || up_axis > 2
    {
        return Err(invalid(&format!(
            "constraint targets the object itself, or got influence {influence}, track axis {track_axis} or up axis {up_axis} | fix: pass another object, an influence from 0 to 1, a track axis from 0 to 5 and an up axis from 0 to 2"
        )));
    }
    let object = ctx.resolve_object(id)?;
    let target = ctx.resolve_object(target_id)?;
    let (kind_name, constraint_name) = match kind {
        0 => ("TRACK_TO", "Track To"),
        1 => ("COPY_TRANSFORMS", "Copy Transforms"),
        2 => ("CHILD_OF", "Child Of"),
        _ => return Err(invalid("unknown constraint kind")),
    };
    let constraint = ctx
        .engine
        .create_constraint(object, kind_name, constraint_name)
        .map_err(shim_err)?;
    ctx.engine
        .set_ptr(constraint, "target", Some(target))
        .map_err(shim_err)?;
    ctx.engine
        .set_json(
            constraint,
            "influence",
            serde_json::json!(f64::from(influence)),
        )
        .map_err(shim_err)?;
    if kind_name == "TRACK_TO" {
        let track_axis =
            i32::try_from(track_axis).map_err(|_| invalid("track axis out of range"))?;
        let up_axis = i32::try_from(up_axis).map_err(|_| invalid("up axis out of range"))?;
        ctx.engine
            .track_to_set_axes(constraint, track_axis, up_axis)
            .map_err(shim_err)?;
    }
    if kind_name == "CHILD_OF" {
        // From here on the object goes with its target. Blender notes where that stands when
        // it first evaluates the constraint; there is no later moment for that here.
        let name = ctx.object_name_str(target);
        let snapshot = ctx.engine_snapshot_without_overlay(None)?;
        let entity = ctx.engine.object_entity_id(&name).and_then(|id| snapshot.entity(id));
        let world = entity.map_or_else(
            || ctx.world_matrix(target),
            |entity| crate::garment::affine(entity.transform),
        );
        let inverse = world.inverse();
        if !inverse.is_finite() {
            return Err(invalid(&format!("'{name}' has a scale of 0 on an axis, so nothing can follow it | fix: give it a scale other than 0 first")));
        }
        ctx.engine
            .child_of_set_inverse(constraint, inverse.to_cols_array())
            .map_err(shim_err)?;
    }
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn clear_constraints(ctx: &mut EngineCtx<'_>, id: u32) -> Result {
    let object = ctx.resolve_object(id)?;
    let constraints = ctx.engine.constraints(object).map_err(shim_err)?;
    for constraint in constraints {
        ctx.engine
            .remove_constraint(object, constraint)
            .map_err(shim_err)?;
    }
    ctx.mark_edited();
    Ok(())
}

fn path_matches(channel: u32, path: &str) -> bool {
    let shape_key = path.starts_with("key_blocks[") && path.ends_with("].value");
    match channel {
        0 => matches!(path, "location" | "rotation_euler" | "scale") || shape_key,
        1 => path == "location",
        2 => path == "rotation_euler",
        3 => path == "scale",
        4 => shape_key,
        // Internal: visibility keys written by `key_hidden` (not a public channel).
        7 => matches!(path, "hide_render" | "hide_viewport"),
        5 => matches!(
            path,
            "energy" | "color" | "temperature" | "location" | "rotation_euler"
        ),
        6 => matches!(
            path,
            "location"
                | "rotation_euler"
                | "lens"
                | "dof.focus_distance"
                | "dof.aperture_fstop"
        ),
        _ => false,
    }
}

fn stage_interpolation(
    engine: &NativeEngine,
    owner: Handle,
    channel: u32,
    interpolation: i64,
    edits: &mut FieldEdits,
) -> Result<bool> {
    let Some((action, slot)) = engine.bound_action(owner).map_err(shim_err)? else {
        return Ok(false);
    };
    let action_value = engine.value(action).map_err(shim_err)?;
    let parsed =
        ba_blend::rig::action(action_value).ok_or_else(|| invalid("invalid action data"))?;
    let mut curves: Vec<(u64, String)> = parsed
        .slot_fcurves(slot)
        .map(|curve| (curve.old, curve.rna_path.clone()))
        .collect();
    if curves.is_empty() {
        curves = parsed
            .all_fcurves()
            .map(|curve| (curve.old, curve.rna_path.clone()))
            .collect();
    }
    let mut matched = false;
    for (curve_old, path) in curves {
        if !path_matches(channel, &path) {
            continue;
        }
        matched = true;
        let Some(curve) = action_value.get(curve_old) else {
            return Err(invalid("action F-Curve block is missing"));
        };
        for point in curve.array("bezt") {
            let field = point
                .field("ipo")
                .ok_or_else(|| invalid("BezTriple has no interpolation field"))?;
            edits.int(field, interpolation).map_err(shim_err)?;
        }
    }
    Ok(matched)
}

pub(crate) fn anim_set_interpolation(
    ctx: &mut EngineCtx<'_>,
    id: u32,
    channel: u32,
    mode: u32,
) -> Result {
    if channel > 6 {
        return Err(invalid("interpolation channel out of range (0..=6)"));
    }
    let interpolation: i64 = match mode {
        0 => 1, // linear
        1 => 2, // bezier
        2 => 0, // constant/step
        _ => return Err(invalid("interpolation mode out of range (0..=2)")),
    };
    let owners: Vec<Handle> = match channel {
        5 => {
            let (obj, data) = super::light_cam::light_data_and_object(ctx, id)?;
            vec![data, obj]
        }
        6 => {
            let (obj, data) = super::light_cam::camera_view(ctx)?;
            vec![obj, data]
        }
        _ => {
            let object = ctx.resolve_object(id)?;
            let mut handles = vec![object];
            if (channel == 0 || channel == 4)
                && let Some(mesh) = mesh_data(ctx, object)?
                && let Some(key) = ctx.engine.ptr(mesh, "key").map_err(shim_err)?
            {
                handles.push(key);
            }
            handles
        }
    };
    let mut edits = ctx.engine.field_edits();
    let mut matched = false;
    for owner in owners {
        matched |= stage_interpolation(ctx.engine, owner, channel, interpolation, &mut edits)?;
    }
    if matched {
        ctx.engine.apply_fields(edits).map_err(shim_err)?;
        ctx.mark_edited();
    }
    Ok(())
}
