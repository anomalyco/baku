//! Direct NativeEngine light and camera authoring helpers.

use super::{
    BA_INVALID_ID, BA_OBJ_CAMERA, BA_OBJ_LIGHT, BA_OBJ_MESH, BaBounds, EngineCtx, check_finite3,
    object_kind_code, read_id_name, shim_err,
};
use crate::Result;
use crate::film::{BA_LINK_LIGHT, BA_LINK_SHADOW, BaCamera, BaCameraEx, BaLight, aim};
use ba_core::dom::{Handle, Kind, LightLink, NativeEngine};
use glam::{EulerRot, Mat4, Quat, Vec2, Vec3};
use serde_json::{Value as JsonValue, json};
use std::collections::HashSet;

fn number_f32(value: &JsonValue, what: &str) -> Result<f32> {
    let n = value
        .as_f64()
        .ok_or_else(|| crate::invalid(&format!("{what} is not a number")))?;
    let f = n as f32;
    if !f.is_finite() {
        return Err(crate::invalid(&format!("{what} is not finite")));
    }
    Ok(f)
}

fn json_bool(value: &JsonValue, what: &str) -> Result<bool> {
    value
        .as_bool()
        .ok_or_else(|| crate::invalid(&format!("{what} is not a boolean")))
}

fn get_f32(engine: &NativeEngine, h: Handle, path: &str) -> Result<f32> {
    let value = engine.get_json(h, path).map_err(shim_err)?;
    number_f32(&value, path)
}

fn get_vec3(engine: &NativeEngine, h: Handle, path: &str) -> Result<[f32; 3]> {
    let value = engine.get_json(h, path).map_err(shim_err)?;
    let items = value
        .as_array()
        .filter(|items| items.len() >= 3)
        .ok_or_else(|| crate::invalid(&format!("{path} expects three components")))?;
    let mut out = [0.0f32; 3];
    for (slot, item) in out.iter_mut().zip(items) {
        *slot = number_f32(item, path)?;
    }
    Ok(out)
}

fn parent_of(ctx: &EngineCtx<'_>, obj: Handle) -> Result<Option<Handle>> {
    ctx.engine.ptr(obj, "parent").map_err(shim_err)
}

fn world_position(ctx: &EngineCtx<'_>, obj: Handle) -> [f32; 3] {
    let matrix = ctx.world_matrix(obj);
    let p = matrix.w_axis.truncate();
    [p.x, p.y, p.z]
}

fn set_world_position(ctx: &mut EngineCtx<'_>, obj: Handle, position: [f32; 3]) -> Result {
    check_finite3(position, "position")?;
    if parent_of(ctx, obj)?.is_some() {
        let current = ctx.world_matrix(obj);
        let (scale, rotation, _) = current.to_scale_rotation_translation();
        if !scale.is_finite() || !rotation.is_finite() {
            return Err(crate::invalid("non-finite object transform"));
        }
        let world =
            Mat4::from_scale_rotation_translation(scale, rotation, Vec3::from_array(position));
        ctx.engine
            .set_json(obj, "matrix_world", json!(world.to_cols_array().to_vec()))
            .map_err(shim_err)?;
    } else {
        ctx.engine
            .set_vec(obj, "location", &position)
            .map_err(shim_err)?;
    }
    Ok(())
}

fn set_world_rotation(ctx: &mut EngineCtx<'_>, obj: Handle, rotation: [f32; 3]) -> Result {
    check_finite3(rotation, "rotation")?;
    if parent_of(ctx, obj)?.is_some() {
        let current = ctx.world_matrix(obj);
        let (scale, _, translation) = current.to_scale_rotation_translation();
        if !scale.is_finite() || !translation.is_finite() {
            return Err(crate::invalid("non-finite object transform"));
        }
        let q = Quat::from_euler(EulerRot::ZYX, rotation[2], rotation[1], rotation[0]);
        let world = Mat4::from_scale_rotation_translation(scale, q, translation);
        ctx.engine
            .set_json(obj, "matrix_world", json!(world.to_cols_array().to_vec()))
            .map_err(shim_err)?;
    } else {
        ctx.engine
            .set_vec(obj, "rotation_euler", &rotation)
            .map_err(shim_err)?;
    }
    Ok(())
}

fn look_at_object(ctx: &mut EngineCtx<'_>, obj: Handle, target: [f32; 3]) -> Result {
    check_finite3(target, "target")?;
    let eye = world_position(ctx, obj);
    let pose = aim(eye, target)?;
    set_world_rotation(ctx, obj, pose.rotation)
}

fn is_light_object(engine: &NativeEngine, obj: Handle) -> bool {
    object_kind_code(engine, obj) == BA_OBJ_LIGHT
}

fn is_camera_object(engine: &NativeEngine, obj: Handle) -> bool {
    object_kind_code(engine, obj) == BA_OBJ_CAMERA
}

fn is_hidden(ctx: &EngineCtx<'_>, obj: Handle) -> Result<bool> {
    let render = ctx.engine.get_json(obj, "hide_render").map_err(shim_err)?;
    if json_bool(&render, "hide_render")? {
        return Ok(true);
    }
    let viewport = ctx
        .engine
        .get_json(obj, "hide_viewport")
        .map_err(shim_err)?;
    json_bool(&viewport, "hide_viewport")
}

pub(crate) fn light_data_and_object(ctx: &mut EngineCtx<'_>, id: u32) -> Result<(Handle, Handle)> {
    ctx.resolve_light(id)
}

pub(crate) fn validate_light(spec: &BaLight) -> Result {
    use std::f32::consts::PI;
    if !(1..=4).contains(&spec.kind) {
        return Err(crate::invalid(&format!(
            "light kind {} does not exist | fix: use baku.point, baku.sun, baku.spot or baku.area",
            spec.kind
        )));
    }
    let [r, g, b] = spec.rgb;
    let (energy, size) = match spec.kind {
        2 => ("sun strength", "sun angle in radians"),
        _ => ("light power in watts", "light size in metres"),
    };
    crate::within(energy, spec.energy, 0.0, f32::MAX)?;
    crate::within(size, spec.size, 0.0, if spec.kind == 2 { PI } else { f32::MAX })?;
    if spec.kind == 4 {
        crate::above_zero("area light size in metres", spec.size)?;
    }
    for (channel, value) in [("red", r), ("green", g), ("blue", b)] {
        crate::within(&format!("light color {channel}"), value, 0.0, f32::MAX)?;
    }
    crate::within("light temperature in kelvin", spec.kelvin, 0.0, f32::MAX)?;
    crate::within("spot angle in radians", spec.angle, 0.0, PI)?;
    crate::within("spot blend", spec.blend, 0.0, 1.0)?;
    check_finite3(spec.eye, "light position")?;
    check_finite3(spec.target, "light look_at target")
}

fn apply_light(ctx: &mut EngineCtx<'_>, obj: Handle, data: Handle, spec: &BaLight) -> Result {
    validate_light(spec)?;
    let kind = match spec.kind {
        2 => "SUN",
        3 => "SPOT",
        4 => "AREA",
        _ => "POINT",
    };
    ctx.engine.set_str(data, "type", kind).map_err(shim_err)?;
    ctx.engine
        .set_vec(data, "color", &spec.rgb)
        .map_err(shim_err)?;
    ctx.engine
        .set_f64(data, "energy", f64::from(spec.energy))
        .map_err(shim_err)?;
    match spec.kind {
        2 => {
            ctx.engine
                .set_f64(data, "angle", f64::from(spec.size))
                .map_err(shim_err)?;
        }
        3 => {
            ctx.engine
                .set_f64(data, "shadow_soft_size", f64::from(spec.size))
                .map_err(shim_err)?;
            ctx.engine
                .set_f64(data, "spot_size", f64::from(spec.angle))
                .map_err(shim_err)?;
            ctx.engine
                .set_f64(data, "spot_blend", f64::from(spec.blend))
                .map_err(shim_err)?;
        }
        4 => {
            ctx.engine
                .set_f64(data, "size", f64::from(spec.size))
                .map_err(shim_err)?;
            ctx.engine
                .set_f64(data, "size_y", f64::from(spec.size))
                .map_err(shim_err)?;
        }
        _ => {
            ctx.engine
                .set_f64(data, "shadow_soft_size", f64::from(spec.size))
                .map_err(shim_err)?;
        }
    }
    if spec.kelvin > 0.0 {
        ctx.engine
            .set_f64(data, "temperature", f64::from(spec.kelvin))
            .map_err(shim_err)?;
    }
    ctx.engine
        .set_bool(data, "use_temperature", spec.kelvin > 0.0)
        .map_err(shim_err)?;
    let pose = if spec.kind == 1 {
        ba_data_abi::blend::writer::Transform {
            location: spec.eye,
            rotation: [0.0; 3],
            scale: [1.0; 3],
        }
    } else {
        aim(spec.eye, spec.target)?
    };
    set_world_position(ctx, obj, pose.location)?;
    set_world_rotation(ctx, obj, pose.rotation)?;
    ctx.engine
        .set_vec(obj, "scale", &[1.0, 1.0, 1.0])
        .map_err(shim_err)?;
    Ok(())
}

fn find_named_object(ctx: &EngineCtx<'_>, name: &str, kind: u32) -> Result<Option<Handle>> {
    let mut by_data = None;
    for obj in ctx.engine.items(Kind::Object) {
        if object_kind_code(ctx.engine, obj) != kind {
            continue;
        }
        if ctx.object_name_str(obj) == name {
            return Ok(Some(obj));
        }
        if by_data.is_none()
            && let Some(data) = ctx.engine.ptr(obj, "data").map_err(shim_err)?
            && read_id_name(ctx.engine, data) == name
        {
            by_data = Some(obj);
        }
    }
    Ok(by_data)
}

fn unknown_named(ctx: &EngineCtx<'_>, label: &str, name: &str, kind: u32) -> crate::Failure {
    let mut objects = ctx.engine.items(Kind::Object);
    objects.retain(|&obj| object_kind_code(ctx.engine, obj) == kind);
    let names: Vec<_> = objects.into_iter().map(|obj| ctx.object_name_str(obj)).collect();
    crate::unknown_name(label, name, &names)
}

pub(crate) fn light_find(ctx: &mut EngineCtx<'_>, name: &str) -> Result<u32> {
    let obj = find_named_object(ctx, name, BA_OBJ_LIGHT)?
        .ok_or_else(|| unknown_named(ctx, "light", name, BA_OBJ_LIGHT))?;
    Ok(ctx.intern_light(obj))
}

pub(crate) fn light_name(ctx: &mut EngineCtx<'_>, id: u32) -> Result<String> {
    let (obj, data) = light_data_and_object(ctx, id)?;
    let name = ctx.object_name_str(obj);
    if name.is_empty() {
        Ok(read_id_name(ctx.engine, data))
    } else {
        Ok(name)
    }
}

pub(crate) fn light_as_object(ctx: &mut EngineCtx<'_>, id: u32) -> Result<u32> {
    let (obj, _) = light_data_and_object(ctx, id)?;
    Ok(ctx.intern_object(obj))
}

pub(crate) fn light_count(ctx: &mut EngineCtx<'_>) -> Result<u32> {
    let mut count = 0u32;
    for obj in ctx.engine.items(Kind::Object) {
        if is_light_object(ctx.engine, obj) {
            count = count
                .checked_add(1)
                .ok_or_else(|| crate::invalid("light count overflow"))?;
        }
    }
    Ok(count)
}

pub(crate) fn add_light(ctx: &mut EngineCtx<'_>, spec: &BaLight) -> Result<u32> {
    validate_light(spec)?;
    let data = ctx.engine.create(Kind::Light, "Light").map_err(shim_err)?;
    let name = read_id_name(ctx.engine, data);
    let obj = ctx
        .engine
        .create_object(&name, Some(data))
        .map_err(shim_err)?;
    let id = ctx.intern_light(obj);
    apply_light(ctx, obj, data, spec)?;
    ctx.mark_edited();
    Ok(id)
}

pub(crate) fn set_light(ctx: &mut EngineCtx<'_>, id: u32, spec: &BaLight) -> Result {
    validate_light(spec)?;
    let (obj, data) = light_data_and_object(ctx, id)?;
    apply_light(ctx, obj, data, spec)?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn clear_lights(ctx: &mut EngineCtx<'_>) -> Result {
    let mut lights = Vec::new();
    for obj in ctx.engine.items(Kind::Object) {
        if is_light_object(ctx.engine, obj) {
            let data = ctx
                .engine
                .ptr(obj, "data")
                .map_err(shim_err)?
                .ok_or_else(|| crate::invalid("light object has no data"))?;
            lights.push((obj, data));
        }
    }
    if lights.is_empty() {
        return Ok(());
    }
    for &(obj, _) in &lights {
        ctx.engine.remove_object_unlinking(obj).map_err(shim_err)?;
    }
    let mut still_used = HashSet::new();
    for obj in ctx.engine.items(Kind::Object) {
        if let Some(data) = ctx.engine.ptr(obj, "data").map_err(shim_err)? {
            still_used.insert(data);
        }
    }
    let mut removed_data = HashSet::new();
    for (_, data) in lights {
        if !still_used.contains(&data) && removed_data.insert(data) {
            ctx.engine.remove(data).map_err(shim_err)?;
        }
    }
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn light_get_pos(ctx: &mut EngineCtx<'_>, id: u32) -> Result<[f32; 3]> {
    let (obj, _) = light_data_and_object(ctx, id)?;
    get_vec3(ctx.engine, obj, "location")
}

pub(crate) fn light_set_pos(ctx: &mut EngineCtx<'_>, id: u32, x: f32, y: f32, z: f32) -> Result {
    check_finite3([x, y, z], "light position")?;
    let (obj, _) = light_data_and_object(ctx, id)?;
    ctx.engine
        .set_vec(obj, "location", &[x, y, z])
        .map_err(shim_err)?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn light_look_at(ctx: &mut EngineCtx<'_>, id: u32, tx: f32, ty: f32, tz: f32) -> Result {
    let (obj, _) = light_data_and_object(ctx, id)?;
    look_at_object(ctx, obj, [tx, ty, tz])?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn light_set_energy(ctx: &mut EngineCtx<'_>, id: u32, watts: f32) -> Result {
    crate::within("light energy", watts, 0.0, f32::MAX)?;
    let (_, data) = light_data_and_object(ctx, id)?;
    ctx.engine
        .set_f64(data, "energy", f64::from(watts))
        .map_err(shim_err)?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn light_get_energy(ctx: &mut EngineCtx<'_>, id: u32) -> Result<f32> {
    let (_, data) = light_data_and_object(ctx, id)?;
    get_f32(ctx.engine, data, "energy")
}

pub(crate) fn light_set_color(ctx: &mut EngineCtx<'_>, id: u32, r: f32, g: f32, b: f32) -> Result {
    check_finite3([r, g, b], "light color")?;
    if r < 0.0 || g < 0.0 || b < 0.0 {
        return Err(crate::invalid(&format!("light color is [{r}, {g}, {b}] | fix: pass three numbers of 0 or more")));
    }
    let (_, data) = light_data_and_object(ctx, id)?;
    ctx.engine
        .set_vec(data, "color", &[r, g, b])
        .map_err(shim_err)?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn light_get_color(ctx: &mut EngineCtx<'_>, id: u32) -> Result<[f32; 3]> {
    let (_, data) = light_data_and_object(ctx, id)?;
    get_vec3(ctx.engine, data, "color")
}

pub(crate) fn light_set_temperature(ctx: &mut EngineCtx<'_>, id: u32, kelvin: f32) -> Result {
    crate::above_zero("light temperature in kelvin", kelvin)?;
    let (_, data) = light_data_and_object(ctx, id)?;
    ctx.engine
        .set_f64(data, "temperature", f64::from(kelvin))
        .map_err(shim_err)?;
    ctx.engine
        .set_bool(data, "use_temperature", true)
        .map_err(shim_err)?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn light_set_spread(ctx: &mut EngineCtx<'_>, id: u32, radians: f32) -> Result {
    if !radians.is_finite() || !(0.0..=std::f32::consts::PI).contains(&radians) {
        return Err(crate::invalid(&format!("light spread is {radians} radians | fix: pass 0 to 3.1415")));
    }
    let (_, data) = light_data_and_object(ctx, id)?;
    ctx.engine
        .set_f64(data, "spread", f64::from(radians))
        .map_err(shim_err)?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn light_set_shadow(ctx: &mut EngineCtx<'_>, id: u32, enabled: bool) -> Result {
    let (_, data) = light_data_and_object(ctx, id)?;
    ctx.engine
        .set_bool(data, "use_shadow", enabled)
        .map_err(shim_err)?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn light_set_visibility(ctx: &mut EngineCtx<'_>, id: u32, mask: u32) -> Result {
    if mask > 63 {
        return Err(crate::invalid(&format!("ray mask is {mask} | fix: add up RAY_CAMERA, RAY_DIFFUSE, RAY_GLOSSY, RAY_TRANSMISSION, RAY_VOLUME and RAY_SHADOW, or use RAY_ALL")));
    }
    let (obj, _) = light_data_and_object(ctx, id)?;
    const RAYS: [&str; 6] = [
        "visible_camera",
        "visible_diffuse",
        "visible_glossy",
        "visible_transmission",
        "visible_volume_scatter",
        "visible_shadow",
    ];
    for (bit, path) in RAYS.into_iter().enumerate() {
        ctx.engine
            .set_bool(obj, path, mask & (1 << bit) != 0)
            .map_err(shim_err)?;
    }
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn light_link(
    ctx: &mut EngineCtx<'_>,
    id: u32,
    links: u32,
    objects: &[u32],
    exclude: bool,
) -> Result {
    let (light, _) = light_data_and_object(ctx, id)?;
    let objects: Vec<_> = (objects.iter())
        .map(|&object| ctx.resolve_object(object))
        .collect::<Result<_>>()?;
    ctx.engine
        .transaction(|engine| {
            for (flag, link) in [
                (BA_LINK_LIGHT, LightLink::Receivers),
                (BA_LINK_SHADOW, LightLink::Blockers),
            ] {
                if links & flag != 0 {
                    engine.link_light(light, link, &objects, exclude)?;
                }
            }
            Ok(())
        })
        .map_err(shim_err)?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn light_key_energy(ctx: &mut EngineCtx<'_>, id: u32, frame: u32, watts: f32) -> Result {
    crate::within("light energy", watts, 0.0, f32::MAX)?;
    let (_, data) = light_data_and_object(ctx, id)?;
    ctx.engine
        .keyframes_insert(data, "energy", &[(f64::from(frame), vec![watts])])
        .map_err(shim_err)?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn light_key_color(
    ctx: &mut EngineCtx<'_>,
    id: u32,
    frame: u32,
    r: f32,
    g: f32,
    b: f32,
) -> Result {
    check_finite3([r, g, b], "light color")?;
    if r < 0.0 || g < 0.0 || b < 0.0 {
        return Err(crate::invalid(&format!("light color is [{r}, {g}, {b}] | fix: pass three numbers of 0 or more")));
    }
    let (_, data) = light_data_and_object(ctx, id)?;
    ctx.engine
        .keyframes_insert(data, "color", &[(f64::from(frame), vec![r, g, b])])
        .map_err(shim_err)?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn light_key_temperature(
    ctx: &mut EngineCtx<'_>,
    id: u32,
    frame: u32,
    kelvin: f32,
) -> Result {
    crate::above_zero("light temperature in kelvin", kelvin)?;
    let (_, data) = light_data_and_object(ctx, id)?;
    ctx.engine
        .set_bool(data, "use_temperature", true)
        .map_err(shim_err)?;
    ctx.engine
        .keyframes_insert(data, "temperature", &[(f64::from(frame), vec![kelvin])])
        .map_err(shim_err)?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn camera_view(ctx: &mut EngineCtx<'_>) -> Result<(Handle, Handle)> {
    let scene = ctx.engine.active_scene().map_err(shim_err)?;
    if let Some(obj) = ctx.engine.ptr(scene, "camera").map_err(shim_err)? {
        let data = ctx
            .engine
            .ptr(obj, "data")
            .map_err(shim_err)?
            .ok_or_else(|| crate::invalid("active camera has no data"))?;
        return Ok((obj, data));
    }
    if let Some(obj) = find_named_camera_view(ctx) {
        let data = ctx
            .engine
            .ptr(obj, "data")
            .map_err(shim_err)?
            .ok_or_else(|| crate::invalid("camera has no data"))?;
        ctx.engine
            .set_ptr(scene, "camera", Some(obj))
            .map_err(shim_err)?;
        ctx.mark_edited();
        return Ok((obj, data));
    }
    let data = ctx
        .engine
        .create(Kind::Camera, "Camera")
        .map_err(shim_err)?;
    let name = read_id_name(ctx.engine, data);
    let obj = ctx
        .engine
        .create_object(&name, Some(data))
        .map_err(shim_err)?;
    ctx.engine
        .set_ptr(scene, "camera", Some(obj))
        .map_err(shim_err)?;
    ctx.mark_edited();
    Ok((obj, data))
}

fn find_named_camera_view(ctx: &EngineCtx<'_>) -> Option<Handle> {
    ctx.engine
        .items(Kind::Object)
        .into_iter()
        .find(|&obj| is_camera_object(ctx.engine, obj))
}

fn check_dof(focus_m: f32, fstop: f32) -> Result {
    crate::within("camera focus distance in metres", focus_m, 0.0, f32::MAX)?;
    crate::within("camera f-stop", fstop, 0.0, f32::MAX)?;
    if (focus_m == 0.0) != (fstop == 0.0) {
        return Err(crate::invalid(&format!(
            "depth of field got focus {focus_m} m and f-stop {fstop} | fix: pass both above 0, or both 0 for everything sharp"
        )));
    }
    Ok(())
}

fn validate_camera(spec: &BaCamera) -> Result {
    check_finite3(spec.eye, "camera position")?;
    check_finite3(spec.target, "camera look_at target")?;
    crate::above_zero("camera lens in mm", spec.lens_mm)?;
    check_dof(spec.focus_m, spec.fstop)?;
    if spec.continuous > 1 {
        return Err(crate::invalid("invalid camera continuity flag"));
    }
    if ![spec.shutter, spec.shutter_open, spec.shutter_close]
        .into_iter()
        .all(f32::is_finite)
        || spec.shutter < 0.0
        || spec.shutter_open > 0.0
        || spec.shutter_close < 0.0
        || (spec.shutter_open != 0.0
            && spec.shutter_close != 0.0
            && spec.shutter_open != -spec.shutter_close)
        || !(spec.shutter_close - spec.shutter_open).is_finite()
    {
        return Err(crate::invalid(&format!("camera shutter is {} from {} to {} | fix: pass a duration of 0 or more, an opening of 0 or less and a closing of 0 or more", spec.shutter, spec.shutter_open, spec.shutter_close)));
    }
    Ok(())
}

fn clamp_aperture_ratio(ctx: &mut EngineCtx<'_>, data: Handle) -> Result<f32> {
    let current_value = ctx
        .engine
        .get_json(data, "dof.aperture_ratio")
        .map_err(shim_err)?;
    let current = current_value.as_f64().unwrap_or(0.0) as f32;
    let ratio = if current.is_finite() && current >= 0.01 {
        current
    } else {
        1.0
    };
    let ratio = ratio.max(0.01);
    ctx.engine
        .set_f64(data, "dof.aperture_ratio", f64::from(ratio))
        .map_err(shim_err)?;
    Ok(ratio)
}

fn set_camera_dof_on(ctx: &mut EngineCtx<'_>, data: Handle, focus_m: f32, fstop: f32) -> Result {
    check_dof(focus_m, fstop)?;
    if focus_m == 0.0 {
        ctx.engine
            .set_f64(data, "dof.focus_distance", 0.0)
            .map_err(shim_err)?;
        ctx.engine
            .set_f64(data, "dof.aperture_fstop", 0.0)
            .map_err(shim_err)?;
        ctx.engine
            .set_bool(data, "dof.use_dof", false)
            .map_err(shim_err)?;
        return Ok(());
    }
    clamp_aperture_ratio(ctx, data)?;
    ctx.engine
        .set_f64(data, "dof.focus_distance", f64::from(focus_m))
        .map_err(shim_err)?;
    ctx.engine
        .set_f64(data, "dof.aperture_fstop", f64::from(fstop))
        .map_err(shim_err)?;
    ctx.engine
        .set_bool(data, "dof.use_dof", true)
        .map_err(shim_err)?;
    Ok(())
}

fn apply_camera_spec(
    ctx: &mut EngineCtx<'_>,
    obj: Handle,
    data: Handle,
    spec: &BaCamera,
) -> Result {
    validate_camera(spec)?;
    let pose = aim(spec.eye, spec.target)?;
    set_world_position(ctx, obj, pose.location)?;
    set_world_rotation(ctx, obj, pose.rotation)?;
    ctx.engine
        .set_vec(obj, "scale", &[1.0, 1.0, 1.0])
        .map_err(shim_err)?;
    ctx.engine
        .set_f64(data, "lens", f64::from(spec.lens_mm))
        .map_err(shim_err)?;
    set_camera_dof_on(ctx, data, spec.focus_m, spec.fstop)?;
    Ok(())
}

pub(crate) fn camera_find(ctx: &mut EngineCtx<'_>, name: &str) -> Result<u32> {
    let obj = find_named_object(ctx, name, BA_OBJ_CAMERA)?
        .ok_or_else(|| unknown_named(ctx, "camera", name, BA_OBJ_CAMERA))?;
    Ok(ctx.intern_camera(obj))
}

pub(crate) fn camera_active(ctx: &mut EngineCtx<'_>) -> Result<u32> {
    let scene = ctx.engine.active_scene().map_err(shim_err)?;
    let Some(obj) = ctx.engine.ptr(scene, "camera").map_err(shim_err)? else {
        return Ok(BA_INVALID_ID);
    };
    Ok(ctx.intern_camera(obj))
}

pub(crate) fn camera_set_active(ctx: &mut EngineCtx<'_>, id: u32) -> Result {
    let scene = ctx.engine.active_scene().map_err(shim_err)?;
    if id == BA_INVALID_ID {
        ctx.engine
            .set_ptr(scene, "camera", None)
            .map_err(shim_err)?;
        ctx.mark_edited();
        return Ok(());
    }
    let (obj, _) = ctx.resolve_camera(id)?;
    ctx.engine
        .set_ptr(scene, "camera", Some(obj))
        .map_err(shim_err)?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn camera_add(ctx: &mut EngineCtx<'_>, name: &str, spec: &BaCamera) -> Result<u32> {
    validate_camera(spec)?;
    let data = ctx.engine.create(Kind::Camera, name).map_err(shim_err)?;
    let obj = ctx
        .engine
        .create_object(name, Some(data))
        .map_err(shim_err)?;
    let id = ctx.intern_camera(obj);
    apply_camera_spec(ctx, obj, data, spec)?;
    let scene = ctx.engine.active_scene().map_err(shim_err)?;
    if ctx.engine.ptr(scene, "camera").map_err(shim_err)?.is_none() {
        ctx.engine
            .set_ptr(scene, "camera", Some(obj))
            .map_err(shim_err)?;
    }
    let effective = if spec.shutter_open != 0.0 || spec.shutter_close != 0.0 {
        spec.shutter_close - spec.shutter_open
    } else {
        spec.shutter
    };
    if effective > 0.0 {
        camera_set_shutter(ctx, effective)?;
    }
    ctx.mark_edited();
    Ok(id)
}

pub(crate) fn camera_name(ctx: &mut EngineCtx<'_>, id: u32) -> Result<String> {
    let (obj, data) = ctx.resolve_camera(id)?;
    let name = ctx.object_name_str(obj);
    if name.is_empty() {
        Ok(read_id_name(ctx.engine, data))
    } else {
        Ok(name)
    }
}

pub(crate) fn camera_as_object(ctx: &mut EngineCtx<'_>, id: u32) -> Result<u32> {
    let (obj, _) = ctx.resolve_camera(id)?;
    Ok(ctx.intern_object(obj))
}

pub(crate) fn camera_get_pos(ctx: &mut EngineCtx<'_>, id: u32) -> Result<[f32; 3]> {
    let (obj, _) = ctx.resolve_camera(id)?;
    get_vec3(ctx.engine, obj, "location")
}

pub(crate) fn camera_set_pos(ctx: &mut EngineCtx<'_>, id: u32, x: f32, y: f32, z: f32) -> Result {
    check_finite3([x, y, z], "camera position")?;
    let (obj, _) = ctx.resolve_camera(id)?;
    ctx.engine
        .set_vec(obj, "location", &[x, y, z])
        .map_err(shim_err)?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn camera_look_at(
    ctx: &mut EngineCtx<'_>,
    id: u32,
    tx: f32,
    ty: f32,
    tz: f32,
) -> Result {
    let (obj, _) = ctx.resolve_camera(id)?;
    look_at_object(ctx, obj, [tx, ty, tz])?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn camera_set_lens(ctx: &mut EngineCtx<'_>, id: u32, lens_mm: f32) -> Result {
    crate::above_zero("camera lens in mm", lens_mm)?;
    let (_, data) = ctx.resolve_camera(id)?;
    ctx.engine
        .set_f64(data, "lens", f64::from(lens_mm))
        .map_err(shim_err)?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn camera_get_lens(ctx: &mut EngineCtx<'_>, id: u32) -> Result<f32> {
    let (_, data) = ctx.resolve_camera(id)?;
    get_f32(ctx.engine, data, "lens")
}

pub(crate) fn camera_set_dof(ctx: &mut EngineCtx<'_>, id: u32, focus_m: f32, fstop: f32) -> Result {
    let (_, data) = ctx.resolve_camera(id)?;
    set_camera_dof_on(ctx, data, focus_m, fstop)?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn camera_set_shift(
    ctx: &mut EngineCtx<'_>,
    id: u32,
    shift_x: f32,
    shift_y: f32,
) -> Result {
    if !shift_x.is_finite() || !shift_y.is_finite() {
        return Err(crate::invalid(&format!("camera shift is [{shift_x}, {shift_y}] | fix: pass finite numbers")));
    }
    let (_, data) = ctx.resolve_camera(id)?;
    ctx.engine
        .set_f64(data, "shift_x", f64::from(shift_x))
        .map_err(shim_err)?;
    ctx.engine
        .set_f64(data, "shift_y", f64::from(shift_y))
        .map_err(shim_err)?;
    ctx.mark_edited();
    Ok(())
}

fn bounds_points(bounds: &BaBounds) -> Result<Vec<Vec3>> {
    check_finite3(bounds.min, "bounds min")?;
    check_finite3(bounds.max, "bounds max")?;
    for axis in 0..3 {
        if bounds.min[axis] > bounds.max[axis] {
            return Err(crate::invalid("invalid bounds"));
        }
    }
    let mut points = Vec::with_capacity(8);
    for i in 0..8u32 {
        let mut p = [0.0f32; 3];
        for axis in 0..3 {
            p[axis] = if i & (1 << axis) == 0 {
                bounds.min[axis]
            } else {
                bounds.max[axis]
            };
        }
        points.push(Vec3::from_array(p));
    }
    Ok(points)
}

fn points_bounds(points: &[Vec3]) -> (Vec3, Vec3) {
    points.iter().fold((Vec3::MAX, Vec3::MIN), |(lo, hi), &p| {
        (lo.min(p), hi.max(p))
    })
}

fn camera_basis(back: Vec3) -> (Vec3, Vec3) {
    let up = if back.z.abs() > 0.99999 {
        Vec3::Y
    } else {
        Vec3::Z
    };
    let right = up.cross(back).normalize();
    (right, back.cross(right))
}

fn camera_orbit(az: f32, el: f32) -> Vec3 {
    Vec3::new(az.sin() * el.cos(), -az.cos() * el.cos(), el.sin()).normalize()
}

fn fit_camera(points: &[Vec3], back: Vec3, fill: f32, lens: f32, dims: Vec2) -> Result<BaCamera> {
    if !back.is_finite()
        || !fill.is_finite()
        || fill <= 0.0
        || !lens.is_finite()
        || lens <= 0.0
        || !dims.is_finite()
        || dims.min_element() <= 0.0
        || points.is_empty()
        || points.iter().any(|p| !p.is_finite())
    {
        return Err(crate::invalid("invalid camera parameters"));
    }
    let (lo, hi) = points_bounds(points);
    let center = (lo + hi) * 0.5;
    let (u, v) = camera_basis(back);
    let multiplier = 2.0 * lens * dims.max_element() / (36.0 * fill);
    let min_depth = (hi - lo).length() * f32::EPSILON.sqrt();
    let mut distance = 0.0f32;
    for &p in points {
        let q = p - center;
        let extent = (Vec2::new(q.dot(u), q.dot(v)).abs() / dims).max_element();
        distance = distance.max(q.dot(back) + (extent * multiplier).max(min_depth));
    }
    let eye = center + back * distance;
    if !eye.is_finite() || eye == center {
        return Err(crate::invalid("the target has no size, so no distance frames it | fix: frame an object with a size above 0"));
    }
    Ok(BaCamera {
        eye: eye.into(),
        target: center.into(),
        lens_mm: lens,
        focus_m: 0.0,
        fstop: 0.0,
        shutter: 0.0,
        shutter_open: 0.0,
        shutter_close: 0.0,
        continuous: 0,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn camera_fit(
    ctx: &mut EngineCtx<'_>,
    ids: &[u32],
    w: u32,
    h: u32,
    az: f32,
    el: f32,
    fill: f32,
    lens: f32,
) -> Result<BaCamera> {
    if !az.is_finite()
        || !el.is_finite()
        || !fill.is_finite()
        || !(0.0..=1.0).contains(&fill)
        || fill == 0.0
        || !lens.is_finite()
        || lens <= 0.0
        || w == 0
        || h == 0
    {
        return Err(crate::invalid(&format!(
            "camera fit got a {w} x {h} frame, angles {az} and {el}, fill {fill} and lens {lens} mm | fix: pass a frame of 1 or more pixels, angles in radians, a fill above 0 up to 1 and a lens above 0"
        )));
    }
    let mut objects = Vec::new();
    if ids.is_empty() {
        for obj in ctx.engine.items(Kind::Object) {
            if object_kind_code(ctx.engine, obj) == BA_OBJ_MESH && !is_hidden(ctx, obj)? {
                objects.push(obj);
            }
        }
    } else {
        let mut seen = HashSet::new();
        for &id in ids {
            let obj = ctx.resolve_object(id)?;
            if !seen.insert(obj) || is_hidden(ctx, obj)? {
                return Err(crate::invalid(&format!(
                    "target '{}' is hidden or listed twice | fix: pass visible objects once each",
                    ctx.object_name_str(obj)
                )));
            }
            objects.push(obj);
        }
    }
    if objects.is_empty() {
        return Err(crate::invalid("there is no visible object to frame | fix: add or show an object first"));
    }
    let mut points = Vec::new();
    for obj in objects {
        let bounds = ctx.world_bounds(obj, true)?;
        points.extend(bounds_points(&bounds)?);
    }
    if points.is_empty() {
        return Err(crate::invalid("there is no visible object to frame | fix: add or show an object first"));
    }
    let back = camera_orbit(az, el);
    fit_camera(&points, back, fill, lens, Vec2::new(w as f32, h as f32))
}

pub(crate) fn camera_frame_object(
    ctx: &mut EngineCtx<'_>,
    cam_id: u32,
    obj_id: u32,
    margin: f32,
) -> Result {
    crate::above_zero("camera frame margin", margin)?;
    let (cam_obj, cam_data) = ctx.resolve_camera(cam_id)?;
    let target_obj = ctx.resolve_object(obj_id)?;
    let bounds = ctx.world_bounds(target_obj, true)?;
    let points = bounds_points(&bounds)?;
    let lens = get_f32(ctx.engine, cam_data, "lens")?;
    if !lens.is_finite() || lens <= 0.0 {
        return Err(crate::invalid("camera lens must be positive"));
    }
    let scene = ctx.engine.active_scene().map_err(shim_err)?;
    let width = get_i32_prop(ctx.engine, scene, "render.resolution_x")?;
    let height = get_i32_prop(ctx.engine, scene, "render.resolution_y")?;
    if width <= 0 || height <= 0 {
        return Err(crate::invalid("invalid render resolution"));
    }
    let current = ctx.world_matrix(cam_obj);
    let eye = current.w_axis.truncate();
    let (lo, hi) = points_bounds(&points);
    let center = (lo + hi) * 0.5;
    let back = (eye - center)
        .try_normalize()
        .unwrap_or_else(|| Vec3::new(0.0, -1.0, 0.0));
    let fitted = fit_camera(
        &points,
        back,
        1.0 / margin,
        lens,
        Vec2::new(width as f32, height as f32),
    )?;
    let pose = aim(fitted.eye, fitted.target)?;
    set_world_position(ctx, cam_obj, fitted.eye)?;
    set_world_rotation(ctx, cam_obj, pose.rotation)?;
    ctx.mark_edited();
    Ok(())
}

fn get_i32_prop(engine: &NativeEngine, h: Handle, path: &str) -> Result<i32> {
    let value = engine.get_json(h, path).map_err(shim_err)?;
    let n = value
        .as_i64()
        .ok_or_else(|| crate::invalid(&format!("{path} is not an integer")))?;
    i32::try_from(n).map_err(|_| crate::invalid(&format!("{path} is out of range")))
}

fn key_camera_object_transform(
    ctx: &mut EngineCtx<'_>,
    obj: Handle,
    frame: u32,
    location: [f32; 3],
    rotation: [f32; 3],
) -> Result {
    let frame = f64::from(frame);
    ctx.engine
        .keyframes_insert(obj, "location", &[(frame, location.to_vec())])
        .map_err(shim_err)?;
    ctx.engine
        .keyframes_insert(obj, "rotation_euler", &[(frame, rotation.to_vec())])
        .map_err(shim_err)?;
    Ok(())
}

pub(crate) fn camera_key_loc(
    ctx: &mut EngineCtx<'_>,
    frame: u32,
    x: f32,
    y: f32,
    z: f32,
) -> Result {
    check_finite3([x, y, z], "camera location")?;
    let (obj, _) = camera_view(ctx)?;
    ctx.engine
        .keyframes_insert(obj, "location", &[(f64::from(frame), vec![x, y, z])])
        .map_err(shim_err)?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn camera_key_target(
    ctx: &mut EngineCtx<'_>,
    frame: u32,
    x: f32,
    y: f32,
    z: f32,
) -> Result {
    check_finite3([x, y, z], "camera target")?;
    let (obj, _) = camera_view(ctx)?;
    let mut eye = world_position(ctx, obj);
    if let Some(world) = ctx.world_matrix_at_frame(obj, frame as f32) {
        let p = world.w_axis.truncate();
        let candidate = [p.x, p.y, p.z];
        if candidate.iter().all(|v| v.is_finite()) {
            eye = candidate;
        }
    } else {
        let name = ctx.object_name_str(obj);
        let snapshot = ctx.engine_snapshot_without_overlay(Some(frame))?;
        if let Some(id) = ctx.engine.object_entity_id(&name)
            && let Some(entity) = snapshot.entity(id)
        {
            let t = entity.transform;
            let candidate = [t[3], t[7], t[11]];
            if candidate.iter().all(|v| v.is_finite()) {
                eye = candidate;
            }
        }
    }
    let pose = aim(eye, [x, y, z])?;
    ctx.engine
        .keyframes_insert(
            obj,
            "rotation_euler",
            &[(f64::from(frame), pose.rotation.to_vec())],
        )
        .map_err(shim_err)?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn camera_key_lens(ctx: &mut EngineCtx<'_>, frame: u32, lens_mm: f32) -> Result {
    crate::above_zero("camera lens in mm", lens_mm)?;
    let (_, data) = camera_view(ctx)?;
    ctx.engine
        .keyframes_insert(data, "lens", &[(f64::from(frame), vec![lens_mm])])
        .map_err(shim_err)?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn camera_key_dof(
    ctx: &mut EngineCtx<'_>,
    frame: u32,
    focus_m: f32,
    fstop: f32,
) -> Result {
    check_dof(focus_m, fstop)?;
    let (_, data) = camera_view(ctx)?;
    set_camera_dof_on(ctx, data, focus_m, fstop)?;
    let frame = f64::from(frame);
    ctx.engine
        .keyframes_insert(data, "dof.focus_distance", &[(frame, vec![focus_m])])
        .map_err(shim_err)?;
    ctx.engine
        .keyframes_insert(data, "dof.aperture_fstop", &[(frame, vec![fstop])])
        .map_err(shim_err)?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn camera_set_shutter(ctx: &mut EngineCtx<'_>, shutter: f32) -> Result {
    crate::within("camera shutter", shutter, 0.0, f32::MAX)?;
    let scene = ctx.engine.active_scene().map_err(shim_err)?;
    ctx.engine
        .set_bool(scene, "render.use_motion_blur", shutter > 0.0)
        .map_err(shim_err)?;
    if ctx
        .engine
        .get_json(scene, "render.motion_blur_shutter")
        .is_ok()
    {
        ctx.engine
            .set_f64(scene, "render.motion_blur_shutter", f64::from(shutter))
            .map_err(shim_err)?;
    }
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn camera_set_ex(ctx: &mut EngineCtx<'_>, cfg: &BaCameraEx) -> Result {
    let values = [
        cfg.sensor_x_mm,
        cfg.sensor_y_mm,
        cfg.shift_x,
        cfg.shift_y,
        cfg.ortho_scale,
        cfg.near,
        cfg.far,
        cfg.blade_rotation,
        cfg.aperture_ratio,
    ];
    if cfg.projection > 1
        || cfg.sensor_fit > 2
        || !values.into_iter().all(f32::is_finite)
        || cfg.sensor_x_mm < 0.0
        || cfg.sensor_y_mm < 0.0
        || cfg.ortho_scale < 0.0
        || cfg.near < 0.0
        || cfg.far < 0.0
        || cfg.aperture_ratio < 0.0
    {
        return Err(crate::invalid("a camera optics setting is out of range | fix: use projection 0 or 1, sensor_fit 0 to 2, and sizes, ortho_scale, near, far and aperture_ratio of 0 or more"));
    }
    let (_, data) = camera_view(ctx)?;
    ctx.engine
        .set_str(
            data,
            "type",
            if cfg.projection == 1 {
                "ORTHO"
            } else {
                "PERSP"
            },
        )
        .map_err(shim_err)?;
    ctx.engine
        .set_str(
            data,
            "sensor_fit",
            match cfg.sensor_fit {
                1 => "HORIZONTAL",
                2 => "VERTICAL",
                _ => "AUTO",
            },
        )
        .map_err(shim_err)?;
    if cfg.sensor_x_mm > 0.0 {
        ctx.engine
            .set_f64(data, "sensor_width", f64::from(cfg.sensor_x_mm))
            .map_err(shim_err)?;
    }
    if cfg.sensor_y_mm > 0.0 {
        ctx.engine
            .set_f64(data, "sensor_height", f64::from(cfg.sensor_y_mm))
            .map_err(shim_err)?;
    }
    ctx.engine
        .set_f64(data, "shift_x", f64::from(cfg.shift_x))
        .map_err(shim_err)?;
    ctx.engine
        .set_f64(data, "shift_y", f64::from(cfg.shift_y))
        .map_err(shim_err)?;
    if cfg.ortho_scale > 0.0 {
        ctx.engine
            .set_f64(data, "ortho_scale", f64::from(cfg.ortho_scale))
            .map_err(shim_err)?;
    }
    if cfg.near > 0.0 {
        ctx.engine
            .set_f64(data, "clip_start", f64::from(cfg.near))
            .map_err(shim_err)?;
    }
    if cfg.far > 0.0 {
        ctx.engine
            .set_f64(data, "clip_end", f64::from(cfg.far))
            .map_err(shim_err)?;
    }
    let blades = if cfg.blades == 0 {
        0
    } else {
        cfg.blades.clamp(3, 16) as i32
    };
    ctx.engine
        .set_i32(data, "dof.aperture_blades", blades)
        .map_err(shim_err)?;
    ctx.engine
        .set_f64(
            data,
            "dof.aperture_rotation",
            f64::from(
                cfg.blade_rotation
                    .clamp(-std::f32::consts::PI, std::f32::consts::PI),
            ),
        )
        .map_err(shim_err)?;
    if cfg.aperture_ratio > 0.0 {
        ctx.engine
            .set_f64(
                data,
                "dof.aperture_ratio",
                f64::from(cfg.aperture_ratio.max(0.01)),
            )
            .map_err(shim_err)?;
    }
    ctx.mark_edited();
    Ok(())
}

/// Resolve the active timeline marker camera at `frame` following Blender's
/// `BKE_scene_camera_switch_find` rule: highest marker frame `<= frame` with a
/// non-hidden bound camera (ties broken by timeline order), or the earliest
/// camera-bound marker before the first marker.
pub(crate) fn marker_camera_for_frame(engine: &NativeEngine, frame: i32) -> Option<Handle> {
    let scene = engine.active_scene().ok()?;
    let markers = engine.collection_items(scene, "timeline_markers").ok()?;
    let mut eligible: Vec<(i32, usize, Handle)> = Vec::new();
    for (index, marker) in markers.into_iter().enumerate() {
        let Ok(Some(cam)) = engine.ptr(marker, "camera") else {
            continue;
        };
        if !is_camera_object(engine, cam) {
            continue;
        }
        let hidden = engine
            .get_json(cam, "hide_render")
            .ok()
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        if hidden {
            continue;
        }
        let marker_frame = engine
            .value(marker)
            .ok()
            .map(|v| v.int("frame") as i32)?;
        eligible.push((marker_frame, index, cam));
    }
    if eligible.is_empty() {
        return None;
    }
    eligible.sort_by_key(|&(f, idx, _)| (f, idx));
    let mut dedup: Vec<(i32, Handle)> = Vec::with_capacity(eligible.len());
    for (f, _, cam) in eligible {
        if dedup.last().is_some_and(|&(prev_f, _)| prev_f == f) {
            continue;
        }
        dedup.push((f, cam));
    }
    let idx = dedup.partition_point(|&(f, _)| f <= frame);
    Some(if idx == 0 {
        dedup[0].1
    } else {
        dedup[idx - 1].1
    })
}

fn camera_data_of(ctx: &EngineCtx<'_>, obj: Handle) -> Result<Handle> {
    ctx.engine
        .ptr(obj, "data")
        .map_err(shim_err)?
        .ok_or_else(|| crate::invalid("camera object has no data"))
}

fn create_shot_camera(
    ctx: &mut EngineCtx<'_>,
    frame: u32,
    name: &str,
) -> Result<(Handle, Handle)> {
    let base_name = if name.is_empty() {
        format!("ShotCamera_{frame}")
    } else if ctx.engine.find(Kind::Object, name).is_ok() {
        format!("Camera_{name}")
    } else {
        name.to_owned()
    };
    let data = ctx
        .engine
        .create(Kind::Camera, &base_name)
        .map_err(shim_err)?;
    let cam_name = read_id_name(ctx.engine, data);
    let obj = ctx
        .engine
        .create_object(&cam_name, Some(data))
        .map_err(shim_err)?;
    Ok((obj, data))
}

fn key_camera_optics(ctx: &mut EngineCtx<'_>, data: Handle, frame: u32, cam: &BaCamera) -> Result {
    let f = f64::from(frame);
    ctx.engine
        .keyframes_insert(data, "lens", &[(f, vec![cam.lens_mm])])
        .map_err(shim_err)?;
    ctx.engine
        .keyframes_insert(data, "dof.focus_distance", &[(f, vec![cam.focus_m])])
        .map_err(shim_err)?;
    ctx.engine
        .keyframes_insert(data, "dof.aperture_fstop", &[(f, vec![cam.fstop])])
        .map_err(shim_err)?;
    Ok(())
}

fn seed_camera_keys_at_current_pose(
    ctx: &mut EngineCtx<'_>,
    obj: Handle,
    data: Handle,
    frame: u32,
) -> Result {
    let loc = get_vec3(ctx.engine, obj, "location")?;
    let rot = get_vec3(ctx.engine, obj, "rotation_euler")?;
    let lens = get_f32(ctx.engine, data, "lens")?;
    let focus_m = get_f32(ctx.engine, data, "dof.focus_distance").unwrap_or(0.0);
    let fstop = get_f32(ctx.engine, data, "dof.aperture_fstop").unwrap_or(0.0);
    key_camera_object_transform(ctx, obj, frame, loc, rot)?;
    let f = f64::from(frame);
    ctx.engine
        .keyframes_insert(data, "lens", &[(f, vec![lens])])
        .map_err(shim_err)?;
    ctx.engine
        .keyframes_insert(data, "dof.focus_distance", &[(f, vec![focus_m])])
        .map_err(shim_err)?;
    ctx.engine
        .keyframes_insert(data, "dof.aperture_fstop", &[(f, vec![fstop])])
        .map_err(shim_err)?;
    Ok(())
}

pub(crate) fn shot(ctx: &mut EngineCtx<'_>, frame: u32, name: &str, cam: &BaCamera) -> Result {
    validate_camera(cam)?;
    let frame_i = i32::try_from(frame).map_err(|_| crate::invalid("frame outside scene range"))?;
    let scene = ctx.engine.active_scene().map_err(shim_err)?;
    let existing_markers = ctx
        .engine
        .collection_items(scene, "timeline_markers")
        .map_err(shim_err)?;
    let mut same_frame_markers: Vec<(Handle, Option<Handle>)> = Vec::new();
    let mut other_camera_markers: Vec<(i32, Handle)> = Vec::new();
    for marker in existing_markers {
        let marker_frame = ctx.engine.value(marker).map_err(shim_err)?.int("frame") as i32;
        let bound_cam = ctx
            .engine
            .ptr(marker, "camera")
            .map_err(shim_err)?
            .filter(|&h| is_camera_object(ctx.engine, h));
        if marker_frame == frame_i {
            same_frame_markers.push((marker, bound_cam));
        } else if let Some(cam_h) = bound_cam {
            other_camera_markers.push((marker_frame, cam_h));
        }
    }

    let (obj, data) = if cam.continuous == 1 {
        // Glide: animate the preceding shot's camera smoothly into this frame.
        let prev = other_camera_markers
            .iter()
            .filter(|&&(f, _)| f < frame_i)
            .max_by_key(|&&(f, _)| f)
            .or_else(|| other_camera_markers.iter().min_by_key(|&&(f, _)| f))
            .copied();
        let (obj, data) = if let Some((prev_f, prev_cam)) = prev {
            let prev_data = camera_data_of(ctx, prev_cam)?;
            // Ensure the preceding cut has a keyframe anchor at `prev_f` so the glide
            // interpolates cleanly from the previous shot's pose.
            if prev_f >= 0 {
                let has_adt = ctx.engine.ptr(prev_cam, "adt").map_err(shim_err)?.is_some();
                if !has_adt {
                    seed_camera_keys_at_current_pose(ctx, prev_cam, prev_data, prev_f as u32)?;
                }
            }
            (prev_cam, prev_data)
        } else {
            camera_view(ctx)?
        };
        apply_camera_spec(ctx, obj, data, cam)?;
        let pose = aim(cam.eye, cam.target)?;
        key_camera_object_transform(ctx, obj, frame, pose.location, pose.rotation)?;
        key_camera_optics(ctx, data, frame, cam)?;
        (obj, data)
    } else {
        // Hard cut: dedicate a crisp camera to each cut so adjacent shots never drift
        // or interpolate across the cut boundary.
        let same_cam_exclusive = same_frame_markers.iter().find_map(|&(_, bound)| {
            bound.filter(|&c| !other_camera_markers.iter().any(|&(_, oc)| oc == c))
        });
        let (obj, data) = if let Some(existing_cam) = same_cam_exclusive {
            (existing_cam, camera_data_of(ctx, existing_cam)?)
        } else if other_camera_markers.is_empty() {
            camera_view(ctx)?
        } else {
            create_shot_camera(ctx, frame, name)?
        };
        apply_camera_spec(ctx, obj, data, cam)?;
        (obj, data)
    };
    let _ = data;

    let effective = if cam.shutter_open != 0.0 || cam.shutter_close != 0.0 {
        cam.shutter_close - cam.shutter_open
    } else {
        cam.shutter
    };
    if effective > 0.0 {
        camera_set_shutter(ctx, effective)?;
    }

    for (marker, _) in same_frame_markers {
        ctx.engine
            .timeline_marker_remove(scene, marker)
            .map_err(shim_err)?;
    }
    let marker = ctx
        .engine
        .timeline_marker_new(scene, name, frame_i)
        .map_err(shim_err)?;
    ctx.engine
        .set_ptr(marker, "camera", Some(obj))
        .map_err(shim_err)?;

    // Keep `scene.camera` aligned with the marker active at the current scene frame.
    let current_frame = ctx.engine.frame();
    if let Some(active_cam) = marker_camera_for_frame(ctx.engine, current_frame) {
        let _ = ctx.engine.set_ptr(scene, "camera", Some(active_cam));
    }

    ctx.mark_edited();
    Ok(())
}
