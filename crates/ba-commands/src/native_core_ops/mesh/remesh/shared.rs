//! Reading a mesh object as world-space triangles in millimetres and writing processed
//! triangles back, for mesh.remesh, mesh.decimate and voxel mesh.boolean.
//!
//! The authored mesh (before modifiers) is triangulated, moved to world space and scaled by
//! the scene unit length; results go back through the inverse of that transform, so the
//! object's transform, modifiers and material slots stay as they are.

use crate::native_core_ops::geom::ears::{Inside, Ring};
use crate::native_core_ops::geom::{author, capture};
use crate::native_core_ops::support::shim;
use ba_core::dom::mesh::MeshGeometry;
use ba_core::dom::{Handle, Kind, NativeEngine};
use ba_fluid_gpu::gpu_context::GpuContext;
use ba_protocol::{BaConfig, CommandError, ErrorCode};
use glam::{DMat4, DVec2, DVec3};
use serde_json::{Map, Value, json};

/// One mesh object in world-space millimetres.
pub(crate) struct Operand {
    pub mesh: ba_remesh_gpu::Mesh,
    /// The object and its mesh datablock.
    pub object: Handle,
    pub data: Handle,
    /// The object's material slots, in slot order.
    pub slots: Vec<Option<Handle>>,
    /// The name of the UV map `mesh.uvs` was read from.
    pub uv_name: Option<String>,
    /// World-space millimetres back to the object's local space.
    pub inverse: DMat4,
}

pub(crate) fn validation(cmd: &str, message: impl Into<String>) -> CommandError {
    CommandError::new(
        ErrorCode::ValidationError,
        format!("{cmd}: {}", message.into()),
    )
}

pub(crate) fn state_error(cmd: &str, message: impl Into<String>) -> CommandError {
    CommandError::new(
        ErrorCode::InvalidState,
        format!("{cmd}: {}", message.into()),
    )
}

pub(crate) fn internal_error(cmd: &str, message: impl Into<String>) -> CommandError {
    CommandError::new(
        ErrorCode::InternalError,
        format!("{cmd}: {}", message.into()),
    )
}

/// An engine failure, with what the command was doing.
fn engine_error(
    cmd: &str,
    what: impl Into<String>,
    error: ba_core::dom::ShimError,
) -> CommandError {
    let error = shim(error);
    CommandError::new(
        error.code,
        format!("{cmd}: {}: {}", what.into(), error.message),
    )
}

pub(crate) fn params_map<'a>(
    params: &'a Value,
    cmd: &str,
) -> Result<&'a Map<String, Value>, CommandError> {
    params
        .as_object()
        .ok_or_else(|| validation(cmd, "parameters must be an object"))
}

pub(crate) fn required_object_name(
    map: &Map<String, Value>,
    key: &str,
    cmd: &str,
) -> Result<String, CommandError> {
    match map.get(key) {
        Some(Value::String(name)) if !name.is_empty() => Ok(name.clone()),
        Some(Value::String(_)) | None | Some(Value::Null) => Err(validation(
            cmd,
            format!("'{key}' is required and must be a non-empty object name"),
        )),
        Some(other) => Err(validation(
            cmd,
            format!("'{key}' must be an object name string, got {other}"),
        )),
    }
}

pub(crate) fn optional_bool(
    map: &Map<String, Value>,
    key: &str,
    default: bool,
    cmd: &str,
) -> Result<bool, CommandError> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(value)) => Ok(*value),
        Some(other) => Err(validation(
            cmd,
            format!("'{key}' must be a boolean, got {other}"),
        )),
    }
}

pub(crate) fn optional_number(
    map: &Map<String, Value>,
    key: &str,
    default: Option<f64>,
    cmd: &str,
) -> Result<Option<f64>, CommandError> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(value) => {
            let number = value
                .as_f64()
                .filter(|number| number.is_finite())
                .ok_or_else(|| validation(cmd, format!("'{key}' must be a finite number")))?;
            Ok(Some(number))
        }
    }
}

pub(crate) fn positive_mm(
    map: &Map<String, Value>,
    key: &str,
    default: Option<f64>,
    cmd: &str,
) -> Result<f64, CommandError> {
    let value = optional_number(map, key, default, cmd)?
        .ok_or_else(|| validation(cmd, format!("'{key}' is required")))?;
    if value <= 0.0 {
        return Err(validation(
            cmd,
            format!("'{key}' must be greater than 0 mm"),
        ));
    }
    Ok(value)
}

pub(crate) fn nonnegative_mm(
    map: &Map<String, Value>,
    key: &str,
    default: f64,
    cmd: &str,
) -> Result<f64, CommandError> {
    let value = optional_number(map, key, Some(default), cmd)?.unwrap_or(default);
    if value < 0.0 {
        return Err(validation(cmd, format!("'{key}' must be at least 0 mm")));
    }
    Ok(value)
}

/// Millimetres per scene unit: a unit is a metre without a unit system (0) or a usable unit
/// length, else that many metres.
fn mm_per_unit(system: i64, scale_length: f64) -> f64 {
    if system == 0 || !scale_length.is_finite() || scale_length <= 0.0 {
        1000.0
    } else {
        1000.0 * scale_length
    }
}

/// Millimetres per unit of the active scene.
pub(crate) fn scene_mm_per_bu(engine: &NativeEngine, cmd: &str) -> Result<f64, CommandError> {
    let scene = engine
        .active_scene()
        .map_err(|error| engine_error(cmd, "active scene", error))?;
    let scene = engine
        .value(scene)
        .map_err(|error| engine_error(cmd, "active scene", error))?;
    let mm_per_bu = mm_per_unit(
        scene.int("unit.system"),
        f64::from(scene.float("unit.scale_length")),
    );
    if !mm_per_bu.is_finite() || mm_per_bu <= 0.0 {
        return Err(state_error(cmd, "Scene unit scale is invalid"));
    }
    Ok(mm_per_bu)
}

/// The mesh datablock of the object named `name`.
fn mesh_datablock(
    engine: &NativeEngine,
    name: &str,
    cmd: &str,
) -> Result<(Handle, Handle), CommandError> {
    let object = author::object_handle(engine, name)?;
    let object_type = engine
        .get_json(object, "type")
        .ok()
        .and_then(|value| value.as_str().map(str::to_string))
        .unwrap_or_default();
    match engine.ptr(object, "data") {
        Ok(Some(mesh)) if object_type == "MESH" && engine.kind(mesh).ok() == Some(Kind::Mesh) => {
            Ok((object, mesh))
        }
        _ if object_type == "MESH" => Err(state_error(
            cmd,
            format!("Object '{name}' has no mesh data"),
        )
        .with_details(json!({"object": name, "type": object_type}))),
        _ => Err(state_error(
            cmd,
            format!("Object '{name}' is a {object_type} object, not a mesh"),
        )
        .with_hint("Use a mesh object, or build geometry from script.run.")
        .with_details(json!({"object": name, "type": object_type}))),
    }
}

/// The mesh of an object whose geometry may be replaced: used by this object only, without
/// shape keys, local and not overridden.
pub(crate) fn editable_target(
    engine: &NativeEngine,
    name: &str,
    cmd: &str,
) -> Result<(Handle, Handle), CommandError> {
    let (object, mesh) = mesh_datablock(engine, name, cmd)?;
    let users = engine
        .document()
        .ids("OB")
        .filter(|other| other.ptr("data") == mesh.old())
        .count();
    if users > 1 {
        return Err(state_error(
            cmd,
            "make the target mesh single-user before replacing geometry",
        ));
    }
    let value = |handle: Handle, label: &str| {
        engine
            .value(handle)
            .map_err(|error| engine_error(cmd, label.to_string(), error))
    };
    if value(mesh, "mesh data")?.ptr("key") != 0 {
        return Err(state_error(
            cmd,
            format!("Mesh '{name}' has shape keys that would be overwritten"),
        )
        .with_hint("Apply or remove shape keys before replacing the mesh topology."));
    }
    for (handle, label) in [(object, name), (mesh, "mesh data")] {
        let id = value(handle, label)?;
        if id.ptr("id.lib") != 0 || id.ptr("id.override_library") != 0 {
            return Err(state_error(
                cmd,
                format!("'{name}' uses linked, overridden or read-only data"),
            )
            .with_hint("Make both the object and its mesh local and editable first."));
        }
    }
    Ok((object, mesh))
}

/// The mesh of an object that is only read.
pub(crate) fn readable_operand(
    engine: &NativeEngine,
    name: &str,
    cmd: &str,
) -> Result<(Handle, Handle), CommandError> {
    mesh_datablock(engine, name, cmd)
}

/// Ear clipping of a polygon with more than four corners, projected along the dominant axis
/// of its normal. Whatever cannot be clipped (a degenerate or self-crossing outline) is
/// fanned, so every polygon gives `corners - 2` triangles.
fn clip_ears(points: &[DVec3], out: &mut Vec<[usize; 3]>) {
    let origin = points[0];
    let normal: DVec3 = points[1..]
        .windows(2)
        .map(|pair| (pair[0] - origin).cross(pair[1] - origin))
        .sum();
    let [x, y, z] = normal.abs().to_array();
    let axis = if x >= y && x >= z {
        0
    } else if y >= z {
        1
    } else {
        2
    };
    let flat: Vec<DVec2> = points
        .iter()
        .map(|p| match axis {
            0 => DVec2::new(p.y, p.z),
            1 => DVec2::new(p.z, p.x),
            _ => DVec2::new(p.x, p.y),
        })
        .collect();
    // The corners left on the outline, from the one clipping stopped at.
    let rest: Vec<usize> = if normal[axis] != 0.0 {
        // Only a corner that turns inwards can lie inside an ear, and cutting ears never
        // makes one: the corners that turn inwards now are all that ever have to be tested.
        let mut ring = Ring::new(&flat, normal[axis].signum(), Inside::Inward);
        let mut at = 0;
        while ring.len() > 3
            && let Some(ear) = ring.ear_from(at)
        {
            let triangle = ring.cut(ear);
            at = triangle[0];
            out.push(triangle);
        }
        ring.around(at).collect()
    } else {
        (0..points.len()).collect()
    };
    out.extend(rest[1..].windows(2).map(|pair| [rest[0], pair[0], pair[1]]));
}

/// The triangles of one polygon as indices into its corners. A quad is split along its 0-2
/// diagonal unless that folds it, as the engine's own triangulation does.
fn polygon_triangles(points: &[DVec3], out: &mut Vec<[usize; 3]>) {
    out.clear();
    match points.len() {
        0..=2 => {}
        3 => out.push([0, 1, 2]),
        4 => {
            let [b, c, d] = [1, 2, 3].map(|i| points[i] - points[0]);
            let (left, right) = (b.cross(c), c.cross(d));
            let flip = left.dot(right) < 0.0
                || ((left == DVec3::ZERO || right == DVec3::ZERO)
                    && b.cross(d).dot((c - b).cross(d - b)) > 0.0);
            out.extend(if flip {
                [[0, 1, 3], [1, 2, 3]]
            } else {
                [[0, 1, 2], [0, 2, 3]]
            });
        }
        _ => clip_ears(points, out),
    }
}

/// The UV map a mesh is read with: the active one, else `UVMap`, else the first.
fn read_uv_map(authored: &ba_blend::mesh::Mesh, active: &str) -> Option<String> {
    let maps = &authored.uv_maps;
    maps.iter()
        .find(|map| !active.is_empty() && map.name == active)
        .or_else(|| maps.iter().find(|map| map.name == "UVMap"))
        .or_else(|| maps.first())
        .map(|map| map.name.clone())
}

/// Reads the authored mesh of `object` as world-space triangles in millimetres, with its
/// active UV map and per-triangle material slots.
pub(crate) fn read_operand(
    engine: &NativeEngine,
    object: Handle,
    mesh: Handle,
    name: &str,
    mm_per_bu: f64,
    allow_empty: bool,
    cmd: &str,
) -> Result<Operand, CommandError> {
    let world = DMat4::from_cols_array_2d(&capture::object(engine, name)?.matrix_world).transpose();
    if !world.is_finite() || world.determinant() == 0.0 {
        return Err(state_error(
            cmd,
            format!("Object '{name}' has a singular or non-finite world transform"),
        ));
    }
    let inverse = world.inverse() * DMat4::from_scale(DVec3::splat(mm_per_bu.recip()));
    if !inverse.is_finite() {
        return Err(state_error(cmd, "inverse transform is non-finite"));
    }
    let geometry = engine
        .mesh_read(mesh)
        .map_err(|error| engine_error(cmd, format!("reading mesh '{name}'"), error))?;
    let vertex_count = geometry.positions.len();
    let mut positions = Vec::with_capacity(vertex_count);
    for &local in &geometry.positions {
        let world_point = world.transform_point3(DVec3::from(local.map(f64::from))) * mm_per_bu;
        let position = world_point.as_vec3().to_array();
        if !position.iter().all(|value| value.is_finite()) {
            return Err(validation(
                cmd,
                format!("Object '{name}' has non-finite world-space coordinates"),
            ));
        }
        positions.push(position);
    }

    let slots = engine
        .material_slots(object)
        .map_err(|error| engine_error(cmd, "material slots", error))?;
    let corner_count = geometry.corner_verts.len();
    let has_uv = !geometry.uvs.is_empty();
    if has_uv && geometry.uvs.len() != corner_count {
        return Err(internal_error(
            cmd,
            format!("Object '{name}' has inconsistent triangulation arrays"),
        ));
    }
    let uv_name = if has_uv {
        let active = engine
            .value(mesh)
            .map_err(|error| engine_error(cmd, "mesh data", error))?
            .string("active_uv_map_attribute");
        read_uv_map(&geometry, active)
    } else {
        None
    };
    // The stored slot of each face: the mesh as read limits them to its own table, which is
    // shorter than what the object shows when slots are linked to the object.
    let face_count = geometry.face_offsets.len().saturating_sub(1);
    let face_slots = engine
        .foreach_get_ints(mesh, "polygons", "material_index", 1)
        .ok()
        .filter(|stored| stored.len() == face_count)
        .unwrap_or_else(|| geometry.material_indices.clone());
    let last_slot = slots.len().saturating_sub(1);
    let mut triangles = Vec::new();
    let mut materials = Vec::new();
    let mut uvs = Vec::new();
    let mut corners = Vec::new();
    let mut local = Vec::new();
    for (face, span) in geometry.face_offsets.windows(2).enumerate() {
        let (start, end) = (span[0].max(0) as usize, span[1].max(0) as usize);
        let Some(face_verts) = geometry.corner_verts.get(start..end) else {
            return Err(internal_error(
                cmd,
                format!("Object '{name}' has inconsistent triangulation arrays"),
            ));
        };
        corners.clear();
        for &vertex in face_verts {
            if vertex < 0 || vertex as usize >= vertex_count {
                return Err(internal_error(
                    cmd,
                    format!("Object '{name}' has an out-of-range triangle vertex {vertex}"),
                ));
            }
            corners.push(DVec3::from(
                geometry.positions[vertex as usize].map(f64::from),
            ));
        }
        polygon_triangles(&corners, &mut local);
        let material = face_slots.get(face).copied().unwrap_or(0);
        let material = usize::try_from(material).unwrap_or(0).min(last_slot) as u32;
        for triangle in &local {
            triangles.push(triangle.map(|corner| face_verts[corner] as u32));
            materials.push(material);
            if has_uv {
                uvs.push(triangle.map(|corner| geometry.uvs[start + corner]));
            }
        }
    }
    if triangles.is_empty() && !allow_empty {
        return Err(validation(cmd, format!("Object '{name}' has no faces")));
    }

    // A mirrored object winds its world-space triangles the other way round.
    if inverse.determinant() < 0.0 {
        for triangle in &mut triangles {
            triangle.swap(1, 2);
        }
        for uv in &mut uvs {
            uv.swap(1, 2);
        }
    }
    Ok(Operand {
        mesh: ba_remesh_gpu::Mesh {
            positions,
            triangles,
            materials,
            uvs,
        },
        object,
        data: mesh,
        slots,
        uv_name,
        inverse,
    })
}

/// A processed mesh must be well formed and name only material slots the target has.
pub(crate) fn validate_result(
    result: &ba_remesh_gpu::Mesh,
    slot_count: usize,
    cmd: &str,
) -> Result<(), CommandError> {
    if result.triangles.is_empty() {
        return Ok(());
    }
    result
        .validate()
        .map_err(|error| validation(cmd, format!("result validation failed: {error}")))?;
    if slot_count == 0 {
        if let Some(&material) = result.materials.iter().find(|&&material| material != 0) {
            return Err(internal_error(
                cmd,
                format!("result references material {material} but the mesh has no material slots"),
            ));
        }
    } else if let Some(&material) = result
        .materials
        .iter()
        .find(|&&material| material as usize >= slot_count)
    {
        return Err(internal_error(
            cmd,
            format!("result material index {material} exceeds {slot_count} material slots"),
        ));
    }
    Ok(())
}

/// Appends one slot to the mesh's material table; an empty slot is appended filled and then
/// cleared, since the table only grows by a material.
fn append_slot(
    engine: &mut NativeEngine,
    mesh: Handle,
    slot: Option<Handle>,
) -> ba_core::dom::Result<()> {
    if let Some(material) = slot {
        return engine.append_material(mesh, material);
    }
    let existing = engine.items(Kind::Material).into_iter().next();
    let filler = match existing {
        Some(material) => material,
        None => engine.create(Kind::Material, "Material")?,
    };
    engine.append_material(mesh, filler)?;
    let index = engine.material_slots(mesh)?.len() - 1;
    engine.set_material_slot(mesh, index, None)?;
    if existing.is_none() {
        engine.remove(filler)?;
    }
    Ok(())
}

/// Puts `geometry` on a new mesh datablock that takes the place of the object's mesh: under
/// its name, with its custom properties and the slots the object shows, then `append_slots`,
/// and with `uvs` as its one UV map, `uv_name`. The old datablock is removed with everything
/// that described its vertices, edges and faces (weights, extra maps, edge marks), since
/// none of those elements exist any more.
fn swap_mesh(
    staged: &mut NativeEngine,
    object: Handle,
    mesh: Handle,
    geometry: &MeshGeometry,
    uvs: &[f32],
    uv_name: &str,
    append_slots: &[Option<Handle>],
) -> ba_core::dom::Result<()> {
    let name = staged.value(mesh)?.id_name().to_owned();
    // Slots may be linked to the object and outnumber the mesh's own: the table is as long
    // as what the object shows, so that every slot a face names exists.
    let shown = staged.material_slots(object)?.len();
    let own = staged.material_slots(mesh)?;
    let fake_user = staged.get_json(mesh, "use_fake_user")?;
    let mut properties = Vec::new();
    for key in staged.idprop_keys(mesh)? {
        if let Ok(value) = staged.idprop_get(mesh, &key) {
            properties.push((key, value));
        }
    }

    let fresh = staged.create(Kind::Mesh, if name.is_empty() { "Mesh" } else { &name })?;
    for slot in 0..shown {
        append_slot(staged, fresh, own.get(slot).copied().flatten())?;
    }
    for &slot in append_slots {
        append_slot(staged, fresh, slot)?;
    }
    staged.mesh_replace(fresh, geometry)?;
    if !uvs.is_empty() {
        staged.foreach_set_floats(fresh, "uv_layers", &format!("{uv_name}.uv"), uvs)?;
    }
    for (key, value) in properties {
        // A property the engine cannot write back is left behind rather than failing the edit.
        let _ = staged.idprop_set(fresh, &key, value);
    }
    if fake_user == Value::Bool(true) {
        staged.set_json(fresh, "use_fake_user", fake_user)?;
    }
    // Rebinding keeps the object's own slot links and sizes its table to the new mesh's.
    staged.set_ptr(object, "data", Some(fresh))?;
    staged.remove(mesh)?;
    if !name.is_empty() {
        staged.set_json(fresh, "name", Value::String(name))?;
    }
    Ok(())
}

/// Replaces the mesh of the object `target` was read from with `result` (world-space
/// millimetres), smooth shaded, after appending `append_slots` to its material table; its
/// UV map, if it has one, is named `uv_name`. Returns the vertex and triangle counts written. The document is unchanged when
/// this fails.
pub(crate) fn commit_result(
    engine: &mut NativeEngine,
    name: &str,
    target: &Operand,
    result: &ba_remesh_gpu::Mesh,
    append_slots: &[Option<Handle>],
    uv_name: &str,
    cmd: &str,
) -> Result<(usize, usize), CommandError> {
    let (object, mesh, inverse) = (target.object, target.data, target.inverse);
    let empty = result.triangles.is_empty();
    let order = if inverse.determinant() < 0.0 {
        [0, 2, 1]
    } else {
        [0, 1, 2]
    };
    let mut geometry = MeshGeometry::default();
    let mut uvs = Vec::new();
    if !empty {
        for &position in &result.positions {
            let local = inverse
                .transform_point3(DVec3::from(position.map(f64::from)))
                .as_vec3()
                .to_array();
            if !local.iter().all(|value| value.is_finite()) {
                return Err(validation(
                    cmd,
                    "result coordinates cannot be represented in the object's local space",
                ));
            }
            geometry.positions.push(local);
        }
        let index = |value: usize, what: &str| {
            i32::try_from(value)
                .map_err(|_| internal_error(cmd, format!("{what} does not fit in i32")))
        };
        geometry.face_offsets.push(0);
        for triangle in &result.triangles {
            for corner in order {
                geometry
                    .corner_verts
                    .push(index(triangle[corner] as usize, "vertex index")?);
            }
            geometry
                .face_offsets
                .push(index(geometry.corner_verts.len(), "corner count")?);
        }
        geometry.sharp_face = vec![false; result.triangles.len()];
        for &material in &result.materials {
            geometry
                .material_indices
                .push(index(material as usize, "material index")?);
        }
        for triangle in &result.uvs {
            uvs.extend(order.iter().flat_map(|&corner| triangle[corner]));
        }
    }
    let uv_name = if uv_name.is_empty() { "UVMap" } else { uv_name };

    engine
        .transaction(|staged| {
            swap_mesh(staged, object, mesh, &geometry, &uvs, uv_name, append_slots)
        })
        .map_err(|error| {
            state_error(cmd, format!("replacing mesh '{name}': {}", error.message))
                .with_hint("The mesh must be local and used by this object alone.")
        })?;
    Ok((geometry.positions.len(), result.triangles.len()))
}

/// Runs `compute` on the shared compute device while holding one of the machine's GPU slots
/// (config.gpu_slots; none is taken at 0), queueing for it until admitted or cancelled.
/// Returns what `compute` returned and the `gpu_wait_ms` and `gpu_slot` a result reports for
/// a slot this call took; the slot is free again when this returns. Within a command that
/// already runs under admission, that command's slot and report cover the work instead.
pub(crate) fn on_gpu<T>(
    config: &BaConfig,
    cmd: &str,
    what: &str,
    compute: impl FnOnce(&GpuContext) -> Result<T, CommandError>,
) -> Result<(T, Map<String, Value>), CommandError> {
    use crate::handlers::gpu as admission;
    let mut out = None;
    let report = admission::run_command(admission::settings(config, true), || {
        admission::acquire()?;
        let device = GpuContext::acquire().map_err(|error| {
            state_error(cmd, format!("GPU {what} unavailable: {error}"))
                .with_hint("Ensure a wgpu adapter is available (Metal/Vulkan/DX12).")
        })?;
        out = Some(compute(&device)?);
        Ok(Value::Object(Map::new()))
    })?;
    let out = out.ok_or_else(|| internal_error(cmd, format!("GPU {what} did not run")))?;
    let report = match report {
        Value::Object(report) => report,
        _ => Map::new(),
    };
    Ok((out, report))
}

/// Whether a size in millimetres is one the voxel grid can use: positive and finite as the
/// single-precision number it is sampled with.
pub(crate) fn voxel_mm(value: f64, key: &str, cmd: &str) -> Result<f32, CommandError> {
    let single = value as f32;
    if !single.is_finite() || (value > 0.0 && single == 0.0) {
        return Err(validation(
            cmd,
            format!("'{key}' is outside the range of sizes in millimetres"),
        ));
    }
    Ok(single)
}

/// The command's result: the object and the counts of its new mesh, with `extra` keys.
pub(crate) fn response_with(
    name: &str,
    vertices: usize,
    triangles: usize,
    extra: Map<String, Value>,
) -> Value {
    let mut out = response(name, vertices, triangles);
    if let Value::Object(map) = &mut out {
        map.extend(extra);
    }
    out
}

pub(crate) fn response(name: &str, vertices: usize, triangles: usize) -> Value {
    json!({"object": name, "vertices": vertices, "triangles": triangles})
}

/// Measurements the tests of the three commands share.
#[cfg(test)]
pub(crate) mod probe {
    use crate::native_core_ops::geom::math::{V3, cross, distance, dot, sub};
    use crate::native_core_ops::geom::{TriBvh, author, capture};
    use crate::native_core_ops::testkit::Harness;
    use ba_core::dom::mesh::MeshGeometry;
    use ba_core::dom::{Handle, Kind, NativeEngine};
    use serde_json::Value;
    use std::collections::HashMap;

    /// A triangle mesh with one vertex per position.
    pub(crate) struct Solid {
        pub positions: Vec<V3>,
        pub triangles: Vec<[u32; 3]>,
    }

    impl Solid {
        /// Whether every edge is shared by exactly two triangles that traverse it in opposite
        /// directions.
        pub(crate) fn closed(&self) -> bool {
            let mut edges = HashMap::new();
            for triangle in &self.triangles {
                for i in 0..3 {
                    *edges
                        .entry((triangle[i], triangle[(i + 1) % 3]))
                        .or_insert(0u32) += 1;
                }
            }
            !edges.is_empty()
                && edges
                    .iter()
                    .all(|(&(a, b), &n)| n == 1 && edges.get(&(b, a)) == Some(&1))
        }

        /// The enclosed volume, positive for outward winding.
        pub(crate) fn volume(&self) -> f64 {
            self.triangles
                .iter()
                .map(|t| {
                    let [a, b, c] = t.map(|v| self.positions[v as usize]);
                    dot(a, cross(b, c)) / 6.0
                })
                .sum()
        }

        pub(crate) fn bvh(&self) -> TriBvh {
            TriBvh::build(&self.positions, &self.triangles)
        }

        /// Vertices and triangle centres.
        fn samples(&self) -> Vec<V3> {
            let mut out = self.positions.clone();
            out.extend(self.triangles.iter().map(|t| {
                let [a, b, c] = t.map(|v| self.positions[v as usize]);
                [0, 1, 2].map(|k| (a[k] + b[k] + c[k]) / 3.0)
            }));
            out
        }

        /// The largest distance from a sample of either surface to the other surface.
        pub(crate) fn hausdorff(&self, other: &Solid) -> f64 {
            let one_way = |from: &Solid, to: &Solid| {
                let bvh = to.bvh();
                from.samples()
                    .into_iter()
                    .map(|p| {
                        bvh.closest_point(p)
                            .map_or(f64::INFINITY, |hit| hit.distance)
                    })
                    .fold(0.0, f64::max)
            };
            one_way(self, other).max(one_way(other, self))
        }

        /// The largest distance of a vertex from `centre`, and the smallest.
        pub(crate) fn radii(&self, centre: V3) -> (f64, f64) {
            self.positions
                .iter()
                .map(|&p| distance(p, centre))
                .fold((0.0, f64::INFINITY), |(hi, lo), d| (hi.max(d), lo.min(d)))
        }

        /// The bounding box.
        pub(crate) fn bounds(&self) -> (V3, V3) {
            self.positions.iter().fold(
                ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]),
                |(lo, hi), p| {
                    (
                        [0, 1, 2].map(|k| lo[k].min(p[k])),
                        [0, 1, 2].map(|k| hi[k].max(p[k])),
                    )
                },
            )
        }
    }

    /// The evaluated world-space surface of an object, vertices joined by position and
    /// triangles wound as the world sees them.
    pub(crate) fn solid(h: &Harness, name: &str) -> Solid {
        let surface = capture::surface(&h.engine, name).expect("surface");
        let mut index = HashMap::new();
        let mut positions = Vec::new();
        let triangles = surface
            .triangles
            .iter()
            .map(|triangle| {
                let mut corners = triangle.map(|v| {
                    let p = surface.positions[v as usize];
                    *index.entry(p.map(f64::to_bits)).or_insert_with(|| {
                        positions.push(p);
                        positions.len() as u32 - 1
                    })
                });
                if surface.mirrored() {
                    corners.swap(1, 2);
                }
                corners
            })
            .collect();
        Solid {
            positions,
            triangles,
        }
    }

    pub(crate) fn add(h: &mut Harness, name: &str, geometry: &MeshGeometry) {
        let created =
            author::create_mesh_object(&mut h.engine, name, geometry, None).expect("object");
        assert_eq!(created, name);
    }

    /// Gives the session GPU slots of its own, so that a test neither waits for nor delays
    /// other work on this machine.
    pub(crate) fn own_slots(h: &mut Harness) {
        h.config.gpu_slot_prefix = Some(h.dir.path().join("gpu-slot"));
    }

    /// The material named `name`, created when missing.
    pub(crate) fn material(h: &mut Harness, name: &str) -> Handle {
        match h.engine.find(Kind::Material, name) {
            Ok(material) => material,
            Err(_) => h.engine.create(Kind::Material, name).expect("material"),
        }
    }

    /// Links the materials in the slots of the object's mesh to the object instead, and
    /// leaves the mesh without a slot table of its own, as a file written elsewhere may hold
    /// them. The engine keeps both tables the same length, so the file's bytes are edited
    /// and the session reopened from them.
    pub(crate) fn link_slots_to_object(h: &mut Harness, object: &str) {
        let materials = slot_names(h, object);
        let mesh = author::mesh_handle(&h.engine, object).expect("mesh");
        let slots: Vec<Handle> = h
            .engine
            .material_slots(mesh)
            .expect("slots")
            .into_iter()
            .map(|slot| slot.expect("material"))
            .collect();
        let mut bytes = h.engine.exact_save().to_vec();
        {
            let file = h.engine.document();
            let handle = author::object_handle(&h.engine, object).expect("object");
            let value = h.engine.value(handle).expect("object");
            let pointer = file.header().pointer_size;
            let table = value.block(value.ptr("mat")).expect("slot table");
            for (index, slot) in slots.iter().enumerate() {
                let at = table.start + index * pointer;
                bytes[at..at + pointer].copy_from_slice(&slot.old().to_le_bytes()[..pointer]);
            }
            let linked = value.block(value.ptr("matbits")).expect("slot links");
            bytes[linked.start..linked.start + slots.len()].fill(1);
            let dna = file.dna();
            let count = dna
                .field(dna.find("Mesh").expect("mesh type"), "totcol")
                .expect("slot count");
            let block = file.block(mesh.old()).expect("mesh block");
            bytes[block.start + count.offset..block.start + count.offset + count.size].fill(0);
        }
        h.engine = NativeEngine::from_bytes(&bytes).expect("edited file");
        let handle = author::object_handle(&h.engine, object).expect("object");
        let mesh = author::mesh_handle(&h.engine, object).expect("mesh");
        assert_eq!(slot_names(h, object), materials);
        assert_eq!(object_linked(h, object), vec![true; materials.len()]);
        assert!(h.engine.material_slots(mesh).expect("slots").is_empty());
        let value = h.engine.value(handle).expect("object");
        assert_eq!(value.int("totcol"), materials.len() as i64);
    }

    /// The name of the material in each slot of `object`; null for an empty slot.
    pub(crate) fn slot_names(h: &Harness, object: &str) -> Vec<Value> {
        let object = author::object_handle(&h.engine, object).expect("object");
        h.engine
            .material_slots(object)
            .expect("slots")
            .into_iter()
            .map(|slot| {
                slot.map_or(Value::Null, |material| {
                    h.engine.get_json(material, "name").expect("name")
                })
            })
            .collect()
    }

    /// Which of the object's slots are linked to the object rather than to its mesh.
    pub(crate) fn object_linked(h: &Harness, object: &str) -> Vec<bool> {
        let handle = author::object_handle(&h.engine, object).expect("object");
        let value = h.engine.value(handle).expect("object");
        let count = h.engine.material_slots(handle).expect("slots").len();
        let links = value.data("matbits").unwrap_or_default();
        (0..count)
            .map(|slot| links.get(slot).is_some_and(|&link| link != 0))
            .collect()
    }

    /// Leaves the object's mesh without an active or default UV map, as an older file may:
    /// the bytes that point at those names are cleared and the session reopened.
    pub(crate) fn forget_active_uv_map(h: &mut Harness, object: &str) {
        let mesh = author::mesh_handle(&h.engine, object).expect("mesh");
        let mut bytes = h.engine.exact_save().to_vec();
        {
            let file = h.engine.document();
            let dna = file.dna();
            let block = file.block(mesh.old()).expect("mesh block");
            for name in ["active_uv_map_attribute", "default_uv_map_attribute"] {
                let field = dna
                    .field(dna.find("Mesh").expect("mesh type"), name)
                    .expect("UV map name");
                bytes[block.start + field.offset..block.start + field.offset + field.size].fill(0);
            }
        }
        h.engine = NativeEngine::from_bytes(&bytes).expect("edited file");
        let mesh = author::mesh_handle(&h.engine, object).expect("mesh");
        let value = h.engine.value(mesh).expect("mesh");
        assert_eq!(value.string("active_uv_map_attribute"), "");
    }

    /// The names of the UV maps of the object's mesh.
    pub(crate) fn uv_maps(h: &Harness, object: &str) -> Vec<String> {
        let mesh = author::mesh_handle(&h.engine, object).expect("mesh");
        let mesh = h.engine.mesh_read(mesh).expect("mesh");
        mesh.uv_maps.iter().map(|map| map.name.clone()).collect()
    }
    /// Whether this machine has a compute device.
    pub(crate) fn has_gpu() -> bool {
        ba_fluid_gpu::gpu_context::GpuContext::acquire().is_ok()
    }

    /// The length of the longest edge.
    pub(crate) fn longest_edge(solid: &Solid) -> f64 {
        solid
            .triangles
            .iter()
            .flat_map(|t| {
                let p = t.map(|v| solid.positions[v as usize]);
                [sub(p[1], p[0]), sub(p[2], p[1]), sub(p[0], p[2])]
            })
            .map(|e| dot(e, e).sqrt())
            .fold(0.0, f64::max)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_core_ops::testkit::Harness;

    fn flat(points: &[[f64; 2]]) -> Vec<DVec3> {
        points.iter().map(|p| DVec3::new(p[0], p[1], 0.0)).collect()
    }

    /// The triangles must tile the outline: all wound as it is, with its area in total.
    fn tiles(points: &[DVec3], triangles: &[[usize; 3]], area: f64, slack: f64) {
        assert_eq!(triangles.len(), points.len() - 2);
        let mut sum = 0.0;
        for triangle in triangles {
            let [a, b, c] = triangle.map(|i| points[i]);
            let normal = (b - a).cross(c - a);
            assert!(normal.z > 0.0, "{triangle:?} is folded");
            sum += 0.5 * normal.z;
        }
        assert!((sum - area).abs() < slack, "{sum}");
    }

    #[test]
    fn polygons_split_into_triangles() {
        let mut out = Vec::new();
        polygon_triangles(&flat(&[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]), &mut out);
        assert_eq!(out, [[0, 1, 2]]);
        polygon_triangles(
            &flat(&[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
            &mut out,
        );
        assert_eq!(out, [[0, 1, 2], [0, 2, 3]]);
        // A dart: the 0-2 diagonal would leave the quad, so the other one is used.
        let dart = flat(&[[2.0, -1.0], [0.5, 0.0], [2.0, 1.0], [0.0, 0.0]]);
        polygon_triangles(&dart, &mut out);
        assert_eq!(out, [[0, 1, 3], [1, 2, 3]]);

        // An L, a comb and a star, each started at every corner in turn.
        let outlines: [(&[[f64; 2]], f64); 3] = [
            (
                &[
                    [0.0, 0.0],
                    [2.0, 0.0],
                    [2.0, 1.0],
                    [1.0, 1.0],
                    [1.0, 2.0],
                    [0.0, 2.0],
                ],
                3.0,
            ),
            (
                &[
                    [0.0, 0.0],
                    [5.0, 0.0],
                    [5.0, 3.0],
                    [4.0, 3.0],
                    [4.0, 1.0],
                    [3.0, 1.0],
                    [3.0, 3.0],
                    [2.0, 3.0],
                    [2.0, 1.0],
                    [1.0, 1.0],
                    [1.0, 3.0],
                    [0.0, 3.0],
                ],
                11.0,
            ),
            (
                &[
                    [0.0, -3.0],
                    [1.0, -1.0],
                    [3.0, 0.0],
                    [1.0, 1.0],
                    [0.0, 3.0],
                    [-1.0, 1.0],
                    [-3.0, 0.0],
                    [-1.0, -1.0],
                ],
                12.0,
            ),
        ];
        for (outline, area) in outlines {
            for start in 0..outline.len() {
                let mut turned = flat(outline);
                turned.rotate_left(start);
                polygon_triangles(&turned, &mut out);
                tiles(&turned, &out, area, 1e-12);
                // Seen from behind, the outline runs the other way and so must its triangles.
                let mirrored: Vec<DVec3> =
                    turned.iter().map(|p| DVec3::new(-p.x, p.y, 0.0)).collect();
                polygon_triangles(&mirrored, &mut out);
                assert_eq!(out.len(), outline.len() - 2);
                assert!(out.iter().all(|t| {
                    let [a, b, c] = t.map(|i| mirrored[i]);
                    (b - a).cross(c - a).z < 0.0
                }));
            }
        }
        // An outline without area still gives a triangle per corner beyond two.
        let line = flat(&[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]]);
        polygon_triangles(&line, &mut out);
        assert_eq!(out, [[0, 1, 2], [0, 2, 3], [0, 3, 4]]);
        polygon_triangles(&line[..2], &mut out);
        assert!(out.is_empty());
    }

    #[test]
    fn scene_units_scale_millimetres() {
        assert_eq!(mm_per_unit(0, 0.01), 1000.0);
        assert_eq!(mm_per_unit(1, 1.0), 1000.0);
        assert_eq!(mm_per_unit(1, 0.001), 1.0);
        assert_eq!(mm_per_unit(2, 0.0254), 25.4);
        for broken in [0.0, -2.0, f64::NAN, f64::INFINITY] {
            assert_eq!(mm_per_unit(1, broken), 1000.0);
        }
        let h = Harness::factory();
        assert_eq!(scene_mm_per_bu(&h.engine, "mesh.remesh").unwrap(), 1000.0);
    }

    #[test]
    fn many_sided_faces_are_read_as_closed_solids() {
        // An L-shaped prism: two six-sided caps and six quads.
        let outline = [
            [0.0, 0.0],
            [2.0, 0.0],
            [2.0, 1.0],
            [1.0, 1.0],
            [1.0, 2.0],
            [0.0, 2.0],
        ];
        let mut positions = Vec::new();
        for z in [0.0, 1.0] {
            positions.extend(outline.iter().map(|p: &[f32; 2]| [p[0], p[1], z]));
        }
        let mut faces = vec![vec![5, 4, 3, 2, 1, 0], vec![6, 7, 8, 9, 10, 11]];
        for i in 0..6 {
            let j = (i + 1) % 6;
            faces.push(vec![i, j, j + 6, i + 6]);
        }
        let mut h = Harness::empty();
        probe::add(&mut h, "Ell", &author::from_polygons(&positions, &faces));
        author::set_transform(
            &mut h.engine,
            "Ell",
            Some([4.0, 5.0, 6.0]),
            None,
            Some([1.0, 1.0, -2.0]),
        )
        .unwrap();
        let (object, mesh) = editable_target(&h.engine, "Ell", "mesh.decimate").unwrap();
        let operand = read_operand(
            &h.engine,
            object,
            mesh,
            "Ell",
            1000.0,
            false,
            "mesh.decimate",
        )
        .unwrap();
        assert_eq!(operand.mesh.triangles.len(), 2 * 4 + 6 * 2);
        assert_eq!(operand.mesh.materials, vec![0; 20]);
        assert!(operand.mesh.uvs.is_empty() && operand.slots.is_empty());
        // Wound outwards in the world although the object is mirrored, in millimetres.
        ba_remesh_gpu::check_closed(&operand.mesh).unwrap();
        let volume: f64 = operand
            .mesh
            .triangles
            .iter()
            .map(|t| {
                let [a, b, c] =
                    t.map(|v| DVec3::from(operand.mesh.positions[v as usize].map(f64::from)));
                a.dot(b.cross(c)) / 6.0
            })
            .sum();
        assert!((volume / 6e9 - 1.0).abs() < 1e-6, "{volume}");
        let low = operand
            .mesh
            .positions
            .iter()
            .map(|p| p[2])
            .fold(f32::MAX, f32::min);
        assert_eq!(low, 4000.0);

        // Written back unchanged, the object shows the same solid.
        let before = probe::solid(&h, "Ell");
        let (vertices, triangles) = commit_result(
            &mut h.engine,
            "Ell",
            &operand,
            &operand.mesh,
            &[],
            "UVMap",
            "mesh.decimate",
        )
        .unwrap();
        assert_eq!((vertices, triangles), (12, 20));
        let after = probe::solid(&h, "Ell");
        assert!(after.closed());
        assert!((after.volume() - 6.0).abs() < 1e-6 && (before.volume() - 6.0).abs() < 1e-6);
        assert!(after.hausdorff(&before) < 1e-6);
    }

    /// Ear clipping that tries the corners one after another and tests each against every
    /// corner that turns inwards.
    fn scanned_ears(points: &[DVec3], out: &mut Vec<[usize; 3]>) {
        let twice_area = |a: DVec2, b: DVec2, c: DVec2| (b - a).perp_dot(c - a);
        let count = points.len();
        let normal: DVec3 = points[1..]
            .windows(2)
            .map(|pair| (pair[0] - points[0]).cross(pair[1] - points[0]))
            .sum();
        let [x, y, z] = normal.abs().to_array();
        let axis = if x >= y && x >= z {
            0
        } else if y >= z {
            1
        } else {
            2
        };
        let sign = normal[axis].signum();
        let flat: Vec<DVec2> = points
            .iter()
            .map(|p| match axis {
                0 => DVec2::new(p.y, p.z),
                1 => DVec2::new(p.z, p.x),
                _ => DVec2::new(p.x, p.y),
            })
            .collect();
        let mut prev: Vec<usize> = (0..count).map(|i| (i + count - 1) % count).collect();
        let mut next: Vec<usize> = (0..count).map(|i| (i + 1) % count).collect();
        let mut alive = vec![true; count];
        let turns_out =
            |a: usize, b: usize, c: usize| sign * twice_area(flat[a], flat[b], flat[c]) > 0.0;
        let inward: Vec<usize> = (0..count)
            .filter(|&i| !turns_out(prev[i], i, next[i]))
            .collect();
        let (mut left, mut at, mut since_cut) = (count, 0, 0);
        while left > 3 && since_cut < left && normal[axis] != 0.0 {
            let (a, b, c) = (prev[at], at, next[at]);
            let (pa, pb, pc) = (flat[a], flat[b], flat[c]);
            let ear = turns_out(a, b, c)
                && inward.iter().all(|&k| {
                    let p = flat[k];
                    !alive[k]
                        || [a, b, c].contains(&k)
                        || [pa, pb, pc].contains(&p)
                        || sign * twice_area(pa, pb, p) < 0.0
                        || sign * twice_area(pb, pc, p) < 0.0
                        || sign * twice_area(pc, pa, p) < 0.0
                });
            if ear {
                out.push([a, b, c]);
                alive[b] = false;
                next[a] = c;
                prev[c] = a;
                left -= 1;
                since_cut = 0;
                at = a;
            } else {
                since_cut += 1;
                at = c;
            }
        }
        let mut pair = (next[at], next[next[at]]);
        while pair.1 != at {
            out.push([at, pair.0, pair.1]);
            pair = (pair.1, next[pair.1]);
        }
    }

    /// A saw: a bar with `teeth` teeth along its upper side.
    fn saw(teeth: usize) -> Vec<DVec3> {
        let mut saw = vec![
            DVec3::new(teeth as f64, -1.0, 0.0),
            DVec3::new(0.0, -1.0, 0.0),
        ];
        for tooth in 0..teeth {
            saw.push(DVec3::new(tooth as f64, 1.0, 0.0));
            saw.push(DVec3::new(tooth as f64 + 0.5, 0.0, 0.0));
        }
        saw.reverse();
        saw
    }

    #[test]
    fn ears_are_the_ones_a_scan_of_every_corner_finds() {
        let mut seed = 11u64;
        let mut random = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut outlines = vec![saw(3), saw(40)];
        for round in 0..300 {
            let count = 5 + (random() * 60.0) as usize;
            // Outlines around a centre, which do not cross themselves, and corners thrown
            // on a coarse lattice, which cross, repeat and line up.
            outlines.push(
                (0..count)
                    .map(|i| {
                        let (sin, cos) =
                            (std::f64::consts::TAU * i as f64 / count as f64).sin_cos();
                        let radius = 0.2 + random();
                        let turned = if round % 2 == 0 { sin } else { -sin };
                        DVec3::new(radius * cos, radius * turned, random() * 0.1)
                    })
                    .collect(),
            );
            outlines.push(
                (0..count)
                    .map(|_| DVec3::new((random() * 7.0).floor(), 0.0, (random() * 7.0).floor()))
                    .collect(),
            );
        }
        let (mut out, mut scanned) = (Vec::new(), Vec::new());
        for outline in &outlines {
            polygon_triangles(outline, &mut out);
            scanned.clear();
            scanned_ears(outline, &mut scanned);
            assert_eq!(out, scanned, "{outline:?}");
            assert_eq!(out.len(), outline.len() - 2);
        }
    }

    #[test]
    fn huge_faces_are_split_ear_by_ear() {
        let mut out = Vec::new();
        let count = 200_000;
        let circle: Vec<DVec3> = (0..count)
            .map(|i| {
                let (sin, cos) = (std::f64::consts::TAU * i as f64 / count as f64).sin_cos();
                DVec3::new(cos, sin, 0.0)
            })
            .collect();
        polygon_triangles(&circle, &mut out);
        let polygon = 0.5 * count as f64 * (std::f64::consts::TAU / count as f64).sin();
        tiles(&circle, &out, polygon, 1e-9);

        // A saw has as many inward corners as outward ones: testing each of the one against
        // each of the other would take their product. It is tiled exactly, however long.
        let saw_area = |teeth: usize| 1.5 * teeth as f64 - 0.5;
        for teeth in [3, 20, 500, 150_000] {
            let outline = saw(teeth);
            let started = std::time::Instant::now();
            polygon_triangles(&outline, &mut out);
            assert!(started.elapsed().as_secs() < 60, "{:?}", started.elapsed());
            tiles(&outline, &out, saw_area(teeth), 1e-6);
        }
    }
    #[test]
    fn sizes_must_fit_the_voxel_grid() {
        assert_eq!(voxel_mm(1.5, "voxel_size_mm", "mesh.remesh").unwrap(), 1.5);
        assert_eq!(
            voxel_mm(0.0, "smooth_radius_mm", "mesh.boolean").unwrap(),
            0.0
        );
        for value in [1e-60, 1e39, 1e300, f64::INFINITY, f64::NAN] {
            let error = voxel_mm(value, "voxel_size_mm", "mesh.remesh").unwrap_err();
            assert_eq!(error.code, ErrorCode::ValidationError, "{value}");
            assert_eq!(
                error.message,
                "mesh.remesh: 'voxel_size_mm' is outside the range of sizes in millimetres"
            );
        }
    }

    #[test]
    fn gpu_work_waits_for_a_slot_and_reports_it() {
        use crate::handlers::jobs::with_request_cancel;
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;
        use std::time::{Duration, Instant};

        let mut h = Harness::empty();
        probe::own_slots(&mut h);
        h.config.gpu_slots = 1;
        let prefix = ba_supervisor::gpu_slot_prefix(&h.config);
        let ran = |config: &BaConfig| {
            let mut ran = false;
            let out = on_gpu(config, "mesh.remesh", "remesh", |_| {
                ran = true;
                Ok(7)
            });
            (out, ran)
        };
        let refused_without_device = |error: &CommandError| {
            assert!(!probe::has_gpu());
            assert_eq!(error.code, ErrorCode::InvalidState);
            assert!(
                error
                    .message
                    .starts_with("mesh.remesh: GPU remesh unavailable: "),
                "{}",
                error.message
            );
        };

        // A free slot is taken, reported and given back.
        match ran(&h.config) {
            (Ok((out, report)), ran) => {
                assert!(ran && out == 7);
                assert_eq!(report["gpu_slot"]["slot"], 1);
                assert_eq!(report["gpu_slot"]["slots"], 1);
                assert!(report["gpu_wait_ms"].as_f64().unwrap() >= 0.0);
                assert_eq!(report.len(), 2);
            }
            (Err(error), ran) => {
                assert!(!ran);
                refused_without_device(&error);
            }
        }
        let held = ba_supervisor::gpu_slot::try_acquire(&prefix, 1)
            .unwrap()
            .expect("the slot is free again");

        // While another holds the only slot, a cancelled request gives up without computing.
        let gone = Arc::new(AtomicBool::new(true));
        let (out, computed) = with_request_cancel(gone, || ran(&h.config));
        let error = out.unwrap_err();
        assert!(!computed);
        assert_eq!(error.code, ErrorCode::JobCancelled);
        assert!(error.message.contains("waiting"), "{}", error.message);

        // A request that is not cancelled waits until the slot is free.
        let started = Instant::now();
        let release = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(400));
            drop(held);
        });
        let (out, computed) = ran(&h.config);
        assert!(started.elapsed() >= Duration::from_millis(400));
        release.join().unwrap();
        match out {
            Ok((_, report)) => {
                assert!(computed);
                assert!(
                    report["gpu_wait_ms"].as_f64().unwrap() >= 300.0,
                    "{report:?}"
                );
                assert_eq!(report["gpu_slot"]["waited_for"], "slot");
            }
            Err(error) => refused_without_device(&error),
        }

        // Without slots there is no admission and nothing to report.
        h.config.gpu_slots = 0;
        let held = ba_supervisor::gpu_slot::try_acquire(&prefix, 1).unwrap();
        assert!(held.is_some());
        match ran(&h.config) {
            (Ok((_, report)), _) => assert!(report.is_empty()),
            (Err(error), _) => refused_without_device(&error),
        }
    }
}
