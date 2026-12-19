//! Sparse world-space mesh processing commands: `mesh.remesh`, `mesh.boolean` and
//! `mesh.decimate`.
//!
//! Geometry is read from native Rust RNA in world-space millimetres (Blender units scaled by
//! the scene unit length), processed by `ba-remesh-gpu`, validated, and only then written back
//! to the target mesh. Material slots (including the second boolean operand's slots) and the
//! active UV layer are read and restored through the same RNA layer.

use super::asset::{
    ObjectModeGuard,
    rna::{Arg, R},
    unit_scale_cm,
};
use crate::CommandContext;
use ba_protocol::{CommandError, ErrorCode};
use blender_sys::BlenderEngine;
use glam::{DMat4, DVec3};
use serde_json::{Map, Value, json};

struct Operand {
    mesh: ba_remesh_gpu::Mesh,
    slots: Vec<Option<R>>,
    uv_name: Option<String>,
    inverse: DMat4,
}

fn validation(cmd: &str, message: impl Into<String>) -> CommandError {
    CommandError::new(
        ErrorCode::ValidationError,
        format!("{cmd}: {}", message.into()),
    )
}

fn rna_error(cmd: &str, what: impl Into<String>, error: impl std::fmt::Display) -> CommandError {
    CommandError::new(
        ErrorCode::BlenderError,
        format!("{cmd}: {}: {error}", what.into()),
    )
}

fn state_error(cmd: &str, message: impl Into<String>) -> CommandError {
    CommandError::new(
        ErrorCode::InvalidState,
        format!("{cmd}: {}", message.into()),
    )
}

fn internal_error(cmd: &str, message: impl Into<String>) -> CommandError {
    CommandError::new(
        ErrorCode::InternalError,
        format!("{cmd}: {}", message.into()),
    )
}

fn params_map<'a>(params: &'a Value, cmd: &str) -> Result<&'a Map<String, Value>, CommandError> {
    params
        .as_object()
        .ok_or_else(|| validation(cmd, "parameters must be an object"))
}

fn required_object_name(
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

fn optional_bool(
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

fn optional_number(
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

fn positive_mm(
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

fn nonnegative_mm(
    map: &Map<String, Value>,
    key: &str,
    default: f64,
    cmd: &str,
) -> Result<f64, CommandError> {
    let value = optional_number(map, key, Some(default), cmd)?.unwrap();
    if value < 0.0 {
        return Err(validation(cmd, format!("'{key}' must be at least 0 mm")));
    }
    Ok(value)
}

fn find_object(name: &str, cmd: &str) -> Result<R, CommandError> {
    R::data()
        .map_err(|error| rna_error(cmd, "bpy.data", error))?
        .ptr("objects")
        .map_err(|error| rna_error(cmd, "bpy.data.objects", error))?
        .named(name)
        .map_err(|error| rna_error(cmd, "bpy.data.objects", error))?
        .ok_or_else(|| {
            CommandError::new(ErrorCode::NotFound, format!("Object '{name}' not found"))
                .with_hint("Run scene.inspect to list object names.")
        })
}

fn mesh_datablock(ob: R, name: &str, cmd: &str) -> Result<R, CommandError> {
    let object_type = ob
        .string("type")
        .map_err(|error| rna_error(cmd, "object.type", error))?;
    if object_type != "MESH" {
        return Err(state_error(
            cmd,
            format!("Object '{name}' is a {object_type} object, not a mesh"),
        )
        .with_hint("Use a mesh object, or build geometry from script.run.")
        .with_details(json!({"object": name, "type": object_type})));
    }
    ob.ptr("data")
        .map_err(|error| rna_error(cmd, format!("{name}.data"), error))
}

fn editable_target(ob: R, name: &str, cmd: &str) -> Result<R, CommandError> {
    let mesh = mesh_datablock(ob, name, cmd)?;
    if mesh
        .int("users")
        .map_err(|e| rna_error(cmd, "mesh.users", e))?
        > 1
    {
        return Err(state_error(
            cmd,
            "make the target mesh single-user before replacing geometry",
        ));
    }
    let mode = ob
        .string("mode")
        .map_err(|error| rna_error(cmd, format!("{name}.mode"), error))?;
    if mode != "OBJECT" {
        return Err(state_error(
            cmd,
            format!("Object '{name}' must be in Object mode (currently {mode})"),
        ));
    }
    if mesh
        .boolean("is_editmode")
        .map_err(|error| rna_error(cmd, format!("{name}.data.is_editmode"), error))?
    {
        return Err(state_error(
            cmd,
            format!("Mesh '{name}' is still being edited in another view layer"),
        ));
    }
    if mesh
        .opt("shape_keys")
        .map_err(|error| rna_error(cmd, format!("{name}.data.shape_keys"), error))?
        .is_some()
    {
        return Err(state_error(
            cmd,
            format!("Mesh '{name}' has shape keys that would be overwritten"),
        )
        .with_hint("Apply or remove shape keys before replacing the mesh topology."));
    }
    for (id, label) in [(ob, name), (mesh, "mesh data")] {
        if id
            .opt("library")
            .map_err(|error| rna_error(cmd, format!("{label}.library"), error))?
            .is_some()
            || id
                .opt("override_library")
                .map_err(|error| rna_error(cmd, format!("{label}.override_library"), error))?
                .is_some()
            || !id
                .boolean("is_editable")
                .map_err(|error| rna_error(cmd, format!("{label}.is_editable"), error))?
        {
            return Err(state_error(
                cmd,
                format!("'{name}' uses linked, overridden or read-only data"),
            )
            .with_hint("Make both the object and its mesh local and editable first."));
        }
    }
    Ok(mesh)
}

fn readable_operand(ob: R, name: &str, cmd: &str) -> Result<R, CommandError> {
    let mesh = mesh_datablock(ob, name, cmd)?;
    if mesh
        .boolean("is_editmode")
        .map_err(|error| rna_error(cmd, format!("{name}.data.is_editmode"), error))?
    {
        return Err(state_error(
            cmd,
            format!("Mesh '{name}' is still being edited in another view layer"),
        ));
    }
    Ok(mesh)
}

fn read_slots(ob: R, mesh: R, cmd: &str) -> Result<Vec<Option<R>>, CommandError> {
    let len = |id: R, key: &str| {
        id.ptr(key)
            .and_then(|c| c.len())
            .map_err(|e| rna_error(cmd, key, e))
    };
    let n = len(mesh, "materials")?.max(len(ob, "material_slots")?);
    (0..n)
        .map(|i| {
            super::asset::resolve_material_slot(ob, mesh, i)
                .map_err(|e| rna_error(cmd, "material slot", e))
        })
        .collect()
}

fn read_operand(
    ob: R,
    mesh: R,
    name: &str,
    mm_per_bu: f64,
    allow_empty: bool,
    cmd: &str,
) -> Result<Operand, CommandError> {
    let world = ob
        .matrix("matrix_world")
        .map_err(|error| rna_error(cmd, format!("{name}.matrix_world"), error))?
        .as_dmat4();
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
    let coords = mesh
        .ptr("vertices")
        .and_then(|vertices| vertices.floats("co", 3))
        .map_err(|error| rna_error(cmd, format!("{name}.vertices"), error))?;
    if coords.len() % 3 != 0 {
        return Err(internal_error(
            cmd,
            "vertex coordinate array is not a multiple of 3",
        ));
    }
    let vertex_count = coords.len() / 3;
    let mut positions = Vec::with_capacity(vertex_count);
    for chunk in coords.as_chunks::<3>().0 {
        let world_point = world.transform_point3(DVec3::from([
            f64::from(chunk[0]),
            f64::from(chunk[1]),
            f64::from(chunk[2]),
        ])) * mm_per_bu;
        let position = world_point.as_vec3().to_array();
        if !position.iter().all(|value| value.is_finite()) {
            return Err(validation(
                cmd,
                format!("Object '{name}' has non-finite world-space coordinates"),
            ));
        }
        positions.push(position);
    }

    mesh.invoke("calc_loop_triangles")
        .map_err(|error| rna_error(cmd, format!("{name}.calc_loop_triangles"), error))?;
    let triangles_collection = mesh
        .ptr("loop_triangles")
        .map_err(|error| rna_error(cmd, format!("{name}.loop_triangles"), error))?;
    let tri_vertices = triangles_collection
        .ints("vertices", 3)
        .map_err(|error| rna_error(cmd, format!("{name}.loop_triangles.vertices"), error))?;
    let tri_loops = triangles_collection
        .ints("loops", 3)
        .map_err(|error| rna_error(cmd, format!("{name}.loop_triangles.loops"), error))?;
    let tri_materials = triangles_collection
        .ints("material_index", 1)
        .map_err(|error| rna_error(cmd, format!("{name}.loop_triangles.material_index"), error))?;
    let triangle_count = tri_vertices.len() / 3;
    if tri_vertices.len() % 3 != 0
        || tri_loops.len() != triangle_count * 3
        || tri_materials.len() != triangle_count
    {
        return Err(internal_error(
            cmd,
            format!("Object '{name}' has inconsistent triangulation arrays"),
        ));
    }

    let slots = read_slots(ob, mesh, cmd)?;
    let mut triangles = Vec::with_capacity(triangle_count);
    let mut materials = Vec::with_capacity(triangle_count);
    for (index, chunk) in tri_vertices.as_chunks::<3>().0.iter().enumerate() {
        let mut triangle = [0u32; 3];
        for (corner, &vertex) in chunk.iter().enumerate() {
            if vertex < 0 || vertex as usize >= vertex_count {
                return Err(internal_error(
                    cmd,
                    format!("Object '{name}' has an out-of-range triangle vertex {vertex}"),
                ));
            }
            triangle[corner] = vertex as u32;
        }
        triangles.push(triangle);
        let material = tri_materials[index].max(0) as usize;
        materials.push(material.min(slots.len().saturating_sub(1)) as u32);
    }

    if triangles.is_empty() && !allow_empty {
        return Err(validation(cmd, format!("Object '{name}' has no faces")));
    }

    let uv_layers = mesh
        .ptr("uv_layers")
        .map_err(|error| rna_error(cmd, format!("{name}.uv_layers"), error))?;
    let uv_layer = match uv_layers
        .opt("active")
        .map_err(|error| rna_error(cmd, format!("{name}.uv_layers.active"), error))?
    {
        Some(layer) => Some(layer),
        None if uv_layers
            .len()
            .map_err(|error| rna_error(cmd, format!("{name}.uv_layers"), error))?
            > 0 =>
        {
            Some(
                uv_layers
                    .at(0)
                    .map_err(|error| rna_error(cmd, format!("{name}.uv_layers"), error))?,
            )
        }
        None => None,
    };
    let mut uv_name = None;
    let mut uvs = Vec::new();
    if let Some(layer) = uv_layer {
        let name_value = layer
            .string("name")
            .map_err(|error| rna_error(cmd, format!("{name}.uv_layers.name"), error))?;
        let uv_values = layer
            .ptr("uv")
            .and_then(|uv| uv.floats("vector", 2))
            .map_err(|error| rna_error(cmd, format!("{name}.uv_layers.uv"), error))?;
        if uv_values.len() % 2 != 0 {
            return Err(internal_error(cmd, "UV array is not a multiple of 2"));
        }
        let uv_count = uv_values.len() / 2;
        if !triangles.is_empty() {
            uvs.reserve(triangle_count);
            for chunk in tri_loops.as_chunks::<3>().0 {
                let mut corners = [[0.0f32; 2]; 3];
                for (corner, &loop_index) in chunk.iter().enumerate() {
                    if loop_index < 0 || loop_index as usize >= uv_count {
                        return Err(internal_error(
                            cmd,
                            format!(
                                "Object '{name}' has an out-of-range UV loop index {loop_index}"
                            ),
                        ));
                    }
                    let offset = loop_index as usize * 2;
                    corners[corner] = [uv_values[offset], uv_values[offset + 1]];
                }
                uvs.push(corners);
            }
        }
        uv_name = Some(name_value);
    }

    // Mirror both positions and corner order: GPU output is wound in world
    // space and Blender expects outward faces in the local mesh.
    if inverse.determinant() < 0. {
        for tri in &mut triangles {
            tri.swap(1, 2);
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
        slots,
        uv_name,
        inverse,
    })
}

fn slot_identity(slot: Option<R>, cmd: &str) -> Result<Option<i64>, CommandError> {
    slot.map(|material| {
        material
            .int("session_uid")
            .map(i64::from)
            .map_err(|error| rna_error(cmd, "material.session_uid", error))
    })
    .transpose()
}

type SlotMapping = (Vec<Option<R>>, Vec<usize>, Vec<usize>);

/// Combine the two operands' material slots. Slots already on the target keep their indices;
/// new slots from the second operand are appended (or matched to an existing slot with the same
/// material). The returned vectors map each operand's material indices into the combined list.
fn combine_slots(a: &[Option<R>], b: &[Option<R>], cmd: &str) -> Result<SlotMapping, CommandError> {
    let mut combined = a.to_vec();
    let map_a = if a.is_empty() {
        vec![0]
    } else {
        (0..a.len()).collect()
    };
    let map_b;
    if b.is_empty() {
        if combined.is_empty() {
            map_b = vec![0];
        } else {
            let index = if let Some(index) = combined.iter().position(Option::is_none) {
                index
            } else {
                combined.push(None);
                combined.len() - 1
            };
            map_b = vec![index];
        }
    } else {
        if a.is_empty() {
            combined.push(None);
        }
        let mut identities = Vec::with_capacity(combined.len());
        for slot in &combined {
            identities.push(slot_identity(*slot, cmd)?);
        }
        let mut mapped = Vec::with_capacity(b.len());
        for slot in b {
            let identity = slot_identity(*slot, cmd)?;
            let index = if let Some(index) = identities.iter().position(|other| *other == identity)
            {
                index
            } else {
                combined.push(*slot);
                identities.push(identity);
                combined.len() - 1
            };
            mapped.push(index);
        }
        map_b = mapped;
    }
    let appended = combined[a.len()..].to_vec();
    Ok((appended, map_a, map_b))
}

fn remap_materials(
    mesh: &mut ba_remesh_gpu::Mesh,
    map: &[usize],
    cmd: &str,
) -> Result<(), CommandError> {
    if mesh.triangles.is_empty() {
        return Ok(());
    }
    if mesh.materials.is_empty() {
        let mapped = map.first().copied().unwrap_or(0);
        let material = u32::try_from(mapped)
            .map_err(|_| internal_error(cmd, "material slot index overflow"))?;
        mesh.materials = vec![material; mesh.triangles.len()];
        return Ok(());
    }
    for material in &mut mesh.materials {
        let mapped = map.get(*material as usize).copied().ok_or_else(|| {
            internal_error(cmd, format!("material index {} out of range", *material))
        })?;
        *material = u32::try_from(mapped)
            .map_err(|_| internal_error(cmd, "material slot index overflow"))?;
    }
    Ok(())
}

fn validate_result(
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
    if !result.materials.is_empty() {
        if slot_count == 0 {
            if let Some(&material) = result.materials.iter().find(|&&material| material != 0) {
                return Err(internal_error(
                    cmd,
                    format!(
                        "result references material {material} but the mesh has no material slots"
                    ),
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
    }
    Ok(())
}

fn commit_result(
    engine: &BlenderEngine,
    name: &str,
    result: &ba_remesh_gpu::Mesh,
    inverse: DMat4,
    append_slots: &[Option<R>],
    uv_name: &str,
    cmd: &str,
) -> Result<(usize, usize), CommandError> {
    let empty = result.triangles.is_empty();
    let order = if inverse.determinant() < 0. {
        [0, 2, 1]
    } else {
        [0, 1, 2]
    };
    let mut positions = Vec::with_capacity(result.positions.len() * 3);
    if !empty {
        for &position in &result.positions {
            let local = inverse.transform_point3(DVec3::from([
                f64::from(position[0]),
                f64::from(position[1]),
                f64::from(position[2]),
            ]));
            let local = [local.x as f32, local.y as f32, local.z as f32];
            if !local.iter().all(|value| value.is_finite()) {
                return Err(validation(
                    cmd,
                    "result coordinates cannot be represented in the object's local space",
                ));
            }
            positions.extend(local);
        }
    }
    let face_vertices: Vec<i32> = if empty {
        Vec::new()
    } else {
        result
            .triangles
            .iter()
            .flat_map(|triangle| order.map(|index| triangle[index] as i32))
            .collect()
    };
    let face_sizes: Vec<i32> = vec![3; result.triangles.len()];

    engine
        .mesh_upload(name, &positions, &face_vertices, &face_sizes, true)
        .map_err(|error| {
            CommandError::new(
                ErrorCode::BlenderError,
                format!("{cmd}: replacing mesh '{name}': {}", error.message),
            )
        })?;

    let mesh = R::data()
        .map_err(|error| rna_error(cmd, "bpy.data", error))?
        .ptr("objects")
        .map_err(|error| rna_error(cmd, "bpy.data.objects", error))?
        .named(name)
        .map_err(|error| rna_error(cmd, "bpy.data.objects", error))?
        .ok_or_else(|| internal_error(cmd, format!("Object '{name}' vanished after mesh upload")))?
        .ptr("data")
        .map_err(|error| rna_error(cmd, format!("{name}.data"), error))?;

    if !append_slots.is_empty() {
        let materials = mesh
            .ptr("materials")
            .map_err(|error| rna_error(cmd, "mesh.materials", error))?;
        for slot in append_slots {
            let argument = match slot {
                Some(material) => Arg::Ptr(*material),
                None => Arg::Null,
            };
            materials
                .exec("append", &[argument])
                .map_err(|error| rna_error(cmd, "mesh.materials.append", error))?;
        }
    }

    if !empty && !result.materials.is_empty() {
        let mut indices = Vec::with_capacity(result.materials.len());
        for &material in &result.materials {
            indices.push(
                i32::try_from(material)
                    .map_err(|_| internal_error(cmd, "material index does not fit in i32"))?,
            );
        }
        mesh.ptr("polygons")
            .map_err(|error| rna_error(cmd, "mesh.polygons", error))?
            .put_ints("material_index", &mut indices)
            .map_err(|error| rna_error(cmd, "mesh.polygons.material_index", error))?;
    }

    if !empty && !result.uvs.is_empty() {
        let layers = mesh
            .ptr("uv_layers")
            .map_err(|error| rna_error(cmd, "mesh.uv_layers", error))?;
        let layer = match layers
            .named(uv_name)
            .map_err(|error| rna_error(cmd, "mesh.uv_layers", error))?
        {
            Some(layer) => layer,
            None => layers
                .make("new", &[Arg::Str(uv_name), Arg::Bool(false)])
                .map_err(|error| rna_error(cmd, "mesh.uv_layers.new", error))?,
        };
        let mut values = Vec::with_capacity(result.uvs.len() * 6);
        for triangle in &result.uvs {
            for i in order {
                let uv = triangle[i];
                values.push(uv[0]);
                values.push(uv[1]);
            }
        }
        layer
            .ptr("uv")
            .map_err(|error| rna_error(cmd, "mesh.uv_layers.uv", error))?
            .put("vector", &mut values)
            .map_err(|error| rna_error(cmd, "mesh.uv_layers.uv", error))?;
        let _ = layer.set_bool("active_render", true);
        let _ = layers.set_ptr("active", Some(layer));
    }

    Ok((positions.len() / 3, result.triangles.len()))
}

fn scene_mm_per_bu(cmd: &str) -> Result<f64, CommandError> {
    let scene = R::context()
        .map_err(|error| rna_error(cmd, "bpy.context.scene", error))?
        .ptr("scene")
        .map_err(|error| rna_error(cmd, "bpy.context.scene", error))?;
    let mm_per_bu = unit_scale_cm(scene) * 10.0;
    if !mm_per_bu.is_finite() || mm_per_bu <= 0.0 {
        return Err(state_error(cmd, "Scene unit scale is invalid"));
    }
    Ok(mm_per_bu)
}

fn response(name: &str, vertices: usize, triangles: usize) -> Value {
    json!({"object": name, "vertices": vertices, "triangles": triangles})
}

pub fn handle_remesh(ctx: &mut CommandContext<'_>, params: &Value) -> Result<Value, CommandError> {
    const CMD: &str = "mesh.remesh";
    let map = params_map(params, CMD)?;
    let name = required_object_name(map, "object", CMD)?;
    let voxel_size_mm = positive_mm(map, "voxel_size_mm", None, CMD)?;
    let mode = match map.get("mode") {
        None | Some(Value::Null) => ba_remesh_gpu::Mode::DualContour,
        Some(Value::String(mode)) => match mode.as_str() {
            "dual_contour" => ba_remesh_gpu::Mode::DualContour,
            "surface_nets" => ba_remesh_gpu::Mode::SurfaceNets,
            other => {
                return Err(validation(CMD, format!("unknown mode '{other}'"))
                    .with_hint("Use dual_contour or surface_nets."));
            }
        },
        Some(other) => {
            return Err(validation(
                CMD,
                format!("'mode' must be a string, got {other}"),
            ));
        }
    };
    let adaptivity = optional_number(map, "adaptivity", Some(0.0), CMD)?.unwrap();
    if !(0.0..1.0).contains(&adaptivity) {
        return Err(validation(CMD, "'adaptivity' must be in [0, 1)"));
    }
    let preserve_sharp = optional_bool(map, "preserve_sharp", true, CMD)?;
    let transfer_attributes = optional_bool(map, "transfer_attributes", true, CMD)?;

    let mut mode_guard = ObjectModeGuard::enter(ctx.engine, Some(&name)).map_err(|error| {
        state_error(
            CMD,
            format!("cannot switch '{name}' to Object mode: {error}"),
        )
    })?;
    let mm_per_bu = scene_mm_per_bu(CMD)?;
    let object = find_object(&name, CMD)?;
    let mesh = editable_target(object, &name, CMD)?;
    let input = read_operand(object, mesh, &name, mm_per_bu, false, CMD)?;
    input.mesh.validate().map_err(|error| {
        validation(
            CMD,
            format!("input mesh '{name}' failed validation: {error}"),
        )
    })?;

    let settings = ba_remesh_gpu::Settings {
        voxel_size: voxel_size_mm as f32,
        mode,
        smooth_radius: 0.0,
        transfer_attributes,
        ..Default::default()
    };
    let slot = super::gpu::solver_slot(ctx.config)?;
    let gpu = ba_fluid_gpu::gpu_context::GpuContext::acquire().map_err(|error| {
        state_error(CMD, format!("GPU remesh unavailable: {error}"))
            .with_hint("Ensure a wgpu adapter is available (Metal/Vulkan/DX12).")
    })?;
    let result = ba_remesh_gpu::remesh_adaptive(
        &gpu.device,
        &gpu.queue,
        &input.mesh,
        settings,
        adaptivity,
        preserve_sharp,
    )
    .map_err(|error| state_error(CMD, format!("GPU remesh failed: {error}")))?;
    drop(gpu);
    drop(slot);

    if result.triangles.is_empty() {
        return Err(state_error(
            CMD,
            format!("GPU remesh produced an empty mesh for '{name}'"),
        ));
    }
    validate_result(&result, input.slots.len(), CMD)?;
    let uv_name = input.uv_name.unwrap_or_else(|| "UVMap".to_string());
    let (vertices, triangles) = commit_result(
        ctx.engine,
        &name,
        &result,
        input.inverse,
        &[],
        &uv_name,
        CMD,
    )?;
    mode_guard
        .restore()
        .map_err(|error| state_error(CMD, error))?;
    crate::eval::mark(ctx.state, crate::eval::Pending::Tagged);
    Ok(response(&name, vertices, triangles))
}

pub fn handle_boolean(ctx: &mut CommandContext<'_>, params: &Value) -> Result<Value, CommandError> {
    if params.get("base").is_some() {
        return super::spatial::boolean::handle(ctx, params);
    }
    const CMD: &str = "mesh.boolean";
    let map = params_map(params, CMD)?;
    let a_name = required_object_name(map, "a", CMD)?;
    let b_name = required_object_name(map, "b", CMD)?;
    let op = match map.get("op") {
        Some(Value::String(op)) => match op.as_str() {
            "union" => ba_remesh_gpu::Op::Union,
            "difference" => ba_remesh_gpu::Op::Difference,
            "intersect" => ba_remesh_gpu::Op::Intersect,
            "smooth_union" => ba_remesh_gpu::Op::SmoothUnion,
            "smooth_difference" => ba_remesh_gpu::Op::SmoothDifference,
            other => {
                return Err(
                    validation(CMD, format!("unknown boolean op '{other}'")).with_hint(
                        "Use union, difference, intersect, smooth_union or smooth_difference.",
                    ),
                );
            }
        },
        Some(other) => {
            return Err(validation(
                CMD,
                format!("'op' must be a string, got {other}"),
            ));
        }
        None => return Err(validation(CMD, "'op' is required")),
    };
    let voxel_size_mm = positive_mm(map, "voxel_size_mm", Some(1.0), CMD)?;
    let smooth_radius_mm = nonnegative_mm(map, "smooth_radius_mm", 2.0, CMD)?;

    let mut mode_guard = ObjectModeGuard::enter(ctx.engine, Some(&a_name)).map_err(|error| {
        state_error(
            CMD,
            format!("cannot switch '{a_name}' to Object mode: {error}"),
        )
    })?;
    let mm_per_bu = scene_mm_per_bu(CMD)?;
    let a_ob = find_object(&a_name, CMD)?;
    let a_mesh = editable_target(a_ob, &a_name, CMD)?;
    let b_ob = find_object(&b_name, CMD)?;
    let b_mesh = readable_operand(b_ob, &b_name, CMD)?;
    let mut a = read_operand(a_ob, a_mesh, &a_name, mm_per_bu, true, CMD)?;
    let mut b = read_operand(b_ob, b_mesh, &b_name, mm_per_bu, true, CMD)?;

    let a_empty = a.mesh.triangles.is_empty();
    let b_empty = b.mesh.triangles.is_empty();
    if b_empty && op != ba_remesh_gpu::Op::Intersect {
        mode_guard.restore().map_err(|e| state_error(CMD, e))?;
        return Ok(response(
            &a_name,
            a.mesh.positions.len(),
            a.mesh.triangles.len(),
        ));
    }
    let uv_name = a
        .uv_name
        .clone()
        .or_else(|| b.uv_name.clone())
        .unwrap_or_else(|| "UVMap".to_string());

    let mut append_slots: Vec<Option<R>> = Vec::new();
    let result = match op {
        _ if a_empty || b_empty => match op {
            ba_remesh_gpu::Op::Union | ba_remesh_gpu::Op::SmoothUnion if a_empty && b_empty => {
                ba_remesh_gpu::Mesh::default()
            }
            ba_remesh_gpu::Op::Union | ba_remesh_gpu::Op::SmoothUnion if a_empty => {
                let (appended, _, map_b) = if a.slots.is_empty() {
                    (
                        b.slots.clone(),
                        Vec::new(),
                        (0..b.slots.len().max(1)).collect(),
                    )
                } else {
                    combine_slots(&a.slots, &b.slots, CMD)?
                };
                remap_materials(&mut b.mesh, &map_b, CMD)?;
                append_slots = appended;
                b.mesh
            }
            ba_remesh_gpu::Op::Difference | ba_remesh_gpu::Op::SmoothDifference if b_empty => {
                a.mesh
            }
            ba_remesh_gpu::Op::Union | ba_remesh_gpu::Op::SmoothUnion => a.mesh,
            _ => ba_remesh_gpu::Mesh::default(),
        },
        _ => {
            let (appended, map_a, map_b) = combine_slots(&a.slots, &b.slots, CMD)?;
            remap_materials(&mut a.mesh, &map_a, CMD)?;
            remap_materials(&mut b.mesh, &map_b, CMD)?;
            a.mesh.validate().map_err(|error| {
                validation(
                    CMD,
                    format!("input mesh '{a_name}' failed validation: {error}"),
                )
            })?;
            b.mesh.validate().map_err(|error| {
                validation(
                    CMD,
                    format!("input mesh '{b_name}' failed validation: {error}"),
                )
            })?;
            append_slots = appended;
            let settings = ba_remesh_gpu::Settings {
                voxel_size: voxel_size_mm as f32,
                mode: ba_remesh_gpu::Mode::DualContour,
                smooth_radius: smooth_radius_mm as f32,
                transfer_attributes: true,
                ..Default::default()
            };
            let slot = super::gpu::solver_slot(ctx.config)?;
            let gpu = ba_fluid_gpu::gpu_context::GpuContext::acquire().map_err(|error| {
                state_error(CMD, format!("GPU boolean unavailable: {error}"))
                    .with_hint("Ensure a wgpu adapter is available (Metal/Vulkan/DX12).")
            })?;
            let result =
                ba_remesh_gpu::boolean(&gpu.device, &gpu.queue, &a.mesh, &b.mesh, op, settings)
                    .map_err(|error| state_error(CMD, format!("GPU boolean failed: {error}")))?;
            drop(gpu);
            drop(slot);
            result
        }
    };

    let slot_count = a.slots.len() + append_slots.len();
    validate_result(&result, slot_count, CMD)?;
    let (vertices, triangles) = commit_result(
        ctx.engine,
        &a_name,
        &result,
        a.inverse,
        &append_slots,
        &uv_name,
        CMD,
    )?;
    mode_guard
        .restore()
        .map_err(|error| state_error(CMD, error))?;
    crate::eval::mark(ctx.state, crate::eval::Pending::Tagged);
    Ok(response(&a_name, vertices, triangles))
}

pub fn handle_decimate(
    ctx: &mut CommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    const CMD: &str = "mesh.decimate";
    let map = params_map(params, CMD)?;
    let name = required_object_name(map, "object", CMD)?;
    let ratio = optional_number(map, "ratio", None, CMD)?;
    let target_tris = match map.get("target_tris") {
        None | Some(Value::Null) => None,
        Some(Value::Number(number)) => {
            let value = number
                .as_u64()
                .or_else(|| number.as_i64().and_then(|value| u64::try_from(value).ok()))
                .ok_or_else(|| validation(CMD, "'target_tris' must be a positive integer"))?;
            if value == 0 {
                return Err(validation(CMD, "'target_tris' must be at least 1"));
            }
            Some(value)
        }
        Some(other) => {
            return Err(validation(
                CMD,
                format!("'target_tris' must be a positive integer, got {other}"),
            ));
        }
    };
    match (ratio, target_tris) {
        (Some(_), Some(_)) => {
            return Err(validation(
                CMD,
                "Provide either ratio or target_tris, not both",
            ));
        }
        (None, None) => {
            return Err(validation(CMD, "Provide either ratio or target_tris"));
        }
        (Some(ratio), None) => {
            if !ratio.is_finite() || ratio <= 0.0 || ratio > 1.0 {
                return Err(validation(CMD, "'ratio' must be in (0, 1]"));
            }
        }
        (None, Some(_)) => {}
    }
    let preserve_uv_seams = optional_bool(map, "preserve_uv_seams", true, CMD)?;
    let preserve_boundaries = optional_bool(map, "preserve_boundaries", true, CMD)?;

    let mut mode_guard = ObjectModeGuard::enter(ctx.engine, Some(&name)).map_err(|error| {
        state_error(
            CMD,
            format!("cannot switch '{name}' to Object mode: {error}"),
        )
    })?;
    let mm_per_bu = scene_mm_per_bu(CMD)?;
    let object = find_object(&name, CMD)?;
    let mesh = editable_target(object, &name, CMD)?;
    let input = read_operand(object, mesh, &name, mm_per_bu, false, CMD)?;
    input.mesh.validate().map_err(|error| {
        validation(
            CMD,
            format!("input mesh '{name}' failed validation: {error}"),
        )
    })?;
    let input_tris = input.mesh.triangles.len();
    let target = match (ratio, target_tris) {
        (Some(ratio), None) => {
            let requested = ((input_tris as f64 * ratio).round() as usize).max(1);
            // A fixed boundary implies interior collapses only. Nearest legal
            // parity for ratios; explicit requests below remain exact.
            if preserve_boundaries || ba_remesh_gpu::check_closed(&input.mesh).is_ok() {
                let remove = input_tris.saturating_sub(requested);
                input_tris.saturating_sub(remove & !1)
            } else {
                requested
            }
        }
        (None, Some(target)) => {
            usize::try_from(target).map_err(|_| validation(CMD, "'target_tris' is too large"))?
        }
        _ => unreachable!(),
    };
    let simplify = if ratio.is_some() {
        ba_remesh_gpu::decimate_best_effort
    } else {
        ba_remesh_gpu::decimate
    };
    let result = simplify(
        &input.mesh,
        ba_remesh_gpu::Decimate {
            target_tris: target,
            preserve_uv_seams,
            preserve_boundaries,
            preserve_sharp: optional_bool(map, "preserve_sharp", true, CMD)?,
        },
    )
    .map_err(|error| state_error(CMD, format!("mesh decimation failed: {error}")))?;
    if result.triangles.is_empty() {
        return Err(state_error(
            CMD,
            format!("decimation produced an empty mesh for '{name}'"),
        ));
    }
    if result.triangles.len() == input_tris {
        mode_guard.restore().map_err(|e| state_error(CMD, e))?;
        return Ok(response(&name, input.mesh.positions.len(), input_tris));
    }
    validate_result(&result, input.slots.len(), CMD)?;
    let uv_name = input.uv_name.unwrap_or_else(|| "UVMap".to_string());
    let (vertices, triangles) = commit_result(
        ctx.engine,
        &name,
        &result,
        input.inverse,
        &[],
        &uv_name,
        CMD,
    )?;
    mode_guard
        .restore()
        .map_err(|error| state_error(CMD, error))?;
    crate::eval::mark(ctx.state, crate::eval::Pending::Tagged);
    Ok(response(&name, vertices, triangles))
}

pub fn register(reg: &mut crate::HandlerRegistry) {
    reg.register("mesh.remesh", handle_remesh);
    reg.register("mesh.boolean", handle_boolean);
    reg.register("mesh.decimate", handle_decimate);
}
