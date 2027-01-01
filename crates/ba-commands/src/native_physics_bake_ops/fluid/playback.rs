//! Playback of a fluid sequence as ordinary mesh objects. Keyed objects are local meshes:
//! variable topology, empty intervals and visibility survive a .blend round trip and need
//! no frame callback.

use super::super::{NativeContext, scene};
use super::Playback;
use super::material::{self, Materials};
use super::{
    DEFAULT_OUTPUT_OBJECT, RAIN_MANIFEST, count, fluid_error, get, option, output_name, round_ms,
    validation,
};
use ba_core::dom::{
    Handle, Kind, MeshAttributeDomain, MeshAttributeType, MeshAttributeValues, NativeEngine,
    ShimError,
};
use ba_fluid_gpu::FluidError;
use glam::Vec3;
use ba_fluid_gpu::gpu_context::GpuContext;
use ba_core::dom::mesh::MeshGeometry;
use ba_fluid_gpu::mesher::{
    BALLISTIC_SPHERE_PROTO_MESH, BALLISTIC_SPHERE_PROTO_PROP, BallisticSphere, FluidMesh,
    smooth_ballistic_sphere_template,
};
#[cfg(test)]
use ba_fluid_gpu::precipitation::Streak;
use ba_fluid_gpu::precipitation::{DropletMesher, RainConfig, RainFrame, RainSequence, streak_surface};
use ba_fluid_gpu::sequence::{Layer, LiquidParts, PointFields, Sequence, Surface};
use ba_core::engine_abi::{CommandError, ErrorCode};
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

/// Custom property on a keyed collection and its objects: the take's output name.
const OWNER: &str = "baku_fluid_sequence";
/// Custom property marking a ballistic droplet `POINTCLOUD` object's owner.
pub(crate) const BALLISTIC_OWNER: &str = "baku_fluid_ballistic_owner";
/// The object properties a keyed sample is shown and hidden with.
const VISIBILITY: [&str; 2] = ["hide_render", "hide_viewport"];

fn error(message: String) -> CommandError {
    CommandError::new(
        ErrorCode::InvalidState,
        format!("Fluid playback: {message}"),
    )
}

fn text(error: ShimError) -> String {
    error.to_string()
}

/// Point attributes published by fluid playback, which may be replaced when a seek
/// changes the mesh topology.
fn is_fluid_attribute(name: &str) -> bool {
    name.starts_with("mix_")
        || matches!(
            name,
            "velocity"
                | "custom_normal"
                | "material_index"
                | "height"
                | "thickness"
                | "wet_mask"
                | "foam"
                | "receiver"
                | "capillary"
                | "bed"
                | "radius"
                | "age"
                | "lifetime"
                | "kind"
                | "slot"
                | "film_radius"
                | "fog_radius"
                | "wall_limit"
                | "foam_density"
                | "foam_edge"
                | "foam_age"
                | "edge_foam"
                | "flow_a"
                | "flow_b"
                | "flow_mix"
                | "ripple"
                | "drop_axes"
                | "rain_weight"
                | "rain_kind"
                | "rain_clear"
                | "rain_wet"
                | "rain_path_m"
                | "rain_rim"
        )
}

/// Replace the geometry of `name` with a fresh mesh when its old point attributes cannot
/// change size in place. The object keeps its transform, visibility animation, modifiers
/// and material slots; the old mesh is removed once nothing else uses it.
fn swap_mesh(
    engine: &mut NativeEngine,
    name: &str,
    object: Handle,
    mesh: &ba_fluid_gpu::mesher::FluidMesh,
) -> Result<(), CommandError> {
    let old_mesh = engine
        .ptr(object, "data")
        .map_err(|e| error(text(e)))?
        .ok_or_else(|| error(format!("'{name}' has no mesh datablock")))?;
    let old_mesh_name = engine
        .value(old_mesh)
        .map_err(|e| error(text(e)))?
        .id_name()
        .to_owned();
    let slots = engine.material_slots(object).map_err(|e| error(text(e)))?;
    let mut serial = 0u32;
    let temp_name = loop {
        let candidate = format!("__baku_fluid_mesh_{serial}");
        if engine.find(Kind::Object, &candidate).is_err()
            && engine.find(Kind::Mesh, &candidate).is_err()
        {
            break candidate;
        }
        serial += 1;
    };
    engine
        .mesh_upload(
            &temp_name,
            mesh.positions.as_flattened(),
            bytemuck::cast_slice(&mesh.indices),
            &vec![3; mesh.triangle_count()],
            true,
        )
        .map_err(|e| error(text(e)))?;
    let temp_object = engine
        .find(Kind::Object, &temp_name)
        .map_err(|e| error(text(e)))?;
    let new_mesh = engine
        .ptr(temp_object, "data")
        .map_err(|e| error(text(e)))?
        .ok_or_else(|| error("fresh fluid mesh has no datablock".into()))?;
    let placeholder = slots.iter().find_map(|slot| *slot);
    for slot in &slots {
        match slot {
            Some(material) => engine
                .append_material(new_mesh, *material)
                .map_err(|e| error(text(e)))?,
            None => {
                if let Some(material) = placeholder {
                    engine
                        .append_material(new_mesh, material)
                        .map_err(|e| error(text(e)))?;
                    let count = engine
                        .material_slots(new_mesh)
                        .map_err(|e| error(text(e)))?
                        .len();
                    engine
                        .set_material_slot(new_mesh, count - 1, None)
                        .map_err(|e| error(text(e)))?;
                }
            }
        }
    }
    engine
        .set_ptr(object, "data", Some(new_mesh))
        .map_err(|e| error(text(e)))?;
    for (index, material) in slots.iter().enumerate() {
        let current = engine
            .material_slots(object)
            .map_err(|e| error(text(e)))?
            .get(index)
            .copied()
            .flatten();
        if current != *material {
            engine
                .set_material_slot(object, index, *material)
                .map_err(|e| error(text(e)))?;
        }
    }
    engine.remove(temp_object).map_err(|e| error(text(e)))?;
    let shared = engine.items(Kind::Object).into_iter().any(|other| {
        engine
            .value(other)
            .is_ok_and(|value| value.ptr("data") == old_mesh.old())
    });
    if !shared && engine.remove(old_mesh).is_ok() && !old_mesh_name.is_empty() {
        let _ = engine.set_str(new_mesh, "name", &old_mesh_name);
    }
    Ok(())
}

#[derive(Clone, Copy, Default)]
struct UploadOptions {
    time: f32,
    mixed: bool,
    foam: bool,
    with_flow: bool,
}

impl UploadOptions {
    fn for_sequence(seq: &Sequence, layer: Layer, frame: u32) -> Self {
        let fps = if seq.fps.is_finite() && seq.fps > 0.0 {
            seq.fps
        } else {
            24.0
        };
        Self {
            time: frame as f32 / fps,
            mixed: layer == Layer::Liquid && seq.mixed,
            foam: layer == Layer::Liquid && seq.foam.is_some(),
            with_flow: layer != Layer::Spray,
        }
    }
}

fn is_mix_channel(name: &str) -> bool {
    matches!(
        name,
        "mix_color_r"
            | "mix_color_g"
            | "mix_color_b"
            | "mix_absorption_r"
            | "mix_absorption_g"
            | "mix_absorption_b"
    )
}

/// Create the mesh object `name`, or replace its geometry, from a cache surface: smooth
/// triangles and its point attributes. The cache reader validated every index. An
/// existing object keeps its mesh datablock and material slots, transform, visibility
/// animation and modifiers; a seek whose attributes would change size or meaning swaps
/// to a fresh mesh so fluid attributes are removed and recreated cleanly.
pub(super) fn upload(
    engine: &mut NativeEngine,
    name: &str,
    surface: &Surface,
) -> Result<(), CommandError> {
    upload_with_options(engine, name, surface, None, UploadOptions::default())
}

fn upload_with_options(
    engine: &mut NativeEngine,
    name: &str,
    surface: &Surface,
    faces: Option<&[i32]>,
    opts: UploadOptions,
) -> Result<(), CommandError> {
    let existing = engine.find(Kind::Object, name).ok();
    let fresh = existing.is_none();
    if let Some(object) = existing
        && scene::object_type(engine, object)? != "MESH"
    {
        return Err(error(format!("'{name}' must be a mesh in Object mode")));
    }
    let mesh = &surface.mesh;
    let vertex_count = mesh.vertex_count();
    let face_count = mesh.triangle_count();
    if vertex_count > i32::MAX as usize || mesh.indices.len() > i32::MAX as usize {
        return Err(error("mesh exceeds Blender index limits".into()));
    }
    let has_scalar = |target: &str| {
        surface
            .scalars
            .iter()
            .any(|(scalar, values)| *scalar == target && values.len() == vertex_count)
    };
    let has_flow = opts.with_flow
        && vertex_count > 0
        && !mesh.indices.is_empty()
        && mesh.normals.len() == vertex_count
        && mesh.velocities.len() == vertex_count;
    let has_explicit_foam = has_scalar("foam") || (opts.foam && has_scalar("foam_density"));
    let conflict = if let Some(object) = existing {
        let expected_point = |attr_name: &str| match attr_name {
            "velocity" => mesh.velocities.len() == vertex_count,
            "custom_normal" => mesh.normals.len() == vertex_count,
            "material_index" => false,
            "flow_a" | "flow_b" | "flow_mix" | "ripple" => has_flow,
            "mix_color" => {
                opts.mixed
                    && ["mix_color_r", "mix_color_g", "mix_color_b"]
                        .into_iter()
                        .all(has_scalar)
            }
            "mix_absorption" => {
                opts.mixed
                    && ["mix_absorption_r", "mix_absorption_g", "mix_absorption_b"]
                        .into_iter()
                        .all(has_scalar)
            }
            "foam" => has_scalar("foam") || (opts.foam && has_scalar("foam_density")) || has_flow,
            "edge_foam" => has_scalar("edge_foam") || (opts.foam && has_scalar("foam_edge")),
            other if is_mix_channel(other) => false,
            other if !opts.mixed && other.starts_with("mix_") => false,
            other if !opts.foam && matches!(other, "foam_density" | "foam_edge" | "foam_age") => {
                false
            }
            other => has_scalar(other),
        };
        let expected_faces = faces.is_some_and(|values| values.len() == face_count);
        engine
            .mesh_attributes(object)
            .map(|attributes| {
                attributes.iter().any(|attribute| {
                    if !is_fluid_attribute(&attribute.name) {
                        return false;
                    }
                    match attribute.domain {
                        "POINT" => {
                            attribute.len != vertex_count || !expected_point(&attribute.name)
                        }
                        "FACE" if attribute.name == "material_index" => {
                            attribute.len != face_count
                                || !expected_faces
                                || faces.is_some_and(|values| values.len() != face_count)
                        }
                        // A fluid attribute on another domain (e.g. CORNER `custom_normal`
                        // from a split-normal pass) must also be swapped cleanly.
                        _ => true,
                    }
                })
            })
            .map_err(|e| error(text(e)))?
    } else {
        false
    };
    if conflict {
        let object = existing.expect("conflict belongs to an existing object");
        swap_mesh(engine, name, object, mesh)?;
    } else {
        engine
            .mesh_upload(
                name,
                mesh.positions.as_flattened(),
                bytemuck::cast_slice(&mesh.indices),
                &vec![3; mesh.triangle_count()],
                true,
            )
            .map_err(|e| {
                let failure = error(text(e));
                if existing.is_some() {
                    failure.with_hint(format!(
                        "Publish into a new object, or remove the extra attributes of '{name}'."
                    ))
                } else {
                    failure
                }
            })?;
    }
    if vertex_count == 0 {
        if fresh {
            set_identity_transform(engine, name)?;
        }
        return Ok(());
    }
    let object = engine
        .find(Kind::Object, name)
        .map_err(|e| error(text(e)))?;
    if fresh {
        set_identity_transform(engine, name)?;
    }
    let set = |engine: &mut NativeEngine,
               attr_name: &str,
               ty: MeshAttributeType,
               values: &[f32]|
     -> Result<(), CommandError> {
        engine
            .mesh_attribute_set(
                object,
                attr_name,
                MeshAttributeDomain::Point,
                ty,
                MeshAttributeValues::Floats(values),
            )
            .map_err(|e| error(text(e)))
    };
    if has_flow {
        let mut bending = vec![0.0_f32; vertex_count];
        for tri in mesh.indices.as_chunks::<3>().0 {
            let ix = tri.map(|i| i as usize);
            if ix.iter().all(|&i| i < vertex_count) {
                for (a, b) in [(ix[0], ix[1]), (ix[1], ix[2]), (ix[2], ix[0])] {
                    let angle =
                        1.0 - Vec3::from(mesh.normals[a]).dot(Vec3::from(mesh.normals[b]));
                    bending[a] = bending[a].max(angle);
                    bending[b] = bending[b].max(angle);
                }
            }
        }
        let period = 0.095_f32;
        let t = (opts.time / period).fract();
        let alpha = 0.5 + 0.5 * (std::f32::consts::TAU * t).cos();
        let mut ripple = Vec::with_capacity(vertex_count);
        let mut legacy_foam = if has_explicit_foam {
            Vec::new()
        } else {
            Vec::with_capacity(vertex_count)
        };
        for (i, &angle) in bending.iter().enumerate() {
            let speed = Vec3::from(mesh.velocities[i]).length();
            let bend = (3.0 * angle).clamp(0.0, 1.0);
            let energy = (speed / (speed + 0.5)).clamp(0.0, 1.0);
            ripple.push((0.035 + energy * (0.7 + 0.45 * bend)).min(1.0));
            if !has_explicit_foam {
                legacy_foam
                    .push((bend * energy * (mesh.normals[i][2] * 1.2 + 0.13)).clamp(0.0, 1.0));
            }
        }
        for (attr_name, phase) in [("flow_a", t), ("flow_b", (t + 0.5).fract())] {
            let dt = (phase - 0.5) * period;
            let coords: Vec<[f32; 3]> = mesh
                .positions
                .iter()
                .zip(&mesh.velocities)
                .map(|(p, v)| (Vec3::from(*p) - dt * Vec3::from(*v)).to_array())
                .collect();
            set(
                engine,
                attr_name,
                MeshAttributeType::FloatVector,
                coords.as_flattened(),
            )?;
        }
        set(
            engine,
            "flow_mix",
            MeshAttributeType::Float,
            &vec![alpha; vertex_count],
        )?;
        set(engine, "ripple", MeshAttributeType::Float, &ripple)?;
        if !has_explicit_foam {
            set(engine, "foam", MeshAttributeType::Float, &legacy_foam)?;
        }
    }
    if mesh.velocities.len() == vertex_count {
        set(
            engine,
            "velocity",
            MeshAttributeType::FloatVector,
            mesh.velocities.as_flattened(),
        )?;
    }
    if mesh.normals.len() == vertex_count {
        set(
            engine,
            "custom_normal",
            MeshAttributeType::FloatVector,
            mesh.normals.as_flattened(),
        )?;
    }
    let mut columns: BTreeMap<&str, &[f32]> = BTreeMap::new();
    for (attr_name, values) in &surface.scalars {
        if values.len() == vertex_count {
            columns.entry(*attr_name).or_insert(values.as_slice());
        }
    }
    for (&key, &values) in &columns {
        if is_mix_channel(key) {
            continue;
        }
        if !opts.mixed && key.starts_with("mix_") {
            continue;
        }
        if !opts.foam && matches!(key, "foam_density" | "foam_edge" | "foam_age") {
            continue;
        }
        set(engine, key, MeshAttributeType::Float, values)?;
    }
    if opts.mixed {
        for (target, channels) in [
            ("mix_color", ["mix_color_r", "mix_color_g", "mix_color_b"]),
            (
                "mix_absorption",
                ["mix_absorption_r", "mix_absorption_g", "mix_absorption_b"],
            ),
        ] {
            let present = channels
                .iter()
                .filter(|&&ch| columns.contains_key(ch))
                .count();
            if present == 0 {
                continue;
            }
            if present != 3 {
                return Err(error(format!("incomplete scalar channels for '{target}'")));
            }
            let red = columns[channels[0]];
            let green = columns[channels[1]];
            let blue = columns[channels[2]];
            let mut rgb = Vec::with_capacity(vertex_count * 3);
            for i in 0..vertex_count {
                rgb.extend_from_slice(&[red[i], green[i], blue[i]]);
            }
            set(engine, target, MeshAttributeType::FloatVector, &rgb)?;
        }
    }
    if opts.foam {
        for (source, alias) in [("foam_density", "foam"), ("foam_edge", "edge_foam")] {
            if !columns.contains_key(alias)
                && let Some(&values) = columns.get(source)
            {
                set(engine, alias, MeshAttributeType::Float, values)?;
            }
        }
    }
    if let Some(values) = faces.filter(|values| values.len() == face_count && face_count > 0) {
        engine
            .mesh_attribute_set(
                object,
                "material_index",
                MeshAttributeDomain::Face,
                MeshAttributeType::Int,
                MeshAttributeValues::Ints(values),
            )
            .map_err(|e| error(text(e)))?;
    }
    Ok(())
}

pub(crate) fn ballistic_object_name(object: &str) -> String {
    const SUFFIX: &str = ".drops";
    if object.len() + SUFFIX.len() <= MAX_NAME {
        return format!("{object}{SUFFIX}");
    }
    let hash = blake3::hash(object.as_bytes()).to_hex();
    let tail = format!(".{}{SUFFIX}", &hash[..8]);
    let mut cut = MAX_NAME - tail.len();
    while cut > 0 && !object.is_char_boundary(cut) {
        cut -= 1;
    }
    format!("{}{tail}", &object[..cut])
}

/// Ensure the single shared, closed, smooth-shaded subdivision-3 unit icosphere
/// `Mesh` datablock (642v/1,280t, exact analytical radial `custom_normal`, no
/// scene `Object`) exists and return its datablock name.
pub(crate) fn ensure_ballistic_sphere_proto(
    engine: &mut NativeEngine,
) -> ba_core::dom::Result<String> {
    for suffix in 0u32.. {
        let candidate = if suffix == 0 {
            BALLISTIC_SPHERE_PROTO_MESH.to_owned()
        } else {
            format!("{BALLISTIC_SPHERE_PROTO_MESH}.{suffix:03}")
        };
        // Avoid colliding with any scene Object of the same name so
        // `prepare_instance_cloud` always resolves the standalone `ME` block.
        if engine.find(Kind::Object, &candidate).is_ok() {
            continue;
        }
        if let Ok(existing) = engine.find(Kind::Mesh, &candidate) {
            let owned = engine
                .idprop_get(existing, BALLISTIC_SPHERE_PROTO_PROP)
                .ok()
                .and_then(|v| v.as_i64())
                == Some(1);
            let local = engine
                .value(existing)
                .is_ok_and(|v| v.ptr("id.lib") == 0);
            if owned && local {
                return Ok(candidate);
            }
            continue;
        }
        let tpl = smooth_ballistic_sphere_template();
        let face_count = tpl.indices.len() / 3;
        let geom = MeshGeometry {
            positions: tpl.positions.clone(),
            edges: tpl.edges.clone(),
            face_offsets: (0..=face_count).map(|i| (i * 3) as i32).collect(),
            corner_verts: tpl.indices.iter().map(|&i| i as i32).collect(),
            uvs: Vec::new(),
            material_indices: vec![0; face_count],
            sharp_face: vec![false; face_count],
            sharp_edge: vec![false; tpl.edges.len()],
        };
        let mesh = engine.create(Kind::Mesh, &candidate)?;
        let init = (|| -> ba_core::dom::Result<String> {
            engine.mesh_replace(mesh, &geom)?;
            engine.mesh_attribute_set(
                mesh,
                "custom_normal",
                MeshAttributeDomain::Point,
                MeshAttributeType::FloatVector,
                MeshAttributeValues::Floats(tpl.positions.as_flattened()),
            )?;
            engine.set_json(mesh, "use_fake_user", json!(true))?;
            engine.idprop_set(mesh, BALLISTIC_SPHERE_PROTO_PROP, json!(1))?;
            Ok(engine.value(mesh)?.id_name().to_owned())
        })();
        return match init {
            Ok(name) => Ok(name),
            Err(failure) => {
                let _ = engine.remove(mesh);
                Err(failure)
            }
        };
    }
    Err(ShimError::invalid(
        "could not allocate a unique ballistic sphere prototype mesh name",
    ))
}

/// Remove any engine-owned ballistic sphere prototype `Mesh` datablock that is
/// no longer referenced by any `PointCloud` instance cloud or `Object`.
pub(crate) fn cleanup_unused_ballistic_sphere_protos(engine: &mut NativeEngine) {
    let mut referenced = BTreeSet::new();
    for pc in engine.items(Kind::PointCloud) {
        if let Ok(bytes) = engine.idprop_get_bytes(pc, NativeEngine::INSTANCE_MESH_PROP) {
            let raw = bytes.split(|&b| b == 0).next().unwrap_or(&bytes);
            if let Ok(name) = std::str::from_utf8(raw)
                && !name.is_empty()
            {
                referenced.insert(name.to_owned());
            }
        }
    }
    let objects = engine.items(Kind::Object);
    for mesh in engine.items(Kind::Mesh) {
        let owned = engine
            .idprop_get(mesh, BALLISTIC_SPHERE_PROTO_PROP)
            .ok()
            .and_then(|v| v.as_i64())
            == Some(1);
        if !owned {
            continue;
        }
        let Ok(value) = engine.value(mesh) else {
            continue;
        };
        if value.ptr("id.lib") != 0 || referenced.contains(value.id_name()) {
            continue;
        }
        if objects
            .iter()
            .any(|&ob| engine.value(ob).is_ok_and(|v| v.ptr("data") == mesh.old()))
        {
            continue;
        }
        let _ = engine.set_json(mesh, "use_fake_user", json!(false));
        let _ = engine.remove(mesh);
    }
}

pub(crate) fn upload_ballistic_pointcloud_data(
    engine: &mut NativeEngine,
    target: Handle,
    spheres: &[BallisticSphere],
    scalars: &[(&'static str, Vec<f32>)],
    mixed: bool,
    foam: bool,
) -> ba_core::dom::Result<()> {
    let n = spheres.len();
    if n > i32::MAX as usize {
        return Err(ShimError::invalid(
            "ballistic sphere count exceeds Blender point cloud limit",
        ));
    }
    if n == 0 {
        engine.pointcloud_upload(target, &[], &[], &[], None)?;
        cleanup_unused_ballistic_sphere_protos(engine);
        return Ok(());
    }
    let positions: Vec<[f32; 3]> = spheres.iter().map(|s| s.centre).collect();
    let velocities: Vec<[f32; 3]> = spheres.iter().map(|s| s.velocity).collect();
    let radii: Vec<f32> = spheres.iter().map(BallisticSphere::true_radius).collect();
    let transforms: Vec<[f32; 12]> = spheres
        .iter()
        .map(|s| {
            let r = s.smooth_instance_radius();
            let [x, y, z] = s.centre;
            [r, 0.0, 0.0, x, 0.0, r, 0.0, y, 0.0, 0.0, r, z]
        })
        .collect();
    let zeros = vec![0.0f32; n];
    let mut columns: BTreeMap<&str, &[f32]> = BTreeMap::new();
    for (name, values) in scalars {
        if values.len() != n {
            return Err(ShimError::value(format!(
                "point cloud attribute '{name}' count {} does not match point count {n}",
                values.len()
            )));
        }
        columns.entry(*name).or_insert(values.as_slice());
    }
    let mut scalar_refs: Vec<(&str, &[f32])> = vec![
        ("radius", radii.as_slice()),
        ("ripple", zeros.as_slice()),
        ("flow_mix", zeros.as_slice()),
    ];
    let mut written: BTreeSet<&str> = [
        "position",
        "velocity",
        "drop_axes",
        "radius",
        "ripple",
        "flow_mix",
    ]
    .into_iter()
    .collect();
    for (&key, &values) in &columns {
        if is_mix_channel(key) {
            continue;
        }
        if !mixed && key.starts_with("mix_") {
            continue;
        }
        if !foam && matches!(key, "foam_density" | "foam_edge" | "foam_age") {
            continue;
        }
        if written.insert(key) {
            scalar_refs.push((key, values));
        }
    }
    if foam {
        for (source, alias) in [("foam_density", "foam"), ("foam_edge", "edge_foam")] {
            if !columns.contains_key(alias)
                && !written.contains(alias)
                && let Some(&values) = columns.get(source)
            {
                written.insert(alias);
                scalar_refs.push((alias, values));
            }
        }
    }
    let proto_mesh = ensure_ballistic_sphere_proto(engine)?;
    engine.instance_cloud_upload(target, &proto_mesh, Some(&proto_mesh), &transforms)?;
    if !positions.is_empty() {
        engine.pointcloud_set_attribute(
            target,
            "velocity",
            MeshAttributeType::FloatVector,
            MeshAttributeValues::Floats(velocities.as_flattened()),
        )?;
        for &(name, values) in &scalar_refs {
            engine.pointcloud_set_attribute(
                target,
                name,
                MeshAttributeType::Float,
                MeshAttributeValues::Floats(values),
            )?;
        }
        for name in ["flow_a", "flow_b"] {
            engine.pointcloud_set_attribute(
                target,
                name,
                MeshAttributeType::FloatVector,
                MeshAttributeValues::Floats(positions.as_flattened()),
            )?;
        }
        if mixed {
            for (attr, channels) in [
                ("mix_color", ["mix_color_r", "mix_color_g", "mix_color_b"]),
                (
                    "mix_absorption",
                    [
                        "mix_absorption_r",
                        "mix_absorption_g",
                        "mix_absorption_b",
                    ],
                ),
            ] {
                let present = channels
                    .iter()
                    .filter(|&&channel| columns.contains_key(channel))
                    .count();
                if present == 0 {
                    continue;
                }
                if present != 3 {
                    return Err(ShimError::value(format!(
                        "incomplete scalar channels for '{attr}'"
                    )));
                }
                let red = columns[channels[0]];
                let green = columns[channels[1]];
                let blue = columns[channels[2]];
                let mut rgb = Vec::with_capacity(n * 3);
                for i in 0..n {
                    rgb.extend_from_slice(&[red[i], green[i], blue[i]]);
                }
                engine.pointcloud_set_attribute(
                    target,
                    attr,
                    MeshAttributeType::FloatVector,
                    MeshAttributeValues::Floats(rgb.as_slice()),
                )?;
            }
        }
    }
    Ok(())
}

fn ensure_pointcloud_object(
    engine: &mut NativeEngine,
    name: &str,
    owner: &str,
) -> ba_core::dom::Result<Handle> {
    if name.len() > MAX_NAME {
        return Err(ShimError::invalid(format!(
            "ballistic droplet object name '{name}' exceeds {MAX_NAME} bytes"
        )));
    }
    if let Ok(existing) = engine.find(Kind::Object, name) {
        let is_cloud = engine
            .ptr(existing, "data")
            .ok()
            .flatten()
            .is_some_and(|data| engine.kind(data).is_ok_and(|kind| kind == Kind::PointCloud));
        let owned = engine
            .idprop_get(existing, BALLISTIC_OWNER)
            .ok()
            .and_then(|value| value.as_str().map(str::to_owned))
            .as_deref()
            == Some(owner);
        if !is_cloud || !owned {
            return Err(ShimError::invalid(format!(
                "object '{name}' is in use; cannot attach ballistic droplets"
            )));
        }
        return Ok(existing);
    }
    let cloud = engine.create(Kind::PointCloud, name)?;
    let object = match engine.create_object(name, Some(cloud)) {
        Ok(object) => object,
        Err(failure) => {
            let _ = engine.remove(cloud);
            return Err(failure);
        }
    };
    engine.idprop_set(object, BALLISTIC_OWNER, json!(owner))?;
    Ok(object)
}

pub(crate) fn remove_owned_ballistic_pointcloud(
    engine: &mut NativeEngine,
    owner: &str,
) -> ba_core::dom::Result<()> {
    let name = ballistic_object_name(owner);
    if let Ok(object) = engine.find(Kind::Object, &name) {
        let owned = engine
            .idprop_get(object, BALLISTIC_OWNER)
            .ok()
            .and_then(|value| value.as_str().map(str::to_owned))
            .as_deref()
            == Some(owner);
        let is_cloud = engine
            .ptr(object, "data")
            .ok()
            .flatten()
            .is_some_and(|data| engine.kind(data).is_ok_and(|kind| kind == Kind::PointCloud));
        if !owned || !is_cloud {
            return Ok(());
        }
        let data = engine.ptr(object, "data")?;
        engine.remove_object_unlinking(object)?;
        if let Some(cloud) = data {
            let removable =
                engine.kind(cloud)? == Kind::PointCloud && engine.value(cloud)?.int("id.us") == 0;
            if removable {
                engine.remove(cloud)?;
            }
        }
        cleanup_unused_ballistic_sphere_protos(engine);
    }
    Ok(())
}

pub(crate) fn sync_ballistic_pointcloud(
    engine: &mut NativeEngine,
    owner_object: &str,
    spheres: &[BallisticSphere],
    scalars: &[(&'static str, Vec<f32>)],
    mixed: bool,
    foam: bool,
) -> ba_core::dom::Result<Option<String>> {
    if spheres.is_empty() {
        remove_owned_ballistic_pointcloud(engine, owner_object)?;
        return Ok(None);
    }
    let owner = engine.find(Kind::Object, owner_object)?;
    let name = ballistic_object_name(owner_object);
    let drops = ensure_pointcloud_object(engine, &name, owner_object)?;
    // Parent the companion cloud directly to the liquid object with an
    // identity local transform (and identity parent inverse) so it inherits
    // the owner's full world transform, including parent-inverse offsets,
    // axis-angle rotations, delta transforms, animation, and constraints.
    engine.set_ptr(drops, "parent", Some(owner))?;
    engine.set_json(drops, "location", json!([0.0, 0.0, 0.0]))?;
    engine.set_json(drops, "rotation_mode", json!("XYZ"))?;
    engine.set_json(drops, "rotation_euler", json!([0.0, 0.0, 0.0]))?;
    engine.set_json(drops, "scale", json!([1.0, 1.0, 1.0]))?;
    for property in [
        "hide_render",
        "hide_viewport",
        "visible_camera",
        "visible_diffuse",
        "visible_glossy",
        "visible_transmission",
        "visible_volume_scatter",
        "visible_shadow",
    ] {
        if let Ok(value) = engine.get_json(owner, property) {
            engine.set_json(drops, property, value)?;
        }
    }
    // Mirror the owner's collection memberships so collection-level render
    // hiding, view-layer exclusion, and holdout flags affect both objects.
    let mut collections = engine.items(Kind::Collection);
    for sc in engine.items(Kind::Scene) {
        if let Some(master) = engine.ptr(sc, "master_collection")?
            && !collections.contains(&master)
        {
            collections.push(master);
        }
    }
    for collection in collections {
        let members = engine.collection_items(collection, "objects")?;
        let owner_in = members.contains(&owner);
        let drops_in = members.contains(&drops);
        if owner_in && !drops_in {
            engine.link_object(collection, drops)?;
        } else if !owner_in && drops_in {
            engine.unlink_object(collection, drops)?;
        }
    }
    let owner_material = engine.material_slots(owner)?.first().copied().flatten();
    match (
        owner_material,
        engine.material_slots(drops)?.first().copied(),
    ) {
        (Some(material), None) => engine.append_material(drops, material)?,
        (Some(material), Some(Some(current))) if current == material => {}
        (Some(material), Some(_)) => {
            engine.set_material_slot(drops, 0, Some(material))?;
        }
        (None, Some(_)) => {
            if let Some(data) = engine.ptr(drops, "data")? {
                engine.clear_materials(data)?;
            }
        }
        (None, None) => {}
    }
    upload_ballistic_pointcloud_data(engine, drops, spheres, scalars, mixed, foam)?;
    Ok(Some(name))
}

/// Upload the last sample of each layer: the liquid into `base`, every other layer into
/// `<base>.<layer>`.
pub(super) fn last(
    ctx: &mut NativeContext<'_>,
    seq: &Sequence,
    base: &str,
    surfaces: BTreeMap<Layer, Surface>,
    liquid_spheres: Option<&(Vec<BallisticSphere>, PointFields)>,
    materials: &BTreeMap<Layer, String>,
) -> Result<Vec<String>, CommandError> {
    let engine = &mut *ctx.engine;
    let materials = Materials::resolve(engine, seq, materials).map_err(error)?;
    let mut names = vec![];
    for (layer, surface) in surfaces {
        let name = last_name(base, layer);
        let user = material::user_material(engine, &name);
        let opts = UploadOptions::for_sequence(seq, layer, seq.frame_end);
        upload_with_options(engine, &name, &surface, None, opts)?;
        materials.bind(engine, &name, layer, user).map_err(error)?;
        let drops_name = if layer == Layer::Liquid {
            if let Some((spheres, sphere_scalars)) = liquid_spheres {
                sync_ballistic_pointcloud(
                    engine,
                    &name,
                    spheres,
                    sphere_scalars,
                    opts.mixed,
                    opts.foam,
                )
                .map_err(|failure| error(text(failure)))?
            } else {
                remove_owned_ballistic_pointcloud(engine, &name)
                    .map_err(|failure| error(text(failure)))?;
                None
            }
        } else {
            None
        };
        names.push(name);
        if let Some(drops) = drops_name {
            names.push(drops);
        }
    }
    Ok(names)
}

/// Show the object on `first..after` only: `hide_render` and `hide_viewport` are keyed
/// hidden before its sample and from the next one. The value each property is left with
/// is the one its keys give at the scene's current frame. The caller makes the keys hold.
fn visibility(
    engine: &mut NativeEngine,
    object: &str,
    first: u32,
    after: u32,
) -> Result<(), String> {
    let (first, after) = (i64::from(first), i64::from(after));
    let shown = (first..after).contains(&i64::from(engine.frame()));
    let hidden_keys = (true, vec![first - 1, after]);
    let shown_keys = (false, vec![first]);
    let order = if shown {
        [hidden_keys, shown_keys]
    } else {
        [shown_keys, hidden_keys]
    };
    for property in VISIBILITY {
        for (hidden, frames) in &order {
            let handle = engine.find(Kind::Object, object).map_err(text)?;
            engine.set_bool(handle, property, *hidden).map_err(text)?;
            for &frame in frames {
                let handle = engine.find(Kind::Object, object).map_err(text)?;
                engine
                    .keyframe_insert(handle, property, -1, Some(frame as f64))
                    .map_err(text)?;
            }
        }
    }
    Ok(())
}

fn owned(engine: &NativeEngine, id: Handle, base: &str) -> bool {
    engine
        .value(id)
        .is_ok_and(|value| value.ptr("id.lib") == 0 && value.int("id.flag") & 512 == 0)
        && engine
            .idprop_get(id, OWNER)
            .is_ok_and(|value| value.as_str() == Some(base))
}

fn set_owner(engine: &mut NativeEngine, kind: Kind, name: &str, base: &str) -> Result<(), String> {
    let id = engine.find(kind, name).map_err(text)?;
    engine
        .idprop_set(id, OWNER, Value::String(base.to_owned()))
        .map_err(text)
}

/// Only replace our own unshared collection in this scene. An object added
/// by the caller, or now linked elsewhere as well (in another collection or in another
/// scene), is not disposable.
fn replaceable(engine: &NativeEngine, group: Handle, base: &str) -> Result<bool, String> {
    let scene_handle = engine.active_scene().map_err(text)?;
    let master = engine
        .ptr(scene_handle, "master_collection")
        .map_err(text)?
        .ok_or("active scene has no master collection")?;
    let children = |collection| {
        engine
            .collection_items(collection, "children")
            .map_err(text)
    };
    let objects = |collection| engine.collection_items(collection, "objects").map_err(text);
    if !owned(engine, group, base)
        || !children(master)?.contains(&group)
        || !children(group)?.is_empty()
    {
        return Ok(false);
    }
    // Every other place a link can come from: the collections of the document and the
    // master collection of each scene, which is not among them.
    let mut others = engine.items(Kind::Collection);
    for other_scene in engine.items(Kind::Scene) {
        others.extend(engine.ptr(other_scene, "master_collection").map_err(text)?);
    }
    others.retain(|&collection| collection != group && collection != master);
    for &other in &others {
        if children(other)?.contains(&group) {
            return Ok(false);
        }
    }
    others.push(master);
    for object in objects(group)? {
        let kind = scene::object_type(engine, object).map_err(|e| e.message)?;
        if !owned(engine, object, base)
            || !matches!(kind.as_str(), "MESH" | "VOLUME" | "POINTCLOUD")
        {
            return Ok(false);
        }
        for &other in &others {
            if objects(other)?.contains(&object) {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// Remove a keyed object, and its mesh and visibility action when nothing else uses them.
fn remove_mesh(engine: &mut NativeEngine, object: Handle) -> Result<(), String> {
    let value = engine.value(object).map_err(text)?;
    // The addresses are the references we have actually checked. Names can be shared
    // between local IDs and a linked library.
    let data = value.follow("data");
    let mesh = data
        .as_ref()
        .filter(|data| data.ty() == "Mesh")
        .map(|data| data.old())
        .unwrap_or(0);
    let volume = data
        .as_ref()
        .filter(|data| data.ty() == "Volume")
        .map(|data| data.old())
        .unwrap_or(0);
    let pointcloud = data
        .as_ref()
        .filter(|data| data.ty() == "PointCloud")
        .map(|data| data.old())
        .unwrap_or(0);
    let action = value.follow("adt").map_or(0, |adt| adt.ptr("action"));
    engine.remove(object).map_err(text)?;
    let in_use = |engine: &NativeEngine, kind: Kind, id: Handle| {
        engine.items(Kind::Object).into_iter().any(|other| {
            engine.value(other).is_ok_and(|other| match kind {
                Kind::Mesh | Kind::Volume | Kind::PointCloud => other.ptr("data") == id.old(),
                _ => other
                    .follow("adt")
                    .is_some_and(|adt| adt.ptr("action") == id.old()),
            })
        })
    };
    for (kind, id) in [
        (Kind::Mesh, mesh),
        (Kind::Volume, volume),
        (Kind::PointCloud, pointcloud),
        (Kind::Action, action),
    ] {
        if id != 0
            && let Some(handle) = engine.items(kind).into_iter().find(|h| h.old() == id)
            && engine
                .value(handle)
                .is_ok_and(|v| v.ptr("id.lib") == 0 && v.int("id.flag") & 512 == 0)
            && !in_use(engine, kind, handle)
        {
            // The engine refuses to remove a datablock something else still points at
            // (a constraint, a modifier, another datablock's animation); that one stays.
            if let Err(failure) = engine.remove(handle) {
                eprintln!("Fluid playback: keeping referenced data: {failure}");
            }
        }
    }
    if pointcloud != 0 {
        cleanup_unused_ballistic_sphere_protos(engine);
    }
    Ok(())
}

/// Remove the previous take published under `base`. Returns the material each of its
/// objects carried when the user chose it, by object name.
fn take_previous(
    engine: &mut NativeEngine,
    base: &str,
) -> Result<BTreeMap<String, Handle>, CommandError> {
    let Ok(group) = engine.find(Kind::Collection, base) else {
        return Ok(BTreeMap::new());
    };
    if !replaceable(engine, group, base).map_err(error)? {
        return Err(error(format!(
            "collection '{base}' is in use; choose a new output_object"
        )));
    }
    let objects = engine
        .collection_items(group, "objects")
        .map_err(|e| error(text(e)))?;
    let mut looks = BTreeMap::new();
    for &object in &objects {
        let name = scene::name(engine, object)?;
        if let Some(look) = material::user_material(engine, &name) {
            looks.insert(name, look);
        }
    }
    for object in objects {
        remove_mesh(engine, object).map_err(error)?;
    }
    engine.remove(group).map_err(|e| error(text(e)))?;
    Ok(looks)
}

/// Longest datablock name, in bytes.
const MAX_NAME: usize = 255;
/// Longest `output_object` of a keyed take: the visibility action of the longest sample
/// name, `<base>.shallow_water.1048574Action`, still has to fit a datablock name.
const MAX_KEYED_BASE: usize = MAX_NAME - ".shallow_water.1048574Action".len();

pub(super) fn check_limits(base: &str, end: u32) -> Result<(), CommandError> {
    if end > 1_048_574 || base.len() > MAX_KEYED_BASE {
        return Err(validation(
            "Sequence exceeds Blender frame or name limits",
            format!("Use frames up to 1048574 and an output_object up to {MAX_KEYED_BASE} bytes."),
        ));
    }
    Ok(())
}

/// The name of the object `playback: last` publishes a layer into.
fn last_name(base: &str, layer: Layer) -> String {
    if layer == Layer::Liquid {
        base.to_owned()
    } else {
        format!("{base}.{}", layer.name())
    }
}

/// Refuse an `output_object` whose per-layer object names would not fit a datablock name.
pub(super) fn check_last_names(base: &str, layers: &[Layer]) -> Result<(), CommandError> {
    let longest = layers
        .iter()
        .filter(|&&layer| layer != Layer::Vdb)
        .map(|&layer| last_name(base, layer).len() - base.len())
        .max()
        .unwrap_or(0);
    if base.len() + longest > MAX_NAME {
        return Err(validation(
            "Layer object names exceed Blender name limits",
            format!(
                "Use an output_object up to {} bytes for these layers.",
                MAX_NAME - longest
            ),
        ));
    }
    Ok(())
}

fn volume_error(failure: ShimError) -> CommandError {
    error(text(failure))
}

fn configure_volume(
    engine: &mut NativeEngine,
    volume: Handle,
    filepath: &Path,
    is_sequence: bool,
    frame_start: i32,
    frame_duration: i32,
    frame_offset: i32,
) -> Result<(), CommandError> {
    engine
        .set_volume_filepath(volume, &filepath.to_string_lossy())
        .map_err(volume_error)?;
    engine
        .set_bool(volume, "is_sequence", is_sequence)
        .map_err(volume_error)?;
    engine
        .set_i32(volume, "frame_start", frame_start)
        .map_err(volume_error)?;
    engine
        .set_i32(volume, "frame_duration", frame_duration)
        .map_err(volume_error)?;
    engine
        .set_i32(volume, "frame_offset", frame_offset)
        .map_err(volume_error)?;
    engine
        .set_str(volume, "sequence_mode", "EXTEND")
        .map_err(volume_error)?;
    Ok(())
}

fn set_identity_transform(engine: &mut NativeEngine, name: &str) -> Result<(), CommandError> {
    let handle = engine.find(Kind::Object, name).map_err(|e| error(text(e)))?;
    let rotation_path = scene::rotation_path(&scene::rotation_mode(engine, handle));
    let rotation: Vec<f32> = match rotation_path {
        "rotation_quaternion" => vec![1.0, 0.0, 0.0, 0.0],
        "rotation_axis_angle" => vec![0.0, 0.0, 1.0, 0.0],
        _ => vec![0.0, 0.0, 0.0],
    };
    engine
        .set_vec(handle, "location", &[0.0, 0.0, 0.0])
        .map_err(|e| error(text(e)))?;
    engine
        .set_vec(handle, rotation_path, &rotation)
        .map_err(|e| error(text(e)))?;
    engine
        .set_vec(handle, "scale", &[1.0, 1.0, 1.0])
        .map_err(|e| error(text(e)))?;
    Ok(())
}

fn publish_volume_sequence(
    engine: &mut NativeEngine,
    seq: &Sequence,
    vdb_dir: &Path,
    name: &str,
    materials: &Materials,
    user: Option<Handle>,
    collection: Option<&str>,
) -> Result<(), CommandError> {
    let frame_start = i32::try_from(seq.frame_start)
        .map_err(|_| error(format!("VDB frame_start {} out of range", seq.frame_start)))?;
    let frame_end = i32::try_from(seq.frame_end)
        .map_err(|_| error(format!("VDB frame_end {} out of range", seq.frame_end)))?;
    let duration = frame_end
        .checked_sub(frame_start)
        .and_then(|span| span.checked_add(1))
        .ok_or_else(|| error("VDB frame range overflow".into()))?;
    let offset = frame_start
        .checked_sub(1)
        .ok_or_else(|| error("VDB frame offset overflow".into()))?;
    let first = seq
        .layers
        .get(&Layer::Vdb)
        .and_then(|track| track.first())
        .map(|sample| sample.frame)
        .ok_or_else(|| error("sequence has no VDB frames".into()))?;
    let filepath = vdb_dir.join(Layer::Vdb.file(first));
    if !filepath.is_file() {
        return Err(error(format!(
            "VDB frame '{}' not found",
            filepath.display()
        )));
    }
    let volume = engine.create(Kind::Volume, name).map_err(volume_error)?;
    configure_volume(
        engine,
        volume,
        &filepath,
        duration > 1,
        frame_start,
        duration,
        offset,
    )?;
    engine
        .create_object(name, Some(volume))
        .map_err(volume_error)?;
    set_identity_transform(engine, name)?;
    if let Some(collection) = collection {
        scene::move_to_collection(engine, name, collection)?;
        set_owner(engine, Kind::Object, name, collection).map_err(error)?;
    }
    materials
        .bind(engine, name, Layer::Vdb, user)
        .map_err(error)?;
    Ok(())
}

fn vdb_frame_file(
    dir: &Path,
    seq: &Sequence,
    frame: u32,
) -> Result<std::path::PathBuf, CommandError> {
    if !seq.layers.contains_key(&Layer::Vdb) || !(seq.frame_start..=seq.frame_end).contains(&frame)
    {
        return Err(fluid_error(FluidError::InvalidGeometry(format!(
            "not a playable vdb frame: {frame}"
        ))));
    }
    let stride = seq.output.stride;
    if stride == 0 {
        return Err(fluid_error(FluidError::InvalidGeometry(
            "fluid sequence has zero stride".into(),
        )));
    }
    let index = ((frame - seq.frame_start) / stride) as usize;
    let sample = seq
        .layers
        .get(&Layer::Vdb)
        .and_then(|track| track.get(index))
        .ok_or_else(|| fluid_error(FluidError::InvalidGeometry(format!("no VDB frame {frame}"))))?;
    Ok(dir.join(Layer::Vdb.file(sample.frame)))
}

fn load_vdb_frame(
    engine: &mut NativeEngine,
    seq: &Sequence,
    dir: &Path,
    materials: &BTreeMap<Layer, String>,
    object: &str,
    frame: u32,
) -> Result<std::path::PathBuf, CommandError> {
    let path = vdb_frame_file(dir, seq, frame)?;
    let metadata = std::fs::symlink_metadata(&path)
        .map_err(|failure| error(format!("VDB frame '{}': {failure}", path.display())))?;
    if !metadata.is_file() {
        return Err(error(format!(
            "'{}' is not a regular VDB file",
            path.display()
        )));
    }
    let bytes = std::fs::read(&path)
        .map_err(|failure| error(format!("reading VDB frame '{}': {failure}", path.display())))?;
    if bytes.len() < 8 || !bytes.starts_with(b" BDV") {
        return Err(error(format!(
            "'{}' is not an OpenVDB volume",
            path.display()
        )));
    }
    let existing = engine.find(Kind::Object, object).ok();
    let fresh = existing.is_none();
    if let Some(handle) = existing
        && scene::object_type(engine, handle)? != "VOLUME"
    {
        return Err(error(format!("'{object}' must be a volume in Object mode")));
    }
    let user = material::user_material(engine, object);
    let volume = match existing {
        Some(handle) => engine
            .ptr(handle, "data")
            .map_err(volume_error)?
            .ok_or_else(|| error(format!("'{object}' has no volume data")))?,
        None => {
            let volume = engine.create(Kind::Volume, object).map_err(volume_error)?;
            engine
                .create_object(object, Some(volume))
                .map_err(volume_error)?;
            volume
        }
    };
    configure_volume(engine, volume, &path, false, 1, 1, 0)?;
    if fresh {
        set_identity_transform(engine, object)?;
    }
    let resolved = Materials::resolve(engine, seq, materials).map_err(error)?;
    resolved
        .bind(engine, object, Layer::Vdb, user)
        .map_err(error)?;
    Ok(path)
}

/// Publish every nonempty sample as `<base>.<layer>.<frame:04>` in the collection `base`,
/// visible on its own interval. A take this module published under `base` before is
/// replaced; a collection or object of that name it does not own is left alone.
///
/// Every sample is decoded before the scene changes, so a missing or damaged frame cannot
/// leave partially visible animation or erase a retake. Collection links, ownership tags,
/// materials and visibility keys are written while the meshes are still empty; the
/// geometry goes in last.
pub(super) fn keyed(
    ctx: &mut NativeContext<'_>,
    dir: &Path,
    seq: &Sequence,
    base: &str,
    materials: &BTreeMap<Layer, String>,
    vdb_dir: Option<&Path>,
) -> Result<Vec<String>, CommandError> {
    check_limits(base, seq.frame_end)?;
    let engine = &mut *ctx.engine;
    let host = &*ctx.host;
    let cancelled = || {
        if host.cancelled() {
            Err(fluid_error(FluidError::Cancelled))
        } else {
            Ok(())
        }
    };
    let volume_name = seq.layers.contains_key(&Layer::Vdb).then(|| {
        if seq.layers.keys().all(|&layer| layer == Layer::Vdb) {
            base.to_owned()
        } else {
            format!("{base}.gas")
        }
    });
    let mut tracks: Vec<_> = seq
        .layers
        .iter()
        .map(|(&layer, track)| (layer, track))
        .collect();
    if seq.embedded_spray() {
        tracks.push((Layer::Spray, &seq.layers[&Layer::Liquid]));
    }
    let mut samples = Vec::new();
    for (layer, track) in tracks {
        if layer == Layer::Vdb {
            continue;
        }
        for sample in track {
            cancelled()?;
            if layer == Layer::Liquid {
                let parts = seq
                    .load_liquid_parts(dir, sample.frame)
                    .map_err(|e| error(e.to_string()))?;
                if !parts.surface.mesh.positions.is_empty() {
                    samples.push((
                        Layer::Liquid,
                        sample.frame,
                        format!("{base}.liquid.{:04}", sample.frame),
                        false,
                    ));
                }
                if !parts.spheres.is_empty() {
                    samples.push((
                        Layer::Liquid,
                        sample.frame,
                        format!("{base}.drops.{:04}", sample.frame),
                        true,
                    ));
                }
                continue;
            }
            let surface = seq
                .load(dir, layer, sample.frame)
                .map_err(|e| error(e.to_string()))?;
            if surface.mesh.positions.is_empty() {
                continue;
            }
            let name = format!("{base}.{}.{:04}", layer.name(), sample.frame);
            samples.push((layer, sample.frame, name, false));
        }
    }
    let looks = take_previous(engine, base)?;
    for (_, _, name, _) in &samples {
        if engine.find(Kind::Object, name).is_ok() {
            return Err(error(format!(
                "object '{name}' is in use; choose a new output_object"
            )));
        }
    }
    if let Some(name) = &volume_name
        && engine.find(Kind::Object, name).is_ok()
    {
        return Err(error(format!(
            "object '{name}' is in use; choose a new output_object"
        )));
    }
    let materials = Materials::resolve(engine, seq, materials).map_err(error)?;
    scene::ensure_collection(engine, base)?;
    set_owner(engine, Kind::Collection, base, base).map_err(error)?;
    for (layer, frame, name, is_drops) in &samples {
        cancelled()?;
        if *is_drops {
            let cloud = engine
                .create(Kind::PointCloud, name)
                .map_err(|e| error(text(e)))?;
            let object = match engine.create_object(name, Some(cloud)) {
                Ok(object) => object,
                Err(failure) => {
                    let _ = engine.remove(cloud);
                    return Err(error(text(failure)));
                }
            };
            engine
                .idprop_set(object, BALLISTIC_OWNER, json!(base))
                .map_err(|e| error(text(e)))?;
        } else {
            upload(engine, name, &Surface::default())?;
        }
        scene::move_to_collection(engine, name, base)?;
        set_owner(engine, Kind::Object, name, base).map_err(error)?;
        let material_layer = if *is_drops { Layer::Liquid } else { *layer };
        let saved_look = looks.get(name).copied().or_else(|| {
            is_drops.then(|| looks.get(&format!("{base}.liquid.{frame:04}")).copied())?
        });
        materials
            .bind(engine, name, material_layer, saved_look)
            .map_err(error)?;
        let after = frame
            .saturating_add(seq.output.stride)
            .min(seq.frame_end + 1);
        visibility(engine, name, *frame, after).map_err(error)?;
    }
    if let Some(name) = &volume_name {
        cancelled()?;
        let vdb_dir = vdb_dir.unwrap_or(dir);
        publish_volume_sequence(
            engine,
            seq,
            vdb_dir,
            name,
            &materials,
            looks.get(name).copied(),
            Some(base),
        )?;
    }
    let mut liquid_parts: Option<(u32, LiquidParts)> = None;
    for (layer, frame, name, is_drops) in &samples {
        cancelled()?;
        if *layer == Layer::Liquid {
            if liquid_parts
                .as_ref()
                .is_none_or(|(cached, _)| cached != frame)
            {
                liquid_parts = Some((
                    *frame,
                    seq.load_liquid_parts(dir, *frame)
                        .map_err(|e| error(e.to_string()))?,
                ));
            }
            let (_, parts) = liquid_parts
                .as_ref()
                .expect("liquid parts loaded for the sample");
            let opts = UploadOptions::for_sequence(seq, *layer, *frame);
            if *is_drops {
                let object = engine
                    .find(Kind::Object, name)
                    .map_err(|e| error(text(e)))?;
                upload_ballistic_pointcloud_data(
                    engine,
                    object,
                    &parts.spheres,
                    &parts.sphere_scalars,
                    opts.mixed,
                    opts.foam,
                )
                .map_err(|e| error(text(e)))?;
            } else {
                upload_with_options(engine, name, &parts.surface, None, opts)?;
            }
        } else {
            let surface = seq
                .load(dir, *layer, *frame)
                .map_err(|e| error(e.to_string()))?;
            let opts = UploadOptions::for_sequence(seq, *layer, *frame);
            upload_with_options(engine, name, &surface, None, opts)?;
        }
    }
    // A visibility key holds until the next one: without that, a sample that plays for
    // several frames would fade to hidden between its keys.
    let mut patches = engine.field_edits();
    for (_, _, name, _) in &samples {
        scene::shape_keys(
            engine,
            &mut patches,
            name,
            &VISIBILITY,
            scene::KeyShape::Constant,
        )?;
    }
    engine.apply_fields(patches)?;
    let mut names: Vec<String> = samples.into_iter().map(|(_, _, name, _)| name).collect();
    if let Some(name) = volume_name {
        names.push(name);
    }
    Ok(names)
}

/// Put one sample of `layer` into the mesh object `object` with the layer's material. A
/// look the user gave the object stays unless the request names a material for the layer.
#[cfg(test)]
fn seek(
    engine: &mut NativeEngine,
    seq: &Sequence,
    materials: &BTreeMap<Layer, String>,
    object: &str,
    layer: Layer,
    surface: &Surface,
) -> Result<(), CommandError> {
    seek_frame(engine, seq, materials, object, layer, seq.frame_start, surface)
}

fn seek_frame(
    engine: &mut NativeEngine,
    seq: &Sequence,
    materials: &BTreeMap<Layer, String>,
    object: &str,
    layer: Layer,
    frame: u32,
    surface: &Surface,
) -> Result<(), CommandError> {
    let user = material::user_material(engine, object);
    let materials = Materials::resolve(engine, seq, materials).map_err(error)?;
    let opts = UploadOptions::for_sequence(seq, layer, frame);
    upload_with_options(engine, object, surface, None, opts)?;
    materials.bind(engine, object, layer, user).map_err(error)
}

/// Names of the attributes stored on the mesh of `object`.
pub(super) fn mesh_attributes(
    engine: &NativeEngine,
    object: &str,
) -> Result<Vec<String>, CommandError> {
    let read = |e: ShimError| error(text(e));
    let handle = engine.find(Kind::Object, object).map_err(read)?;
    let value = engine.value(handle).map_err(read)?;
    let Some(mesh) = value.follow("data") else {
        return Ok(Vec::new());
    };
    let count = usize::try_from(mesh.int("attribute_storage.dna_attributes_num")).unwrap_or(0);
    Ok(mesh
        .array("attribute_storage.dna_attributes")
        .take(count)
        .map(|attribute| attribute.string("name").to_owned())
        .filter(|name| !name.is_empty())
        .collect())
}

pub(crate) fn bounds(positions: &[[f32; 3]]) -> Option<[[f32; 3]; 2]> {
    let mut lo = *positions.first()?;
    let mut hi = lo;
    for p in positions {
        for axis in 0..3 {
            lo[axis] = lo[axis].min(p[axis]);
            hi[axis] = hi[axis].max(p[axis]);
        }
    }
    Some([lo, hi])
}

// ---------------------------------------------------------------------------
// Precipitation (rain.json) playback
// ---------------------------------------------------------------------------

#[derive(Default)]
struct RainGeometry {
    surface: Surface,
    faces: Option<Vec<i32>>,
    streaks: usize,
    beads: usize,
    sliding: usize,
    trails: usize,
    condensation: usize,
    meshing_ms: f64,
}

#[derive(Default)]
pub(super) struct RainUpload {
    pub(super) names: Vec<String>,
    pub(super) vertices: usize,
    pub(super) triangles: usize,
    pub(super) streaks: usize,
    pub(super) beads: usize,
    pub(super) sliding: usize,
    pub(super) trails: usize,
    pub(super) condensation: Option<usize>,
    pub(super) drop_mesh_ms: f64,
    pub(super) decode_ms: f64,
    pub(super) upload_ms: f64,
    pub(super) bounds: Option<[[f32; 3]; 2]>,
}

impl RainUpload {
    /// Counts are totals over published frames, not the solver's slot budgets.
    pub(super) fn mesh_stats(&self, mut stats: Value) -> Value {
        stats["uploads"] = self.names.len().into();
        stats["vertices"] = self.vertices.into();
        stats["triangles"] = self.triangles.into();
        stats["streaks"] = self.streaks.into();
        stats["beads"] = self.beads.into();
        stats["sliding"] = self.sliding.into();
        stats["trails"] = self.trails.into();
        stats["drop_mesh_ms"] = self.drop_mesh_ms.into();
        if let Some(active) = self.condensation {
            stats["condensation"] = active.into();
        }
        stats
    }
}

fn rain_layer_available(config: &RainConfig, layer: &str) -> bool {
    match layer {
        "rain" => config.show_streaks,
        "shallow_water" => config.puddle.is_some() || config.shallow_water.is_some(),
        "thin_film" => config.thin_film.is_some() && config.surface_drops.is_none(),
        "surface_drops" => config.surface_drops.is_some(),
        _ => false,
    }
}

fn rain_layers(config: &RainConfig) -> Vec<&'static str> {
    ["rain", "shallow_water", "thin_film", "surface_drops"]
        .into_iter()
        .filter(|layer| rain_layer_available(config, layer))
        .collect()
}

fn rain_attributes(config: &RainConfig, layer: &str) -> Vec<&'static str> {
    match layer {
        "rain" => vec!["rain_weight", "rain_kind"],
        "shallow_water" if config.puddle.is_some() => vec![
            "custom_normal",
            "velocity",
            "height",
            "foam",
            "thickness",
            "wet_mask",
            "rain_rim",
        ],
        "shallow_water" => Layer::ShallowWater.attributes().to_vec(),
        "thin_film" => Layer::ThinFilm.attributes().to_vec(),
        "surface_drops"
            if config
                .surface_drops
                .as_ref()
                .is_some_and(|d| d.weather.is_some()) =>
        {
            vec![
                "custom_normal",
                "rain_clear",
                "rain_wet",
                "rain_path_m",
                "material_index",
            ]
        }
        "surface_drops" => vec![
            "custom_normal",
            "rain_clear",
            "rain_path_m",
            "material_index",
        ],
        _ => vec![],
    }
}

fn rain_geometry(
    config: &RainConfig,
    frame: &RainFrame,
    layer: &str,
    mesher: Option<&DropletMesher>,
) -> Result<RainGeometry, CommandError> {
    match layer {
        "rain" => Ok(RainGeometry {
            surface: streak_surface(config, &frame.streaks, config.camera.map(|c| c.origin)).map_err(fluid_error)?,
            streaks: frame.streaks.len(),
            ..Default::default()
        }),
        "shallow_water" => Ok(RainGeometry {
            surface: frame.water_surface(config).unwrap_or_default(),
            ..Default::default()
        }),
        "thin_film" => Ok(RainGeometry {
            surface: frame.film_surface(config).unwrap_or_default(),
            ..Default::default()
        }),
        "surface_drops" => {
            let mesher = mesher.ok_or_else(|| error("surface drops need a GPU to mesh".into()))?;
            let weather = config
                .surface_drops
                .as_ref()
                .is_some_and(|d| d.weather.is_some());
            let before = Instant::now();
            let mesh = mesher.mesh_frame(frame).map_err(fluid_error)?;
            let meshing_ms = before.elapsed().as_secs_f64() * 1000.0;
            let vertices = mesh.positions.len();
            if vertices > i32::MAX as usize / 3
                || mesh.indices.len() > i32::MAX as usize
                || !mesh.indices.len().is_multiple_of(3)
                || mesh.materials.len() != mesh.indices.len() / 3
                || mesh.normals.len() != vertices
                || mesh.clear.len() != vertices
                || (weather && mesh.wet.len() != vertices)
                || mesh.path_m.len() != vertices
                || mesh.path_m.iter().any(|v| !v.is_finite() || *v < 0.0)
                || mesh
                    .indices
                    .iter()
                    .any(|&i| i < 0 || i as usize >= vertices)
                || mesh.materials.iter().any(|&i| !(0..4).contains(&i))
                || !mesh
                    .positions
                    .iter()
                    .chain(&mesh.normals)
                    .flatten()
                    .all(|v| v.is_finite())
                || !mesh.clear.iter().all(|v| (0.0..=1.0).contains(v))
                || (weather && !mesh.wet.iter().all(|v| (0.0..=1.0).contains(v)))
            {
                return Err(error(
                    "invalid surface drop geometry or attribute column".into(),
                ));
            }
            let condensation = if weather {
                frame
                    .condensation
                    .iter()
                    .filter(|site| site[2] > 0.0)
                    .count()
            } else {
                0
            };
            let mut sliding = 0usize;
            let mut beads = 0usize;
            let mut trails = 0usize;
            for bead in &frame.beads {
                if bead.body[2] > 0.0 {
                    beads += 1;
                    sliding += usize::from(bead.motion[2] > 0.0);
                }
                trails += usize::from(bead.trail[2] > 0.0);
            }
            let mut scalars = vec![("rain_clear", mesh.clear)];
            if weather {
                scalars.push(("rain_wet", mesh.wet));
            }
            scalars.push(("rain_path_m", mesh.path_m));
            Ok(RainGeometry {
                surface: Surface {
                    mesh: FluidMesh {
                        positions: mesh.positions,
                        normals: mesh.normals,
                        indices: mesh.indices.into_iter().map(|i| i as u32).collect(),
                        ..Default::default()
                    },
                    scalars,
                },
                faces: Some(mesh.materials),
                beads,
                sliding,
                trails,
                condensation,
                meshing_ms,
                ..Default::default()
            })
        }
        _ => Err(error(format!("unknown rain layer '{layer}'"))),
    }
}

/// Publish a rain sequence, mirroring the liquid playback modes.
pub(super) fn publish_rain(
    ctx: &mut NativeContext<'_>,
    dir: &Path,
    seq: &RainSequence,
    base: &str,
    playback: Playback,
    seek: Option<(u32, &str)>,
    device: Option<Arc<GpuContext>>,
) -> Result<RainUpload, CommandError> {
    let receiver = seq
        .config
        .surface_drops
        .as_ref()
        .filter(|_| seek.is_none_or(|(_, target)| target == "surface_drops"));
    let weather = receiver.is_some_and(|drops| drops.weather.is_some());
    let mut out = RainUpload {
        condensation: weather.then_some(0),
        ..RainUpload::default()
    };
    if playback == Playback::None {
        return Ok(out);
    }
    let keyed = playback == Playback::Keyed;
    let last = seek.map_or(seq.last, |(frame, _)| frame);
    let first = if keyed { seq.first } else { last };
    let needs_mesher = receiver.is_some();
    let mut slot_guard = None;
    let device = if needs_mesher {
        Some(match device {
            Some(device) => device,
            None => {
                slot_guard = Some(ctx.host.gpu_slot()?);
                GpuContext::acquire().map_err(fluid_error)?
            }
        })
    } else {
        None
    };
    let mesher = match (&seq.config.surface_drops, device) {
        (Some(drops), Some(device)) if needs_mesher => {
            Some(DropletMesher::new(device, drops).map_err(fluid_error)?)
        }
        _ => None,
    };
    let layers: Vec<&str> = match seek {
        Some((_, layer)) => vec![layer],
        None => rain_layers(&seq.config),
    };
    let started = Instant::now();
    let mut decoded = std::time::Duration::ZERO;
    let mut planned: Vec<(String, u32, String, RainGeometry)> = Vec::new();
    for frame in first..=last {
        if ctx.host.cancelled() {
            return Err(fluid_error(FluidError::Cancelled));
        }
        let before = Instant::now();
        let sample = seq.load(dir, frame).map_err(fluid_error)?;
        decoded += before.elapsed();
        for &layer in &layers {
            let geometry = rain_geometry(&seq.config, &sample, layer, mesher.as_ref())?;
            out.drop_mesh_ms += geometry.meshing_ms;
            if keyed && geometry.surface.mesh.positions.is_empty() {
                continue;
            }
            let name = if keyed {
                format!("{base}.{layer}.{frame:04}")
            } else if seek.is_some() || layer == "rain" {
                base.to_owned()
            } else {
                format!("{base}.{layer}")
            };
            planned.push((layer.to_owned(), frame, name, geometry));
        }
    }
    out.names = planned.iter().map(|(_, _, name, _)| name.clone()).collect();
    for (_, _, _, geometry) in &planned {
        out.vertices += geometry.surface.mesh.vertex_count();
        out.triangles += geometry.surface.mesh.triangle_count();
        out.streaks += geometry.streaks;
        out.beads += geometry.beads;
        out.sliding += geometry.sliding;
        out.trails += geometry.trails;
        if let Some(active) = &mut out.condensation {
            *active += geometry.condensation;
        }
    }
    if let Some((_, _, _, geometry)) = planned.last()
        && !geometry.surface.mesh.positions.is_empty()
    {
        out.bounds = bounds(&geometry.surface.mesh.positions);
    }
    let engine = &mut *ctx.engine;
    if keyed {
        let looks = take_previous(engine, base)?;
        for (_, _, name, _) in &planned {
            if engine.find(Kind::Object, name).is_ok() {
                return Err(error(format!(
                    "object '{name}' is in use; choose a new output_object"
                )));
            }
        }
        let materials = material::RainMaterials::resolve(engine, &seq.config).map_err(error)?;
        scene::ensure_collection(engine, base)?;
        set_owner(engine, Kind::Collection, base, base).map_err(error)?;
        for (layer, frame, name, _) in &planned {
            upload(engine, name, &Surface::default())?;
            scene::move_to_collection(engine, name, base)?;
            set_owner(engine, Kind::Object, name, base).map_err(error)?;
            materials
                .bind(engine, name, layer, looks.get(name).copied())
                .map_err(error)?;
            if matches!(layer.as_str(), "shallow_water" | "rain")
                && let Ok(obj) = engine.find(Kind::Object, name)
            {
                let _ = engine.set_bool(obj, "visible_shadow", false);
            }
            visibility(engine, name, *frame, frame.saturating_add(1)).map_err(error)?;
        }
        let mut patches = engine.field_edits();
        for (_, _, name, _) in &planned {
            scene::shape_keys(
                engine,
                &mut patches,
                name,
                &VISIBILITY,
                scene::KeyShape::Constant,
            )?;
        }
        engine.apply_fields(patches)?;
        let fps = if seq.config.fps.is_finite() && seq.config.fps > 0.0 {
            seq.config.fps
        } else {
            24.0
        };
        for (layer, frame, name, geometry) in &planned {
            let opts = UploadOptions {
                time: *frame as f32 / fps,
                with_flow: matches!(layer.as_str(), "shallow_water" | "thin_film"),
                ..Default::default()
            };
            upload_with_options(
                engine,
                name,
                &geometry.surface,
                geometry.faces.as_deref(),
                opts,
            )?;
        }
    } else {
        let materials = material::RainMaterials::resolve(engine, &seq.config).map_err(error)?;
        let fps = if seq.config.fps.is_finite() && seq.config.fps > 0.0 {
            seq.config.fps
        } else {
            24.0
        };
        for (layer, frame, name, geometry) in &planned {
            let user = material::user_material(engine, name);
            let opts = UploadOptions {
                time: *frame as f32 / fps,
                with_flow: matches!(layer.as_str(), "shallow_water" | "thin_film"),
                ..Default::default()
            };
            upload_with_options(
                engine,
                name,
                &geometry.surface,
                geometry.faces.as_deref(),
                opts,
            )?;
            materials.bind(engine, name, layer, user).map_err(error)?;
            if matches!(layer.as_str(), "shallow_water" | "rain")
                && let Ok(obj) = engine.find(Kind::Object, name)
            {
                let _ = engine.set_bool(obj, "visible_shadow", false);
            }
        }
    }
    out.decode_ms = round_ms(decoded.as_secs_f64() * 1000.0);
    out.drop_mesh_ms = round_ms(out.drop_mesh_ms);
    out.upload_ms = round_ms((started.elapsed().saturating_sub(decoded)).as_secs_f64() * 1000.0);
    drop(slot_guard);
    Ok(out)
}

fn rain_load(
    ctx: &mut NativeContext<'_>,
    map: &Map<String, Value>,
    dir: &Path,
    import: bool,
) -> Result<Value, CommandError> {
    let started = Instant::now();
    let seq = RainSequence::open(dir).map_err(fluid_error)?;
    if import {
        let base = output_name(map, "output_object")?;
        check_limits(&base, seq.last)?;
        let result = publish_rain(ctx, dir, &seq, &base, Playback::Keyed, None, None)?;
        return Ok(result.mesh_stats(json!({
            "collection": base, "layers": seq.summary(),
            "frame_start": seq.first, "frame_end": seq.last, "stride": 1,
            "decode_ms": result.decode_ms, "upload_ms": result.upload_ms,
            "elapsed_ms": round_ms(started.elapsed().as_secs_f64() * 1000.0),
        })));
    }
    let frame = count(get(map, "frame").unwrap_or(&Value::Null), "frame")?;
    if !(seq.first..=seq.last).contains(&frame) || get(map, "object").is_none() {
        return Err(validation(
            "Missing target object or frame outside the rain sequence",
            format!("Pass object and a frame in {}..={}.", seq.first, seq.last),
        ));
    }
    let object = output_name(map, "object")?;
    let mut layer = option::<String>(map, "layer")?.unwrap_or_else(|| "rain".into());
    if layer == "puddle" {
        layer = "shallow_water".into();
    }
    if !rain_layer_available(&seq.config, &layer) {
        return Err(validation(
            format!("Unavailable rain layer '{layer}'"),
            "Choose rain, shallow_water (puddle), thin_film or surface_drops from the baked layers.",
        ));
    }
    let attributes = rain_attributes(&seq.config, &layer);
    let result = publish_rain(
        ctx,
        dir,
        &seq,
        &object,
        Playback::Last,
        Some((frame, &layer)),
        None,
    )?;
    Ok(result.mesh_stats(json!({
        "object": object, "frame": frame, "layer": layer, "attributes": attributes,
        "bounds": result.bounds, "decode_ms": result.decode_ms,
        "upload_ms": result.upload_ms,
        "elapsed_ms": round_ms(started.elapsed().as_secs_f64() * 1000.0),
    })))
}

/// `fluid.import_sequence` (`import`) and `fluid.load_sequence_frame` over the sequence in
/// `dir`.
pub(super) fn load(
    ctx: &mut NativeContext<'_>,
    map: &Map<String, Value>,
    dir: &Path,
    import: bool,
) -> Result<Value, CommandError> {
    if dir
        .join(RAIN_MANIFEST)
        .try_exists()
        .map_err(|e| fluid_error(e.into()))?
    {
        return rain_load(ctx, map, dir, import);
    }
    let started = Instant::now();
    let mut seq = Sequence::open(dir).map_err(fluid_error)?;
    if let Some(enabled) = option(map, "auto_material")? {
        seq.auto_material = Some(enabled);
    }
    if let Some(name) = option::<String>(map, "preset")? {
        seq.optics = None;
        seq.look = Some(name);
    }
    if let Some(fields) = get(map, "optics") {
        let look = material::resolved_look(&seq).map_err(error)?;
        seq.optics = Some(
            ba_fluid_gpu::LiquidRecipe::patch_optics(&look, fields.clone()).map_err(fluid_error)?,
        );
    }
    let materials = option(map, "materials")?.unwrap_or_default();
    if import {
        let base = output_name(map, "output_object")?;
        let names = keyed(ctx, dir, &seq, &base, &materials, Some(dir))?;
        return Ok(json!({
            "collection": base, "uploads": names.len(), "layers": seq.summary(),
            "frame_start": seq.frame_start, "frame_end": seq.frame_end, "stride": seq.output.stride,
            "elapsed_ms": round_ms(started.elapsed().as_secs_f64()*1000.0),
        }));
    }
    let frame = count(get(map, "frame").unwrap_or(&Value::Null), "frame")?;
    let layer = match option::<Layer>(map, "layer")? {
        Some(layer) => layer,
        None if !seq.layers.contains_key(&Layer::Liquid)
            && seq.layers.contains_key(&Layer::Vdb) =>
        {
            Layer::Vdb
        }
        None => Layer::Liquid,
    };
    if get(map, "object").is_none() {
        return Err(validation(
            "Missing target object",
            format!("Pass object: \"{DEFAULT_OUTPUT_OBJECT}\" or a mesh name."),
        ));
    }
    let object = output_name(map, "object")?;
    if layer == Layer::Vdb {
        let path = load_vdb_frame(ctx.engine, &seq, dir, &materials, &object, frame)?;
        let elapsed = started.elapsed();
        return Ok(json!({
            "object": object,
            "frame": frame,
            "layer": layer,
            "path": path.to_string_lossy().into_owned(),
            "elapsed_ms": round_ms(elapsed.as_secs_f64() * 1000.0),
        }));
    }
    let decoded;
    let (vertices, triangles, bounds, drops) = if layer == Layer::Liquid {
        let parts = seq.load_liquid_parts(dir, frame).map_err(fluid_error)?;
        let vertices = parts.surface.mesh.vertex_count();
        let triangles = parts.surface.mesh.triangle_count();
        let bounds = if parts.surface.mesh.positions.is_empty() {
            let centres: Vec<[f32; 3]> = parts.spheres.iter().map(|s| s.centre).collect();
            bounds(&centres)
        } else {
            bounds(&parts.surface.mesh.positions)
        };
        decoded = started.elapsed();
        let engine = &mut *ctx.engine;
        seek_frame(engine, &seq, &materials, &object, layer, frame, &parts.surface)?;
        let opts = UploadOptions::for_sequence(&seq, layer, frame);
        let drops_object = sync_ballistic_pointcloud(
            engine,
            &object,
            &parts.spheres,
            &parts.sphere_scalars,
            opts.mixed,
            opts.foam,
        )
        .map_err(|failure| error(text(failure)))?;
        let drops = if parts.spheres.is_empty() {
            None
        } else {
            Some((parts.spheres.len(), drops_object))
        };
        (vertices, triangles, bounds, drops)
    } else {
        let surface = seq.load(dir, layer, frame).map_err(fluid_error)?;
        let vertices = surface.mesh.vertex_count();
        let triangles = surface.mesh.triangle_count();
        let bounds = bounds(&surface.mesh.positions);
        decoded = started.elapsed();
        let engine = &mut *ctx.engine;
        seek_frame(engine, &seq, &materials, &object, layer, frame, &surface)?;
        remove_owned_ballistic_pointcloud(engine, &object)
            .map_err(|failure| error(text(failure)))?;
        (vertices, triangles, bounds, None)
    };
    let engine = &mut *ctx.engine;
    // Only what the uploaded mesh really carries is reported.
    let carried = mesh_attributes(engine, &object)?;
    let attributes: Vec<&str> = seq
        .attributes(layer)
        .into_iter()
        .filter(|name| carried.iter().any(|found| found == name))
        .collect();
    let elapsed = started.elapsed();
    let mut result = json!({
        "object":object, "frame":frame, "layer":layer, "vertices":vertices, "triangles":triangles,
        "attributes": attributes, "bounds":bounds, "uploads":1,
        "decode_ms":round_ms(decoded.as_secs_f64()*1000.0),
        "upload_ms":round_ms((elapsed-decoded).as_secs_f64()*1000.0),
        "elapsed_ms":round_ms(elapsed.as_secs_f64()*1000.0),
    });
    if let Some((count, drops_object)) = drops {
        result["ballistic_spheres"] = json!(count);
        result["drops_object"] = json!(drops_object);
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::super::super::testing::{self, Session};
    use super::super::synthetic::{self, Frame, Take};
    use super::*;
    use std::path::PathBuf;

    fn session(root: &Path) -> Session {
        Session::rooted(testing::factory(), root)
    }

    fn written(root: &Path, name: &str, seed: u64) -> Take {
        let dir = root.join(name);
        std::fs::create_dir_all(&dir).unwrap();
        synthetic::write(&dir, seed)
    }

    #[derive(serde::Serialize)]
    struct TestRainSample {
        streaks: u32,
        blake3: String,
    }

    #[derive(serde::Serialize)]
    struct TestRainSequence {
        version: u32,
        config: RainConfig,
        first: u32,
        last: u32,
        samples: Vec<TestRainSample>,
    }

    /// Write a two-frame RN01 cache with one then two streaks, without a solver or GPU.
    fn written_rain(root: &Path, name: &str) -> PathBuf {
        let dir = root.join(name);
        std::fs::create_dir_all(&dir).unwrap();
        let config = RainConfig::resolve(&json!({"drops": 16, "show_streaks": true})).unwrap();
        let mut samples = Vec::new();
        for (frame, count) in [(1u32, 1usize), (2, 2)] {
            let streaks: Vec<Streak> = (0..count)
                .map(|i| Streak {
                    head: [i as f32, 1.0, 2.0, 0.004],
                    tail: [i as f32, 0.0, 1.0, 0.8],
                    motion: [0.0, 0.0, -9.0, i as f32],
                })
                .collect();
            let mut bytes = Vec::new();
            for word in [
                u32::from_le_bytes(*b"RN01"),
                frame,
                streaks.len() as u32,
                0,
                0,
            ] {
                bytes.extend_from_slice(&word.to_le_bytes());
            }
            for streak in &streaks {
                for lane in streak.head.iter().chain(&streak.tail).chain(&streak.motion) {
                    bytes.extend_from_slice(&lane.to_le_bytes());
                }
            }
            std::fs::write(dir.join(format!("rain_{frame:04}.bin")), &bytes).unwrap();
            samples.push(TestRainSample {
                streaks: streaks.len() as u32,
                blake3: blake3::hash(&bytes).to_hex().to_string(),
            });
        }
        let sequence = TestRainSequence {
            version: 1,
            config,
            first: 1,
            last: 2,
            samples,
        };
        let digest = blake3::hash(&serde_json::to_vec(&sequence).unwrap()).to_hex();
        let index = json!({
            "sequence": serde_json::to_value(&sequence).unwrap(),
            "blake3": digest.to_string(),
        });
        std::fs::write(dir.join(RAIN_MANIFEST), serde_json::to_vec(&index).unwrap()).unwrap();
        dir
    }

    fn count(engine: &NativeEngine, kind: Kind) -> usize {
        engine.items(kind).len()
    }

    #[test]
    fn import_round_trip_is_exact_and_a_retake_replaces_the_take() {
        let root = tempfile::tempdir().unwrap();
        let mut session = session(root.path());
        let before = (
            count(&session.engine, Kind::Mesh),
            count(&session.engine, Kind::Action),
        );
        for (name, seed) in [("a", 7), ("b", 19), ("c", 4242)] {
            let take = written(root.path(), name, seed);
            for _ in 0..2 {
                let result = session
                    .run(
                        "fluid.import_sequence",
                        json!({"sequence_dir": name, "output_object": "Take"}),
                    )
                    .unwrap();
                let uploads = synthetic::assert_keyed(&session.engine, "Take", &take);
                assert_eq!(result["collection"], "Take");
                assert_eq!(result["uploads"], uploads);
                assert_eq!(result["frame_start"], take.frame_start);
                assert_eq!(result["frame_end"], take.frame_end);
                assert_eq!(result["stride"], take.stride);
                assert_eq!(result["layers"]["liquid"]["frames"], take.liquid.len());
                assert_eq!(result["layers"]["spray"]["frames"], take.spray.len());
                // Nothing of an earlier take is left behind: one mesh and one action per
                // object.
                assert_eq!(count(&session.engine, Kind::Mesh), before.0 + uploads);
                assert_eq!(count(&session.engine, Kind::Action), before.1 + uploads);
            }
        }
        // The document reopens with the same take.
        let take = written(root.path(), "c2", 4242);
        let reopened = NativeEngine::from_bytes(session.engine.exact_save()).unwrap();
        synthetic::assert_keyed(&reopened, "Take", &take);
    }

    #[test]
    fn keyed_samples_show_on_their_own_frames_as_the_scene_seeks() {
        let root = tempfile::tempdir().unwrap();
        let mut session = session(root.path());
        let take = (1..)
            .map(|seed| {
                std::fs::remove_dir_all(root.path().join("take")).ok();
                written(root.path(), "take", seed)
            })
            .find(|take| take.stride > 1 && take.liquid.len() > 2)
            .unwrap();
        session
            .run(
                "fluid.import_sequence",
                json!({"sequence_dir": "take", "output_object": "Take"}),
            )
            .unwrap();
        let before = session.engine.exact_save().to_vec();
        let start = session.engine.frame();
        for frame in take.frame_start.saturating_sub(1)..=take.frame_end + 1 {
            session.engine.frame_set(frame as i32).unwrap();
            for layer in [Layer::Liquid, Layer::Spray] {
                for sample in take.track(layer) {
                    if sample.positions.is_empty() {
                        continue;
                    }
                    let name = format!("Take.{}.{:04}", layer.name(), sample.frame);
                    let after = (sample.frame + take.stride).min(take.frame_end + 1);
                    let plays = (sample.frame..after).contains(&frame);
                    // What a render of this frame draws: the sample that plays, alone.
                    let shown = session.engine.evaluated_mesh_named(&name).unwrap();
                    assert_eq!(shown.visibility != 0, plays, "{name} at frame {frame}");
                }
            }
        }
        session.engine.frame_set(start).unwrap();
        assert_eq!(session.engine.exact_save(), before);

        // A mesh that frames are loaded into keeps the visibility its user keyed: hidden
        // on the take's first frame, shown from the next one on.
        let first = take.frame_start + 1;
        let load = |session: &mut Session, frame: u32| {
            session
                .run(
                    "fluid.load_sequence_frame",
                    json!({"sequence_dir": "take", "frame": frame, "object": "Proxy"}),
                )
                .unwrap();
        };
        load(&mut session, first);
        for (hidden, frame) in [(true, first - 1), (false, first)] {
            let proxy = session.engine.find(Kind::Object, "Proxy").unwrap();
            for property in VISIBILITY {
                session.engine.set_bool(proxy, property, hidden).unwrap();
                session
                    .engine
                    .keyframe_insert(proxy, property, -1, Some(f64::from(frame)))
                    .unwrap();
            }
        }
        for frame in [first - 1, first, take.frame_end] {
            session.engine.frame_set(frame as i32).unwrap();
            load(&mut session, frame);
            let sample = take.sample(Layer::Liquid, frame).unwrap();
            synthetic::assert_geometry(&session.engine, "Proxy", sample);
            let shown = session.engine.evaluated_mesh_named("Proxy").unwrap();
            assert_eq!(shown.visibility != 0, frame >= first, "frame {frame}");
        }
    }
    #[test]
    fn seeking_loads_any_frame_of_any_layer_exactly() {
        let root = tempfile::tempdir().unwrap();
        let mut session = session(root.path());
        // The first seed whose take holds samples over several frames.
        let take = (1..)
            .map(|seed| {
                std::fs::remove_dir_all(root.path().join("take")).ok();
                written(root.path(), "take", seed)
            })
            .find(|take| take.stride > 1 && take.liquid.len() > 2)
            .unwrap();
        for layer in [Layer::Liquid, Layer::Spray] {
            // Back to front, so consecutive seeks change the topology of one object.
            for frame in (take.frame_start..=take.frame_end).rev() {
                let expected = take.sample(layer, frame).unwrap();
                let object = format!("Seek.{}", layer.name());
                let result = session
                    .run(
                        "fluid.load_sequence_frame",
                        json!({"sequence_dir": "take", "layer": layer.name(), "frame": frame,
                            "object": object}),
                    )
                    .unwrap();
                synthetic::assert_geometry(&session.engine, &object, expected);
                assert_eq!(result["object"], object.as_str());
                assert_eq!(result["frame"], frame);
                assert_eq!(result["layer"], layer.name());
                assert_eq!(result["vertices"], expected.positions.len());
                assert_eq!(result["triangles"], expected.triangles.len());
                assert_eq!(result["uploads"], 1);
                assert_eq!(result["bounds"], json!(bounds(&expected.positions)));
                // The mesh carries its solved point attributes and reports them.
                let carried = mesh_attributes(&session.engine, &object).unwrap();
                let sequence = Sequence::open(&root.path().join("take")).unwrap();
                let named = sequence.attributes(layer);
                assert!(named.contains(&"velocity"));
                if expected.positions.is_empty() {
                    assert_eq!(result["attributes"], json!([]));
                } else {
                    let present: Vec<&str> = named
                        .iter()
                        .copied()
                        .filter(|name| carried.iter().any(|found| found == name))
                        .collect();
                    assert!(present.contains(&"velocity"), "{present:?}");
                    assert_eq!(result["attributes"], json!(present));
                }
                assert!(
                    carried.iter().any(|found| found == "position"),
                    "{carried:?}"
                );
            }
        }
        // One mesh per target, however often it was replaced, and the
        // object's mesh datablock keeps its name across topology swaps.
        assert_eq!(count(&session.engine, Kind::Mesh), 1 + 2);
        let liquid = session.engine.find(Kind::Object, "Seek.liquid").unwrap();
        let mesh = session.engine.ptr(liquid, "data").unwrap().unwrap();
        let mesh_name = session.engine.value(mesh).unwrap().id_name().to_owned();
        assert_eq!(mesh_name, "Seek.liquid");
        // The default layer is the liquid.
        let result = session
            .run(
                "fluid.load_sequence_frame",
                json!({"sequence_dir": "take", "frame": take.frame_start, "object": "Default"}),
            )
            .unwrap();
        assert_eq!(result["layer"], "liquid");
        synthetic::assert_geometry(&session.engine, "Default", &take.liquid[0]);
    }

    #[test]
    fn rain_json_imports_and_seeks_cleanly() {
        let root = tempfile::tempdir().unwrap();
        let mut session = session(root.path());
        written_rain(root.path(), "rain");
        let imported = session
            .run(
                "fluid.import_sequence",
                json!({"sequence_dir": "rain", "output_object": "RainTake"}),
            )
            .unwrap();
        assert_eq!(imported["collection"], "RainTake");
        assert_eq!(imported["uploads"], 2);
        assert_eq!(imported["frame_start"], 1);
        assert_eq!(imported["frame_end"], 2);
        assert_eq!(imported["streaks"], 3);
        assert_eq!(imported["triangles"], 6);
        assert_eq!(imported["layers"]["rain"]["frames"], 2);
        let first = "RainTake.rain.0001";
        let carried = mesh_attributes(&session.engine, first).unwrap();
        assert!(
            carried.iter().any(|name| name == "rain_weight"),
            "{carried:?}"
        );
        assert!(
            carried.iter().any(|name| name == "rain_kind"),
            "{carried:?}"
        );
        let handle = session.engine.find(Kind::Object, first).unwrap();
        let geometry = session.engine.mesh_geometry(handle).unwrap();
        assert_eq!(geometry.positions.len(), 4);
        assert_eq!(geometry.corner_verts.len(), 6);

        let seek = |session: &mut Session, frame: u32, object: &str| {
            session
                .run(
                    "fluid.load_sequence_frame",
                    json!({"sequence_dir": "rain", "frame": frame, "object": object}),
                )
                .unwrap()
        };
        let result = seek(&mut session, 2, "RainSeek");
        assert_eq!(result["layer"], "rain");
        assert_eq!(result["vertices"], 8);
        assert_eq!(result["triangles"], 4);
        assert_eq!(result["attributes"], json!(["rain_weight", "rain_kind"]));
        assert!(result["bounds"].is_array());
        let result = seek(&mut session, 1, "RainSeek");
        assert_eq!(result["vertices"], 4);
        assert_eq!(result["triangles"], 2);
        let handle = session.engine.find(Kind::Object, "RainSeek").unwrap();
        let attributes = session.engine.mesh_attributes(handle).unwrap();
        for name in ["rain_weight", "rain_kind"] {
            let attribute = attributes
                .iter()
                .find(|attribute| attribute.name == name)
                .unwrap_or_else(|| panic!("missing {name}: {attributes:?}"));
            assert_eq!(attribute.len, 4);
        }
        let error = session
            .run(
                "fluid.load_sequence_frame",
                json!({"sequence_dir": "rain", "frame": 1, "object": "RainSeek",
                    "layer": "shallow_water"}),
            )
            .unwrap_err();
        assert_eq!(error.code, ErrorCode::ValidationError);
        assert!(
            error.message.contains("Unavailable rain layer"),
            "{error:?}"
        );
        let error = session
            .run(
                "fluid.load_sequence_frame",
                json!({"sequence_dir": "rain", "frame": 9, "object": "RainSeek"}),
            )
            .unwrap_err();
        assert_eq!(error.code, ErrorCode::ValidationError);
        assert!(
            error.message.contains("outside the rain sequence"),
            "{error:?}"
        );
    }

    #[test]
    fn a_failed_import_or_seek_names_the_problem_and_leaves_the_document_alone() {
        let root = tempfile::tempdir().unwrap();
        let mut session = session(root.path());
        let take = written(root.path(), "take", 11);
        let before = session.engine.exact_save().to_vec();
        let seek = |extra: Value| {
            let mut params = json!({"sequence_dir": "take", "frame": take.frame_start,
                "object": "Seek"});
            for (key, value) in extra.as_object().unwrap() {
                params[key] = value.clone();
            }
            params
        };
        let cases = [
            (
                "fluid.load_sequence_frame",
                seek(json!({"frame": take.frame_end + 1})),
                ErrorCode::ValidationError,
                "not a playable liquid frame",
            ),
            (
                "fluid.load_sequence_frame",
                seek(json!({"layer": "lava"})),
                ErrorCode::ValidationError,
                "Invalid layer",
            ),
            (
                "fluid.load_sequence_frame",
                seek(json!({"layer": "vdb"})),
                ErrorCode::ValidationError,
                "not a playable vdb frame",
            ),
            (
                "fluid.load_sequence_frame",
                seek(json!({"layer": "thin_film"})),
                ErrorCode::ValidationError,
                "no thin_film frame",
            ),
            (
                "fluid.load_sequence_frame",
                seek(json!({"frame": -1})),
                ErrorCode::ValidationError,
                "frame",
            ),
            (
                "fluid.load_sequence_frame",
                json!({"sequence_dir": "take", "frame": take.frame_start}),
                ErrorCode::ValidationError,
                "Missing target object",
            ),
            (
                "fluid.load_sequence_frame",
                json!({"frame": take.frame_start, "object": "Seek"}),
                ErrorCode::ValidationError,
                "Missing sequence_dir",
            ),
            (
                "fluid.load_sequence_frame",
                seek(json!({"sequence_dir": "nowhere"})),
                ErrorCode::ValidationError,
                "sequence.json",
            ),
            (
                "fluid.load_sequence_frame",
                seek(json!({"object": "Camera"})),
                ErrorCode::InvalidState,
                "'Camera' must be a mesh",
            ),
            (
                "fluid.load_sequence_frame",
                seek(json!({"materials": {"liquid": "Nope"}})),
                ErrorCode::InvalidState,
                "material 'Nope' not found",
            ),
            (
                "fluid.import_sequence",
                json!({"sequence_dir": "take", "output_object": " "}),
                ErrorCode::ValidationError,
                "Invalid 'output_object'",
            ),
            (
                "fluid.import_sequence",
                json!({"sequence_dir": "take", "materials": {"spray": "Nope"}}),
                ErrorCode::InvalidState,
                "material 'Nope' not found",
            ),
        ];
        for (command, params, code, needle) in cases {
            let error = session.run(command, params.clone()).unwrap_err();
            assert_eq!(error.code, code, "{params}: {error:?}");
            assert!(error.message.contains(needle), "{params}: {error:?}");
            assert_eq!(session.engine.exact_save(), before, "{params}");
        }

        // A collection or an object of the take's name that this module did not publish.
        scene::ensure_collection(&mut session.engine, "Theirs").unwrap();
        let named = session.engine.exact_save().to_vec();
        let error = session
            .run(
                "fluid.import_sequence",
                json!({"sequence_dir": "take", "output_object": "Theirs"}),
            )
            .unwrap_err();
        assert_eq!(error.code, ErrorCode::InvalidState);
        assert!(
            error.message.contains("collection 'Theirs' is in use"),
            "{error:?}"
        );
        assert_eq!(session.engine.exact_save(), named);
        let first = take
            .liquid
            .iter()
            .find(|f| !f.positions.is_empty())
            .unwrap();
        let squatter = format!("Take.liquid.{:04}", first.frame);
        scene::upload_triangles(
            &mut session.engine,
            &squatter,
            &[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
            &[[0, 1, 2]],
            false,
        )
        .unwrap();
        let named = session.engine.exact_save().to_vec();
        let error = session
            .run(
                "fluid.import_sequence",
                json!({"sequence_dir": "take", "output_object": "Take"}),
            )
            .unwrap_err();
        assert!(
            error
                .message
                .contains(&format!("object '{squatter}' is in use")),
            "{error:?}"
        );
        assert_eq!(session.engine.exact_save(), named);

        // A damaged sample fails the import before the scene changes, and the seek of
        // that frame; a damaged manifest fails both.
        let file = root
            .path()
            .join("take")
            .join(Layer::Liquid.file(first.frame));
        let mut bytes = std::fs::read(&file).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0x40;
        std::fs::write(&file, &bytes).unwrap();
        let error = session
            .run(
                "fluid.import_sequence",
                json!({"sequence_dir": "take", "output_object": "Fresh"}),
            )
            .unwrap_err();
        assert_eq!(error.code, ErrorCode::InvalidState);
        assert!(error.message.contains("checksum mismatch"), "{error:?}");
        assert_eq!(session.engine.exact_save(), named);
        let error = session
            .run(
                "fluid.load_sequence_frame",
                seek(json!({"frame": first.frame})),
            )
            .unwrap_err();
        assert_eq!(error.code, ErrorCode::ValidationError);
        assert!(error.message.contains("checksum mismatch"), "{error:?}");
        std::fs::remove_file(&file).unwrap();
        let error = session
            .run(
                "fluid.load_sequence_frame",
                seek(json!({"frame": first.frame})),
            )
            .unwrap_err();
        assert!(
            error.message.contains(&Layer::Liquid.file(first.frame)),
            "{error:?}"
        );
        let manifest = root.path().join("take").join(super::super::MANIFEST);
        let text = std::fs::read_to_string(&manifest).unwrap();
        std::fs::write(&manifest, text.replace("synthetic-11", "synthetic-12")).unwrap();
        for command in ["fluid.import_sequence", "fluid.load_sequence_frame"] {
            let error = session.run(command, seek(json!({}))).unwrap_err();
            assert_eq!(error.code, ErrorCode::ValidationError);
            assert!(
                error.message.contains("manifest checksum mismatch"),
                "{error:?}"
            );
        }
        // The host decides what may be read; its refusal names the key.
        let error = session
            .run(
                "fluid.import_sequence",
                json!({"sequence_dir": "../outside"}),
            )
            .unwrap_err();
        assert_eq!(error.code, ErrorCode::ValidationError);
        assert!(
            error.message.starts_with("sequence_dir '../outside': "),
            "{error:?}"
        );
    }

    #[test]
    fn layers_take_named_user_and_automatic_materials() {
        let root = tempfile::tempdir().unwrap();
        let mut session = session(root.path());
        let take = written(root.path(), "take", 7);
        let frame = take
            .liquid
            .iter()
            .find(|f| !f.positions.is_empty())
            .unwrap();
        let slot = |engine: &NativeEngine, object: &str| -> Option<String> {
            let handle = engine.find(Kind::Object, object).unwrap();
            let material = engine
                .material_slots(handle)
                .unwrap()
                .into_iter()
                .flatten()
                .next()?;
            Some(engine.value(material).unwrap().id_name().to_owned())
        };
        let seek = |extra: Value| {
            let mut params = json!({"sequence_dir": "take", "frame": frame.frame,
                "object": "Seek"});
            for (key, value) in extra.as_object().unwrap() {
                params[key] = value.clone();
            }
            params
        };
        // The synthetic take turns automatic materials off.
        session
            .run("fluid.load_sequence_frame", seek(json!({})))
            .unwrap();
        assert_eq!(slot(&session.engine, "Seek"), None);
        // Asking for them builds the look once and tags it: the Principled surface has the
        // look's values and the volume node its absorption and scattering coefficients.
        for (object, preset) in [("Seek", None), ("Mercury", Some("mercury"))] {
            let mut params = seek(json!({"auto_material": true, "object": object}));
            let mut sequence = Sequence::open(&root.path().join("take")).unwrap();
            if let Some(preset) = preset {
                params["preset"] = json!(preset);
                sequence.look = Some(preset.to_owned());
            }
            let look = material::resolved_look(&sequence).unwrap();
            session.run("fluid.load_sequence_frame", params).unwrap();
            let name = slot(&session.engine, object).unwrap();
            assert!(name.starts_with("BA Fluid p1 · "), "{name}");
            let material = session.engine.find(Kind::Material, &name).unwrap();
            assert_eq!(
                session
                    .engine
                    .idprop_get(material, "baku_fluid_graph")
                    .unwrap(),
                json!(name)
            );
            let tree = session.engine.node_tree(material).unwrap().unwrap();
            let socket = |node: &str, name: &str| -> Value {
                let node = session.engine.find_node(tree, node).unwrap();
                let socket = session.engine.find_socket(node, name).unwrap();
                session.engine.get_json(socket, "default_value").unwrap()
            };
            let floats = |value: Value| -> Vec<f32> { serde_json::from_value(value).unwrap() };
            assert_eq!(socket("Principled BSDF", "IOR"), json!(look.ior));
            assert_eq!(
                socket("Principled BSDF", "Roughness"),
                json!(look.roughness)
            );
            assert_eq!(
                socket("Principled BSDF", "Coat Weight"),
                json!(look.coat_weight)
            );
            let transmission = if look.clear_fraction < 1.0 {
                look.clear_fraction
            } else {
                look.transmission_weight
            };
            assert_eq!(
                socket("Principled BSDF", "Transmission Weight"),
                json!(transmission)
            );
            let density = socket("Medium", "Density").as_f64().unwrap() as f32;
            let color = floats(socket("Medium", "Color"));
            for channel in 0..3 {
                let absorb =
                    (1.0 - look.volume_absorption_color[channel]) * look.volume_absorption_density;
                let scatter = look.volume_scatter_color[channel] * look.volume_scatter_density;
                let (got_absorb, got_scatter) = if look.volume_scatter_density > 0.0 {
                    let tint = floats(socket("Medium", "Absorption Color"));
                    (
                        (1.0 - color[channel]) * (1.0 - tint[channel].sqrt()) * density,
                        color[channel] * density,
                    )
                } else {
                    ((1.0 - color[channel]) * density, 0.0)
                };
                let close = |got: f32, want: f32| (got - want).abs() <= 1e-4 * want.abs().max(1.0);
                assert!(close(got_absorb, absorb), "{name}: {got_absorb} {absorb}");
                assert!(
                    close(got_scatter, scatter),
                    "{name}: {got_scatter} {scatter}"
                );
            }
            assert!(session.engine.links(tree).unwrap().len() >= 2, "{name}");
        }
        let materials = count(&session.engine, Kind::Material);
        session
            .run(
                "fluid.load_sequence_frame",
                seek(json!({"auto_material": true})),
            )
            .unwrap();
        assert_eq!(count(&session.engine, Kind::Material), materials);
        // A material the request names wins over the managed one, and stays as the
        // user's look on later seeks.
        session.engine.create(Kind::Material, "Mine").unwrap();
        session
            .run(
                "fluid.load_sequence_frame",
                seek(json!({"auto_material": true, "materials": {"liquid": "Mine"}})),
            )
            .unwrap();
        assert_eq!(slot(&session.engine, "Seek").as_deref(), Some("Mine"));
        session
            .run(
                "fluid.load_sequence_frame",
                seek(json!({"auto_material": true})),
            )
            .unwrap();
        assert_eq!(slot(&session.engine, "Seek").as_deref(), Some("Mine"));
        synthetic::assert_geometry(&session.engine, "Seek", frame);
        // A keyed import binds per layer: the named material on the liquid, the droplet
        // look on spray. A retake keeps a look the user put on one sample.
        session
            .run(
                "fluid.import_sequence",
                json!({"sequence_dir": "take", "output_object": "Take", "auto_material": true,
                    "materials": {"liquid": "Mine"}}),
            )
            .unwrap();
        let liquid = format!("Take.liquid.{:04}", frame.frame);
        assert_eq!(slot(&session.engine, &liquid).as_deref(), Some("Mine"));
        let drops: &Frame = take.spray.iter().find(|f| !f.positions.is_empty()).unwrap();
        let spray = format!("Take.spray.{:04}", drops.frame);
        let droplets = slot(&session.engine, &spray).unwrap();
        assert!(droplets.starts_with("BA drops p1 · "), "{droplets}");
        let handle = session.engine.find(Kind::Object, &spray).unwrap();
        let mine = session.engine.find(Kind::Material, "Mine").unwrap();
        session
            .engine
            .set_material_slot(handle, 0, Some(mine))
            .unwrap();
        session
            .run(
                "fluid.import_sequence",
                json!({"sequence_dir": "take", "output_object": "Take", "auto_material": true}),
            )
            .unwrap();
        assert_eq!(slot(&session.engine, &spray).as_deref(), Some("Mine"));
        assert_eq!(slot(&session.engine, &liquid).as_deref(), Some("Mine"));
        synthetic::assert_keyed(&session.engine, "Take", &take);
    }

    #[test]
    fn synthetic_sequences_read_back_as_written_for_many_seeds() {
        let root = tempfile::tempdir().unwrap();
        let mut strides = std::collections::BTreeSet::new();
        let mut empty = 0;
        for seed in 0..96 {
            let take = written(root.path(), &format!("s{seed}"), seed);
            let dir = root.path().join(format!("s{seed}"));
            Sequence::open(&dir).unwrap().verify(&dir, None).unwrap();
            let read = synthetic::read(&dir);
            assert_eq!(read.liquid, take.liquid, "seed {seed}");
            assert_eq!(read.spray, take.spray, "seed {seed}");
            assert_eq!(
                (read.frame_start, read.frame_end, read.stride),
                (take.frame_start, take.frame_end, take.stride)
            );
            strides.insert(take.stride);
            empty += take
                .liquid
                .iter()
                .filter(|f| f.positions.is_empty())
                .count();
        }
        assert_eq!(strides.len(), 3);
        assert!(empty > 10, "{empty} empty samples");
        // Through the engine: one held frame of each layer for a spread of seeds.
        let mut session = session(root.path());
        for seed in (0..96).step_by(7) {
            let take = synthetic::read(&root.path().join(format!("s{seed}")));
            for layer in [Layer::Liquid, Layer::Spray] {
                let frame = take.frame_end;
                session
                    .run(
                        "fluid.load_sequence_frame",
                        json!({"sequence_dir": format!("s{seed}"), "layer": layer.name(),
                            "frame": frame, "object": format!("Seek.{}", layer.name())}),
                    )
                    .unwrap();
                synthetic::assert_geometry(
                    &session.engine,
                    &format!("Seek.{}", layer.name()),
                    take.sample(layer, frame).unwrap(),
                );
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_sequence_dir_that_links_out_of_the_root_is_refused() {
        let root = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let take = synthetic::write(outside.path(), 11);
        std::os::unix::fs::symlink(outside.path(), root.path().join("link")).unwrap();
        // The same take reached through a link that stays inside the root is read.
        written(root.path(), "real", 11);
        std::os::unix::fs::symlink(root.path().join("real"), root.path().join("near")).unwrap();
        let mut session = session(root.path());
        let before = session.engine.exact_save().to_vec();
        for (command, params) in [
            (
                "fluid.import_sequence",
                json!({"sequence_dir": "link", "output_object": "Take"}),
            ),
            (
                "fluid.load_sequence_frame",
                json!({"sequence_dir": "link", "frame": take.frame_start, "object": "Seek"}),
            ),
            (
                "fluid.load_sequence_frame",
                json!({"sequence_dir": "link/../link", "frame": take.frame_start,
                    "object": "Seek"}),
            ),
        ] {
            let error = session.run(command, params.clone()).unwrap_err();
            assert_eq!(
                error.code,
                ErrorCode::ValidationError,
                "{params}: {error:?}"
            );
            assert!(
                error.message.starts_with("sequence_dir 'link"),
                "{params}: {error:?}"
            );
            assert!(error.message.contains("outside the root"), "{error:?}");
            assert_eq!(session.engine.exact_save(), before, "{params}");
        }
        session
            .run(
                "fluid.load_sequence_frame",
                json!({"sequence_dir": "near", "frame": take.frame_start, "object": "Seek"}),
            )
            .unwrap();
        synthetic::assert_geometry(&session.engine, "Seek", &take.liquid[0]);
    }

    #[test]
    fn a_take_linked_into_another_scene_is_not_replaced() {
        let root = tempfile::tempdir().unwrap();
        let mut session = session(root.path());
        let take = written(root.path(), "take", 7);
        let import = json!({"sequence_dir": "take", "output_object": "Take"});
        session
            .run("fluid.import_sequence", import.clone())
            .unwrap();
        let sample = take
            .liquid
            .iter()
            .find(|f| !f.positions.is_empty())
            .unwrap();
        let sample = format!("Take.liquid.{:04}", sample.frame);
        let active = session.engine.active_scene().unwrap();
        let active = session.engine.value(active).unwrap().id_name().to_owned();
        session.engine.create(Kind::Scene, "Other").unwrap();
        let other_master = |engine: &NativeEngine| {
            let other = engine.find(Kind::Scene, "Other").unwrap();
            engine.ptr(other, "master_collection").unwrap().unwrap()
        };
        let scene_now = session.engine.active_scene().unwrap();
        assert_eq!(
            session.engine.value(scene_now).unwrap().id_name(),
            active.as_str()
        );
        let unlinked = session.engine.checkpoint();

        // The other scene shows one object of the take.
        let object = session.engine.find(Kind::Object, &sample).unwrap();
        let master = other_master(&session.engine);
        session.engine.link_object(master, object).unwrap();
        let linked = session.engine.exact_save().to_vec();
        let error = session
            .run("fluid.import_sequence", import.clone())
            .unwrap_err();
        assert_eq!(error.code, ErrorCode::InvalidState);
        assert!(
            error.message.contains("collection 'Take' is in use"),
            "{error:?}"
        );
        assert_eq!(session.engine.exact_save(), linked);

        // The other scene shows the whole collection.
        session.engine.restore(&unlinked).unwrap();
        let collection = session.engine.find(Kind::Collection, "Take").unwrap();
        let master = other_master(&session.engine);
        session.engine.link_child(master, collection).unwrap();
        let linked = session.engine.exact_save().to_vec();
        let error = session
            .run("fluid.import_sequence", import.clone())
            .unwrap_err();
        assert!(
            error.message.contains("collection 'Take' is in use"),
            "{error:?}"
        );
        assert_eq!(session.engine.exact_save(), linked);

        // With a second scene that does not use the take, a retake replaces it.
        session.engine.restore(&unlinked).unwrap();
        session.run("fluid.import_sequence", import).unwrap();
        synthetic::assert_keyed(&session.engine, "Take", &take);
    }

    #[test]
    fn a_retake_leaves_an_action_that_something_else_still_uses() {
        let root = tempfile::tempdir().unwrap();
        let mut session = session(root.path());
        let take = written(root.path(), "take", 7);
        let import = json!({"sequence_dir": "take", "output_object": "Take"});
        session
            .run("fluid.import_sequence", import.clone())
            .unwrap();
        let sample = take
            .liquid
            .iter()
            .find(|f| !f.positions.is_empty())
            .unwrap();
        let shared = format!("Take.liquid.{:04}Action", sample.frame);
        // Point the light's animation at the visibility action of one sample.
        let engine = &mut session.engine;
        let light = engine.find(Kind::Light, "Light").unwrap();
        engine
            .keyframe_insert(light, "energy", -1, Some(1.0))
            .unwrap();
        let light = engine.find(Kind::Light, "Light").unwrap();
        let adt = engine.ptr(light, "animation_data").unwrap().unwrap();
        let action = engine.find(Kind::Action, &shared).unwrap();
        engine.set_ptr(adt, "action", Some(action)).unwrap();
        let light = engine.find(Kind::Light, "Light").unwrap();
        let used = engine.value(light).unwrap().follow("adt").unwrap();
        assert_eq!(used.follow("action").unwrap().id_name(), shared.as_str());

        session.run("fluid.import_sequence", import).unwrap();
        // The new samples have their own actions; the one the light uses is still there.
        let engine = &session.engine;
        let light = engine.find(Kind::Light, "Light").unwrap();
        let used = engine.value(light).unwrap().follow("adt").unwrap();
        assert_eq!(used.follow("action").unwrap().id_name(), shared.as_str());
        synthetic::assert_keyed(engine, "Take", &take);
    }

    #[test]
    fn a_retake_keeps_fake_user_meshes_and_actions() {
        let root = tempfile::tempdir().unwrap();
        let mut session = session(root.path());
        let take = written(root.path(), "take", 7);
        let import = json!({"sequence_dir":"take","output_object":"Take"});
        session
            .run("fluid.import_sequence", import.clone())
            .unwrap();
        let frame = take
            .liquid
            .iter()
            .find(|f| !f.positions.is_empty())
            .unwrap()
            .frame;
        let object = session
            .engine
            .find(Kind::Object, &format!("Take.liquid.{frame:04}"))
            .unwrap();
        let mesh = session.engine.ptr(object, "data").unwrap().unwrap();
        let adt = session
            .engine
            .ptr(object, "animation_data")
            .unwrap()
            .unwrap();
        let action = session.engine.ptr(adt, "action").unwrap().unwrap();
        for id in [mesh, action] {
            session.engine.set_bool(id, "use_fake_user", true).unwrap();
        }
        session.run("fluid.import_sequence", import).unwrap();
        for id in [mesh, action] {
            let kept = session
                .engine
                .document()
                .get(id.old())
                .expect("protected datablock");
            assert_ne!(kept.int("id.flag") & 512, 0);
        }
    }

    /// A sequence with one empty thin-film sample and the look `look`, without files.
    fn thin_film_sequence(look: &str) -> Sequence {
        serde_json::from_value(json!({
            "version": 9, "recipe": "thin", "frame_start": 1, "frame_end": 1,
            "output": {"layers": null, "preroll": 0, "stride": 1, "include_velocity": true,
                "no_mesh": false, "sidecar": null},
            "fps": 24.0, "resolution": [16, 16, 16],
            "domain_min": [-1.0, -1.0, 0.0], "domain_max": [1.0, 1.0, 2.0],
            "thin_film": ba_fluid_gpu::thin_film::ThinFilmConfig::default(),
            "shallow_water": null, "look": look,
            "layers": {"thin_film": [
                {"frame": 1, "vertices": 0, "triangles": 0, "bytes": 0, "blake3": ""}
            ]},
        }))
        .unwrap()
    }

    #[test]
    fn a_users_material_outranks_the_automatic_thin_film() {
        let mut engine = testing::factory();
        let slot = |engine: &NativeEngine, object: &str| -> Option<String> {
            let handle = engine.find(Kind::Object, object).unwrap();
            let material = engine
                .material_slots(handle)
                .unwrap()
                .into_iter()
                .flatten()
                .next()?;
            Some(engine.value(material).unwrap().id_name().to_owned())
        };
        let none = BTreeMap::new();
        let film = Surface::default();
        // Blood is turbid, so its film has a material of its own; water's film shares
        // the body's.
        for (look, prefix) in [
            ("arterial_blood", "BA Fluid p1 thin · "),
            ("water", "BA Fluid p1 · "),
        ] {
            let seq = thin_film_sequence(look);
            let object = format!("Film.{look}");
            seek(&mut engine, &seq, &none, &object, Layer::ThinFilm, &film).unwrap();
            let automatic = slot(&engine, &object).unwrap();
            assert!(automatic.starts_with(prefix), "{automatic}");

            // A material the user put on the object survives the next seek.
            engine.create(Kind::Material, "Mine").ok();
            let handle = engine.find(Kind::Object, &object).unwrap();
            let mine = engine.find(Kind::Material, "Mine").unwrap();
            engine.set_material_slot(handle, 0, Some(mine)).unwrap();
            seek(&mut engine, &seq, &none, &object, Layer::ThinFilm, &film).unwrap();
            assert_eq!(slot(&engine, &object).as_deref(), Some("Mine"), "{look}");

            // A material the request names for the layer replaces it.
            engine.create(Kind::Material, "Asked").ok();
            let asked = BTreeMap::from([(Layer::ThinFilm, "Asked".to_owned())]);
            seek(&mut engine, &seq, &asked, &object, Layer::ThinFilm, &film).unwrap();
            assert_eq!(slot(&engine, &object).as_deref(), Some("Asked"), "{look}");
        }
    }

    #[test]
    fn a_managed_material_is_found_again_beside_a_users_namesake() {
        let root = tempfile::tempdir().unwrap();
        let mut session = session(root.path());
        let take = written(root.path(), "take", 7);
        let seek = json!({"sequence_dir": "take", "frame": take.frame_start, "object": "Seek",
            "auto_material": true});
        session
            .run("fluid.load_sequence_frame", seek.clone())
            .unwrap();
        let managed: Vec<String> = session
            .engine
            .items(Kind::Material)
            .into_iter()
            .map(|material| session.engine.value(material).unwrap().id_name().to_owned())
            .filter(|name| name.starts_with("BA Fluid p1 · "))
            .collect();
        assert_eq!(managed.len(), 1, "{managed:?}");
        // The user makes that material their own: without the tag it is no longer managed.
        let material = session.engine.find(Kind::Material, &managed[0]).unwrap();
        session
            .engine
            .idprop_remove(material, "baku_fluid_graph")
            .unwrap();
        let object = session.engine.find(Kind::Object, "Seek").unwrap();
        session.engine.remove_material_slot(object, 0).unwrap();
        // The next seek builds one managed material beside it, and later seeks reuse it.
        session
            .run("fluid.load_sequence_frame", seek.clone())
            .unwrap();
        let materials = count(&session.engine, Kind::Material);
        let object = session.engine.find(Kind::Object, "Seek").unwrap();
        let bound = session.engine.material_slots(object).unwrap()[0].unwrap();
        let bound = session.engine.value(bound).unwrap().id_name().to_owned();
        assert_ne!(bound, managed[0]);
        for _ in 0..2 {
            session
                .run("fluid.load_sequence_frame", seek.clone())
                .unwrap();
        }
        assert_eq!(count(&session.engine, Kind::Material), materials);
        let object = session.engine.find(Kind::Object, "Seek").unwrap();
        let again = session.engine.material_slots(object).unwrap()[0].unwrap();
        assert_eq!(
            session.engine.value(again).unwrap().id_name(),
            bound.as_str()
        );
    }

    fn written_ballistic(root: &Path, name: &str) -> (PathBuf, Vec<BallisticSphere>) {
        use ba_fluid_gpu::export::{BfluidFrame, BfluidWriteOptions, write_bfluid_v2_bytes};
        use ba_fluid_gpu::mesher::{
            BALLISTIC_SPHERE_TRIANGLES, BALLISTIC_SPHERE_VERTICES, FluidMesh,
        };
        use ba_fluid_gpu::sequence::encode_scalars_v2_bytes;
        let dir = root.join(name);
        std::fs::create_dir_all(&dir).unwrap();
        let spheres = vec![
            BallisticSphere {
                centre: [0.5, 0.25, 0.75],
                radius: 0.04,
                velocity: [1.0, -2.0, 0.5],
            },
            BallisticSphere {
                centre: [1.5, -0.5, 0.25],
                radius: 0.03,
                velocity: [-0.5, 0.25, 3.0],
            },
            BallisticSphere {
                centre: [-0.25, 0.75, 1.25],
                radius: 0.05,
                velocity: [0.0, 1.5, -1.0],
            },
        ];
        let mesh = || FluidMesh {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            velocities: vec![[0.25, 0.5, -0.75]; 3],
            indices: vec![0, 1, 2],
            ..Default::default()
        };
        let empty: &[BallisticSphere] = &[];
        let mut rows = Vec::new();
        for (frame, frame_spheres) in [(1u32, spheres.as_slice()), (2u32, empty)] {
            let frame_data = BfluidFrame {
                frame,
                mesh: mesh(),
                whitewater: vec![],
            };
            let bytes = write_bfluid_v2_bytes(
                &frame_data,
                frame_spheres,
                &BfluidWriteOptions::lossless(),
            )
            .unwrap();
            std::fs::write(dir.join(Layer::Liquid.file(frame)), &bytes).unwrap();
            let compact = 3 + frame_spheres.len();
            let columns: Vec<(&'static str, Vec<f32>)> = [
                ("foam_density", 0.1f32),
                ("foam_edge", 0.2f32),
                ("foam_age", 0.3f32),
            ]
            .into_iter()
            .map(|(column, base)| {
                (
                    column,
                    (0..compact)
                        .map(|i| base + i as f32 * 0.05)
                        .collect::<Vec<f32>>(),
                )
            })
            .collect();
            let scalar_bytes = encode_scalars_v2_bytes(
                frame,
                compact,
                &columns,
                ba_fluid_gpu::CacheCompression::Lossless,
            )
            .unwrap();
            std::fs::write(dir.join(format!("frame_{frame:04}.scalars")), &scalar_bytes).unwrap();
            rows.push(json!({
                "frame": frame,
                "vertices": 3 + frame_spheres.len() * BALLISTIC_SPHERE_VERTICES,
                "triangles": 1 + frame_spheres.len() * BALLISTIC_SPHERE_TRIANGLES,
                "bytes": bytes.len(),
                "blake3": blake3::hash(&bytes).to_hex().to_string(),
                "scalars": {
                    "bytes": scalar_bytes.len(),
                    "blake3": blake3::hash(&scalar_bytes).to_hex().to_string(),
                },
            }));
        }
        let manifest = json!({
            "version": 9,
            "recipe": "ballistic-test",
            "frame_start": 1,
            "frame_end": 2,
            "output": {
                "layers": null, "preroll": 0, "stride": 1,
                "include_velocity": true, "no_mesh": false, "sidecar": null,
            },
            "fps": 24.0,
            "resolution": [16, 16, 16],
            "domain_min": [-1.0, -1.0, -3.0],
            "domain_max": [7.0, 7.0, 1.0],
            "thin_film": null,
            "shallow_water": null,
            "look": "water",
            "auto_material": false,
            "foam": serde_json::to_value(ba_fluid_gpu::FoamConfig::default()).unwrap(),
            "layers": {"liquid": rows},
        });
        let sequence: Sequence = serde_json::from_value(manifest).unwrap();
        sequence.seal(&dir).unwrap();
        (dir, spheres)
    }

    fn assert_ballistic_cloud(engine: &NativeEngine, object: &str, spheres: &[BallisticSphere]) {
        use ba_blend::strands::{PointAttrValues, read_pointcloud_data};
        let handle = engine.find(Kind::Object, object).unwrap();
        assert_eq!(scene::object_type(engine, handle).unwrap(), "POINTCLOUD");
        assert_eq!(
            engine.pointcloud_point_count(handle).unwrap(),
            spheres.len()
        );
        let names = engine.pointcloud_attribute_names(handle).unwrap();
        for required in [
            "position",
            "velocity",
            "radius",
            "ripple",
            "flow_mix",
            "flow_a",
            "flow_b",
            "foam_density",
            "foam_edge",
            "foam_age",
            "foam",
            "edge_foam",
        ] {
            assert!(
                names.iter().any(|name| name == required),
                "{object}: missing {required}: {names:?}"
            );
        }
        let data = engine.ptr(handle, "data").unwrap().unwrap();
        let cloud = read_pointcloud_data(engine.document(), data.old()).unwrap();
        assert_eq!(cloud.count, spheres.len());
        let positions: Vec<[f32; 3]> = spheres.iter().map(|s| s.centre).collect();
        assert_eq!(cloud.positions, positions);
        assert_eq!(
            cloud.radii,
            spheres
                .iter()
                .map(BallisticSphere::true_radius)
                .collect::<Vec<_>>()
        );
        let float = |name: &str| -> Vec<f32> {
            match cloud
                .attrs
                .iter()
                .find_map(|(attr, values)| (attr == name).then_some(values))
            {
                Some(PointAttrValues::Float(values)) => values.clone(),
                other => panic!("{object}: attribute {name}: {other:?}"),
            }
        };
        let float3 = |name: &str| -> Vec<[f32; 3]> {
            match cloud
                .attrs
                .iter()
                .find_map(|(attr, values)| (attr == name).then_some(values))
            {
                Some(PointAttrValues::Float3(values)) => values.clone(),
                other => panic!("{object}: attribute {name}: {other:?}"),
            }
        };
        let velocities: Vec<[f32; 3]> = spheres.iter().map(|s| s.velocity).collect();
        assert_eq!(float3("velocity"), velocities);
        assert_eq!(float3("flow_a"), positions);
        assert_eq!(float3("flow_b"), positions);
        assert_eq!(float("ripple"), vec![0.0; spheres.len()]);
        assert_eq!(float("flow_mix"), vec![0.0; spheres.len()]);
        let density = float("foam_density");
        let edge = float("foam_edge");
        let age = float("foam_age");
        let expected = |base: f32| -> Vec<f32> {
            (0..spheres.len())
                .map(|i| base + (3 + i) as f32 * 0.05)
                .collect()
        };
        assert_eq!(density, expected(0.1));
        assert_eq!(edge, expected(0.2));
        assert_eq!(age, expected(0.3));
        assert_eq!(float("foam"), density);
        assert_eq!(float("edge_foam"), edge);
        assert!(engine.is_instance_cloud(handle));
        let proto_bytes = engine
            .idprop_get_bytes(data, NativeEngine::INSTANCE_MESH_PROP)
            .unwrap();
        let proto_name = std::str::from_utf8(
            proto_bytes.split(|&b| b == 0).next().unwrap_or(&proto_bytes),
        )
        .unwrap();
        assert_eq!(proto_name, BALLISTIC_SPHERE_PROTO_MESH);
        assert!(
            engine.find(Kind::Object, proto_name).is_err(),
            "prototype mesh must not create a scene Object"
        );
        let proto = engine.find(Kind::Mesh, proto_name).unwrap();
        assert_eq!(
            engine.get_json(proto, "use_fake_user").unwrap(),
            json!(true)
        );
        let geom = engine.mesh_geometry(proto).unwrap();
        assert_eq!(
            geom.positions.len(),
            ba_fluid_gpu::mesher::SMOOTH_BALLISTIC_SPHERE_VERTICES
        );
        assert_eq!(
            geom.corner_verts.len(),
            ba_fluid_gpu::mesher::SMOOTH_BALLISTIC_SPHERE_TRIANGLES * 3
        );
        assert!(geom.sharp_face.iter().all(|&sharp| !sharp));
        let expected_x: Vec<[f32; 3]> = spheres
            .iter()
            .map(|s| [s.smooth_instance_radius(), 0.0, 0.0])
            .collect();
        let expected_y: Vec<[f32; 3]> = spheres
            .iter()
            .map(|s| [0.0, s.smooth_instance_radius(), 0.0])
            .collect();
        let expected_z: Vec<[f32; 3]> = spheres
            .iter()
            .map(|s| [0.0, 0.0, s.smooth_instance_radius()])
            .collect();
        assert_eq!(float3(".baku_inst_x"), expected_x);
        assert_eq!(float3(".baku_inst_y"), expected_y);
        assert_eq!(float3(".baku_inst_z"), expected_z);
    }

    #[test]
    fn ballistic_droplets_publish_as_pointclouds_and_clean_up() {
        let root = tempfile::tempdir().unwrap();
        let mut session = session(root.path());
        let (_dir, spheres) = written_ballistic(root.path(), "ballistic");
        session.engine.create(Kind::Material, "Looks").unwrap();
        let seek = |session: &mut Session, frame: u32| -> Value {
            session
                .run(
                    "fluid.load_sequence_frame",
                    json!({"sequence_dir": "ballistic", "frame": frame, "object": "Seek",
                        "materials": {"liquid": "Looks"}}),
                )
                .unwrap()
        };
        let result = seek(&mut session, 1);
        assert_eq!(result["ballistic_spheres"], json!(3));
        assert_eq!(result["drops_object"], json!("Seek.drops"));
        assert_eq!(result["vertices"], json!(3));
        assert_eq!(result["triangles"], json!(1));
        assert_eq!(
            result["bounds"],
            json!(bounds(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))
        );
        let owner = session.engine.find(Kind::Object, "Seek").unwrap();
        let drops = session.engine.find(Kind::Object, "Seek.drops").unwrap();
        let material = session.engine.find(Kind::Material, "Looks").unwrap();
        assert_eq!(
            session.engine.material_slots(owner).unwrap(),
            vec![Some(material)]
        );
        assert_eq!(
            session.engine.material_slots(drops).unwrap(),
            vec![Some(material)]
        );
        assert_eq!(
            session.engine.idprop_get(drops, BALLISTIC_OWNER).unwrap(),
            json!("Seek")
        );
        assert_eq!(count(&session.engine, Kind::PointCloud), 1);
        assert_ballistic_cloud(&session.engine, "Seek.drops", &spheres);

        let result = seek(&mut session, 2);
        assert!(result.get("ballistic_spheres").is_none());
        assert!(result.get("drops_object").is_none());
        assert!(session.engine.find(Kind::Object, "Seek.drops").is_err());
        assert_eq!(count(&session.engine, Kind::PointCloud), 0);
        assert!(
            session
                .engine
                .find(Kind::Mesh, BALLISTIC_SPHERE_PROTO_MESH)
                .is_err(),
            "unused ballistic sphere prototype mesh must be removed"
        );

        let imported = session
            .run(
                "fluid.import_sequence",
                json!({"sequence_dir": "ballistic", "output_object": "Take",
                    "materials": {"liquid": "Looks"}}),
            )
            .unwrap();
        assert_eq!(imported["uploads"], json!(3));
        let collection_names = |engine: &NativeEngine| -> Vec<String> {
            let collection = engine.find(Kind::Collection, "Take").unwrap();
            let mut names: Vec<String> = engine
                .collection_items(collection, "objects")
                .unwrap()
                .into_iter()
                .map(|object| scene::name(engine, object).unwrap())
                .collect();
            names.sort();
            names
        };
        assert_eq!(
            collection_names(&session.engine),
            ["Take.drops.0001", "Take.liquid.0001", "Take.liquid.0002"]
        );
        assert!(
            session
                .engine
                .find(Kind::Object, "Take.drops.0002")
                .is_err()
        );
        let drops = session.engine.find(Kind::Object, "Take.drops.0001").unwrap();
        assert_eq!(
            session.engine.idprop_get(drops, BALLISTIC_OWNER).unwrap(),
            json!("Take")
        );
        assert_ballistic_cloud(&session.engine, "Take.drops.0001", &spheres);
        let liquid = session
            .engine
            .find(Kind::Object, "Take.liquid.0001")
            .unwrap();
        assert_eq!(
            session.engine.material_slots(drops).unwrap(),
            vec![Some(material)]
        );
        assert_eq!(
            session.engine.material_slots(liquid).unwrap(),
            vec![Some(material)]
        );
        for property in ["hide_render", "hide_viewport"] {
            assert_eq!(
                synthetic::keys(&session.engine, "Take.drops.0001", property),
                [(0, true), (1, false), (2, true)]
            );
            synthetic::assert_held(&session.engine, "Take.drops.0001", property);
        }
        assert_eq!(count(&session.engine, Kind::PointCloud), 1);

        session
            .run(
                "fluid.import_sequence",
                json!({"sequence_dir": "ballistic", "output_object": "Take",
                    "materials": {"liquid": "Looks"}}),
            )
            .unwrap();
        assert_eq!(count(&session.engine, Kind::PointCloud), 1);
        assert_eq!(
            collection_names(&session.engine),
            ["Take.drops.0001", "Take.liquid.0001", "Take.liquid.0002"]
        );
        assert!(
            session
                .engine
                .find(Kind::Object, "Take.drops.0002")
                .is_err()
        );
        assert_ballistic_cloud(&session.engine, "Take.drops.0001", &spheres);
        // Standalone prototype mesh survives a .blend save/reload and orphan purge.
        let saved = session.engine.exact_save();
        let mut reloaded = NativeEngine::from_bytes(saved).unwrap();
        let _ = reloaded.orphans_purge(true, false, true).unwrap();
        assert_ballistic_cloud(&reloaded, "Take.drops.0001", &spheres);
    }

    #[test]
    fn names_that_cannot_be_published_are_refused_up_front() {
        // The longest keyed name is `<base>.shallow_water.1048574`, and its action adds
        // six bytes: 227 bytes of base fill a 255-byte datablock name exactly.
        let base = "x".repeat(227);
        assert_eq!(format!("{base}.shallow_water.1048574Action").len(), 255);
        check_limits(&base, 1_048_574).unwrap();
        let error = check_limits(&"x".repeat(228), 1).unwrap_err();
        assert_eq!(error.code, ErrorCode::ValidationError);
        assert!(error.fix_hint.unwrap().contains("227 bytes"));
        assert!(check_limits("Take", 1_048_575).is_err());
        // `last` names one object per layer.
        let layers = [Layer::Liquid, Layer::ShallowWater, Layer::Vdb];
        check_last_names(&"x".repeat(255), &[Layer::Liquid, Layer::Vdb]).unwrap();
        check_last_names(&"x".repeat(241), &layers).unwrap();
        let error = check_last_names(&"x".repeat(242), &layers).unwrap_err();
        assert_eq!(error.code, ErrorCode::ValidationError);
        assert!(error.fix_hint.unwrap().contains("241 bytes"));
        assert_eq!(last_name("Take", Layer::ShallowWater), "Take.shallow_water");
        assert_eq!(last_name("Take", Layer::Liquid), "Take");
    }
}
