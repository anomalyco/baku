//! Snow game/phone export: materialize evaluated snow frames into scene meshes
//! and bake height, normal, delta, stain and soak maps for traversal.
use super::*;
use ba_core::dom::{
    Handle, Kind, MeshAttributeDomain, MeshAttributeType, MeshAttributeValues, NativeEngine,
};
use ba_imaging::{ExrChannels, ExrCodec, ExrDepth, ExrOptions, ExrWindow};
use ba_snow_gpu::bake_maps::{
    BakedSnowMaps, SnowBakeParams, SnowNormalSpace, SnowProjection, UvTargetTri, bake_maps,
};
use ba_snow_gpu::{SnowFrame, SnowMesh};
use glam::{Mat3, Mat4, Vec3};
use serde_json::{Value, json};
use std::ffi::c_char;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

const SNOW_MATERIAL_NAME: &str = "BA Snow";
const ALL_MAPS: [&str; 5] = ["height", "normal", "delta", "stain", "soak"];

#[derive(Clone, Copy, PartialEq, Eq)]
enum MapFormat {
    Exr32,
    Png16,
    Png8,
}

impl MapFormat {
    fn extension(self) -> &'static str {
        match self {
            Self::Exr32 => "exr",
            Self::Png16 | Self::Png8 => "png",
        }
    }
}

struct BakeOptions {
    output_dir: PathBuf,
    maps: Vec<String>,
    format: MapFormat,
    width: u32,
    height: u32,
    initial_frame: u32,
    normal_space: SnowNormalSpace,
    region: Option<([f32; 3], [f32; 3])>,
    target: Option<String>,
    uv_map: Option<String>,
    margin_px: u32,
}

fn parse_u32_option(
    map: &serde_json::Map<String, Value>,
    key: &str,
) -> std::result::Result<Option<u32>, String> {
    let Some(value) = map.get(key) else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let Some(number) = value.as_u64() else {
        return Err(format!(
            "snow bake option '{key}' must be a non-negative integer"
        ));
    };
    u32::try_from(number)
        .map(Some)
        .map_err(|_| format!("snow bake option '{key}' is out of range"))
}

fn parse_vec3_option(
    map: &serde_json::Map<String, Value>,
    key: &str,
) -> std::result::Result<Option<[f32; 3]>, String> {
    let Some(value) = map.get(key) else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let Some(items) = value.as_array() else {
        return Err(format!(
            "snow bake option '{key}' must be an array of 3 numbers"
        ));
    };
    if items.len() != 3 {
        return Err(format!(
            "snow bake option '{key}' must have 3 numbers, got {}",
            items.len()
        ));
    }
    let mut out = [0.0f32; 3];
    for (slot, item) in out.iter_mut().zip(items) {
        let Some(number) = item.as_f64() else {
            return Err(format!("snow bake option '{key}' must contain numbers"));
        };
        let value = number as f32;
        if !value.is_finite() {
            return Err(format!("snow bake option '{key}' must be finite"));
        }
        *slot = value;
    }
    Ok(Some(out))
}

fn parse_bake_options(opts: &Value) -> std::result::Result<BakeOptions, String> {
    let empty = serde_json::Map::new();
    let map = match opts {
        Value::Null => &empty,
        Value::Object(map) => map,
        other => {
            return Err(format!(
                "snow bake options must be a JSON object, got {other}"
            ));
        }
    };
    let output_dir = map
        .get("output_dir")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|dir| !dir.is_empty())
        .ok_or_else(|| "snow bake options require a non-empty 'output_dir'".to_owned())?;
    let output_dir = PathBuf::from(output_dir);
    let maps = match map.get("maps") {
        None | Some(Value::Null) => ALL_MAPS.iter().map(|name| (*name).to_owned()).collect(),
        Some(value) => {
            let Some(items) = value.as_array() else {
                return Err("snow bake option 'maps' must be an array of map names".to_owned());
            };
            if items.is_empty() {
                return Err("snow bake option 'maps' must not be empty".to_owned());
            }
            let mut maps: Vec<String> = Vec::with_capacity(items.len());
            for item in items {
                let Some(raw) = item.as_str() else {
                    return Err("snow bake 'maps' entries must be strings".to_owned());
                };
                let name = raw.trim().to_ascii_lowercase();
                if !ALL_MAPS.contains(&name.as_str()) {
                    return Err(format!(
                        "unknown snow bake map '{raw}'; expected height, normal, delta, stain or soak"
                    ));
                }
                if maps.iter().any(|existing| existing == &name) {
                    return Err(format!("duplicate snow bake map '{name}'"));
                }
                maps.push(name);
            }
            maps
        }
    };
    let format = match map.get("format") {
        None | Some(Value::Null) => MapFormat::Exr32,
        Some(value) => {
            let Some(raw) = value.as_str() else {
                return Err("snow bake option 'format' must be a string".to_owned());
            };
            match raw.trim().to_ascii_lowercase().as_str() {
                "exr32" => MapFormat::Exr32,
                "png16" => MapFormat::Png16,
                "png8" => MapFormat::Png8,
                _ => {
                    return Err(format!(
                        "unknown snow bake format '{raw}'; expected exr32, png16 or png8"
                    ));
                }
            }
        }
    };
    let resolution = parse_u32_option(map, "resolution")?.unwrap_or(512);
    let width = parse_u32_option(map, "width")?.unwrap_or(resolution);
    let height = parse_u32_option(map, "height")?.unwrap_or(resolution);
    if width == 0 || height == 0 {
        return Err(format!(
            "snow bake dimensions must be non-zero, got {width}x{height}"
        ));
    }
    let initial_frame = parse_u32_option(map, "initial_frame")?.unwrap_or(0);
    let normal_space = match map.get("normal_space") {
        None | Some(Value::Null) => SnowNormalSpace::Tangent,
        Some(value) => {
            let Some(raw) = value.as_str() else {
                return Err("snow bake option 'normal_space' must be a string".to_owned());
            };
            match raw.trim().to_ascii_lowercase().as_str() {
                "tangent" => SnowNormalSpace::Tangent,
                "world" => SnowNormalSpace::World,
                _ => {
                    return Err(format!(
                        "unknown snow bake normal_space '{raw}'; expected tangent or world"
                    ));
                }
            }
        }
    };
    let margin_px = parse_u32_option(map, "margin_px")?.unwrap_or(4);
    let region_min = parse_vec3_option(map, "region_min")?;
    let region_max = parse_vec3_option(map, "region_max")?;
    let region = match (region_min, region_max) {
        (None, None) => None,
        (Some(min), Some(max)) => Some((min, max)),
        _ => {
            return Err("snow bake region_min and region_max must be provided together".to_owned());
        }
    };
    let target = match map.get("target") {
        None | Some(Value::Null) => None,
        Some(value) => {
            let Some(raw) = value.as_str() else {
                return Err("snow bake option 'target' must be a string".to_owned());
            };
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Err("snow bake option 'target' must not be empty".to_owned());
            }
            Some(trimmed.to_owned())
        }
    };
    let uv_map = match map.get("uv_map") {
        None | Some(Value::Null) => None,
        Some(value) => {
            let Some(raw) = value.as_str() else {
                return Err("snow bake option 'uv_map' must be a string".to_owned());
            };
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Err("snow bake option 'uv_map' must not be empty".to_owned());
            }
            Some(trimmed.to_owned())
        }
    };
    Ok(BakeOptions {
        output_dir,
        maps,
        format,
        width,
        height,
        initial_frame,
        normal_space,
        region,
        target,
        uv_map,
        margin_px,
    })
}

fn opts_value(pointer: *const c_char) -> Result<Value> {
    if pointer.is_null() {
        return Ok(Value::Null);
    }
    let text = unsafe { std::ffi::CStr::from_ptr(pointer) }
        .to_str()
        .map_err(|_| invalid("invalid UTF-8 in snow bake options"))?;
    if text.trim().is_empty() {
        return Ok(Value::Null);
    }
    serde_json::from_str(text)
        .map_err(|error| invalid(&format!("invalid snow bake options JSON: {error}")))
}

fn resolve_ffi_opts(pointer: *const c_char) -> Result<Value> {
    let mut value = opts_value(pointer)?;
    let options = parse_bake_options(&value).map_err(|message| invalid(&message))?;
    let resolved = resolve_host_path(options.output_dir.to_string_lossy().into_owned());
    if let Some(map) = value.as_object_mut() {
        map.insert("output_dir".to_owned(), Value::String(resolved));
    }
    Ok(value)
}

fn validate_export_mesh(mesh: &SnowMesh) -> Result<()> {
    let vertices = mesh.positions.len();
    if mesh.normals.len() != vertices
        || mesh.surface.len() != vertices
        || !mesh.indices.len().is_multiple_of(3)
    {
        return Err(invalid("snow mesh arrays are inconsistent"));
    }
    if !mesh.stain.is_empty() && mesh.stain.len() != vertices {
        return Err(invalid("snow mesh stain length does not match vertices"));
    }
    if !mesh.glaze.is_empty() && mesh.glaze.len() != vertices {
        return Err(invalid("snow mesh glaze length does not match vertices"));
    }
    if let Some(&index) = mesh
        .indices
        .iter()
        .find(|&&index| index as usize >= vertices)
    {
        return Err(invalid(&format!(
            "snow mesh index {index} is outside {vertices} vertices"
        )));
    }
    if mesh
        .positions
        .iter()
        .flatten()
        .chain(mesh.normals.iter().flatten())
        .chain(mesh.surface.iter().flatten())
        .chain(mesh.stain.iter().flatten())
        .chain(mesh.glaze.iter())
        .any(|value| !value.is_finite())
    {
        return Err(invalid("snow mesh has a non-finite value"));
    }
    Ok(())
}

fn ensure_engine_snow_material(ctx: &mut engine::EngineCtx<'_>) -> Result<Handle> {
    match ctx.engine.find(Kind::Material, SNOW_MATERIAL_NAME) {
        Ok(handle) => {
            if ctx
                .engine
                .node_tree(handle)
                .map_err(engine::shim_err)?
                .is_none()
            {
                let graph = {
                    let doc = ctx.overlay.ensure_doc();
                    snow::snow_material_graph(doc)?
                };
                let meta = snow::snow_optics_meta();
                engine::shader_ops::install_material_graph(
                    ctx.engine,
                    handle,
                    &graph,
                    Some(&meta),
                )?;
            }
            Ok(handle)
        }
        Err(_) => {
            let handle = ctx
                .engine
                .create(Kind::Material, SNOW_MATERIAL_NAME)
                .map_err(engine::shim_err)?;
            let graph = {
                let doc = ctx.overlay.ensure_doc();
                snow::snow_material_graph(doc)?
            };
            let meta = snow::snow_optics_meta();
            engine::shader_ops::install_material_graph(ctx.engine, handle, &graph, Some(&meta))?;
            Ok(handle)
        }
    }
}

fn materialize_engine(
    ctx: &mut engine::EngineCtx<'_>,
    snow_index: u32,
    frame: u32,
    name: &str,
) -> Result<u32> {
    if ctx.engine.find(Kind::Object, name).is_ok() {
        return Err(invalid(&format!("object '{name}' already exists")));
    }
    let source = {
        let doc = ctx.overlay.ensure_doc();
        coupling::prepare_coupled_frame(doc, frame).map_err(engine)?;
        doc.film
            .snow
            .get(snow_index as usize)
            .cloned()
            .ok_or_else(|| invalid("snow index out of range"))?
    };
    let snow = {
        let mut guard = source.lock().map_err(|_| engine("snow source poisoned"))?;
        guard.frame_for_export(frame).map_err(engine)?
    };
    let mesh = &snow.mesh;
    validate_export_mesh(mesh)?;
    let vertex_count = mesh.positions.len();
    let corners: Vec<i32> = mesh
        .indices
        .iter()
        .map(|&index| {
            i32::try_from(index).map_err(|_| invalid("snow mesh index exceeds engine limits"))
        })
        .collect::<Result<Vec<_>>>()?;
    crate::sim_persist::upload_or_replace_tri_mesh(ctx.engine, name, &mesh.positions, &corners)
        .map_err(engine::shim_err)?;
    let object = ctx
        .engine
        .find(Kind::Object, name)
        .map_err(engine::shim_err)?;
    if vertex_count > 0 {
        ctx.engine
            .mesh_attribute_set(
                object,
                "snow_state",
                MeshAttributeDomain::Point,
                MeshAttributeType::FloatColor,
                MeshAttributeValues::Floats(mesh.surface.as_flattened()),
            )
            .map_err(engine::shim_err)?;
        let stain: Vec<[f32; 4]> = if mesh.stain.len() == vertex_count {
            mesh.stain.clone()
        } else {
            vec![[0.0; 4]; vertex_count]
        };
        ctx.engine
            .mesh_attribute_set(
                object,
                "snow_stain",
                MeshAttributeDomain::Point,
                MeshAttributeType::FloatColor,
                MeshAttributeValues::Floats(stain.as_flattened()),
            )
            .map_err(engine::shim_err)?;
        let glaze: Vec<[f32; 4]> = if mesh.glaze.len() == vertex_count {
            mesh.glaze
                .iter()
                .map(|&value| [value, value, value, value])
                .collect()
        } else {
            vec![[0.0; 4]; vertex_count]
        };
        ctx.engine
            .mesh_attribute_set(
                object,
                "snow_glaze",
                MeshAttributeDomain::Point,
                MeshAttributeType::FloatColor,
                MeshAttributeValues::Floats(glaze.as_flattened()),
            )
            .map_err(engine::shim_err)?;
        ctx.engine
            .mesh_attribute_set(
                object,
                "custom_normal",
                MeshAttributeDomain::Point,
                MeshAttributeType::FloatVector,
                MeshAttributeValues::Floats(mesh.normals.as_flattened()),
            )
            .map_err(engine::shim_err)?;
    }
    let material = ensure_engine_snow_material(ctx)?;
    match ctx
        .engine
        .material_slots(object)
        .map_err(engine::shim_err)?
        .first()
    {
        None => ctx
            .engine
            .append_material(object, material)
            .map_err(engine::shim_err)?,
        Some(Some(current)) if *current == material => {}
        Some(_) => ctx
            .engine
            .set_material_slot(object, 0, Some(material))
            .map_err(engine::shim_err)?,
    }
    let id = ctx.intern_object(object);
    ctx.mark_edited();
    Ok(id)
}

fn materialize_document(
    doc: &mut Document,
    snow_index: u32,
    frame: u32,
    name: &str,
) -> Result<u32> {
    if doc.scene.meshes.iter().any(|mesh| mesh.name == name) {
        return Err(invalid(&format!("object '{name}' already exists")));
    }
    let source = {
        coupling::prepare_coupled_frame(doc, frame).map_err(engine)?;
        doc.film
            .snow
            .get(snow_index as usize)
            .cloned()
            .ok_or_else(|| invalid("snow index out of range"))?
    };
    let snow = {
        let mut guard = source.lock().map_err(|_| engine("snow source poisoned"))?;
        guard.frame_for_export(frame).map_err(engine)?
    };
    let mesh = &snow.mesh;
    validate_export_mesh(mesh)?;
    let material_index = match doc
        .scene
        .materials
        .iter()
        .position(|material| material.name == SNOW_MATERIAL_NAME)
    {
        Some(index) => {
            if !doc.textures.graphs.contains_key(&index) {
                let graph = snow::snow_material_graph(doc)?;
                doc.textures.graphs.insert(index, graph);
            }
            index
        }
        None => {
            let graph = snow::snow_material_graph(doc)?;
            let index = doc.scene.materials.len();
            doc.scene.materials.push(ba_blend::writer::Shader {
                name: SNOW_MATERIAL_NAME.to_owned(),
                ..Default::default()
            });
            doc.textures.graphs.insert(index, graph);
            index
        }
    };
    let material_slot =
        i32::try_from(material_index).map_err(|_| invalid("material index exceeds mesh limits"))?;
    let faces = mesh.indices.len() / 3;
    let mut corner_verts = Vec::with_capacity(mesh.indices.len());
    for &index in &mesh.indices {
        let corner =
            i32::try_from(index).map_err(|_| invalid("snow mesh index exceeds document limits"))?;
        corner_verts.push(corner);
    }
    let mut face_offsets = Vec::with_capacity(faces + 1);
    for face in 0..=faces {
        let offset = face
            .checked_mul(3)
            .and_then(|value| i32::try_from(value).ok())
            .ok_or_else(|| invalid("snow mesh corner count exceeds document limits"))?;
        face_offsets.push(offset);
    }
    let geometry = ba_blend::writer::Geometry {
        positions: mesh.positions.clone(),
        corner_verts,
        face_offsets,
        material_indices: vec![material_slot; faces],
        ..Default::default()
    };
    let mesh_id = u32::try_from(doc.scene.meshes.len())
        .map_err(|_| invalid("mesh count exceeds document limits"))?;
    doc.scene.meshes.push(ba_blend::writer::MeshObject {
        name: name.to_owned(),
        transform: Default::default(),
        geometry,
    });
    let vertex_count = mesh.positions.len();
    let stain: Vec<[f32; 4]> = if mesh.stain.len() == vertex_count {
        mesh.stain.clone()
    } else {
        vec![[0.0; 4]; vertex_count]
    };
    let glaze: Vec<[f32; 4]> = if mesh.glaze.len() == vertex_count {
        mesh.glaze
            .iter()
            .map(|&value| [value, value, value, value])
            .collect()
    } else {
        vec![[0.0; 4]; vertex_count]
    };
    doc.film.objects.attrs.insert(
        (mesh_id, ".cycles.attr.snow_state".to_owned()),
        (false, mesh.surface.clone()),
    );
    doc.film.objects.attrs.insert(
        (mesh_id, ".cycles.attr.snow_stain".to_owned()),
        (false, stain),
    );
    doc.film.objects.attrs.insert(
        (mesh_id, ".cycles.attr.snow_glaze".to_owned()),
        (false, glaze),
    );
    if vertex_count > 0 {
        doc.film
            .custom_normals
            .insert(mesh_id, (false, mesh.normals.clone()));
    }
    doc.edited = true;
    Ok(mesh_id)
}

fn engine_world_matrix(engine: &NativeEngine, object: Handle, label: &str) -> anyhow::Result<Mat4> {
    let raw = engine
        .get_json(object, "matrix_world")
        .map_err(|error| anyhow::anyhow!("reading world matrix of target '{label}': {error}"))?;
    let Some(items) = raw.as_array() else {
        return Err(anyhow::anyhow!(
            "world matrix of target '{label}' is not an array"
        ));
    };
    if items.len() != 16 {
        return Err(anyhow::anyhow!(
            "world matrix of target '{label}' has {} values instead of 16",
            items.len()
        ));
    }
    let mut flat = [0.0f32; 16];
    for (slot, item) in flat.iter_mut().zip(items) {
        let Some(value) = item.as_f64() else {
            return Err(anyhow::anyhow!(
                "world matrix of target '{label}' contains a non-numeric value"
            ));
        };
        let value = value as f32;
        if !value.is_finite() {
            return Err(anyhow::anyhow!(
                "world matrix of target '{label}' contains a non-finite value"
            ));
        }
        *slot = value;
    }
    Ok(Mat4::from_cols_array(&flat))
}

fn build_target_tris(
    positions: &[[f32; 3]],
    face_offsets: &[i32],
    corner_verts: &[i32],
    uvs: &[[f32; 2]],
    vertex_normals: &[[f32; 3]],
    world: Mat4,
    label: &str,
) -> anyhow::Result<Vec<UvTargetTri>> {
    if uvs.len() != corner_verts.len() {
        return Err(anyhow::anyhow!(
            "target mesh '{label}' has {} UVs for {} corners",
            uvs.len(),
            corner_verts.len()
        ));
    }
    if face_offsets.len() < 2
        || face_offsets[0] != 0
        || face_offsets.last().copied().unwrap_or(0) as usize != corner_verts.len()
    {
        return Err(anyhow::anyhow!(
            "target mesh '{label}' has invalid face offsets"
        ));
    }
    let linear = Mat3::from_mat4(world);
    let determinant = linear.determinant();
    if !determinant.is_finite() || determinant.abs() <= 1e-20 {
        return Err(anyhow::anyhow!(
            "target mesh '{label}' has a singular world matrix"
        ));
    }
    let normal_matrix = linear.inverse().transpose();
    let mut tris = Vec::new();
    for (face, pair) in face_offsets.windows(2).enumerate() {
        let start = usize::try_from(pair[0])
            .map_err(|_| anyhow::anyhow!("target mesh '{label}' has a negative face offset"))?;
        let end = usize::try_from(pair[1])
            .map_err(|_| anyhow::anyhow!("target mesh '{label}' has a negative face offset"))?;
        if end < start || end.saturating_sub(start) < 3 || end > corner_verts.len() {
            return Err(anyhow::anyhow!(
                "target mesh '{label}' has invalid face {}",
                face + 1
            ));
        }
        for i in (start + 1)..(end - 1) {
            let corners = [start, i, i + 1];
            let mut pos = [[0.0f32; 3]; 3];
            let mut normal = [[0.0f32; 3]; 3];
            let mut uv = [[0.0f32; 2]; 3];
            let mut vertex_indices = [0usize; 3];
            for (k, &corner) in corners.iter().enumerate() {
                let vertex = usize::try_from(corner_verts[corner]).map_err(|_| {
                    anyhow::anyhow!("target mesh '{label}' has a negative corner index")
                })?;
                if vertex >= positions.len() {
                    return Err(anyhow::anyhow!(
                        "target mesh '{label}' corner index {vertex} is outside {} vertices",
                        positions.len()
                    ));
                }
                vertex_indices[k] = vertex;
                let p = positions[vertex];
                let world_p = world.transform_point3(Vec3::from_array(p));
                if !p.iter().all(|v| v.is_finite())
                    || !world_p.to_array().iter().all(|v| v.is_finite())
                {
                    return Err(anyhow::anyhow!(
                        "target mesh '{label}' has a non-finite position"
                    ));
                }
                pos[k] = world_p.to_array();
                let corner_uv = uvs[corner];
                if !corner_uv.iter().all(|v| v.is_finite()) {
                    return Err(anyhow::anyhow!("target mesh '{label}' has a non-finite UV"));
                }
                uv[k] = corner_uv;
            }
            let e1 = Vec3::from_array(pos[1]) - Vec3::from_array(pos[0]);
            let e2 = Vec3::from_array(pos[2]) - Vec3::from_array(pos[0]);
            let face_normal = e1.cross(e2).try_normalize().unwrap_or(Vec3::Z);
            for (k, &vertex) in vertex_indices.iter().enumerate() {
                let transformed = vertex_normals
                    .get(vertex)
                    .copied()
                    .and_then(|raw| {
                        raw.iter()
                            .all(|v| v.is_finite())
                            .then(|| normal_matrix * Vec3::from_array(raw))
                    })
                    .and_then(|vec| vec.try_normalize());
                normal[k] = transformed.unwrap_or(face_normal).to_array();
            }
            tris.push(UvTargetTri { pos, normal, uv });
        }
    }
    if tris.is_empty() {
        return Err(anyhow::anyhow!("target mesh '{label}' has no triangles"));
    }
    Ok(tris)
}

fn extract_engine_target(
    engine: &NativeEngine,
    target: &str,
    uv_map: Option<&str>,
) -> anyhow::Result<Vec<UvTargetTri>> {
    let object = engine
        .find(Kind::Object, target)
        .map_err(|error| anyhow::anyhow!("target object '{target}' not found: {error}"))?;
    let mesh = engine
        .mesh_read(object)
        .map_err(|error| anyhow::anyhow!("reading target mesh '{target}': {error}"))?;
    let world = engine_world_matrix(engine, object, target)?;
    let uvs: &[[f32; 2]] = if let Some(name) = uv_map {
        let layer = mesh.uv_map(name).ok_or_else(|| {
            let available: Vec<&str> = mesh
                .uv_maps
                .iter()
                .map(|layer| layer.name.as_str())
                .collect();
            if available.is_empty() {
                anyhow::anyhow!("target mesh '{target}' has no UV maps (wanted '{name}')")
            } else {
                anyhow::anyhow!(
                    "target mesh '{target}' has no UV map '{name}' (available: {})",
                    available.join(", ")
                )
            }
        })?;
        if layer.domain != ba_blend::mesh::MeshDomain::Corner {
            return Err(anyhow::anyhow!(
                "target mesh '{target}' UV layer '{name}' is not a corner-domain UV map"
            ));
        }
        layer.values.as_ref()
    } else {
        if mesh.uvs.is_empty() {
            return Err(anyhow::anyhow!("target mesh '{target}' has no UV map"));
        }
        mesh.uvs.as_ref()
    };
    build_target_tris(
        &mesh.positions,
        &mesh.face_offsets,
        &mesh.corner_verts,
        uvs,
        &mesh.normals,
        world,
        target,
    )
}

fn geometry_vertex_normals(
    positions: &[[f32; 3]],
    face_offsets: &[i32],
    corner_verts: &[i32],
) -> Vec<[f32; 3]> {
    let mut accum = vec![Vec3::ZERO; positions.len()];
    if face_offsets.len() >= 2 {
        for pair in face_offsets.windows(2) {
            let start = pair[0];
            let end = pair[1];
            if start < 0 || end <= start || (start + 2) >= end {
                continue;
            }
            let start = start as usize;
            let end = end as usize;
            if end > corner_verts.len() {
                continue;
            }
            for i in (start + 1)..(end - 1) {
                let corners = [corner_verts[start], corner_verts[i], corner_verts[i + 1]];
                let mut verts = [0usize; 3];
                let mut valid = true;
                for (k, &corner) in corners.iter().enumerate() {
                    if corner < 0 {
                        valid = false;
                        break;
                    }
                    let index = corner as usize;
                    if index >= positions.len() {
                        valid = false;
                        break;
                    }
                    verts[k] = index;
                }
                if !valid {
                    continue;
                }
                let p0 = Vec3::from_array(positions[verts[0]]);
                let p1 = Vec3::from_array(positions[verts[1]]);
                let p2 = Vec3::from_array(positions[verts[2]]);
                let normal = (p1 - p0).cross(p2 - p0);
                for vertex in verts {
                    accum[vertex] += normal;
                }
            }
        }
    }
    accum
        .into_iter()
        .map(|normal| normal.try_normalize().unwrap_or(Vec3::Z).to_array())
        .collect()
}

fn extract_document_target(
    doc: &Document,
    target: &str,
    uv_map: Option<&str>,
) -> anyhow::Result<Vec<UvTargetTri>> {
    let mesh = doc
        .scene
        .meshes
        .iter()
        .find(|mesh| mesh.name == target)
        .ok_or_else(|| anyhow::anyhow!("target object '{target}' not found"))?;
    if let Some(name) = uv_map
        && name != "UVMap"
    {
        return Err(anyhow::anyhow!(
            "standalone document target mesh '{target}' only has the active 'UVMap' UV layer, not '{name}'"
        ));
    }
    if mesh.geometry.uvs.is_empty() {
        return Err(anyhow::anyhow!("target mesh '{target}' has no UV map"));
    }
    let world = scene::mat4_from_transform(&mesh.transform).map_err(|err| {
        anyhow::anyhow!("reading world matrix of target '{target}': {err}")
    })?;
    let normals = geometry_vertex_normals(
        &mesh.geometry.positions,
        &mesh.geometry.face_offsets,
        &mesh.geometry.corner_verts,
    );
    build_target_tris(
        &mesh.geometry.positions,
        &mesh.geometry.face_offsets,
        &mesh.geometry.corner_verts,
        &mesh.geometry.uvs,
        &normals,
        world,
        target,
    )
}

fn mesh_bounds(
    current: &SnowMesh,
    initial: Option<&SnowMesh>,
) -> anyhow::Result<([f32; 3], [f32; 3])> {
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    let mut any = false;
    for mesh in std::iter::once(current).chain(initial) {
        for p in &mesh.positions {
            if !p.iter().all(|value| value.is_finite()) {
                return Err(anyhow::anyhow!(
                    "snow mesh has a non-finite position; pass region_min and region_max"
                ));
            }
            any = true;
            for (axis, &value) in p.iter().enumerate() {
                min[axis] = min[axis].min(value);
                max[axis] = max[axis].max(value);
            }
        }
    }
    if !any {
        return Err(anyhow::anyhow!(
            "cannot derive snow bake region from an empty mesh; pass region_min and region_max"
        ));
    }
    if max[0] <= min[0] || max[1] <= min[1] {
        return Err(anyhow::anyhow!(
            "snow bake region derived from the mesh has zero XY area; pass region_min and region_max"
        ));
    }
    Ok((min, max))
}

fn encode_map_exr(baked: &BakedSnowMaps, map: &str) -> anyhow::Result<Vec<u8>> {
    let pixels: Vec<[f32; 4]> = match map {
        "height" => baked
            .height_m
            .iter()
            .map(|&height| [height, height, height, 1.0])
            .collect(),
        "normal" => baked
            .normal
            .iter()
            .map(|&normal| [normal[0], normal[1], normal[2], 1.0])
            .collect(),
        "delta" => baked.delta.clone(),
        "stain" => baked.stain.clone(),
        "soak" => baked.soak.clone(),
        other => return Err(anyhow::anyhow!("unknown snow bake map '{other}'")),
    };
    let channels = if map == "height" {
        ExrChannels::Grey
    } else {
        ExrChannels::Rgba
    };
    ba_imaging::encode_exr_single(
        &pixels,
        ExrOptions {
            depth: ExrDepth::Float,
            channels,
            codec: ExrCodec::Zip,
            window: ExrWindow::full(baked.width, baked.height),
        },
    )
    .map_err(|error| anyhow::anyhow!("encoding snow {map} EXR: {error}"))
}

fn quantize_unit(value: f32) -> f64 {
    f64::from(value.clamp(0.0, 1.0))
}

fn normalized_png_height(baked: &BakedSnowMaps, idx: usize) -> f64 {
    if baked.covered_count == 0 || !baked.filled.get(idx).copied().unwrap_or(false) {
        return 0.0;
    }
    let lo = f64::from(baked.height_min);
    let hi = f64::from(baked.height_max);
    let span = hi - lo;
    if span > 0.0 && span.is_finite() {
        ((f64::from(baked.height_m[idx]) - lo) / span).clamp(0.0, 1.0)
    } else {
        1.0
    }
}

fn encode_map_png(
    baked: &BakedSnowMaps,
    map: &str,
    depth: png::BitDepth,
) -> anyhow::Result<Vec<u8>> {
    let channel_count = if map == "height" { 1 } else { 4 };
    let texels = baked.height_m.len();
    let bytes = {
        let mut bytes = Vec::with_capacity(
            texels
                * channel_count
                * (if matches!(depth, png::BitDepth::Sixteen) {
                    2
                } else {
                    1
                }),
        );
        {
            let mut push = |value: f64| match depth {
                png::BitDepth::Sixteen => {
                    let sample = (value.clamp(0.0, 1.0) * 65535.0).round() as u16;
                    bytes.extend_from_slice(&sample.to_be_bytes());
                }
                _ => {
                    bytes.push((value.clamp(0.0, 1.0) * 255.0).round() as u8);
                }
            };
            for idx in 0..texels {
                match map {
                    "height" => push(normalized_png_height(baked, idx)),
                    "normal" => {
                        let normal = baked.normal[idx];
                        push(quantize_unit(normal[0]));
                        push(quantize_unit(normal[1]));
                        push(quantize_unit(normal[2]));
                        push(1.0);
                    }
                    "delta" => {
                        for value in baked.delta[idx] {
                            push(quantize_unit(value));
                        }
                    }
                    "stain" => {
                        for value in baked.stain[idx] {
                            push(quantize_unit(value));
                        }
                    }
                    "soak" => {
                        for value in baked.soak[idx] {
                            push(quantize_unit(value));
                        }
                    }
                    other => return Err(anyhow::anyhow!("unknown snow bake map '{other}'")),
                }
            }
        }
        bytes
    };
    let mut out = std::io::Cursor::new(Vec::new());
    let mut encoder = png::Encoder::new(&mut out, baked.width, baked.height);
    encoder.set_color(if map == "height" {
        png::ColorType::Grayscale
    } else {
        png::ColorType::Rgba
    });
    encoder.set_depth(depth);
    let mut writer = encoder
        .write_header()
        .map_err(|error| anyhow::anyhow!("writing snow {map} PNG header: {error}"))?;
    writer
        .write_image_data(&bytes)
        .map_err(|error| anyhow::anyhow!("encoding snow {map} PNG: {error}"))?;
    writer
        .finish()
        .map_err(|error| anyhow::anyhow!("finishing snow {map} PNG: {error}"))?;
    Ok(out.into_inner())
}

fn write_baked_maps(baked: &BakedSnowMaps, options: &BakeOptions) -> anyhow::Result<Value> {
    std::fs::create_dir_all(&options.output_dir).map_err(|error| {
        anyhow::anyhow!(
            "creating snow bake output directory '{}': {error}",
            options.output_dir.display()
        )
    })?;
    let mut paths = Vec::with_capacity(options.maps.len());
    for map in &options.maps {
        let path = options
            .output_dir
            .join(format!("{map}.{}", options.format.extension()));
        let bytes = match options.format {
            MapFormat::Exr32 => encode_map_exr(baked, map)?,
            MapFormat::Png16 => encode_map_png(baked, map, png::BitDepth::Sixteen)?,
            MapFormat::Png8 => encode_map_png(baked, map, png::BitDepth::Eight)?,
        };
        std::fs::write(&path, &bytes)
            .map_err(|error| anyhow::anyhow!("writing snow map '{}': {error}", path.display()))?;
        paths.push(path.to_string_lossy().into_owned());
    }
    Ok(json!({
        "paths": paths,
        "width": baked.width,
        "height": baked.height,
        "covered": baked.covered_count,
        "height_min": baked.height_min,
        "height_max": baked.height_max,
        "delta_max_abs": baked.delta_max_abs,
        "melt_max": baked.melt_max,
    }))
}

type EvaluatedSnowFrames = (SnowFrame, SnowFrame, ([f32; 3], [f32; 3]));

fn evaluate_source_frames(
    source: &Arc<Mutex<crate::snow::Source>>,
    frame: u32,
    initial_frame: u32,
) -> anyhow::Result<EvaluatedSnowFrames> {
    let mut guard = source
        .lock()
        .map_err(|_| anyhow::anyhow!("snow source poisoned"))?;
    let bounds = guard.domain_bounds();
    let (current, initial) = if initial_frame == frame {
        let current = guard
            .frame_for_export(frame)
            .map_err(|error| anyhow_context(error, frame, "current"))?;
        (current.clone(), current)
    } else {
        let initial = guard
            .frame_for_export(initial_frame)
            .map_err(|error| anyhow_context(error, initial_frame, "initial"))?;
        let current = guard
            .frame_for_export(frame)
            .map_err(|error| anyhow_context(error, frame, "current"))?;
        (current, initial)
    };
    Ok((current, initial, bounds))
}

fn anyhow_context(error: anyhow::Error, frame: u32, label: &str) -> anyhow::Error {
    anyhow::anyhow!("evaluating {label} snow frame {frame}: {error:#}")
}

fn bake_with_target(
    options: &BakeOptions,
    current: &SnowMesh,
    initial: &SnowMesh,
    bounds: Option<([f32; 3], [f32; 3])>,
    target_tris: Option<&[UvTargetTri]>,
) -> anyhow::Result<BakedSnowMaps> {
    if let Some(triangles) = target_tris {
        let params = SnowBakeParams {
            width: options.width,
            height: options.height,
            projection: SnowProjection::TargetUv { triangles },
            normal_space: options.normal_space,
            margin_px: options.margin_px,
        };
        bake_maps(current, Some(initial), &params).map_err(|error| anyhow::anyhow!(error))
    } else {
        let (min, max) = match options.region.or(bounds) {
            Some(bounds) => bounds,
            None => mesh_bounds(current, Some(initial))?,
        };
        let params = SnowBakeParams {
            width: options.width,
            height: options.height,
            projection: SnowProjection::WorldRegion { min, max },
            normal_space: options.normal_space,
            margin_px: options.margin_px,
        };
        bake_maps(current, Some(initial), &params).map_err(|error| anyhow::anyhow!(error))
    }
}

/// Materialize a snow source frame as a mesh object in a borrowed engine scene.
///
/// # Safety
/// `name` is a NUL-terminated UTF-8 object name and `out_id` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_snow_materialize(
    scene: u64,
    snow_index: u32,
    frame: u32,
    name: *const c_char,
    out_id: *mut u32,
) -> BaStatus {
    boundary(|| {
        let raw_name = unsafe { text(name)? };
        let name = raw_name.trim();
        if name.is_empty() {
            return Err(invalid("empty object name"));
        }
        let out = pointer(out_id)?;
        let id = if engine::is_engine_scene(scene) {
            engine::with_engine(scene, |ctx| {
                materialize_engine(ctx, snow_index, frame, name)
            })?
        } else {
            with(&SCENES, scene, |doc| {
                materialize_document(doc, snow_index, frame, name)
            })?
        };
        unsafe { out.write(id) };
        Ok(())
    })
}

/// Bake snow maps from explicit current and optional initial meshes.
pub fn bake_snow_maps_from_meshes(
    engine: Option<&NativeEngine>,
    current: &SnowMesh,
    initial: Option<&SnowMesh>,
    default_bounds: Option<([f32; 3], [f32; 3])>,
    opts: &Value,
) -> anyhow::Result<Value> {
    let options = parse_bake_options(opts).map_err(|message| anyhow::anyhow!("{message}"))?;
    let target_tris = match &options.target {
        Some(target) => {
            let engine = engine.ok_or_else(|| {
                anyhow::anyhow!(
                    "snow bake target '{target}' needs a scene engine to read its UV layout"
                )
            })?;
            Some(extract_engine_target(
                engine,
                target,
                options.uv_map.as_deref(),
            )?)
        }
        None => None,
    };
    let baked = if let Some(triangles) = &target_tris {
        let params = SnowBakeParams {
            width: options.width,
            height: options.height,
            projection: SnowProjection::TargetUv { triangles },
            normal_space: options.normal_space,
            margin_px: options.margin_px,
        };
        bake_maps(current, initial, &params).map_err(|error| anyhow::anyhow!(error))?
    } else {
        let (min, max) = match options.region.or(default_bounds) {
            Some(bounds) => bounds,
            None => mesh_bounds(current, initial)?,
        };
        let params = SnowBakeParams {
            width: options.width,
            height: options.height,
            projection: SnowProjection::WorldRegion { min, max },
            normal_space: options.normal_space,
            margin_px: options.margin_px,
        };
        bake_maps(current, initial, &params).map_err(|error| anyhow::anyhow!(error))?
    };
    write_baked_maps(&baked, &options)
}

/// Materialize snow and bake maps on a borrowed engine scene with overlay sources.
pub fn bake_overlay_snow_maps(
    engine: &mut NativeEngine,
    overlay: &mut crate::EngineOverlay,
    snow_index: u32,
    frame: u32,
    opts: &Value,
) -> anyhow::Result<Value> {
    let options = parse_bake_options(opts).map_err(|message| anyhow::anyhow!("{message}"))?;
    let source = {
        let doc = overlay.ensure_doc();
        doc.film
            .snow
            .get(snow_index as usize)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("snow index {snow_index} is out of range"))?
    };
    coupling::prepare_coupled_frame(&*overlay.ensure_doc(), frame)
        .map_err(|error| anyhow::anyhow!("preparing coupled snow frame {frame}: {error:#}"))?;
    let (current, initial, bounds) = evaluate_source_frames(&source, frame, options.initial_frame)?;
    let target_tris = match &options.target {
        Some(target) => Some(extract_engine_target(
            &*engine,
            target,
            options.uv_map.as_deref(),
        )?),
        None => None,
    };
    let baked = bake_with_target(
        &options,
        &current.mesh,
        &initial.mesh,
        Some(bounds),
        target_tris.as_deref(),
    )?;
    write_baked_maps(&baked, &options)
}

pub(crate) fn bake_document_snow_maps(
    doc: &mut Document,
    snow_index: u32,
    frame: u32,
    opts: &Value,
) -> anyhow::Result<Value> {
    let options = parse_bake_options(opts).map_err(|message| anyhow::anyhow!("{message}"))?;
    let source = doc
        .film
        .snow
        .get(snow_index as usize)
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("snow index {snow_index} is out of range"))?;
    coupling::prepare_coupled_frame(&*doc, frame)
        .map_err(|error| anyhow::anyhow!("preparing coupled snow frame {frame}: {error:#}"))?;
    let (current, initial, bounds) = evaluate_source_frames(&source, frame, options.initial_frame)?;
    let target_tris = match &options.target {
        Some(target) => Some(extract_document_target(
            doc,
            target,
            options.uv_map.as_deref(),
        )?),
        None => None,
    };
    let baked = bake_with_target(
        &options,
        &current.mesh,
        &initial.mesh,
        Some(bounds),
        target_tris.as_deref(),
    )?;
    write_baked_maps(&baked, &options)
}

/// Bake snow maps for an overlay snow source; `opts_json` follows the snow bake schema.
///
/// # Safety
/// `opts_json` is null or a NUL-terminated UTF-8 JSON string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_snow_bake_maps(
    scene: u64,
    snow_index: u32,
    frame: u32,
    opts_json: *const c_char,
) -> BaStatus {
    boundary(|| {
        let value = resolve_ffi_opts(opts_json)?;
        if engine::is_engine_scene(scene) {
            engine::with_engine(scene, |ctx| {
                bake_overlay_snow_maps(
                    &mut *ctx.engine,
                    &mut *ctx.overlay,
                    snow_index,
                    frame,
                    &value,
                )
                .map_err(engine)?;
                Ok(())
            })
        } else {
            with(&SCENES, scene, |doc| {
                bake_document_snow_maps(doc, snow_index, frame, &value).map_err(engine)?;
                Ok(())
            })
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_quad(mesh: &mut SnowMesh, x0: f32, x1: f32, y0: f32, y1: f32, z: f32) {
        let base = mesh.positions.len() as u32;
        for p in [[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]] {
            mesh.positions.push(p);
            mesh.normals.push([0.0, 0.0, 1.0]);
            mesh.surface.push([0.0; 4]);
        }
        mesh.indices
            .extend([base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    fn decode_png16_gray(path: &std::path::Path) -> (u32, u32, Vec<u16>) {
        let bytes = std::fs::read(path).expect("read png");
        let decoder = png::Decoder::new(std::io::Cursor::new(bytes));
        let mut reader = decoder.read_info().expect("png info");
        let mut buf = vec![0u8; reader.output_buffer_size().expect("buf size")];
        let info = reader.next_frame(&mut buf).expect("png frame");
        assert_eq!(info.color_type, png::ColorType::Grayscale);
        assert_eq!(info.bit_depth, png::BitDepth::Sixteen);
        let raw = &buf[..info.buffer_size()];
        let samples: Vec<u16> = raw
            .chunks_exact(2)
            .map(|c| u16::from_be_bytes([c[0], c[1]]))
            .collect();
        (info.width, info.height, samples)
    }

    #[test]
    fn png16_height_normalizes_negative_and_multi_meter_ranges() {
        let tmp = tempfile::tempdir().expect("tempdir");

        // Case 1: entire snow cover below z = 0 m, with uncovered background outside margin.
        let mut neg = SnowMesh::default();
        push_quad(&mut neg, -1.0, -0.5, -1.0, 1.0, -0.156);
        push_quad(&mut neg, -0.5, 0.0, -1.0, 1.0, -0.063);
        let out_neg = tmp.path().join("neg");
        let res = bake_snow_maps_from_meshes(
            None,
            &neg,
            None,
            Some(([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0])),
            &json!({
                "output_dir": out_neg,
                "maps": ["height"],
                "format": "png16",
                "width": 8,
                "height": 4,
                "margin_px": 1,
            }),
        )
        .expect("bake negative snow");
        let h_min = res["height_min"].as_f64().unwrap();
        let h_max = res["height_max"].as_f64().unwrap();
        assert!((h_min - (-0.156)).abs() < 1e-4, "height_min={h_min}");
        assert!((h_max - (-0.063)).abs() < 1e-4, "height_max={h_max}");
        let (w, h, px) = decode_png16_gray(&out_neg.join("height.png"));
        assert_eq!((w, h), (8, 4));
        // Cols 0..2 cover [-1.0, -0.5] at height_min -> 0.
        assert_eq!(px[0], 0);
        assert_eq!(px[1], 0);
        // Cols 2..4 cover [-0.5, 0.0] at height_max -> 65535.
        assert_eq!(px[2], 65535);
        assert_eq!(px[3], 65535);
        // Col 4 is within margin_px=1 of col 3 -> dilated 65535.
        assert_eq!(px[4], 65535);
        // Cols 5..8 are uncovered background outside margin -> 0 (not 65535!).
        assert_eq!(px[5], 0);
        assert_eq!(px[7], 0);

        // Case 2: snow spanning below 0 m to above 1 m (-0.5 m .. 1.5 m, mid 0.5 m).
        let mut span = SnowMesh::default();
        push_quad(&mut span, -1.0, -0.34, -1.0, 1.0, -0.5);
        push_quad(&mut span, -0.34, 0.34, -1.0, 1.0, 0.5);
        push_quad(&mut span, 0.34, 1.0, -1.0, 1.0, 1.5);
        let out_span = tmp.path().join("span");
        let res = bake_snow_maps_from_meshes(
            None,
            &span,
            None,
            Some(([-1.0, -1.0, -1.0], [1.0, 1.0, 2.0])),
            &json!({
                "output_dir": out_span,
                "maps": ["height"],
                "format": "png16",
                "width": 6,
                "height": 2,
                "margin_px": 0,
            }),
        )
        .expect("bake spanning snow");
        let h_min = res["height_min"].as_f64().unwrap();
        let h_max = res["height_max"].as_f64().unwrap();
        assert!((h_min - (-0.5)).abs() < 1e-4);
        assert!((h_max - 1.5).abs() < 1e-4);
        let (_, _, px) = decode_png16_gray(&out_span.join("height.png"));
        let reconstruct = |sample: u16| h_min + (f64::from(sample) / 65535.0) * (h_max - h_min);
        assert!((reconstruct(px[0]) - (-0.5)).abs() < 1e-3);
        assert!((reconstruct(px[3]) - 0.5).abs() < 1e-3);
        assert!((reconstruct(px[5]) - 1.5).abs() < 1e-3);

        // Case 3: flat snow below 0 m still writes non-zero covered texels and zero background.
        let mut flat = SnowMesh::default();
        push_quad(&mut flat, -1.0, 0.0, -1.0, 1.0, -0.5);
        let out_flat = tmp.path().join("flat");
        bake_snow_maps_from_meshes(
            None,
            &flat,
            None,
            Some(([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0])),
            &json!({
                "output_dir": out_flat,
                "maps": ["height"],
                "format": "png16",
                "width": 4,
                "height": 2,
                "margin_px": 0,
            }),
        )
        .expect("bake flat negative snow");
        let (_, _, px) = decode_png16_gray(&out_flat.join("height.png"));
        assert_eq!(px[0], 65535);
        assert_eq!(px[1], 65535);
        assert_eq!(px[2], 0);
        assert_eq!(px[3], 0);

        // Case 4: png8 uses the same [height_min, height_max] normalization.
        let out_neg8 = tmp.path().join("neg8");
        bake_snow_maps_from_meshes(
            None,
            &neg,
            None,
            Some(([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0])),
            &json!({
                "output_dir": out_neg8,
                "maps": ["height"],
                "format": "png8",
                "width": 8,
                "height": 4,
                "margin_px": 0,
            }),
        )
        .expect("bake negative snow png8");
        let bytes = std::fs::read(out_neg8.join("height.png")).expect("read png8");
        let decoder = png::Decoder::new(std::io::Cursor::new(bytes));
        let mut reader = decoder.read_info().expect("png8 info");
        let mut buf = vec![0u8; reader.output_buffer_size().expect("buf size")];
        let info = reader.next_frame(&mut buf).expect("png8 frame");
        assert_eq!(info.color_type, png::ColorType::Grayscale);
        assert_eq!(info.bit_depth, png::BitDepth::Eight);
        let px8 = &buf[..info.buffer_size()];
        assert_eq!(px8[0], 0);
        assert_eq!(px8[2], 255);
        assert_eq!(px8[5], 0);

        // Case 5: high-elevation snow (2500.00..2500.05 m) preserves f64 precision in png16,
        // while exr32 keeps raw signed world metres.
        let mut high = SnowMesh::default();
        push_quad(&mut high, -1.0, 0.0, -1.0, 1.0, 2500.0);
        push_quad(&mut high, 0.0, 1.0, -1.0, 1.0, 2500.05);
        let out_high = tmp.path().join("high");
        let res_high = bake_snow_maps_from_meshes(
            None,
            &high,
            None,
            Some(([-1.0, -1.0, 2499.0], [1.0, 1.0, 2501.0])),
            &json!({
                "output_dir": out_high,
                "maps": ["height"],
                "format": "png16",
                "width": 4,
                "height": 2,
                "margin_px": 0,
            }),
        )
        .expect("bake high-elevation snow");
        assert!((res_high["height_min"].as_f64().unwrap() - 2500.0).abs() < 1e-3);
        assert!((res_high["height_max"].as_f64().unwrap() - 2500.05).abs() < 1e-3);
        let (_, _, px_high) = decode_png16_gray(&out_high.join("height.png"));
        assert_eq!(px_high[0], 0);
        assert_eq!(px_high[3], 65535);

        let out_exr = tmp.path().join("neg_exr");
        bake_snow_maps_from_meshes(
            None,
            &neg,
            None,
            Some(([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0])),
            &json!({
                "output_dir": out_exr,
                "maps": ["height"],
                "format": "exr32",
                "width": 8,
                "height": 4,
                "margin_px": 0,
            }),
        )
        .expect("bake negative snow exr32");
        let exr_img = exr::prelude::read_first_flat_layer_from_file(out_exr.join("height.exr"))
            .expect("decode exr32");
        let ch = &exr_img.layer_data.channel_data.list[0];
        let exr::image::FlatSamples::F32(ref samples) = ch.sample_data else {
            panic!("expected f32 EXR samples");
        };
        assert!((samples[0] - (-0.156)).abs() < 1e-4);
        assert!((samples[2] - (-0.063)).abs() < 1e-4);
    }
}
