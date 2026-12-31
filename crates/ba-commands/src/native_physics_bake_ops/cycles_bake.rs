//! Cycles UV bakes through the standalone render worker: `bake`.
//!
//! One map of a mesh object's material (combined lighting, diffuse colour, emission, ambient
//! occlusion or normals) is baked in the object's UV space. The evaluated scene is exported
//! as a `BSG1` descriptor and arena, `ba-cycles-worker` bakes it in a child process, and the
//! image replaces the destination only after it was checked.

use super::bake_maps::{Staging, destination};
use super::{Host, NativeContext, invalid, scene, state};
use ba_data_abi::blend::mesh::Mesh as BlendMesh;
use ba_core::dom::NativeEngine;
use ba_core::dom::eval::EvaluatedMesh;
use ba_core::dom::media::ImagePixels;
use ba_core::engine_abi::{CommandError, ErrorCode};
use ba_data_abi::scene_graph::shader::{Link, MaterialGraph, Node, Value as ShaderValue};
use ba_data_abi::scene_graph::{Affine, Id, NULL, Scene, Snapshot, wire};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ffi::OsString;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const PASSES: &[&str] = &[
    "COMBINED",
    "DIFFUSE",
    "GLOSSY",
    "TRANSMISSION",
    "EMIT",
    "NORMAL",
    "AO",
    "ROUGHNESS",
    "SHADOW",
    "UV",
    "ENVIRONMENT",
    "POSITION",
];
const PASS_FILTERS: &[&str] = &[
    "DIRECT",
    "INDIRECT",
    "COLOR",
    "DIFFUSE",
    "GLOSSY",
    "TRANSMISSION",
    "SUBSURFACE",
    "AO",
    "EMIT",
    "NONE",
];
const MARGIN_TYPES: &[&str] = &["EXTEND", "ADJACENT_FACES"];
const NORMAL_SPACES: &[&str] = &["TANGENT", "OBJECT", "WORLD"];
const NORMAL_SWIZZLES: &[&str] = &["POS_X", "POS_Y", "POS_Z", "NEG_X", "NEG_Y", "NEG_Z"];
const DEVICES: &[&str] = &[
    "AUTO", "GPU", "CPU", "METAL", "OPTIX", "CUDA", "HIP", "ONEAPI",
];
const FORMATS: &[&str] = &["auto", "exr32", "png16", "png8"];

/// The image encoding of a bake result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OutputFormat {
    Exr32,
    Png16,
    Png8,
}

impl OutputFormat {
    fn is_exr(self) -> bool {
        matches!(self, Self::Exr32)
    }
}

/// How often a running worker is checked for its exit and for cancellation.
const POLL: Duration = Duration::from_millis(10);

/// How much of the end of each output stream of the worker is kept.
const KEPT_OUTPUT: usize = 64 << 10;

/// How long the output streams are read after the worker has exited.
const DRAIN: Duration = Duration::from_secs(2);

/// The largest UV coordinate the worker's scene reader takes.
const UV_LIMIT: f32 = 1e10;

/// The parameters `bake` accepts.
pub fn params_schema() -> Value {
    let mut properties = serde_json::Map::new();
    for (k, v) in [
        ("object", json!({"type": "string", "minLength": 1})),
        ("path", json!({"type": "string", "minLength": 1})),
        ("image_name", json!({"type": "string", "minLength": 1})),
        ("type", json!({"type": "string", "enum": PASSES, "default": "COMBINED"})),
        ("resolution", json!({"type": "integer", "minimum": 1, "default": 1024})),
        ("width", json!({"type": "integer", "minimum": 1})),
        ("height", json!({"type": "integer", "minimum": 1})),
        ("samples", json!({"type": "integer", "minimum": 1, "default": 16})),
        ("margin", json!({"type": "integer", "minimum": 0, "default": 16})),
        ("margin_type", json!({"type": "string", "enum": MARGIN_TYPES, "default": "ADJACENT_FACES"})),
        ("device", json!({"type": "string", "enum": DEVICES, "default": "AUTO"})),
        (
            "pass_filter",
            json!({
                "anyOf": [
                    {"type": "string"},
                    {"type": "array", "items": {"type": "string", "enum": PASS_FILTERS}}
                ]
            }),
        ),
        ("pass_direct", json!({"type": "boolean"})),
        ("pass_indirect", json!({"type": "boolean"})),
        ("pass_color", json!({"type": "boolean"})),
        (
            "material_slots",
            json!({"type": "array", "items": {"type": "integer", "minimum": 0}}),
        ),
        ("normal_space", json!({"type": "string", "enum": NORMAL_SPACES, "default": "TANGENT"})),
        ("normal_r", json!({"type": "string", "enum": NORMAL_SWIZZLES, "default": "POS_X"})),
        ("normal_g", json!({"type": "string", "enum": NORMAL_SWIZZLES, "default": "POS_Y"})),
        ("normal_b", json!({"type": "string", "enum": NORMAL_SWIZZLES, "default": "POS_Z"})),
        (
            "normal_swizzle",
            json!({
                "anyOf": [
                    {"type": "string"},
                    {
                        "type": "array",
                        "minItems": 3,
                        "maxItems": 3,
                        "items": {"type": "string", "enum": NORMAL_SWIZZLES}
                    }
                ]
            }),
        ),
        ("use_selected_to_active", json!({"type": "boolean"})),
        (
            "source_objects",
            json!({"type": "array", "items": {"type": "string", "minLength": 1}}),
        ),
        ("use_cage", json!({"type": "boolean"})),
        ("cage_object", json!({"type": "string", "minLength": 1})),
        ("cage_extrusion", json!({"type": "number", "minimum": 0.0})),
        ("max_ray_distance", json!({"type": "number", "minimum": 0.0})),
        ("uv_map", json!({"type": "string", "minLength": 1})),
        ("uv_layer", json!({"type": "string", "minLength": 1})),
        (
            "uv",
            json!({
                "type": "array",
                "items": {
                    "type": "array", "minItems": 2, "maxItems": 2,
                    "items": {"type": "number", "minimum": -UV_LIMIT, "maximum": UV_LIMIT}
                }
            }),
        ),
        ("unwrap", json!({"type": "boolean"})),
        ("format", json!({"type": "string", "enum": FORMATS, "default": "auto"})),
        ("frame", json!({"type": "integer", "minimum": 0})),
    ] {
        properties.insert(k.to_owned(), v);
    }
    json!({
        "type": "object",
        "additionalProperties": false,
        "required": ["object"],
        "properties": Value::Object(properties),
    })
}

/// The result `bake` returns.
pub fn result_schema() -> Value {
    json!({
        "type": "object",
        "additionalProperties": false,
        "required": [
            "object", "type", "texels", "bytes", "width", "height", "resolution",
            "device", "samples", "margin", "uv"
        ],
        "properties": {
            "path": {"type": "string"},
            "image_name": {"type": "string", "minLength": 1},
            "object": {"type": "string"},
            "type": {"type": "string", "enum": PASSES},
            "texels": {"type": "integer", "minimum": 1},
            "bytes": {"type": "integer", "minimum": 1},
            "width": {"type": "integer", "minimum": 1},
            "height": {"type": "integer", "minimum": 1},
            "resolution": {"type": "integer", "minimum": 1},
            "device": {"type": "string", "enum": DEVICES},
            "samples": {"type": "integer", "minimum": 1},
            "margin": {"type": "integer", "minimum": 0},
            "uv": {"type": "string", "enum": ["mesh", "generated"]}
        }
    })
}

fn params_hint() -> &'static str {
    "Check ba bake --help for the parameters and their ranges."
}

/// A validated `bake` request.
#[derive(Clone, Debug, PartialEq)]
struct Request {
    object: String,
    /// The destination image, resolved by the host.
    path: Option<PathBuf>,
    /// The scene Image datablock to create or update with the baked pixels.
    image_name: Option<String>,
    format: OutputFormat,
    pass: String,
    pass_filter: String,
    resolution: u32,
    width: u32,
    height: u32,
    samples: u32,
    margin: u32,
    margin_type: String,
    material_slots: Vec<u32>,
    normal_space: String,
    normal_r: String,
    normal_g: String,
    normal_b: String,
    use_selected_to_active: bool,
    source_objects: Vec<String>,
    use_cage: bool,
    cage_object: Option<String>,
    cage_extrusion: f32,
    max_ray_distance: f32,
    device: String,
    uv_map: Option<String>,
    /// One UV pair per triangle corner, for a mesh without a UV map.
    uv: Option<Vec<[f32; 2]>>,
    unwrap: bool,
    /// The frame to evaluate the scene at during export.
    frame: Option<u32>,
}

fn integer(params: &Value, key: &str, default: u32) -> Result<u32, CommandError> {
    // The parameter check admits integral JSON floats.
    let Some(value) = params.get(key) else {
        return Ok(default);
    };
    let n = value.as_f64().unwrap_or(f64::NAN);
    if !n.is_finite() || n < 0.0 || n > f64::from(u32::MAX) {
        return Err(invalid(
            format!("Invalid bake parameters: params.{key} is out of range"),
            params_hint(),
        ));
    }
    Ok(n as u32)
}

fn parse(host: &dyn Host, params: &Value) -> Result<Request, CommandError> {
    if params.get("object").and_then(Value::as_str).is_none() {
        return Err(invalid("missing bake object", params_hint()));
    }
    let has_path = params.get("path").and_then(Value::as_str).is_some();
    let has_image_name = params.get("image_name").and_then(Value::as_str).is_some();
    if !has_path && !has_image_name {
        return Err(invalid("missing bake path", params_hint()));
    }
    let problems = crate::spec_abi::validate_params(params, &params_schema());
    if !problems.is_empty() {
        return Err(invalid(
            format!("Invalid bake parameters: {}", problems.join("; ")),
            params_hint(),
        ));
    }
    let text = |key: &str, default: &str| {
        params
            .get(key)
            .and_then(Value::as_str)
            .unwrap_or(default)
            .to_owned()
    };
    let requested = params
        .get("path")
        .and_then(Value::as_str)
        .map(PathBuf::from);
    let image_name = params
        .get("image_name")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let extension = |wanted: &str| {
        requested.as_ref().is_some_and(|path| {
            path.extension()
                .is_some_and(|extension| extension.eq_ignore_ascii_case(wanted))
        })
    };
    let requested_format = text("format", "auto");
    let format = match requested_format.as_str() {
        "auto" => {
            if requested.is_none() || extension("exr") {
                OutputFormat::Exr32
            } else if extension("png") {
                OutputFormat::Png16
            } else {
                return Err(invalid(
                    "expected .png or .exr output",
                    "Give path a .png or .exr file name.",
                ));
            }
        }
        "exr32" => {
            if requested.is_some() && !extension("exr") {
                return Err(invalid(
                    "expected .exr output for format exr32",
                    "Give path a .exr file name, or use format png16/png8 for .png.",
                ));
            }
            OutputFormat::Exr32
        }
        "png16" => {
            if requested.is_some() && !extension("png") {
                return Err(invalid(
                    "expected .png output for format png16",
                    "Give path a .png file name, or use format exr32 for .exr.",
                ));
            }
            OutputFormat::Png16
        }
        "png8" => {
            if requested.is_some() && !extension("png") {
                return Err(invalid(
                    "expected .png output for format png8",
                    "Give path a .png file name, or use format exr32 for .exr.",
                ));
            }
            OutputFormat::Png8
        }
        other => {
            return Err(invalid(
                format!(
                    "Invalid bake parameters: params.format: '{other}' is not one of {}",
                    FORMATS.join(", ")
                ),
                params_hint(),
            ));
        }
    };
    let parse_swizzle_axis = |axis: &str| -> Result<String, CommandError> {
        let axis = axis.trim();
        if NORMAL_SWIZZLES.contains(&axis) {
            Ok(axis.to_owned())
        } else {
            Err(invalid(
                format!(
                    "Invalid bake parameters: params.normal_swizzle: unknown axis '{axis}' (use {})",
                    NORMAL_SWIZZLES.join(", ")
                ),
                params_hint(),
            ))
        }
    };
    let normal_swizzle = match params.get("normal_swizzle") {
        None | Some(Value::Null) => None,
        Some(Value::String(value)) => {
            let parts: Vec<&str> = value.split(',').map(str::trim).collect();
            let [r, g, b] = parts.as_slice() else {
                return Err(invalid(
                    "Invalid bake parameters: params.normal_swizzle: expected three comma-separated axes",
                    params_hint(),
                ));
            };
            Some([
                parse_swizzle_axis(r)?,
                parse_swizzle_axis(g)?,
                parse_swizzle_axis(b)?,
            ])
        }
        Some(Value::Array(items)) => {
            let mut axes: [String; 3] = [
                String::new(),
                String::new(),
                String::new(),
            ];
            if items.len() != axes.len() {
                return Err(invalid(
                    "Invalid bake parameters: params.normal_swizzle: expected three axes",
                    params_hint(),
                ));
            }
            for (slot, item) in axes.iter_mut().zip(items) {
                let value = item.as_str().ok_or_else(|| {
                    invalid(
                        "Invalid bake parameters: params.normal_swizzle: entries must be strings",
                        params_hint(),
                    )
                })?;
                *slot = parse_swizzle_axis(value)?;
            }
            Some(axes)
        }
        Some(_) => {
            return Err(invalid(
                "Invalid bake parameters: params.normal_swizzle: expected a string or array",
                params_hint(),
            ));
        }
    };
    let frame = match params.get("frame") {
        None | Some(Value::Null) => None,
        Some(value) => {
            let number = value.as_f64().ok_or_else(|| {
                invalid(
                    "Invalid bake parameters: params.frame: expected a non-negative integer",
                    params_hint(),
                )
            })?;
            if !number.is_finite()
                || number < 0.0
                || number.fract() != 0.0
                || number > f64::from(i32::MAX)
            {
                return Err(invalid(
                    "Invalid bake parameters: params.frame: expected a non-negative integer",
                    params_hint(),
                ));
            }
            Some(number as u32)
        }
    };
    let uv = match params.get("uv") {
        None | Some(Value::Null) => None,
        Some(uv) => {
            let pairs: Vec<[f32; 2]> = serde_json::from_value(uv.clone()).map_err(|error| {
                invalid(
                    format!("Invalid bake parameters: params.uv: {error}"),
                    params_hint(),
                )
            })?;
            // A number the schema lets through can still leave the range as a float.
            if pairs
                .iter()
                .flatten()
                .any(|value| !value.is_finite() || value.abs() > UV_LIMIT)
            {
                return Err(invalid(
                    format!(
                        "Invalid bake parameters: params.uv: coordinates must be within -{UV_LIMIT:e}..{UV_LIMIT:e}"
                    ),
                    params_hint(),
                ));
            }
            Some(pairs)
        }
    };
    let pass_direct = params.get("pass_direct").and_then(Value::as_bool);
    let pass_indirect = params.get("pass_indirect").and_then(Value::as_bool);
    let pass_color = params.get("pass_color").and_then(Value::as_bool);
    let has_pass_flags =
        pass_direct.is_some() || pass_indirect.is_some() || pass_color.is_some();
    let filter = match params.get("pass_filter") {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(items)) => {
            let mut out = Vec::new();
            for item in items {
                out.push(
                    item.as_str()
                        .ok_or_else(|| {
                            invalid(
                                "Invalid bake parameters: params.pass_filter: entries must be strings",
                                params_hint(),
                            )
                        })?
                        .to_owned(),
                );
            }
            out.join(",")
        }
        Some(_) => {
            return Err(invalid(
                "Invalid bake parameters: params.pass_filter: expected a string or array",
                params_hint(),
            ));
        }
    };
    let mut seen = BTreeSet::new();
    let mut tokens = Vec::new();
    for token in filter.split(',').map(str::trim).filter(|t| !t.is_empty()) {
        if !PASS_FILTERS.contains(&token) {
            return Err(invalid(
                format!(
                    "Invalid bake parameters: params.pass_filter: unknown filter '{token}' (use {})",
                    PASS_FILTERS.join(", ")
                ),
                params_hint(),
            ));
        }
        if seen.insert(token.to_owned()) {
            tokens.push(token.to_owned());
        }
    }
    if has_pass_flags {
        if tokens.is_empty() && params.get("pass_filter").is_none_or(Value::is_null) {
            if pass_direct.unwrap_or(true) {
                tokens.push("DIRECT".to_owned());
            }
            if pass_indirect.unwrap_or(true) {
                tokens.push("INDIRECT".to_owned());
            }
            if pass_color.unwrap_or(true) {
                tokens.push("COLOR".to_owned());
            }
        } else {
            let mut set: BTreeSet<String> = tokens.into_iter().collect();
            for (flag, token) in [
                (pass_direct, "DIRECT"),
                (pass_indirect, "INDIRECT"),
                (pass_color, "COLOR"),
            ] {
                match flag {
                    Some(true) => {
                        set.insert(token.to_owned());
                    }
                    Some(false) => {
                        set.remove(token);
                    }
                    None => {}
                }
            }
            tokens = PASS_FILTERS
                .iter()
                .filter(|t| set.contains(**t))
                .map(|t| (*t).to_owned())
                .collect();
        }
    }
    let pass_filter = tokens.join(",");
    let uv_map = {
        let a = params.get("uv_map").and_then(Value::as_str);
        let b = params.get("uv_layer").and_then(Value::as_str);
        match (a, b) {
            (Some(a), Some(b)) if a != b => {
                return Err(invalid(
                    "Invalid bake parameters: params.uv_map: uv_map and uv_layer name different UV maps",
                    params_hint(),
                ));
            }
            (Some(name), _) | (_, Some(name)) => Some(name.to_owned()),
            _ => None,
        }
    };
    let unwrap = params.get("unwrap") == Some(&Value::Bool(true));
    if uv_map.is_some() && (unwrap || uv.is_some()) {
        return Err(invalid(
            "cannot combine uv_map/uv_layer with uv or unwrap",
            params_hint(),
        ));
    }
    let material_slots: Vec<u32> = params
        .get("material_slots")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_u64)
                .map(|slot| slot as u32)
                .collect()
        })
        .unwrap_or_default();
    let source_objects: Vec<String> = params
        .get("source_objects")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();
    let use_selected_to_active = params
        .get("use_selected_to_active")
        .and_then(Value::as_bool)
        .unwrap_or(!source_objects.is_empty());
    let use_cage = params
        .get("use_cage")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let cage_object = params
        .get("cage_object")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let cage_extrusion = params
        .get("cage_extrusion")
        .and_then(Value::as_f64)
        .unwrap_or(0.0) as f32;
    let max_ray_distance = params
        .get("max_ray_distance")
        .and_then(Value::as_f64)
        .unwrap_or(0.0) as f32;
    let resolution = integer(params, "resolution", 1024)?;
    let width = integer(params, "width", resolution)?;
    let height = integer(params, "height", resolution)?;
    let mut normal_r = text("normal_r", "POS_X");
    let mut normal_g = text("normal_g", "POS_Y");
    let mut normal_b = text("normal_b", "POS_Z");
    if let Some(swizzle) = normal_swizzle {
        for (key, axis, supplied) in [
            (
                "normal_r",
                &swizzle[0],
                params.get("normal_r").and_then(Value::as_str),
            ),
            (
                "normal_g",
                &swizzle[1],
                params.get("normal_g").and_then(Value::as_str),
            ),
            (
                "normal_b",
                &swizzle[2],
                params.get("normal_b").and_then(Value::as_str),
            ),
        ] {
            if let Some(supplied) = supplied
                && supplied != axis
            {
                return Err(invalid(
                    format!(
                        "Invalid bake parameters: params.normal_swizzle: disagrees with {key} ('{supplied}' vs '{axis}')"
                    ),
                    params_hint(),
                ));
            }
        }
        normal_r = swizzle[0].clone();
        normal_g = swizzle[1].clone();
        normal_b = swizzle[2].clone();
    }
    Ok(Request {
        object: text("object", ""),
        path: requested.map(|path| destination(host, &path)).transpose()?,
        image_name,
        format,
        pass: text("type", "COMBINED"),
        pass_filter,
        resolution,
        width,
        height,
        samples: integer(params, "samples", 16)?,
        margin: integer(params, "margin", 16)?,
        margin_type: text("margin_type", "ADJACENT_FACES"),
        material_slots,
        normal_space: text("normal_space", "TANGENT"),
        normal_r,
        normal_g,
        normal_b,
        use_selected_to_active,
        source_objects,
        use_cage,
        cage_object,
        cage_extrusion,
        max_ray_distance,
        device: {
            let requested = text("device", "AUTO");
            match requested.as_str() {
                "AUTO" | "GPU" => {
                    if host.gpu_enabled() && std::env::var("BAKU_GPU").as_deref() != Ok("0") {
                        "AUTO".to_owned()
                    } else {
                        "CPU".to_owned()
                    }
                }
                _ => requested,
            }
        },
        uv_map,
        uv,
        unwrap,
        frame,
    })
}

/// One triangle of a square grid per mesh triangle, so every triangle gets its own texels.
fn atlas_uvs(count: usize) -> Vec<[f32; 2]> {
    let side = (count as f64).sqrt().ceil() as usize;
    let mut uv = Vec::with_capacity(3 * count);
    for i in 0..count {
        let x = (i % side) as f32;
        let y = (i / side) as f32;
        let n = side as f32;
        uv.extend([
            [x / n, y / n],
            [(x + 1.) / n, y / n],
            [(x + 0.5) / n, (y + 1.) / n],
        ]);
    }
    uv
}

/// The power of two that brings a miniature object's local units back into a range the
/// worker's intersection code handles, 1 for everything else.
fn unit_scale(m: &Affine) -> f32 {
    let det = m[0] * (m[5] * m[10] - m[6] * m[9]) - m[1] * (m[4] * m[10] - m[6] * m[8])
        + m[2] * (m[4] * m[9] - m[5] * m[8]);
    let mut d = det.abs();
    let mut scale = 1.;
    while d > 0. && d <= 1e-12 {
        d *= 8.;
        scale *= 2.;
    }
    scale
}

/// Reduce `scene` to what the worker accepts: meshes that an object uses, the active camera
/// and the lights, all placed in world space. UV maps no shader reads are dropped, except on
/// the bake target `target`, whose UV map is the atlas.
fn project(scene: &mut Scene, target: Id) {
    // UV rays do not use a camera, but the worker populates its camera before it selects
    // the bake pass. Give camera-less assets one in the exported scene only.
    if scene.cameras.is_empty() {
        let mut candidate = 1u128;
        while scene.entities.contains_key(&candidate.to_le_bytes()) {
            candidate += 1;
        }
        let id = candidate.to_le_bytes();
        let mut entity = ba_data_abi::scene_graph::Entity::new(id);
        entity.transform[11] = 10.;
        scene.entities.insert(id, entity);
        scene.cameras.insert(
            id,
            ba_data_abi::scene_graph::Camera {
                entity: id,
                projection: 1,
                fit: 0,
                lens_mm: 50.,
                sensor_x_mm: 36.,
                sensor_y_mm: 24.,
                shift_x: 0.,
                shift_y: 0.,
                ortho_scale: 1.,
                near: 0.1,
                far: 1000.,
                focus_m: 10.,
                fstop: 0.,
                aperture_ratio: 1.,
                blade_rotation: 0.,
                blades: 0,
                options: NULL,
            },
        );
    }
    let active = scene
        .cameras
        .contains_key(&scene.render.camera)
        .then_some(scene.render.camera)
        .or_else(|| scene.cameras.keys().next().copied());
    let mut actors: HashSet<Id> = scene.lights.values().map(|light| light.entity).collect();
    if let Some(camera) = active.and_then(|id| scene.cameras.get(&id)) {
        actors.insert(camera.entity);
    }
    // Shared geometry stays in its own units.
    let mut used: HashMap<Id, f32> = HashMap::new();
    for entity in scene.entities.values() {
        if scene
            .meshes
            .get(&entity.geometry)
            .is_some_and(|mesh| !mesh.indices.is_empty())
        {
            used.entry(entity.geometry)
                .and_modify(|scale| *scale = 1.)
                .or_insert_with(|| unit_scale(&entity.transform));
        }
    }
    scene.cameras.retain(|id, _| Some(*id) == active);
    scene.render.camera = active.unwrap_or_default();
    scene.meshes.retain(|id, _| used.contains_key(id));
    let materials = &scene.materials;
    for (id, mesh) in &mut scene.meshes {
        let reads_uv = mesh.slots.iter().any(|slot| {
            materials.get(slot).is_some_and(|graph| {
                graph
                    .nodes
                    .values()
                    .any(|node| matches!(node.ty, "image_texture" | "normal_map"))
                    || graph.links.iter().any(|link| link.out == "UV")
            })
        });
        if *id != target && !reads_uv {
            mesh.uv = Vec::new();
        }
    }
    scene.entities.retain(|id, entity| {
        // Transforms are already in world space.
        entity.parent = [0; 16];
        actors.contains(id) || used.contains_key(&entity.geometry)
    });
    // An asset that is tied to a mesh by its positions (named attributes, hair strands) or
    // that stands in for a library material would lose its mesh to a change of units.
    let bound = scene.assets.0.values().any(|asset| {
        [b"BAATTR01", b"BAHAIR01", b"BALINK01"]
            .iter()
            .any(|magic| asset.starts_with(*magic))
    });
    for entity in scene.entities.values_mut() {
        let Some(&scale) = used.get(&entity.geometry) else {
            continue;
        };
        if scale == 1. || entity.motion != NULL {
            continue;
        }
        let Some(mesh) = scene.meshes.get_mut(&entity.geometry) else {
            continue;
        };
        // Textures and attributes are read in the mesh's own units.
        let reads_position = mesh.slots.iter().any(|slot| {
            materials.get(slot).is_some_and(|graph| {
                graph.nodes.values().any(|node| {
                    node.ty.ends_with("_texture")
                        || matches!(node.ty, "texture_coordinate" | "attribute")
                })
            })
        });
        if mesh.deform != NULL || reads_position || bound {
            continue;
        }
        for value in mesh.positions.iter_mut().flatten() {
            *value /= scale;
        }
        for row in entity.transform.as_chunks_mut::<4>().0 {
            for value in &mut row[..3] {
                *value *= scale;
            }
        }
    }
}

fn color_bytes(value: f32) -> [u8; 4] {
    (if value == 0. { 0. } else { value }).to_le_bytes()
}

fn authored_corners(authored: &BlendMesh, evaluated: &EvaluatedMesh) -> Option<Vec<[usize; 3]>> {
    if authored.positions.len() != evaluated.positions.len() {
        return None;
    }
    let mut corners = Vec::with_capacity(evaluated.triangles.len());
    let mut triangles = evaluated.triangles.iter();
    for face in 0..authored.face_count() {
        let start = usize::try_from(*authored.face_offsets.get(face)?).ok()?;
        let verts = authored.face_verts(face)?;
        for _ in 0..verts.len().checked_sub(2)? {
            let triangle = triangles.next()?;
            let mut mapped = [0usize; 3];
            for (slot, &vertex) in mapped.iter_mut().zip(triangle) {
                let vertex = i32::try_from(vertex).ok()?;
                *slot = start + verts.iter().position(|&candidate| candidate == vertex)?;
            }
            corners.push(mapped);
        }
    }
    triangles.next().is_none().then_some(corners)
}

fn carried_uv_name(authored: &BlendMesh) -> Option<String> {
    authored
        .uv_maps
        .iter()
        .find(|layer| Arc::ptr_eq(&layer.values, &authored.uvs))
        .or_else(|| {
            authored
                .uv_maps
                .iter()
                .find(|layer| layer.values.as_ref() == authored.uvs.as_ref())
        })
        .map(|layer| layer.name.clone())
}

fn layer_triangle_uvs(
    object: &str,
    authored: &BlendMesh,
    evaluated: &EvaluatedMesh,
    layer_name: &str,
    carried_name: Option<&str>,
) -> Result<Vec<[f32; 2]>, CommandError> {
    let map = authored.uv_map(layer_name).ok_or_else(|| {
        state(
            format!("UV map '{layer_name}' not found on object '{object}'"),
            format!(
                "Available UV maps: {}.",
                authored
                    .uv_maps
                    .iter()
                    .map(|layer| layer.name.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        )
    })?;
    if map.values.len() != authored.corner_verts.len() {
        return Err(state(
            format!("UV map '{layer_name}' on object '{object}' does not match its face corners"),
            "Check the mesh UV layer and bake again.",
        ));
    }
    if let Some(corners) = authored_corners(authored, evaluated) {
        let mut out = Vec::with_capacity(evaluated.triangles.len() * 3);
        for triangle in corners {
            for corner in triangle {
                out.push(map.values[corner]);
            }
        }
        return Ok(out);
    }
    if carried_name == Some(layer_name) && evaluated.uvs.len() == evaluated.triangles.len() * 3 {
        return Ok(evaluated.uvs.clone());
    }
    Err(state(
        format!("UV map '{layer_name}' does not reach the evaluated mesh of object '{object}'"),
        "Apply the modifiers that change the faces, or make that UV map the active map, then bake again.",
    ))
}

fn rewrite_graph(graph: &MaterialGraph, render_uv: &str) -> Option<MaterialGraph> {
    let mut out = graph.clone();
    let texcoord: BTreeSet<u32> = out
        .nodes
        .iter()
        .filter(|(_, node)| node.ty == "texture_coordinate")
        .map(|(&id, _)| id)
        .collect();
    let default_uvmap: BTreeSet<u32> = out
        .nodes
        .iter()
        .filter(|(_, node)| {
            node.ty == "uvmap"
                && match node.params.get("attribute") {
                    None => true,
                    Some(ShaderValue::Str(s)) => s.is_empty(),
                    _ => false,
                }
        })
        .map(|(&id, _)| id)
        .collect();
    let uv_links = out.links.iter().any(|link| {
        (link.out == "UV" && texcoord.contains(&link.src)) || default_uvmap.contains(&link.src)
    });
    let unlinked: Vec<u32> = out
        .nodes
        .iter()
        .filter(|(_, node)| node.ty == "image_texture")
        .filter_map(|(&id, _)| {
            (!out
                .links
                .iter()
                .any(|link| link.dst == id && link.inlet == "vector"))
            .then_some(id)
        })
        .collect();
    let default_normal_maps: Vec<u32> = out
        .nodes
        .iter()
        .filter(|(_, node)| {
            node.ty == "normal_map"
                && match node.params.get("attribute") {
                    None => true,
                    Some(ShaderValue::Str(s)) => s.is_empty(),
                    _ => false,
                }
        })
        .map(|(&id, _)| id)
        .collect();
    if !uv_links && unlinked.is_empty() && default_normal_maps.is_empty() {
        return None;
    }
    for nm_id in default_normal_maps {
        if let Some(node) = out.nodes.get_mut(&nm_id) {
            node.params.insert(
                "attribute",
                ShaderValue::Str(format!(".cycles.uv.{render_uv}")),
            );
        }
    }
    if uv_links || !unlinked.is_empty() {
    let attr_id = out.nodes.keys().next_back().copied().unwrap_or(0) + 1;
    let mut params = BTreeMap::new();
    params.insert(
        "attribute",
        ShaderValue::Str(format!(".cycles.uv.{render_uv}")),
    );
    out.nodes.insert(
        attr_id,
        Node {
            ty: "attribute",
            params,
        },
    );
    for link in &mut out.links {
        if (link.out == "UV" && texcoord.contains(&link.src)) || default_uvmap.contains(&link.src) {
            link.src = attr_id;
            link.out = "vector";
        }
    }
    for target in unlinked {
        out.links.push(Link {
            src: attr_id,
            out: "vector",
            dst: target,
            inlet: "vector",
        });
    }
    }
    let mut keep = BTreeSet::new();
    keep.insert(0u32);
    loop {
        let mut changed = false;
        for link in &out.links {
            if keep.contains(&link.dst)
                && !keep.contains(&link.src)
                && out.nodes.contains_key(&link.src)
            {
                keep.insert(link.src);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    out.nodes.retain(|id, _| keep.contains(id));
    out.links
        .retain(|link| keep.contains(&link.src) && keep.contains(&link.dst));
    Some(out)
}

fn rewrite_materials(scene: &mut Scene, entity: Id, geometry: Id, render_uv: &str) -> bool {
    let Some(mesh) = scene.meshes.get(&geometry) else {
        return false;
    };
    let slots = mesh.slots.clone();
    let mut mapping = HashMap::new();
    for old in slots {
        if mapping.contains_key(&old) {
            continue;
        }
        let Some(graph) = scene.materials.get(&old) else {
            continue;
        };
        let Some(rewritten) = rewrite_graph(graph, render_uv) else {
            continue;
        };
        let hash = blake3::hash(&[&b"bake target material"[..], &old, &entity, &geometry].concat());
        let mut private = [0u8; 16];
        private.copy_from_slice(&hash.as_bytes()[..16]);
        scene.materials.insert(private, rewritten);
        mapping.insert(old, private);
    }
    if mapping.is_empty() {
        return false;
    }
    if let Some(mesh) = scene.meshes.get_mut(&geometry) {
        for slot in &mut mesh.slots {
            if let Some(new) = mapping.get(slot) {
                *slot = *new;
            }
        }
    }
    true
}

fn emit_uv_attribute(
    scene: &mut Scene,
    geometry: Id,
    owner: &str,
    label: &str,
    uvs: &[[f32; 2]],
) -> Result<(), CommandError> {
    let mesh = scene
        .meshes
        .get(&geometry)
        .ok_or_else(|| state("missing bake mesh", "Pass a mesh bake target."))?;
    if uvs.len() != mesh.indices.len() * 3 {
        return Err(state(
            "UV attribute does not match bake triangles",
            "Bake again after evaluating the mesh.",
        ));
    }
    let positions: Vec<u8> = mesh
        .positions
        .iter()
        .flatten()
        .copied()
        .flat_map(color_bytes)
        .collect();
    let indices: Vec<u8> = mesh
        .indices
        .iter()
        .flatten()
        .copied()
        .flat_map(u32::to_le_bytes)
        .collect();
    let mut data = b"BAATTR01".to_vec();
    data.extend(wire::slab_hash(
        13,
        7,
        12,
        mesh.positions.len() as u64,
        &positions,
    ));
    data.extend(wire::slab_hash(
        13,
        9,
        12,
        mesh.indices.len() as u64,
        &indices,
    ));
    data.extend((owner.len() as u32).to_le_bytes());
    data.extend(owner.as_bytes());
    data.extend((label.len() as u32).to_le_bytes());
    data.extend(label.as_bytes());
    data.push(1);
    for uv in uvs {
        for value in [uv[0], uv[1], 0., 1.] {
            data.extend(color_bytes(value));
        }
    }
    let hash = wire::slab_hash(13, 1, 1, data.len() as u64, &data);
    let id: [u8; 16] = hash[..16].try_into().unwrap();
    scene.assets.0.entry(id).or_insert(data);
    Ok(())
}

/// The scene the worker bakes and the entity it bakes.
#[derive(Debug)]
struct Export {
    snapshot: Snapshot,
    entity: Id,
    sources: Vec<Id>,
    cage: Option<Id>,
    /// Whether the atlas was generated for this bake instead of read from the mesh.
    generated: bool,
}

/// Give the bake target of `scene` the UVs the request asks for and return the geometry
/// that then carries its atlas, and whether the atlas was generated. `has_uv_map` is what
/// the authored mesh says: the evaluated stream alone does not tell, because a textured
/// material on a mesh without a UV map gets one made up.
fn place_uvs(
    scene: &mut Scene,
    entity: Id,
    geometry: Id,
    has_uv_map: bool,
    request: &Request,
) -> Result<(Id, bool), CommandError> {
    let object = &request.object;
    let mesh = scene
        .meshes
        .get(&geometry)
        .ok_or_else(|| state("bake target is not a mesh", "Pass a mesh object."))?;
    if mesh.indices.is_empty() {
        return Err(state(
            "bake wrote 0 texels: empty mesh",
            "Give the bake target at least one face.",
        ));
    }
    let triangles = mesh.indices.len();
    let (uv, generated) = match &request.uv {
        Some(uv) => {
            if request.unwrap || has_uv_map {
                return Err(invalid(
                    "cannot replace authored UVs or combine --uv and --unwrap",
                    "Pass uv only for a mesh without a UV map, and not together with unwrap.",
                ));
            }
            if uv.len() != triangles * 3 {
                return Err(invalid(
                    "expected one UV pair per triangle corner",
                    format!(
                        "'{object}' has {triangles} triangles: pass {} pairs.",
                        triangles * 3
                    ),
                ));
            }
            (uv.clone(), false)
        }
        None if has_uv_map => {
            if mesh.uv.len() != triangles * 3 {
                return Err(state(
                    format!("the UV map of object {object:?} does not reach its evaluated mesh"),
                    "Apply the modifiers that drop the UV map, then bake again.",
                ));
            }
            return Ok((geometry, false));
        }
        None => {
            if !request.unwrap {
                return Err(state(
                    format!(
                        "object {object:?} has no UV map; pass --unwrap true to generate an atlas"
                    ),
                    "Unwrap the mesh, or pass unwrap: true or one uv pair per triangle corner.",
                ));
            }
            (atlas_uvs(triangles), true)
        }
    };
    // Another object that shows the same mesh keeps the UVs it renders with: the target
    // gets a copy of its own.
    let shared = scene
        .entities
        .values()
        .any(|other| other.id != entity && other.geometry == geometry);
    if !shared {
        if let Some(mesh) = scene.meshes.get_mut(&geometry) {
            mesh.uv = uv;
        }
        return Ok((geometry, generated));
    }
    let mut copy = mesh.clone();
    copy.uv = uv;
    let hash = blake3::hash(&[&b"bake target"[..], &geometry, &entity].concat());
    let mut private: Id = [0; 16];
    private.copy_from_slice(&hash.as_bytes()[..16]);
    scene.meshes.insert(private, copy);
    if let Some(target) = scene.entities.get_mut(&entity) {
        target.geometry = private;
    }
    Ok((private, generated))
}

fn ensure_private_geometry(scene: &mut Scene, entity: Id, geometry: Id) -> Id {
    let shared = scene
        .entities
        .values()
        .any(|other| other.id != entity && other.geometry == geometry);
    if !shared {
        return geometry;
    }
    let Some(copy) = scene.meshes.get(&geometry).cloned() else {
        return geometry;
    };
    let hash = blake3::hash(&[&b"bake target"[..], &geometry, &entity].concat());
    let mut private: Id = [0; 16];
    private.copy_from_slice(&hash.as_bytes()[..16]);
    scene.meshes.insert(private, copy);
    if let Some(target) = scene.entities.get_mut(&entity) {
        target.geometry = private;
    }
    private
}

fn export(engine: &NativeEngine, request: &Request) -> Result<Export, CommandError> {
    let object = &request.object;
    let handle = scene::object(engine, object).map_err(|_| {
        CommandError::new(
            ErrorCode::NotFound,
            format!("unknown bake target {object:?}"),
        )
        .with_hint("Run scene.inspect to list object names.")
    })?;
    if scene::object_type(engine, handle)? != "MESH" {
        return Err(state("bake target is not a mesh", "Pass a mesh object."));
    }
    let authored = engine
        .mesh_read(handle)
        .map_err(|error| scene::shim(&format!("reading bake target '{object}'"), error))?;
    let has_uv_map = !authored.uv_maps.is_empty();
    let data = engine
        .ptr(handle, "data")
        .map_err(|error| scene::shim(&format!("reading bake target '{object}'"), error))?
        .ok_or_else(|| state("bake target has no mesh data", "Pass a mesh object."))?;
    let mesh_value = engine
        .value(data)
        .map_err(|error| scene::shim(&format!("reading bake target '{object}'"), error))?;
    let active_name = mesh_value.string("active_uv_map_attribute").to_owned();
    let default_name = mesh_value.string("default_uv_map_attribute").to_owned();
    let evaluated = engine
        .evaluated_mesh_named(object)
        .map_err(|error| scene::shim(&format!("evaluating bake target '{object}'"), error))?;
    let failed = |what: &str, error: &dyn std::fmt::Display| {
        CommandError::new(ErrorCode::BlenderError, format!("{what}: {error}"))
    };
    let mut scene = ba_core::scene::rebuild(&engine.snapshot())
        .map_err(|error| failed("Reading the evaluated scene", &format!("{error:#}")))?;
    let (mut geometry, generated) = place_uvs(
        &mut scene,
        evaluated.entity,
        evaluated.geometry,
        has_uv_map,
        request,
    )?;
    let carried = carried_uv_name(&authored);
    let render_uv_candidate = |bake_name: &str| -> Option<String> {
        let render = if !default_name.is_empty() {
            default_name.as_str()
        } else if !active_name.is_empty() {
            active_name.as_str()
        } else {
            authored
                .uv_maps
                .first()
                .map(|layer| layer.name.as_str())
                .unwrap_or("")
        };
        if !render.is_empty() && render != bake_name && authored.uv_map(render).is_some() {
            Some(render.to_owned())
        } else {
            None
        }
    };
    let mut new_uv = None;
    let mut render_uv_name = None;
    if let Some(name) = request.uv_map.as_deref() {
        let uvs = layer_triangle_uvs(object, &authored, &evaluated, name, carried.as_deref())?;
        new_uv = Some(uvs);
        render_uv_name = render_uv_candidate(name);
    } else if request.uv.is_none() && !generated {
        // Bake into the active UV layer while keeping active_render available
        // for shader texture sampling during the bake.
        let target_uv = if !active_name.is_empty() && authored.uv_map(&active_name).is_some() {
            Some(active_name.as_str())
        } else {
            carried.as_deref()
        };
        if let Some(bake_name) = target_uv {
            if carried.as_deref() != Some(bake_name) {
                let uvs =
                    layer_triangle_uvs(object, &authored, &evaluated, bake_name, carried.as_deref())?;
                new_uv = Some(uvs);
            }
            render_uv_name = render_uv_candidate(bake_name);
        }
    }
    if let Some(uv) = new_uv {
        geometry = ensure_private_geometry(&mut scene, evaluated.entity, geometry);
        if let Some(mesh) = scene.meshes.get_mut(&geometry) {
            mesh.uv = uv;
        }
    }
    let mut render_attribute = None;
    if let Some(render_uv) = &render_uv_name {
        let uvs = layer_triangle_uvs(object, &authored, &evaluated, render_uv, carried.as_deref())?;
        geometry = ensure_private_geometry(&mut scene, evaluated.entity, geometry);
        if rewrite_materials(&mut scene, evaluated.entity, geometry, render_uv) {
            render_attribute = Some((render_uv.clone(), uvs));
        }
    }
    let mut source_entities = Vec::new();
    let mut cage_entity = None;
    if request.use_selected_to_active {
        for src_name in &request.source_objects {
            let src_handle = scene::object(engine, src_name).map_err(|_| {
                CommandError::new(
                    ErrorCode::NotFound,
                    format!("unknown bake source {src_name:?}"),
                )
            })?;
            if scene::object_type(engine, src_handle)? != "MESH" {
                continue;
            }
            let src_eval = engine.evaluated_mesh_named(src_name).map_err(|error| {
                scene::shim(&format!("evaluating bake source '{src_name}'"), error)
            })?;
            if src_eval.entity != evaluated.entity && scene.entities.contains_key(&src_eval.entity)
            {
                source_entities.push(src_eval.entity);
            }
        }
        if let Some(cage_name) = &request.cage_object {
            let cage_handle = scene::object(engine, cage_name).map_err(|_| {
                CommandError::new(
                    ErrorCode::NotFound,
                    format!("unknown bake cage object {cage_name:?}"),
                )
            })?;
            if scene::object_type(engine, cage_handle)? != "MESH" {
                return Err(state(
                    format!("bake cage object '{cage_name}' is not a mesh"),
                    "Choose a mesh object with matching topology as the cage.",
                ));
            }
            if let Ok(cage_eval) = engine.evaluated_mesh_named(cage_name)
                && scene.entities.contains_key(&cage_eval.entity)
            {
                cage_entity = Some(cage_eval.entity);
            } else {
                // Support hidden-for-render cage objects by inserting their authored
                // geometry with visibility = 0 into the exported scene.
                let cage_mesh = engine.mesh_read(cage_handle).map_err(|error| {
                    scene::shim(&format!("reading bake cage '{cage_name}'"), error)
                })?;
                let mut indices = Vec::new();
                for face in 0..cage_mesh.face_count() {
                    if let Some(verts) = cage_mesh.face_verts(face)
                        && verts.len() >= 3
                    {
                        let v0 = verts[0] as u32;
                        for tri in verts[1..].windows(2) {
                            indices.push([v0, tri[0] as u32, tri[1] as u32]);
                        }
                    }
                }
                let mut transform: Affine = ba_data_abi::scene_graph::IDENTITY;
                if let Ok(mat_val) = engine.get_json(cage_handle, "matrix_world")
                    && let Some(rows) = mat_val.as_array()
                    && rows.len() >= 3
                {
                    let mut parsed = [0.0f32; 12];
                    let mut ok = true;
                    for r in 0..3 {
                        if let Some(row) = rows[r].as_array()
                            && row.len() >= 4
                        {
                            for c in 0..4 {
                                if let Some(v) = row[c].as_f64() {
                                    parsed[r * 4 + c] = v as f32;
                                } else {
                                    ok = false;
                                }
                            }
                        } else {
                            ok = false;
                        }
                    }
                    if ok {
                        transform = parsed;
                    }
                }
                let fallback_slot = scene
                    .meshes
                    .get(&geometry)
                    .and_then(|m| m.slots.first().copied())
                    .or_else(|| scene.materials.keys().next().copied())
                    .unwrap_or([0; 16]);
                let cage_id_hash =
                    blake3::hash(&[&b"bake cage entity"[..], cage_name.as_bytes()].concat());
                let mut cage_id: Id = [0; 16];
                cage_id.copy_from_slice(&cage_id_hash.as_bytes()[..16]);
                let cage_geo_hash =
                    blake3::hash(&[&b"bake cage geom"[..], cage_name.as_bytes()].concat());
                let mut cage_geo: Id = [0; 16];
                cage_geo.copy_from_slice(&cage_geo_hash.as_bytes()[..16]);
                let mut sg_mesh = ba_data_abi::scene_graph::Mesh {
                    positions: cage_mesh.positions.clone(),
                    indices,
                    ..Default::default()
                };
                sg_mesh.slots.push(fallback_slot);
                let mut sg_ent = ba_data_abi::scene_graph::Entity::new(cage_id);
                sg_ent.geometry = cage_geo;
                sg_ent.visibility = 0;
                sg_ent.transform = transform;
                scene.meshes.insert(cage_geo, sg_mesh);
                scene.entities.insert(cage_id, sg_ent);
                cage_entity = Some(cage_id);
            }
        }
    }
    finish_export(
        scene,
        evaluated.entity,
        geometry,
        generated,
        source_entities,
        cage_entity,
        render_attribute,
        request,
    )
}

/// Set `scene` up for the request and encode it. `render_attribute` is the UV map the
/// target's materials read, when its own UVs are only the atlas.
#[allow(clippy::too_many_arguments)]
fn finish_export(
    mut scene: Scene,
    entity: Id,
    geometry: Id,
    generated: bool,
    sources: Vec<Id>,
    cage: Option<Id>,
    render_attribute: Option<(String, Vec<[f32; 2]>)>,
    request: &Request,
) -> Result<Export, CommandError> {
    scene.render.width = request.width;
    scene.render.height = request.height;
    scene.render.samples = request.samples;
    scene.render.shutter = [0.; 2];
    project(&mut scene, geometry);
    if let Some((render_uv, uvs)) = &render_attribute {
        let label = format!(".cycles.uv.{render_uv}");
        emit_uv_attribute(&mut scene, geometry, &request.object, &label, uvs)?;
    }
    let snapshot = scene.build().map_err(|error| {
        CommandError::new(
            ErrorCode::BlenderError,
            format!("Encoding the scene for the worker: {error}"),
        )
    })?;
    Ok(Export {
        snapshot,
        entity,
        sources,
        cage,
        generated,
    })
}

/// The scene for a bake with one texel per authored face corner of the target, and for each
/// the corner the worker samples: three times the triangle plus the corner in it, or `u32::MAX`
/// for a corner no triangle uses. As in Blender the first triangle that uses a corner bakes
/// it. Sets the size of the request to hold them.
fn export_corners(
    engine: &NativeEngine,
    request: &mut Request,
) -> Result<(Export, Vec<u32>), CommandError> {
    let object = request.object.clone();
    let failed = |error| scene::shim(&format!("reading bake target '{object}'"), error);
    let handle = scene::object(engine, &object)?;
    let authored = engine.mesh_read(handle).map_err(failed)?;
    let default_name = engine
        .ptr(handle, "data")
        .map_err(failed)?
        .and_then(|data| engine.value(data).ok())
        .map(|mesh| mesh.string("default_uv_map_attribute").to_owned())
        .unwrap_or_default();
    let evaluated = engine
        .evaluated_mesh_named(&object)
        .map_err(|error| scene::shim(&format!("evaluating bake target '{object}'"), error))?;
    if evaluated.triangles.is_empty() {
        return Err(state(
            format!("object '{object}' has no faces to bake"),
            "Give the bake target at least one face.",
        ));
    }
    let triangles = authored_corners(&authored, &evaluated).ok_or_else(|| {
        state(
            format!(
                "the modifiers of object '{object}' change its faces, so its face corners cannot be baked"
            ),
            "Apply the modifiers that change the faces, then bake again.",
        )
    })?;
    let mut samples = vec![u32::MAX; authored.corner_verts.len()];
    for (index, &corner) in triangles.as_flattened().iter().enumerate() {
        if samples[corner] == u32::MAX {
            samples[corner] = index as u32;
        }
    }
    let side = (samples.len() as f64).sqrt().ceil() as u32;
    (request.width, request.height) = (side, side);

    let mut scene = ba_core::scene::rebuild(&engine.snapshot()).map_err(|error| {
        CommandError::new(
            ErrorCode::BlenderError,
            format!("Reading the evaluated scene: {error:#}"),
        )
    })?;
    let entity = evaluated.entity;
    let mut geometry = evaluated.geometry;
    // The evaluated mesh carries the active UV map; renders use the default one.
    let carried = carried_uv_name(&authored);
    if authored.uv_map(&default_name).is_some() && carried.as_ref() != Some(&default_name) {
        let uv = layer_triangle_uvs(
            &object,
            &authored,
            &evaluated,
            &default_name,
            carried.as_deref(),
        )?;
        geometry = ensure_private_geometry(&mut scene, entity, geometry);
        if let Some(mesh) = scene.meshes.get_mut(&geometry) {
            mesh.uv = uv;
        }
    }
    let export = finish_export(scene, entity, geometry, false, Vec::new(), None, None, request)?;
    Ok((export, samples))
}

/// Write `snapshot` as the worker reads it: the descriptor to `bsg`, and every slab, padded
/// to 64 bytes, to `arena`.
fn write_scene(snapshot: &Snapshot, bsg: &Path, arena: &Path) -> Result<(), String> {
    let descriptor = snapshot.descriptor();
    let slabs = snapshot.slabs().len();
    if slabs == 0 || u32::try_from(slabs).is_err() {
        return Err(format!("scene slab count {slabs} out of range"));
    }
    let padded = |len: usize| -> Option<usize> {
        if len == 0 {
            Some(64)
        } else {
            len.div_ceil(64).checked_mul(64)
        }
    };
    let mut total = 0u64;
    for slab in snapshot.slabs() {
        let len = padded(slab.bytes().len()).ok_or("scene arena size overflow")?;
        total = total
            .checked_add(len as u64)
            .ok_or("scene arena size overflow")?;
    }
    let write = || -> std::io::Result<()> {
        std::fs::write(bsg, &descriptor)?;
        let mut writer = std::io::BufWriter::new(std::fs::File::create(arena)?);
        let zeros = [0u8; 64];
        for slab in snapshot.slabs() {
            let bytes = slab.bytes();
            writer.write_all(bytes)?;
            let pad = padded(bytes.len()).unwrap_or(bytes.len()) - bytes.len();
            writer.write_all(&zeros[..pad])?;
        }
        writer.flush()
    };
    write().map_err(|error| error.to_string())
}

fn hex_id(id: Id) -> String {
    id.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// The worker's command line for one bake; the image path comes last.
#[cfg(test)]
fn arguments(
    request: &Request,
    entity: Id,
    bsg: &Path,
    arena: &Path,
    output: &Path,
) -> Vec<OsString> {
    arguments_with_projection(request, entity, &[], None, bsg, arena, output)
}

fn arguments_with_projection(
    request: &Request,
    entity: Id,
    sources: &[Id],
    cage: Option<Id>,
    bsg: &Path,
    arena: &Path,
    output: &Path,
) -> Vec<OsString> {
    let entity = hex_id(entity);
    let mut args: Vec<OsString> =
        vec!["--scene".into(), bsg.into(), "--arena".into(), arena.into()];
    args.extend(
        [
            "--device",
            &request.device,
            "--bake-object",
            &entity,
            "--bake-type",
            &request.pass,
            "--bake-margin",
            &request.margin.to_string(),
        ]
        .map(OsString::from),
    );
    if request.margin_type != "EXTEND" {
        args.push("--bake-margin-type".into());
        args.push(request.margin_type.clone().into());
    }
    if !request.pass_filter.is_empty() {
        args.push("--bake-pass-filter".into());
        args.push(request.pass_filter.clone().into());
    }
    if !request.material_slots.is_empty() {
        let csv = request
            .material_slots
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(",");
        args.push("--bake-material-slots".into());
        args.push(csv.into());
    }
    if request.pass == "NORMAL" {
        args.push("--bake-normal-space".into());
        args.push(request.normal_space.clone().into());
        args.push("--bake-normal-swizzle".into());
        args.push(
            format!(
                "{},{},{}",
                request.normal_r, request.normal_g, request.normal_b
            )
            .into(),
        );
    }
    if request.use_selected_to_active {
        let csv = sources.iter().copied().map(hex_id).collect::<Vec<_>>().join(",");
        args.push("--bake-sources".into());
        args.push(csv.into());
        if request.use_cage {
            args.push("--bake-use-cage".into());
        }
        if let Some(cage_id) = cage {
            args.push("--bake-cage-object".into());
            args.push(hex_id(cage_id).into());
        }
        if request.cage_extrusion > 0.0 {
            args.push("--bake-cage-extrusion".into());
            args.push(request.cage_extrusion.to_string().into());
        }
        if request.max_ray_distance > 0.0 {
            args.push("--bake-max-ray-distance".into());
            args.push(request.max_ray_distance.to_string().into());
        }
    }
    args.push(
        if request.format.is_exr() {
            "--out-exr"
        } else {
            "--out-png"
        }
        .into(),
    );
    args.push(output.into());
    args
}

fn executable_name() -> &'static str {
    if cfg!(windows) {
        "ba-cycles-worker.exe"
    } else {
        "ba-cycles-worker"
    }
}

fn missing_worker(message: String) -> CommandError {
    state(
        message,
        "Install the ba-cycles-worker package next to ba, or set BA_CYCLES_WORKER to the worker executable.",
    )
}

/// Environment variables that name the worker executable, in order of precedence.
const WORKER_VARIABLES: [&str; 3] = ["BA_CORE_CYCLES_WORKER", "BA_CYCLES_WORKER", "BA_CCL_WORKER"];

/// Where a worker is looked for, in order: the executables the environment names, the one
/// next to the running executable `exe`, the one installed under `home`, and the absolute
/// directories of `path`. The working directory, relative search path entries and build
/// folders are never searched: what is found there is not trusted to be the worker.
fn worker_candidates(
    named: impl IntoIterator<Item = OsString>,
    exe: Option<PathBuf>,
    home: Option<PathBuf>,
    path: Option<OsString>,
) -> Vec<PathBuf> {
    let name = executable_name();
    let mut candidates: Vec<PathBuf> = named.into_iter().map(PathBuf::from).collect();
    if let Some(exe) = exe {
        candidates.push(exe.with_file_name(name));
        if let Some(bin) = exe.parent().filter(|dir| dir.ends_with("bin"))
            && let Some(prefix) = bin.parent()
        {
            candidates.push(prefix.join("lib/cycles").join(name));
        }
    }
    if let Some(home) = home {
        let current = home.join(".local/share/baku/current");
        candidates.push(current.join("bin").join(name));
        candidates.push(current.join("lib/cycles").join(name));
    }
    candidates.extend(
        std::env::split_paths(&path.unwrap_or_default())
            .filter(|dir| dir.is_absolute())
            .map(|dir| dir.join(name)),
    );
    candidates
}

/// Whether `path` is a file this process may execute.
fn runnable(path: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        path.metadata()
            .is_ok_and(|meta| meta.is_file() && meta.permissions().mode() & 0o111 != 0)
    }
    #[cfg(not(unix))]
    path.is_file()
}

/// The first runnable worker of [`worker_candidates`] for this process.
fn discover_worker() -> Option<PathBuf> {
    let named = WORKER_VARIABLES
        .iter()
        .filter_map(|key| std::env::var_os(key).filter(|value| !value.is_empty()));
    let exe = std::env::current_exe().and_then(std::fs::canonicalize).ok();
    worker_candidates(named, exe, std::env::home_dir(), std::env::var_os("PATH"))
        .into_iter()
        .find(|candidate| runnable(candidate))
        .and_then(|found| std::fs::canonicalize(found).ok())
}

/// The worker executable: the one the host names, else a discovered one.
fn find_worker(host: &dyn Host) -> Result<PathBuf, CommandError> {
    let binary = host
        .cycles_worker()
        .or_else(discover_worker)
        .ok_or_else(|| missing_worker("ba-cycles-worker is not installed".into()))?;
    if !binary.is_file() {
        return Err(missing_worker(format!(
            "ba-cycles-worker not found at '{}'",
            binary.display()
        )));
    }
    Ok(binary)
}

/// The last lines of a worker's error output.
fn tail(output: &[u8]) -> String {
    let text = String::from_utf8_lossy(output);
    let lines: Vec<&str> = text
        .lines()
        .map(str::trim_end)
        .filter(|line| !line.is_empty())
        .collect();
    let mut tail = lines[lines.len().saturating_sub(12)..].join("\n");
    if tail.len() > 2000 {
        let mut start = tail.len() - 2000;
        while !tail.is_char_boundary(start) {
            start += 1;
        }
        tail.drain(..start);
    }
    tail
}

/// Append `chunk` to `kept` and drop all but the last `limit` bytes.
fn keep_last(kept: &mut Vec<u8>, chunk: &[u8], limit: usize) {
    kept.extend_from_slice(chunk);
    if kept.len() > limit {
        kept.drain(..kept.len() - limit);
    }
}

/// The end of one output stream of the worker, read on a thread of its own.
struct Stream {
    kept: Arc<Mutex<Vec<u8>>>,
    reader: std::thread::JoinHandle<()>,
}

impl Stream {
    fn read(pipe: Option<impl Read + Send + 'static>) -> Self {
        let kept = Arc::new(Mutex::new(Vec::new()));
        let shared = Arc::clone(&kept);
        let reader = std::thread::spawn(move || {
            let Some(mut pipe) = pipe else {
                return;
            };
            let mut chunk = [0u8; 8192];
            loop {
                match pipe.read(&mut chunk) {
                    Ok(0) => break,
                    Ok(count) => {
                        if let Ok(mut kept) = shared.lock() {
                            keep_last(&mut kept, &chunk[..count], KEPT_OUTPUT);
                        }
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
                    Err(_) => break,
                }
            }
        });
        Self { kept, reader }
    }

    /// What was read. The stream normally ends with the worker; a process the worker left
    /// behind may hold it open, and is not waited for past `deadline`.
    fn finish(self, deadline: Instant) -> Vec<u8> {
        while !self.reader.is_finished() && Instant::now() < deadline {
            std::thread::sleep(POLL);
        }
        self.kept
            .lock()
            .map(|kept| kept.clone())
            .unwrap_or_default()
    }
}

/// The worker process for one bake. It loads the libraries shipped next to it, so the
/// library search path of this process is kept from it, and its temporary files go to
/// `scratch`, which outlives a worker that is killed.
fn worker_command(binary: &Path, args: &[OsString], scratch: &Path) -> Command {
    let mut command = Command::new(binary);
    command
        .args(args)
        .env("TMPDIR", scratch)
        .env("TEMP", scratch)
        .env("TMP", scratch)
        .env_remove("LD_LIBRARY_PATH")
        .env_remove("DYLD_LIBRARY_PATH")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    command
}

fn cancelled() -> CommandError {
    CommandError::new(ErrorCode::JobCancelled, "The bake was cancelled")
}

/// Run the worker to its end and return the end of what it printed. The child is killed
/// when the host cancels the command.
fn run_worker(host: &dyn Host, mut command: Command) -> Result<Vec<u8>, CommandError> {
    let mut child = command.spawn().map_err(|error| {
        missing_worker(format!(
            "Could not start ba-cycles-worker at '{}': {error}",
            Path::new(command.get_program()).display()
        ))
    })?;
    let stdout = Stream::read(child.stdout.take());
    let stderr = Stream::read(child.stderr.take());
    let failed = |message: String| {
        CommandError::new(ErrorCode::BlenderError, message)
            .with_hint("Check the worker's message; a GPU device needs a worker built for it.")
    };
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if host.cancelled() => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(cancelled());
            }
            Ok(None) => std::thread::sleep(POLL),
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(failed(format!("Waiting for ba-cycles-worker: {error}")));
            }
        }
    };
    let deadline = Instant::now() + DRAIN;
    let stdout = stdout.finish(deadline);
    let stderr = stderr.finish(deadline);
    if !status.success() {
        let ended = match status.code() {
            Some(code) => format!("exited with status {code}"),
            None => "was stopped by a signal".into(),
        };
        return Err(failed(format!(
            "ba-cycles-worker {ended}: {}",
            tail(&stderr)
        )));
    }
    Ok(stdout)
}
/// Covered texels, from the last line of worker output that reports them.
fn texels(stdout: &[u8]) -> Option<u64> {
    String::from_utf8_lossy(stdout)
        .lines()
        .rev()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .find_map(|value| value["texels"].as_u64())
}

/// Check that the worker's image is the square lightmap that was asked for: 32-bit float
/// RGBA for EXR, raw 16-bit RGBA for PNG.
fn check_image(path: &Path, request: &Request) -> Result<(), String> {
    let image = image::open(path).map_err(|error| error.to_string())?;
    if image.width() != request.width || image.height() != request.height {
        return Err("wrong lightmap dimensions".into());
    }
    if request.format.is_exr() {
        if !image
            .as_rgba32f()
            .is_some_and(|pixels| pixels.as_raw().iter().all(|value| value.is_finite()))
        {
            return Err("invalid float lightmap".into());
        }
    } else if image.as_rgba16().is_none() {
        return Err("expected raw RGBA16 lightmap".into());
    }
    Ok(())
}

/// Convert a raw RGBA16 PNG to an 8-bit RGBA PNG, rounding instead of truncating.
fn convert_png_to_8_bit(input: &Path, output: &Path) -> Result<(), String> {
    let image = image::open(input).map_err(|error| error.to_string())?;
    let rgba16 = image
        .as_rgba16()
        .ok_or_else(|| "expected raw RGBA16 lightmap".to_owned())?;
    let (width, height) = rgba16.dimensions();
    let mut rgba8 = Vec::with_capacity(width as usize * height as usize * 4);
    for &value in rgba16.as_raw() {
        rgba8.push(((u32::from(value) * 255 + 32767) / 65535) as u8);
    }
    let converted = image::RgbaImage::from_raw(width, height, rgba8)
        .ok_or_else(|| "invalid RGBA8 lightmap buffer".to_owned())?;
    image::DynamicImage::ImageRgba8(converted)
        .save(output)
        .map_err(|error| error.to_string())
}

/// Put the checked image `image` in place of `path` through a staging folder beside it.
fn publish(host: &dyn Host, image: &Path, path: &Path) -> Result<(), String> {
    let staging = Staging::new(host, path.parent().unwrap_or(Path::new("")))?;
    // The scratch folder may be on another volume: copy, then rename within the folder.
    std::fs::copy(image, staging.file(path)).map_err(|error| error.to_string())?;
    staging.publish(std::slice::from_ref(&path.to_path_buf()))
}

/// An image the worker baked, checked, in a scratch folder of its own.
struct Baked {
    output: PathBuf,
    texels: u64,
    bytes: u64,
    _lease: tempfile::TempDir,
}

/// Bake `exported` with the worker `binary`: its UV map, or the face corners `corners` lists.
fn bake_export(
    ctx: &mut NativeContext<'_>,
    request: &Request,
    binary: &Path,
    exported: &Export,
    corners: Option<&[u32]>,
) -> Result<Baked, CommandError> {
    let on_gpu = request.device != "CPU";
    if on_gpu && !ctx.host.gpu_enabled() {
        return Err(state(
            format!(
                "bake on {} needs a GPU and this session runs without one",
                request.device
            ),
            "Pass device: CPU, or run the command in a session that has GPU access.",
        ));
    }

    // The worker reads the scene from, and bakes into, a scratch folder of this command:
    // the output directory is not touched before there is a checked image to put there.
    let unstaged = |error: &dyn std::fmt::Display| {
        CommandError::new(
            ErrorCode::BlenderError,
            format!("Could not export the scene for ba-cycles-worker: {error}"),
        )
        .with_hint("Check that the temporary directory is writable and has free space.")
    };
    let lease = tempfile::Builder::new()
        .prefix("ba-cycles-bake-")
        .tempdir()
        .map_err(|error| unstaged(&error))?;
    let (bsg, arena) = (
        lease.path().join("scene.bsg"),
        lease.path().join("scene.bin"),
    );
    write_scene(&exported.snapshot, &bsg, &arena).map_err(|error| unstaged(&error))?;
    let list = lease.path().join("corners.bin");
    if let Some(corners) = corners {
        let bytes: Vec<u8> = corners.iter().flat_map(|c| c.to_le_bytes()).collect();
        std::fs::write(&list, bytes).map_err(|error| unstaged(&error))?;
    }
    let scratch = lease.path().join("tmp");
    std::fs::create_dir(&scratch).map_err(|error| unstaged(&error))?;
    // The worker tells the format from a lower-case extension.
    let raw_output = lease.path().join(if request.format.is_exr() {
        "bake.exr"
    } else {
        "bake.png"
    });
    if ctx.host.cancelled() {
        return Err(cancelled());
    }
    let stdout = {
        let _slot = if on_gpu {
            Some(ctx.host.gpu_slot()?)
        } else {
            None
        };
        let mut args = arguments_with_projection(
            request,
            exported.entity,
            &exported.sources,
            exported.cage,
            &bsg,
            &arena,
            &raw_output,
        );
        if corners.is_some() {
            // The image and its option stay last.
            let at = args.len() - 2;
            args.splice(at..at, ["--bake-corners".into(), list.into()]);
        }
        run_worker(&*ctx.host, worker_command(binary, &args, &scratch))?
    };
    let worker_error = |message: &str| {
        CommandError::new(
            ErrorCode::BlenderError,
            format!("ba-cycles-worker: {message}"),
        )
        .with_hint("Check the bake target's UV map and material, then bake again.")
    };
    let covered = texels(&stdout).ok_or_else(|| worker_error("missing bake coverage"))?;
    if covered == 0 {
        return Err(worker_error("bake wrote 0 texels"));
    }
    check_image(&raw_output, request).map_err(|error| worker_error(&error))?;
    let output = if request.format == OutputFormat::Png8 {
        let converted = lease.path().join("bake8.png");
        convert_png_to_8_bit(&raw_output, &converted).map_err(|error| {
            worker_error(&format!("could not convert the lightmap to 8-bit PNG: {error}"))
        })?;
        converted
    } else {
        raw_output
    };
    let bytes = std::fs::metadata(&output)
        .map_err(|error| worker_error(&error.to_string()))?
        .len();
    Ok(Baked {
        output,
        texels: covered,
        bytes,
        _lease: lease,
    })
}

/// Store bytes as the named scene Image datablock, creating it or replacing the pixels
/// and filepath of the existing one.
fn store_baked_image(
    engine: &mut NativeEngine,
    name: &str,
    filepath: &str,
    bytes: &[u8],
) -> Result<(), CommandError> {
    let failed = |what: &str, error: &dyn std::fmt::Display| {
        CommandError::new(
            ErrorCode::BlenderError,
            format!("Could not {what} image '{name}': {error}"),
        )
        .with_hint("Check that the scene image datablock is local and writable.")
    };
    match engine.find(ba_core::dom::Kind::Image, name) {
        Ok(handle) => {
            if !filepath.is_empty() {
                engine
                    .set_image_filepath(handle, filepath)
                    .map_err(|error| failed("update the filepath of", &error))?;
            }
            engine
                .set_image_packed_bytes(handle, bytes)
                .map_err(|error| failed("update", &error))?;
            engine.image_mark_painted(handle, false);
            Ok(())
        }
        Err(error) if error.protocol_code() == ErrorCode::NotFound => {
            engine
                .create_packed_image(name, filepath, bytes)
                .map_err(|error| failed("create", &error))?;
            Ok(())
        }
        Err(error) => Err(failed("find", &error)),
    }
}

fn target_frame(frame: Option<u32>) -> Result<Option<i32>, CommandError> {
    frame
        .map(|frame| {
            i32::try_from(frame).map_err(|_| {
                invalid(
                    "Invalid bake parameters: params.frame: frame is outside the scene range",
                    params_hint(),
                )
            })
        })
        .transpose()
}

/// Bake one map of a mesh object at its face corners: the linear RGBA of each authored
/// corner, transparent black for a corner no triangle uses. `params` are those of `handle`;
/// the image they name is not written.
pub(crate) fn bake_corners(
    ctx: &mut NativeContext<'_>,
    params: &Value,
) -> Result<Vec<[f32; 4]>, CommandError> {
    let mut request = parse(&*ctx.host, params)?;
    // Colours are read back as floats, and corners have no margin.
    (request.format, request.margin) = (OutputFormat::Exr32, 0);
    let frame = target_frame(request.frame)?;
    let (exported, corners) = crate::native_core_ops::geom::capture::at_frame(
        ctx.engine,
        frame,
        |engine| export_corners(engine, &mut request),
    )?;
    let binary = find_worker(&*ctx.host)?;
    let baked = bake_export(ctx, &request, &binary, &exported, Some(&corners))?;
    let unread = |error: &dyn std::fmt::Display| {
        CommandError::new(
            ErrorCode::BlenderError,
            format!("Could not read the baked corners: {error}"),
        )
    };
    let bytes = std::fs::read(&baked.output).map_err(|error| unread(&error))?;
    let image = ImagePixels::from_encoded(&bytes).map_err(|error| unread(&error))?;
    // One texel per corner from the bottom left, transparent black where nothing was baked.
    Ok(image.rgba.as_chunks::<4>().0[..corners.len()].to_vec())
}

/// bake: bake one map of a mesh object's material into an image, in its UV space.
pub fn handle(ctx: &mut NativeContext<'_>, params: &Value) -> Result<Value, CommandError> {
    let request = parse(&*ctx.host, params)?;
    let binary = find_worker(&*ctx.host)?;
    let frame = target_frame(request.frame)?;
    let exported = crate::native_core_ops::geom::capture::at_frame(
        ctx.engine,
        frame,
        |engine| export(engine, &request),
    )?;
    let baked = bake_export(ctx, &request, &binary, &exported, None)?;

    let mut published_bytes = baked.bytes;
    if let Some(path) = &request.path {
        ctx.host.before_write(path)?;
        let published = publish(&*ctx.host, &baked.output, path);
        // The host hears the end of the write whether or not it happened.
        ctx.host.after_write(path);
        published.map_err(|error| {
            CommandError::new(
                ErrorCode::BlenderError,
                format!("Could not write bake '{}': {error}", path.display()),
            )
            .with_hint("Check that the output directory is writable and has free space.")
        })?;
        published_bytes = std::fs::metadata(path)
            .map_err(|error| {
                CommandError::new(
                    ErrorCode::BlenderError,
                    format!("Could not measure bake '{}': {error}", path.display()),
                )
                .with_hint("Check that the published image file is readable.")
            })?
            .len();
    }
    if let Some(name) = &request.image_name {
        let bytes = match &request.path {
            Some(path) => std::fs::read(path),
            None => std::fs::read(&baked.output),
        }
        .map_err(|error| {
            CommandError::new(
                ErrorCode::BlenderError,
                format!("Could not read the baked image for '{name}': {error}"),
            )
            .with_hint("Check that the temporary directory and output path are readable.")
        })?;
        let filepath = request
            .path
            .as_ref()
            .map(|path| path.to_string_lossy().into_owned())
            .unwrap_or_default();
        store_baked_image(ctx.engine, name, &filepath, &bytes)?;
    }
    let bytes = if request.path.is_some() {
        published_bytes
    } else {
        baked.bytes
    };
    let mut result = json!({
        "object": request.object,
        "type": request.pass,
        "texels": baked.texels,
        "bytes": bytes,
        "width": request.width,
        "height": request.height,
        "resolution": request.width.max(request.height),
        "device": request.device,
        "samples": request.samples,
        "margin": request.margin,
        "uv": if exported.generated { "generated" } else { "mesh" },
    });
    if let Some(path) = &request.path {
        result["path"] = json!(path.to_string_lossy());
    }
    if let Some(name) = &request.image_name {
        result["image_name"] = json!(name);
    }
    Ok(result)
}
#[cfg(test)]
mod tests {
    use super::super::{DirectHost, GpuHooks, dispatch, testing};
    use super::*;
    use ba_core::dom::Kind;
    use std::sync::atomic::{AtomicBool, Ordering};

    const HINT: &str = "Check ba bake --help for the parameters and their ranges.";

    /// A host with a switchable GPU and cancellation that records what it was asked.
    struct TestHost {
        inner: DirectHost,
        gpu: bool,
        cancelled: Arc<AtomicBool>,
        slots: usize,
        events: Vec<(&'static str, PathBuf, bool)>,
        /// Whether a directory appears in the place of a file once it was announced.
        obstruct: bool,
    }

    impl TestHost {
        fn new(root: &Path, worker: Option<PathBuf>) -> Self {
            Self {
                inner: DirectHost {
                    root: Some(root.to_path_buf()),
                    cycles_worker: worker,
                },
                gpu: true,
                cancelled: Arc::default(),
                slots: 0,
                events: Vec::new(),
                obstruct: false,
            }
        }
    }

    impl Host for TestHost {
        fn resolve(&self, path: &Path, write: bool) -> Result<PathBuf, CommandError> {
            self.inner.resolve(path, write)
        }
        fn before_write(&mut self, path: &Path) -> Result<(), CommandError> {
            self.events
                .push(("before", path.to_path_buf(), path.exists()));
            if self.obstruct {
                std::fs::create_dir_all(path).unwrap();
            }
            Ok(())
        }
        fn after_write(&mut self, path: &Path) {
            self.events
                .push(("after", path.to_path_buf(), path.exists()));
        }
        fn gpu_enabled(&self) -> bool {
            self.gpu
        }
        fn gpu_slot(&mut self) -> Result<Box<dyn std::any::Any>, CommandError> {
            self.slots += 1;
            Ok(Box::new(()))
        }
        fn cycles_worker(&self) -> Option<PathBuf> {
            self.inner.cycles_worker()
        }
        fn cancelled(&self) -> bool {
            self.cancelled.load(Ordering::SeqCst)
        }
    }

    fn run(
        engine: &mut NativeEngine,
        host: &mut TestHost,
        params: &Value,
    ) -> Result<Value, CommandError> {
        let mut hooks = GpuHooks::default();
        let mut ctx = NativeContext {
            engine,
            host,
            hooks: &mut hooks,
        };
        dispatch(&mut ctx, "bake", params)
    }

    fn listing(root: &Path) -> Vec<String> {
        let mut out: Vec<String> = std::fs::read_dir(root)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        out.sort();
        out
    }

    fn hex(id: Id) -> String {
        id.iter().map(|byte| format!("{byte:02x}")).collect()
    }

    fn request(root: &Path, params: Value) -> Request {
        parse(&DirectHost::rooted(root), &params).unwrap()
    }

    /// A mesh object without a UV map: one quad as two triangles.
    fn bare_quad(engine: &mut NativeEngine, name: &str) {
        scene::upload_triangles(
            engine,
            name,
            &[[-1., -1., 0.], [1., -1., 0.], [1., 1., 0.], [-1., 1., 0.]],
            &[[0, 1, 2], [0, 2, 3]],
            false,
        )
        .unwrap();
    }

    #[test]
    fn requests_are_validated_and_defaulted() {
        let root = tempfile::tempdir().unwrap();
        let base = std::fs::canonicalize(root.path()).unwrap();
        std::fs::create_dir(base.join("taken.png")).unwrap();
        let host = DirectHost::rooted(&base);
        let exact = [
            (json!({}), "missing bake object", HINT),
            (json!([1, 2]), "missing bake object", HINT),
            (
                json!({"object": 5, "path": "a.png"}),
                "missing bake object",
                HINT,
            ),
            (json!({"object": "Cube"}), "missing bake path", HINT),
            (
                json!({"object": "Cube", "path": "a.jpg"}),
                "expected .png or .exr output",
                "Give path a .png or .exr file name.",
            ),
            (
                json!({"object": "Cube", "path": "png"}),
                "expected .png or .exr output",
                "Give path a .png or .exr file name.",
            ),
        ];
        for (params, message, hint) in exact {
            let error = parse(&host, &params).unwrap_err();
            assert_eq!(error.code, ErrorCode::ValidationError, "{params}");
            assert_eq!(error.message, message, "{params}");
            assert_eq!(error.fix_hint.as_deref(), Some(hint), "{params}");
        }
        for (key, value) in [
            ("object", json!("")),
            ("type", json!("BOGUS_PASS")),
            ("type", json!("ao")),
            ("resolution", json!(0)),
            ("resolution", json!(12.5)),
            ("width", json!(0)),
            ("height", json!(0)),
            ("pass_filter", json!(["DIRECT", "BOGUS"])),
            ("uv_map", json!("")),
            ("samples", json!(0)),
            ("margin", json!(-1)),
            ("device", json!("BOGUS_DEV")),
            ("unwrap", json!("maybe")),
            ("uv", json!([[0.5]])),
            ("uv", json!([[0.5, 0.5, 0.5]])),
            ("uv", json!("auto")),
            ("uv", json!([[0.5, 1e11]])),
            ("uv", json!([[-1e39, 0.5]])),
            ("format", json!("bogus")),
            ("image_name", json!("")),
            ("frame", json!(-1)),
            ("normal_swizzle", json!("POS_X,POS_Y")),
            ("normal_swizzle", json!(["POS_X", "POS_Y"])),
            ("normal_swizzle", json!("POS_X,BOGUS,POS_Z")),
        ] {
            let mut params = json!({"object": "Cube", "path": "a.png"});
            params[key] = value;
            let error = parse(&host, &params).unwrap_err();
            assert_eq!(error.code, ErrorCode::ValidationError, "{params}");
            assert!(
                error.message.starts_with("Invalid bake parameters: ")
                    && error.message.contains(key),
                "{params}: {}",
                error.message
            );
            assert_eq!(error.fix_hint.as_deref(), Some(HINT));
        }
        let error = parse(&host, &json!({"object": "Cube", "path": "taken.png"})).unwrap_err();
        assert_eq!(error.code, ErrorCode::ValidationError);
        assert_eq!(
            error.message,
            format!("{} is not a regular file", base.join("taken.png").display())
        );
        let error = parse(&host, &json!({"object": "Cube", "path": "../a.png"})).unwrap_err();
        assert_eq!(error.code, ErrorCode::ValidationError);

        let large = request(
            &base,
            json!({
                "object": "Cube", "path": "big.png", "resolution": 16385,
                "width": 20000, "height": 17000, "samples": 70000, "margin": 16385
            }),
        );
        assert_eq!(
            (large.resolution, large.width, large.height, large.samples, large.margin),
            (16385, 20000, 17000, 70000, 16385)
        );

        assert_eq!(
            request(&base, json!({"object": "Cube", "path": "maps/Light.PNG"})),
            Request {
                object: "Cube".into(),
                path: Some(base.join("maps/Light.PNG")),
                image_name: None,
                format: OutputFormat::Png16,
                pass: "COMBINED".into(),
                pass_filter: String::new(),
                resolution: 1024,
                width: 1024,
                height: 1024,
                samples: 16,
                margin: 16,
                margin_type: "ADJACENT_FACES".into(),
                material_slots: Vec::new(),
                normal_space: "TANGENT".into(),
                normal_r: "POS_X".into(),
                normal_g: "POS_Y".into(),
                normal_b: "POS_Z".into(),
                use_selected_to_active: false,
                source_objects: Vec::new(),
                use_cage: false,
                cage_object: None,
                cage_extrusion: 0.0,
                max_ray_distance: 0.0,
                device: if std::env::var("BAKU_GPU").as_deref() == Ok("0") {
                    "CPU"
                } else {
                    "AUTO"
                }
                .into(),
                uv_map: None,
                uv: None,
                unwrap: false,
                frame: None,
            }
        );
        assert_eq!(
            request(
                &base,
                json!({
                    "object": "Cube", "path": "ao.exr", "type": "AO", "resolution": 256,
                    "samples": 4, "margin": 8, "device": "METAL", "unwrap": true,
                    "uv": [[0, 0.5], [1, 0], [0.25, 1]],
                })
            ),
            Request {
                object: "Cube".into(),
                path: Some(base.join("ao.exr")),
                image_name: None,
                format: OutputFormat::Exr32,
                pass: "AO".into(),
                pass_filter: String::new(),
                resolution: 256,
                width: 256,
                height: 256,
                samples: 4,
                margin: 8,
                margin_type: "ADJACENT_FACES".into(),
                material_slots: Vec::new(),
                normal_space: "TANGENT".into(),
                normal_r: "POS_X".into(),
                normal_g: "POS_Y".into(),
                normal_b: "POS_Z".into(),
                use_selected_to_active: false,
                source_objects: Vec::new(),
                use_cage: false,
                cage_object: None,
                cage_extrusion: 0.0,
                max_ray_distance: 0.0,
                device: "METAL".into(),
                uv_map: None,
                uv: Some(vec![[0., 0.5], [1., 0.], [0.25, 1.]]),
                unwrap: true,
                frame: None,
            }
        );
        for pass in PASSES {
            let params = json!({"object": "Cube", "path": "a.png", "type": pass});
            assert_eq!(request(&base, params).pass, *pass);
        }
    }

    #[test]
    fn swizzle_format_image_name_and_frame_are_parsed() {
        let root = tempfile::tempdir().unwrap();
        let base = std::fs::canonicalize(root.path()).unwrap();
        let host = DirectHost::rooted(&base);
        let with_swizzle = request(
            &base,
            json!({
                "object": "Cube", "path": "normal.png", "type": "NORMAL",
                "normal_swizzle": "POS_X, NEG_Y, POS_Z",
            }),
        );
        assert_eq!(
            (
                with_swizzle.normal_r.as_str(),
                with_swizzle.normal_g.as_str(),
                with_swizzle.normal_b.as_str(),
            ),
            ("POS_X", "NEG_Y", "POS_Z")
        );
        assert_eq!(with_swizzle.format, OutputFormat::Png16);
        let from_array = request(
            &base,
            json!({
                "object": "Cube", "path": "normal.exr", "type": "NORMAL",
                "normal_swizzle": ["POS_Z", "NEG_X", "POS_Y"], "normal_g": "NEG_X",
            }),
        );
        assert_eq!(
            (
                from_array.normal_r.as_str(),
                from_array.normal_g.as_str(),
                from_array.normal_b.as_str(),
            ),
            ("POS_Z", "NEG_X", "POS_Y")
        );
        assert_eq!(from_array.format, OutputFormat::Exr32);
        let error = parse(
            &host,
            &json!({
                "object": "Cube", "path": "normal.png",
                "normal_swizzle": "POS_X,NEG_Y,POS_Z", "normal_r": "POS_Y",
            }),
        )
        .unwrap_err();
        assert_eq!(error.code, ErrorCode::ValidationError);
        assert!(error.message.contains("normal_swizzle"), "{}", error.message);

        for (format, path) in [
            ("exr32", "map.png"),
            ("png16", "map.exr"),
            ("png8", "map.exr"),
        ] {
            let error = parse(
                &host,
                &json!({"object": "Cube", "path": path, "format": format}),
            )
            .unwrap_err();
            assert_eq!(error.code, ErrorCode::ValidationError, "{format} {path}");
        }
        let png8 = request(
            &base,
            json!({"object": "Cube", "path": "map.png", "format": "png8"}),
        );
        assert_eq!(png8.format, OutputFormat::Png8);
        let image_only = request(
            &base,
            json!({"object": "Cube", "image_name": "Lightmap"}),
        );
        assert_eq!(image_only.path, None);
        assert_eq!(image_only.image_name.as_deref(), Some("Lightmap"));
        assert_eq!(image_only.format, OutputFormat::Exr32);
        assert_eq!(image_only.frame, None);
        let png8_image = request(
            &base,
            json!({
                "object": "Cube", "image_name": "Lightmap", "format": "png8", "frame": 3,
            }),
        );
        assert_eq!(png8_image.format, OutputFormat::Png8);
        assert_eq!(png8_image.frame, Some(3));
        let both = request(
            &base,
            json!({"object": "Cube", "path": "map.png", "image_name": "Map"}),
        );
        assert_eq!(both.path, Some(base.join("map.png")));
        assert_eq!(both.image_name.as_deref(), Some("Map"));
    }

    #[test]
    fn png8_conversion_rounds_sixteen_bit_values() {
        let root = tempfile::tempdir().unwrap();
        let input = root.path().join("raw16.png");
        let output = root.path().join("bake8.png");
        let raw16: Vec<u16> = vec![
            0, 128, 257, 32768, 65535, 65535, 32768, 257, 128, 0, 65407, 514, 32767, 32768,
            1, 65535,
        ];
        let buffer = image::ImageBuffer::from_raw(2, 2, raw16).unwrap();
        image::DynamicImage::ImageRgba16(buffer)
            .save(&input)
            .unwrap();
        convert_png_to_8_bit(&input, &output).unwrap();
        let converted = image::open(&output).unwrap();
        let rgba8 = converted.as_rgba8().expect("8-bit RGBA PNG");
        assert_eq!((rgba8.width(), rgba8.height()), (2, 2));
        assert_eq!(
            rgba8.as_raw().as_slice(),
            &[0u8, 0, 1, 128, 255, 255, 128, 1, 0, 0, 255, 2, 127, 128, 0, 255]
        );
    }

    #[test]
    fn image_name_creates_and_updates_a_packed_scene_image() {
        let mut engine = testing::factory();
        let first = ImagePixels::new(2, 2, [1.0, 0.0, 0.0, 1.0].repeat(4))
            .unwrap()
            .encoded("PNG")
            .unwrap();
        store_baked_image(&mut engine, "Baked", "maps/baked.png", &first).unwrap();
        let handle = engine.find(Kind::Image, "Baked").unwrap();
        assert_eq!(engine.image_filepath(handle).unwrap(), "maps/baked.png");
        let pixels = engine.image_pixels(handle).unwrap();
        assert_eq!((pixels.width, pixels.height), (2, 2));
        assert_eq!(pixels.rgba, [1.0, 0.0, 0.0, 1.0].repeat(4));
        assert_eq!(engine.image_packed_bytes(handle).unwrap(), Some(first.clone()));
        let count = engine.items(Kind::Image).len();

        let second = ImagePixels::new(1, 2, [0.0, 1.0, 0.0, 1.0].repeat(2))
            .unwrap()
            .encoded("PNG")
            .unwrap();
        store_baked_image(&mut engine, "Baked", "maps/second.png", &second).unwrap();
        assert_eq!(engine.items(Kind::Image).len(), count);
        let updated = engine.find(Kind::Image, "Baked").unwrap();
        assert_eq!(updated, handle);
        assert_eq!(engine.image_filepath(updated).unwrap(), "maps/second.png");
        let pixels = engine.image_pixels(updated).unwrap();
        assert_eq!((pixels.width, pixels.height), (1, 2));
        assert_eq!(pixels.rgba, [0.0, 1.0, 0.0, 1.0].repeat(2));
        assert_eq!(engine.image_packed_bytes(updated).unwrap(), Some(second));
        store_baked_image(&mut engine, "Baked", "", &first).unwrap();
        assert_eq!(engine.image_filepath(updated).unwrap(), "maps/second.png");
        assert_eq!(engine.image_packed_bytes(updated).unwrap(), Some(first));
    }

    #[test]
    fn the_exported_scene_is_the_evaluated_scene_set_up_for_the_bake() {
        let root = tempfile::tempdir().unwrap();
        let mut engine = testing::factory();
        bare_quad(&mut engine, "Bare");
        engine.create_object("Marker", None).unwrap();
        let camera = engine.create(Kind::Camera, "Spare").unwrap();
        engine.create_object("Spare", Some(camera)).unwrap();
        let source = ba_core::scene::rebuild(&engine.snapshot()).unwrap();
        assert_eq!((source.cameras.len(), source.entities.len()), (2, 6));

        let params = json!({
            "object": "Cube", "path": "cube.png", "resolution": 64, "samples": 3,
        });
        let exported = export(&engine, &request(root.path(), params)).unwrap();
        let cube = engine.evaluated_mesh_named("Cube").unwrap();
        assert_eq!(exported.entity, cube.entity);
        assert!(!exported.generated);
        let baked = ba_core::scene::rebuild(&exported.snapshot).unwrap();
        assert_eq!(
            (
                baked.render.width,
                baked.render.height,
                baked.render.samples
            ),
            (64, 64, 3)
        );
        assert_eq!(baked.render.shutter, [0.; 2]);
        // The empty and the spare camera are gone; meshes, the light and the scene camera stay.
        assert_eq!(baked.cameras.len(), 1);
        assert_eq!(baked.render.camera, source.render.camera);
        assert_eq!(baked.lights.len(), source.lights.len());
        assert_eq!(baked.entities.len(), 4);
        assert!(
            baked
                .entities
                .values()
                .all(|entity| entity.parent == [0; 16])
        );
        assert_eq!(baked.entities[&cube.entity].transform, cube.transform);
        let target = &baked.meshes[&cube.geometry];
        assert_eq!(target.uv, cube.uvs);
        assert_eq!(target.indices, cube.triangles);
        assert_eq!(target.positions, cube.positions);
        assert_eq!(baked.meshes.len(), 2);

        // A mesh without a UV map takes supplied pairs or a generated atlas.
        let bare = engine.evaluated_mesh_named("Bare").unwrap();
        let pairs = [
            [0., 0.],
            [0.5, 0.],
            [0.5, 0.5],
            [0., 0.],
            [0.5, 0.5],
            [0., 0.5],
        ];
        let params = json!({"object": "Bare", "path": "bare.png", "uv": pairs});
        let export_uv = export(&engine, &request(root.path(), params)).unwrap();
        assert!(!export_uv.generated);
        let baked = ba_core::scene::rebuild(&export_uv.snapshot).unwrap();
        assert_eq!(baked.meshes[&bare.geometry].uv, pairs);
        // The cube's UV map is not read by its material, so only the target carries one.
        assert!(baked.meshes[&cube.geometry].uv.is_empty());
        let params = json!({"object": "Bare", "path": "bare.png", "unwrap": true});
        let unwrapped = export(&engine, &request(root.path(), params)).unwrap();
        assert!(unwrapped.generated);
        let baked = ba_core::scene::rebuild(&unwrapped.snapshot).unwrap();
        assert_eq!(
            baked.meshes[&bare.geometry].uv,
            [
                [0., 0.],
                [0.5, 0.],
                [0.25, 0.5],
                [0.5, 0.],
                [1., 0.],
                [0.75, 0.5]
            ]
        );
        assert_eq!(atlas_uvs(5).len(), 15);
        assert!(
            atlas_uvs(5)
                .iter()
                .flatten()
                .all(|value| (0. ..=1.).contains(value))
        );

        engine
            .mesh_upload("Points", &[0., 0., 0., 1., 0., 0.], &[], &[], false)
            .unwrap();
        let cases = [
            (
                json!({"object": "Nope", "path": "a.png"}),
                ErrorCode::NotFound,
                "unknown bake target \"Nope\"",
            ),
            (
                json!({"object": "Camera", "path": "a.png"}),
                ErrorCode::InvalidState,
                "bake target is not a mesh",
            ),
            (
                json!({"object": "Points", "path": "a.png"}),
                ErrorCode::InvalidState,
                "bake wrote 0 texels: empty mesh",
            ),
            (
                json!({"object": "Bare", "path": "a.png"}),
                ErrorCode::InvalidState,
                "object \"Bare\" has no UV map; pass --unwrap true to generate an atlas",
            ),
            (
                json!({"object": "Cube", "path": "a.png", "uv": pairs}),
                ErrorCode::ValidationError,
                "cannot replace authored UVs or combine --uv and --unwrap",
            ),
            (
                json!({"object": "Bare", "path": "a.png", "uv": pairs, "unwrap": true}),
                ErrorCode::ValidationError,
                "cannot replace authored UVs or combine --uv and --unwrap",
            ),
            (
                json!({"object": "Bare", "path": "a.png", "uv": [[0, 0], [1, 0], [1, 1]]}),
                ErrorCode::ValidationError,
                "expected one UV pair per triangle corner",
            ),
        ];
        for (params, code, message) in cases {
            let error = export(&engine, &request(root.path(), params.clone())).unwrap_err();
            assert_eq!(error.code, code, "{params}");
            assert_eq!(error.message, message, "{params}");
            assert!(error.fix_hint.is_some(), "{params}");
        }
        assert!(listing(root.path()).is_empty());
    }

    #[test]
    fn the_export_is_the_scene_a_load_of_the_saved_document_gives() {
        let root = tempfile::tempdir().unwrap();
        let engine = testing::factory();
        let blend = root.path().join("scene.blend");
        std::fs::write(&blend, engine.exact_save()).unwrap();
        let mut store = ba_core::SceneStore::new(Scene::default().build().unwrap());
        let loaded = ba_core::blend_bridge::load_blend_to_store(&blend, &mut store).unwrap();
        let mut scene = ba_core::scene::rebuild(&store.head()).unwrap();
        scene.render.width = 48;
        scene.render.height = 48;
        scene.render.samples = 5;
        scene.render.shutter = [0.; 2];
        let expected = scene.build().unwrap();

        let params = json!({
            "object": "Cube", "path": "cube.png", "resolution": 48, "samples": 5,
        });
        let exported = export(&engine, &request(root.path(), params)).unwrap();
        assert_eq!(Some(exported.entity), loaded.sidecar.object_id("Cube"));
        assert_eq!(exported.snapshot.root(), expected.root());
        assert_eq!(exported.snapshot.descriptor(), expected.descriptor());
    }
    #[test]
    fn miniature_meshes_are_rebalanced_and_shared_ones_left_alone() {
        let mut engine = testing::factory();
        let cube = scene::object(&engine, "Cube").unwrap();
        engine.set_vec(cube, "scale", &[1e-5, 1e-5, 1e-5]).unwrap();
        let root = tempfile::tempdir().unwrap();
        let params = json!({"object": "Cube", "path": "cube.png"});
        let exported = export(&engine, &request(root.path(), params)).unwrap();
        let cube = engine.evaluated_mesh_named("Cube").unwrap();
        let baked = ba_core::scene::rebuild(&exported.snapshot).unwrap();
        // det = 1e-15 takes four steps of 8 to pass 1e-12: positions / 16, axes * 16.
        assert_eq!(unit_scale(&cube.transform), 16.);
        let entity = &baked.entities[&cube.entity];
        assert!(
            (entity.transform[0] - 1.6e-4).abs() < 1e-9,
            "{:?}",
            entity.transform
        );
        assert_eq!(entity.transform[3], cube.transform[3]);
        let mesh = &baked.meshes[&cube.geometry];
        assert_eq!(
            mesh.positions[0],
            cube.positions[0].map(|value| value / 16.)
        );
        assert_eq!(mesh.uv, cube.uvs);
        assert_eq!(unit_scale(&ba_data_abi::scene_graph::IDENTITY), 1.);

        // A second miniature object on the same mesh: neither can have the units changed.
        let cube = scene::object(&engine, "Cube").unwrap();
        let data = engine.ptr(cube, "data").unwrap().unwrap();
        engine.create_object("Twin", Some(data)).unwrap();
        let twin = scene::object(&engine, "Twin").unwrap();
        engine.set_vec(twin, "scale", &[1e-5, 1e-5, 1e-5]).unwrap();
        let twin = scene::object(&engine, "Twin").unwrap();
        engine.set_vec(twin, "location", &[3., 0., 0.]).unwrap();
        let cube = engine.evaluated_mesh_named("Cube").unwrap();
        let twin = engine.evaluated_mesh_named("Twin").unwrap();
        assert_eq!(twin.geometry, cube.geometry);
        let params = json!({"object": "Cube", "path": "cube.png"});
        let exported = export(&engine, &request(root.path(), params)).unwrap();
        let baked = ba_core::scene::rebuild(&exported.snapshot).unwrap();
        assert_eq!(baked.meshes[&cube.geometry].positions, cube.positions);
        assert_eq!(baked.entities[&cube.entity].transform, cube.transform);
        assert_eq!(baked.entities[&twin.entity].transform, twin.transform);
        assert_eq!(baked.entities[&twin.entity].geometry, cube.geometry);
    }

    #[test]
    fn meshes_that_shaders_or_assets_find_by_position_keep_their_units() {
        use ba_data_abi::scene_graph::{Entity, MaterialGraph, Mesh, shader::Node};
        let first_x = |node: Option<&'static str>, asset: Option<&[u8]>| -> f32 {
            let (entity, geometry, material) = ([1; 16], [2; 16], [3; 16]);
            let mut scene = Scene::default();
            let mut graph = MaterialGraph::principled([0.8; 3]);
            if let Some(ty) = node {
                let id = graph.nodes.keys().next_back().unwrap() + 1;
                graph.nodes.insert(
                    id,
                    Node {
                        ty,
                        params: Default::default(),
                    },
                );
            }
            scene.materials.insert(material, graph);
            scene.meshes.insert(
                geometry,
                Mesh {
                    positions: vec![[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
                    indices: vec![[0, 1, 2]],
                    tri_material: vec![0],
                    slots: vec![material],
                    author_topology: NULL,
                    deform: NULL,
                    ..Default::default()
                },
            );
            let mut miniature = Entity::new(entity);
            miniature.geometry = geometry;
            miniature.transform = [1e-5, 0., 0., 0., 0., 1e-5, 0., 0., 0., 0., 1e-5, 0.];
            scene.entities.insert(entity, miniature);
            if let Some(asset) = asset {
                scene.assets.0.insert([9; 16], asset.to_vec());
            }
            project(&mut scene, geometry);
            let x = scene.meshes[&geometry].positions[0][0];
            // Units move between the mesh and its transform, never away.
            assert_eq!(x * scene.entities[&entity].transform[0], 1e-5);
            x
        };
        assert_eq!(first_x(None, None), 1. / 16.);
        assert_eq!(first_x(None, Some(b"\x89PNG and so on")), 1. / 16.);
        for node in ["attribute", "texture_coordinate", "noise_texture"] {
            assert_eq!(first_x(Some(node), None), 1., "{node}");
        }
        for asset in [&b"BAATTR01"[..], b"BAHAIR01 strands", b"BALINK01"] {
            assert_eq!(first_x(None, Some(asset)), 1.);
        }
    }

    #[test]
    fn only_the_authored_mesh_says_whether_there_is_a_uv_map() {
        let root = tempfile::tempdir().unwrap();
        let mut engine = testing::factory();
        bare_quad(&mut engine, "Bare");
        let bare = scene::object(&engine, "Bare").unwrap();
        let data = engine.ptr(bare, "data").unwrap().unwrap();
        engine.create_object("Twin", Some(data)).unwrap();
        let bare = engine.evaluated_mesh_named("Bare").unwrap();
        let twin = engine.evaluated_mesh_named("Twin").unwrap();
        // What a textured material leaves on a mesh without a UV map.
        let made_up = vec![[0.; 2]; 6];
        let scene = |shared: bool| {
            let mut scene = ba_core::scene::rebuild(&engine.snapshot()).unwrap();
            scene.meshes.get_mut(&bare.geometry).unwrap().uv = made_up.clone();
            let other = scene.entities.get_mut(&twin.entity).unwrap();
            other.geometry = if shared { bare.geometry } else { [0; 16] };
            scene
        };
        let pairs = [
            [0., 0.],
            [0.5, 0.],
            [0.5, 0.5],
            [0., 0.],
            [0.5, 0.5],
            [0., 0.5],
        ];
        let place = |scene: &mut Scene, has_uv_map: bool, params: Value| {
            let mut params = params;
            params["object"] = json!("Bare");
            params["path"] = json!("bare.png");
            place_uvs(
                scene,
                bare.entity,
                bare.geometry,
                has_uv_map,
                &request(root.path(), params),
            )
        };

        let mut alone = scene(false);
        assert_eq!(
            place(&mut alone, false, json!({"unwrap": true})).unwrap(),
            (bare.geometry, true)
        );
        assert_eq!(alone.meshes[&bare.geometry].uv, atlas_uvs(2));
        let mut alone = scene(false);
        assert_eq!(
            place(&mut alone, false, json!({"uv": pairs})).unwrap(),
            (bare.geometry, false)
        );
        assert_eq!(alone.meshes[&bare.geometry].uv, pairs);
        let error = place(&mut scene(false), false, json!({})).unwrap_err();
        assert_eq!(error.code, ErrorCode::InvalidState);
        assert_eq!(
            error.message,
            "object \"Bare\" has no UV map; pass --unwrap true to generate an atlas"
        );

        // A mesh with a UV map keeps the evaluated stream, and has to have one.
        let mut mapped = scene(false);
        mapped.meshes.get_mut(&bare.geometry).unwrap().uv = pairs.to_vec();
        assert_eq!(
            place(&mut mapped, true, json!({})).unwrap(),
            (bare.geometry, false)
        );
        assert_eq!(mapped.meshes[&bare.geometry].uv, pairs);
        let error = place(&mut mapped, true, json!({"uv": pairs})).unwrap_err();
        assert_eq!(
            error.message,
            "cannot replace authored UVs or combine --uv and --unwrap"
        );
        mapped.meshes.get_mut(&bare.geometry).unwrap().uv.clear();
        let error = place(&mut mapped, true, json!({})).unwrap_err();
        assert_eq!(error.code, ErrorCode::InvalidState);
        assert_eq!(
            error.message,
            "the UV map of object \"Bare\" does not reach its evaluated mesh"
        );

        // Another object on the same mesh keeps what it renders with.
        let mut shared = scene(true);
        let (private, generated) = place(&mut shared, false, json!({"unwrap": true})).unwrap();
        assert!(generated);
        assert_ne!(private, bare.geometry);
        assert_eq!(shared.meshes[&private].uv, atlas_uvs(2));
        assert_eq!(shared.meshes[&private].positions, bare.positions);
        assert_eq!(shared.meshes[&bare.geometry].uv, made_up);
        assert_eq!(shared.entities[&bare.entity].geometry, private);
        assert_eq!(shared.entities[&twin.entity].geometry, bare.geometry);
        // The same private mesh every time.
        let mut again = scene(true);
        assert_eq!(
            place(&mut again, false, json!({"unwrap": true})).unwrap().0,
            private
        );
    }

    #[test]
    fn a_worker_is_only_looked_for_where_one_is_installed() {
        let name = executable_name();
        let absolute = |folder: &str| {
            PathBuf::from(if cfg!(windows) {
                format!("C:\\{folder}")
            } else {
                format!("/{folder}")
            })
        };
        let search = std::env::join_paths([
            absolute("opt"),
            PathBuf::new(),
            PathBuf::from("."),
            PathBuf::from("relative/bin"),
            absolute("usr"),
        ])
        .unwrap();
        let candidates = worker_candidates(
            [OsString::from("named/worker")],
            Some(absolute("app").join("ba")),
            Some(absolute("home")),
            Some(search),
        );
        assert_eq!(
            candidates,
            [
                PathBuf::from("named/worker"),
                absolute("app").join(name),
                absolute("home")
                    .join(".local/share/baku/current/bin")
                    .join(name),
                absolute("home")
                    .join(".local/share/baku/current/lib/cycles")
                    .join(name),
                absolute("opt").join(name),
                absolute("usr").join(name),
            ]
        );
        assert_eq!(
            worker_candidates(
                Vec::new(),
                Some(absolute("prefix").join("bin/ba")),
                None,
                None
            ),
            [
                absolute("prefix").join("bin").join(name),
                absolute("prefix").join("lib/cycles").join(name)
            ]
        );
        assert!(worker_candidates(Vec::new(), None, None, None).is_empty());
        // Nothing but an explicit name is taken from the working directory.
        let here = worker_candidates(Vec::new(), None, None, Some(OsString::from(".")));
        assert!(here.is_empty(), "{here:?}");

        let command = worker_command(
            Path::new("worker"),
            &[OsString::from("--scene")],
            Path::new("scratch"),
        );
        let environment: Vec<(&str, Option<&str>)> = command
            .get_envs()
            .map(|(key, value)| {
                (
                    key.to_str().unwrap(),
                    value.map(|value| value.to_str().unwrap()),
                )
            })
            .collect();
        for key in ["TMPDIR", "TEMP", "TMP"] {
            assert!(
                environment.contains(&(key, Some("scratch"))),
                "{environment:?}"
            );
        }
        for key in ["LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH"] {
            assert!(environment.contains(&(key, None)), "{environment:?}");
        }
        assert_eq!(command.get_args().collect::<Vec<_>>(), ["--scene"]);

        let mut kept = Vec::new();
        keep_last(&mut kept, b"abcdef", 4);
        assert_eq!(kept, b"cdef");
        keep_last(&mut kept, b"gh", 4);
        assert_eq!(kept, b"efgh");
        keep_last(&mut kept, b"", 4);
        assert_eq!(kept, b"efgh");
    }

    #[test]
    fn scene_files_are_deterministic_and_padded_for_the_worker() {
        let root = tempfile::tempdir().unwrap();
        let engine = testing::factory();
        let params = json!({"object": "Cube", "path": "cube.png", "resolution": 32});
        let mut files = Vec::new();
        for run in 0..2 {
            let exported = export(&engine, &request(root.path(), params.clone())).unwrap();
            let bsg = root.path().join(format!("{run}.bsg"));
            let arena = root.path().join(format!("{run}.bin"));
            write_scene(&exported.snapshot, &bsg, &arena).unwrap();
            let descriptor = std::fs::read(&bsg).unwrap();
            assert_eq!(descriptor, exported.snapshot.descriptor());
            let bytes = std::fs::read(&arena).unwrap();
            let mut at = 0;
            for slab in exported.snapshot.slabs() {
                let slab = slab.bytes();
                assert_eq!(&bytes[at..at + slab.len()], slab);
                let padded = slab.len().max(1).div_ceil(64) * 64;
                assert!(
                    bytes[at + slab.len()..at + padded]
                        .iter()
                        .all(|&byte| byte == 0)
                );
                at += padded;
            }
            assert_eq!(at, bytes.len());
            files.push((descriptor, bytes));
        }
        assert_eq!(files[0], files[1]);
        // Another request is another scene.
        let params = json!({"object": "Cube", "path": "cube.png", "resolution": 64});
        let other = export(&engine, &request(root.path(), params)).unwrap();
        assert_ne!(other.snapshot.descriptor(), files[0].0);
    }

    #[test]
    fn the_worker_command_line_names_the_scene_the_target_and_the_image() {
        let root = tempfile::tempdir().unwrap();
        let mut id = [0u8; 16];
        id[0] = 0xab;
        id[15] = 0x07;
        assert_eq!(hex(id), "ab000000000000000000000000000007");
        let params = json!({
            "object": "Cube", "path": "ao.png", "type": "AO", "margin": 3, "device": "METAL",
        });
        let args = arguments(
            &request(root.path(), params),
            id,
            Path::new("/lease/scene.bsg"),
            Path::new("/lease/scene.bin"),
            Path::new("/maps/.stage/bake.png"),
        );
        assert_eq!(
            args,
            [
                "--scene",
                "/lease/scene.bsg",
                "--arena",
                "/lease/scene.bin",
                "--device",
                "METAL",
                "--bake-object",
                "ab000000000000000000000000000007",
                "--bake-type",
                "AO",
                "--bake-margin",
                "3",
                "--bake-margin-type",
                "ADJACENT_FACES",
                "--out-png",
                "/maps/.stage/bake.png",
            ]
            .map(OsString::from)
        );
        let params = json!({"object": "Cube", "path": "light.EXR"});
        let args = arguments(
            &request(root.path(), params),
            id,
            Path::new("a"),
            Path::new("b"),
            Path::new("c.exr"),
        );
        let auto_device = if std::env::var("BAKU_GPU").as_deref() != Ok("0") {
            "AUTO"
        } else {
            "CPU"
        };
        assert_eq!(
            args[4..],
            [
                "--device",
                auto_device,
                "--bake-object",
                "ab000000000000000000000000000007",
                "--bake-type",
                "COMBINED",
                "--bake-margin",
                "16",
                "--bake-margin-type",
                "ADJACENT_FACES",
                "--out-exr",
                "c.exr",
            ]
            .map(OsString::from)
        );
    }

    #[test]
    fn a_missing_worker_is_reported_before_anything_is_written() {
        let root = tempfile::tempdir().unwrap();
        let mut engine = testing::factory();
        let before = engine.exact_save().to_vec();
        let missing = root.path().join("bin/ba-cycles-worker");
        let mut host = TestHost::new(root.path(), Some(missing.clone()));
        let params = json!({"object": "Cube", "path": "maps/cube.png"});
        let error = run(&mut engine, &mut host, &params).unwrap_err();
        assert_eq!(error.code, ErrorCode::InvalidState);
        assert_eq!(
            error.message,
            format!("ba-cycles-worker not found at '{}'", missing.display())
        );
        assert!(
            error
                .fix_hint
                .unwrap()
                .contains("Install the ba-cycles-worker package")
        );
        assert!(host.events.is_empty());
        assert!(listing(root.path()).is_empty());
        assert_eq!(engine.exact_save(), before);
    }

    #[test]
    fn worker_output_is_reduced_to_its_last_lines() {
        assert_eq!(tail(b"one\n\n  two  \nthree\n"), "one\n  two\nthree");
        let long: String = (0..40).map(|line| format!("line {line}\n")).collect();
        let kept = tail(long.as_bytes());
        assert_eq!(kept.lines().count(), 12);
        assert!(kept.starts_with("line 28") && kept.ends_with("line 39"));
        assert_eq!(tail("é".repeat(1500).as_bytes()).len(), 2000);
        assert_eq!(
            texels(b"{\"root\":\"00\"}\n{\"texels\":7}\nnoise\n"),
            Some(7)
        );
        assert_eq!(texels(b"{\"texels\":7}\n{\"texels\":9}\n"), Some(9));
        assert_eq!(texels(b"done\n"), None);
    }

    #[cfg(unix)]
    mod with_a_stand_in_worker {
        use super::*;

        /// An executable script that stands in for the worker. `--probe` exits at once.
        fn script(dir: &Path, body: &str) -> PathBuf {
            use std::os::unix::fs::PermissionsExt;
            let path = dir.join("ba-cycles-worker");
            std::fs::write(
                &path,
                format!("#!/bin/sh\n[ \"$1\" = --probe ] && exit 0\n{body}\n"),
            )
            .unwrap();
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
            // A process forked by another test may still hold the script open for writing.
            for _ in 0..500 {
                match Command::new(&path).arg("--probe").output() {
                    Err(error) if error.kind() == std::io::ErrorKind::ExecutableFileBusy => {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    other => {
                        assert!(other.unwrap().status.success());
                        break;
                    }
                }
            }
            path
        }

        /// A worker that records its arguments and scene files, then answers with `image`
        /// and `texels`.
        fn answering(dir: &Path, image: &Path, texels: &str) -> PathBuf {
            let dir_text = dir.display();
            script(
                dir,
                &format!(
                    "printf '%s\\n' \"$@\" > '{dir_text}/argv'\n\
                     printf '%s\\n' \"$TMPDIR\" > '{dir_text}/tmpdir'\n\
                     cp \"$2\" '{dir_text}/scene.bsg'\n\
                     cp \"$4\" '{dir_text}/scene.bin'\n\
                     for last; do :; done\n\
                     cp '{}' \"$last\"\n\
                     echo 'device=CPU id=CPU' >&2\n\
                     echo '{{\"root\":\"ab\",\"revision\":0,\"slabs\":9}}'\n\
                     {texels}",
                    image.display()
                ),
            )
        }

        fn png16(path: &Path, size: u32) {
            image::ImageBuffer::<image::Rgba<u16>, Vec<u16>>::from_pixel(
                size,
                size,
                image::Rgba([1000, 2000, 3000, 65535]),
            )
            .save(path)
            .unwrap();
        }

        #[test]
        fn a_bake_publishes_the_checked_image_and_reports_it() {
            let root = tempfile::tempdir().unwrap();
            let base = std::fs::canonicalize(root.path()).unwrap();
            let tools = base.join("tools");
            let out = base.join("out");
            std::fs::create_dir_all(&tools).unwrap();
            std::fs::create_dir_all(&out).unwrap();
            std::fs::write(out.join("ao.png"), b"stale").unwrap();
            png16(&tools.join("answer.png"), 32);
            let worker = answering(&tools, &tools.join("answer.png"), "echo '{\"texels\":640}'");
            let mut engine = testing::factory();
            let before = engine.exact_save().to_vec();
            let mut host = TestHost::new(&out, Some(worker));
            host.gpu = false;
            let params = json!({
                "object": "Cube", "path": "ao.png", "type": "AO", "resolution": 32,
                "samples": 2, "margin": 1,
            });
            let result = run(&mut engine, &mut host, &params).unwrap();
            assert!(crate::spec_abi::validate_params(&params, &params_schema()).is_empty());
            let problems = crate::spec_abi::validate_params(&result, &result_schema());
            assert!(problems.is_empty(), "{problems:?}\n{result:#}");
            let image = std::fs::read(tools.join("answer.png")).unwrap();
            assert_eq!(
                result,
                json!({
                    "path": out.join("ao.png").to_string_lossy(), "object": "Cube",
                    "type": "AO", "texels": 640, "bytes": image.len(), "width": 32,
                    "height": 32, "resolution": 32, "device": "CPU", "samples": 2,
                    "margin": 1, "uv": "mesh",
                })
            );
            assert_eq!(std::fs::read(out.join("ao.png")).unwrap(), image);
            assert_eq!(listing(&out), ["ao.png"]);
            assert_eq!(
                host.events,
                [
                    ("before", out.join("ao.png"), true),
                    ("after", out.join("ao.png"), true),
                ]
            );
            assert_eq!(host.slots, 0);
            assert_eq!(engine.exact_save(), before);

            // The worker got the exported scene and the command line built for it.
            let exported = export(&engine, &request(&out, params)).unwrap();
            let argv = std::fs::read_to_string(tools.join("argv")).unwrap();
            let argv: Vec<&str> = argv.lines().collect();
            assert_eq!(argv.len(), 16);
            assert!(argv[1].ends_with("/scene.bsg") && argv[3].ends_with("/scene.bin"));
            assert_eq!([argv[0], argv[2]], ["--scene", "--arena"]);
            assert_eq!(
                argv[4..15],
                [
                    "--device",
                    "CPU",
                    "--bake-object",
                    &hex(exported.entity),
                    "--bake-type",
                    "AO",
                    "--bake-margin",
                    "1",
                    "--bake-margin-type",
                    "ADJACENT_FACES",
                    "--out-png",
                ]
            );
            // The worker bakes into the scratch folder of the command, beside the scene, and
            // keeps its temporary files there.
            let baked = Path::new(argv[15]);
            let scratch = Path::new(argv[1]).parent().unwrap();
            assert_eq!(baked.file_name().unwrap(), "bake.png");
            assert_eq!(baked.parent().unwrap(), scratch);
            assert!(!scratch.starts_with(&base));
            assert_eq!(
                std::fs::read_to_string(tools.join("tmpdir"))
                    .unwrap()
                    .trim(),
                scratch.join("tmp").to_str().unwrap()
            );
            // The scene lease is gone with the command.
            assert!(!Path::new(argv[1]).exists() && !Path::new(argv[3]).exists());
            assert_eq!(
                std::fs::read(tools.join("scene.bsg")).unwrap(),
                exported.snapshot.descriptor()
            );
            let arena: u64 = exported
                .snapshot
                .slabs()
                .map(|slab| (slab.bytes().len().max(1).div_ceil(64) * 64) as u64)
                .sum();
            assert_eq!(
                std::fs::metadata(tools.join("scene.bin")).unwrap().len(),
                arena
            );
        }

        #[test]
        fn a_png8_bake_converts_and_stores_the_named_image() {
            let root = tempfile::tempdir().unwrap();
            let base = std::fs::canonicalize(root.path()).unwrap();
            let tools = base.join("tools");
            let out = base.join("out");
            std::fs::create_dir_all(&tools).unwrap();
            std::fs::create_dir_all(&out).unwrap();
            png16(&tools.join("answer.png"), 16);
            let worker = answering(&tools, &tools.join("answer.png"), "echo '{\"texels\":256}'");
            let mut engine = testing::factory();
            let mut host = TestHost::new(&out, Some(worker));
            host.gpu = false;
            let params = json!({
                "object": "Cube", "path": "map.png", "format": "png8",
                "image_name": "Lightmap", "resolution": 16, "device": "CPU",
            });
            let result = run(&mut engine, &mut host, &params).unwrap();
            let problems = crate::spec_abi::validate_params(&result, &result_schema());
            assert!(problems.is_empty(), "{problems:?}\n{result:#}");
            let path = out.join("map.png");
            assert_eq!(result["path"], json!(path.to_string_lossy()));
            assert_eq!(result["image_name"], "Lightmap");
            assert_eq!(
                result["bytes"].as_u64().unwrap(),
                std::fs::metadata(&path).unwrap().len()
            );
            let converted = image::open(&path).unwrap();
            let rgba8 = converted.as_rgba8().expect("8-bit RGBA PNG");
            assert_eq!(rgba8.get_pixel(0, 0).0, [4, 8, 12, 255]);
            let image = engine.find(Kind::Image, "Lightmap").unwrap();
            assert_eq!(
                engine.image_filepath(image).unwrap(),
                path.to_string_lossy()
            );
            assert_eq!(
                engine.image_packed_bytes(image).unwrap(),
                Some(std::fs::read(&path).unwrap())
            );
            let pixels = engine.image_pixels(image).unwrap();
            assert_eq!((pixels.width, pixels.height), (16, 16));
            assert!((pixels.rgba[0] - 4.0 / 255.0).abs() < 1e-6);

            let count = engine.items(Kind::Image).len();
            let params = json!({
                "object": "Cube", "path": "map2.png", "format": "png8",
                "image_name": "Lightmap", "resolution": 16, "device": "CPU",
            });
            let result = run(&mut engine, &mut host, &params).unwrap();
            assert_eq!(result["image_name"], "Lightmap");
            assert_eq!(engine.items(Kind::Image).len(), count);
            let updated = engine.find(Kind::Image, "Lightmap").unwrap();
            assert_eq!(updated, image);
            assert_eq!(
                engine.image_filepath(updated).unwrap(),
                out.join("map2.png").to_string_lossy()
            );
        }

        #[test]
        fn a_corner_bake_reads_back_the_texel_of_each_corner() {
            let root = tempfile::tempdir().unwrap();
            let base = std::fs::canonicalize(root.path()).unwrap();
            // Every texel holds its own number, counted from the bottom left.
            let numbered =
                image::ImageBuffer::<image::Rgba<f32>, Vec<f32>>::from_fn(5, 5, |x, y| {
                    image::Rgba([(x + 5 * (4 - y)) as f32, 0.25, 0., 1.])
                });
            numbered.save(base.join("answer.exr")).unwrap();
            let worker = answering(
                &base,
                &base.join("answer.exr"),
                &format!(
                    "while [ $# -gt 1 ]; do [ \"$1\" = --bake-corners ] && cp \"$2\" '{}/list'; shift; done\n\
                     echo '{{\"texels\":24}}'",
                    base.display()
                ),
            );
            let mut engine = testing::factory();
            let mut req = request(&base, json!({"object": "Cube", "path": "x.exr"}));
            let (_, samples) = export_corners(&engine, &mut req).unwrap();
            let before = engine.exact_save().to_vec();
            let mut host = TestHost::new(&base, Some(worker));
            let mut hooks = GpuHooks::default();
            let colors = bake_corners(
                &mut NativeContext {
                    engine: &mut engine,
                    host: &mut host,
                    hooks: &mut hooks,
                },
                &json!({"object": "Cube", "path": "x.exr", "type": "DIFFUSE", "margin": 4, "device": "CPU"}),
            )
            .unwrap();
            assert_eq!(colors.len(), 24);
            for (corner, color) in colors.iter().enumerate() {
                assert_eq!(*color, [corner as f32, 0.25, 0., 1.]);
            }
            let list = std::fs::read(base.join("list")).unwrap();
            let sent: Vec<u32> = list
                .as_chunks::<4>()
                .0
                .iter()
                .map(|bytes| u32::from_le_bytes(*bytes))
                .collect();
            assert_eq!(sent, samples);
            let argv = std::fs::read_to_string(base.join("argv")).unwrap();
            assert!(argv.contains("--bake-margin\n0\n"), "{argv}");
            // Neither the image nor the document is written.
            assert!(!base.join("x.exr").exists());
            assert!(host.events.is_empty());
            assert_eq!(engine.exact_save(), before);
        }

        #[test]
        fn a_float_bake_on_a_gpu_device_takes_a_slot_and_generates_an_atlas() {
            let root = tempfile::tempdir().unwrap();
            let base = std::fs::canonicalize(root.path()).unwrap();
            let tools = base.join("tools");
            std::fs::create_dir_all(&tools).unwrap();
            image::Rgba32FImage::from_pixel(8, 8, image::Rgba([0.25, 0.5, 2., 1.]))
                .save(tools.join("answer.exr"))
                .unwrap();
            let worker = answering(&tools, &tools.join("answer.exr"), "echo '{\"texels\":21}'");
            let mut engine = testing::factory();
            bare_quad(&mut engine, "Bare");
            let mut host = TestHost::new(&base, Some(worker));
            let params = json!({
                "object": "Bare", "path": "new/deep/light.exr", "resolution": 8,
                "device": "METAL", "unwrap": true,
            });
            host.gpu = false;
            let error = run(&mut engine, &mut host, &params).unwrap_err();
            assert_eq!(error.code, ErrorCode::InvalidState);
            assert_eq!(
                error.message,
                "bake on METAL needs a GPU and this session runs without one"
            );
            assert_eq!(listing(&base), ["tools"]);
            host.gpu = true;
            let result = run(&mut engine, &mut host, &params).unwrap();
            let problems = crate::spec_abi::validate_params(&result, &result_schema());
            assert!(problems.is_empty(), "{problems:?}\n{result:#}");
            assert_eq!(result["uv"], "generated");
            assert_eq!(result["type"], "COMBINED");
            assert_eq!(result["device"], "METAL");
            assert_eq!(
                (result["samples"].as_u64(), result["margin"].as_u64()),
                (Some(16), Some(16))
            );
            assert_eq!(host.slots, 1);
            let path = base.join("new/deep/light.exr");
            assert_eq!(result["path"], json!(path.to_string_lossy()));
            let image = image::open(&path).unwrap().to_rgba32f();
            assert_eq!(image.dimensions(), (8, 8));
            assert_eq!(image.get_pixel(3, 4).0, [0.25, 0.5, 2., 1.]);
            assert_eq!(listing(&base.join("new/deep")), ["light.exr"]);
            let argv = std::fs::read_to_string(tools.join("argv")).unwrap();
            let argv: Vec<&str> = argv.lines().collect();
            assert_eq!(argv[5], "METAL");
            assert_eq!(argv[12], "--bake-margin-type");
            assert_eq!(argv[13], "ADJACENT_FACES");
            assert_eq!(argv[14], "--out-exr");
            assert!(argv[15].ends_with("/bake.exr"));
            assert_eq!(
                host.events,
                [("before", path.clone(), false), ("after", path, true)]
            );
            // The CPU needs no GPU.
            host.gpu = false;
            let params = json!({
                "object": "Bare", "path": "cpu.exr", "resolution": 8, "unwrap": true,
            });
            run(&mut engine, &mut host, &params).unwrap();
            assert_eq!(host.slots, 1);
        }

        #[test]
        fn a_failing_or_wrong_worker_leaves_nothing_behind() {
            let root = tempfile::tempdir().unwrap();
            let base = std::fs::canonicalize(root.path()).unwrap();
            let tools = base.join("tools");
            let out = base.join("out");
            std::fs::create_dir_all(&tools).unwrap();
            std::fs::create_dir_all(&out).unwrap();
            std::fs::write(out.join("kept.png"), b"previous").unwrap();
            png16(&tools.join("answer.png"), 16);
            image::RgbaImage::from_pixel(16, 16, image::Rgba([1, 2, 3, 255]))
                .save(tools.join("eight.png"))
                .unwrap();
            let mut engine = testing::factory();
            let before = engine.exact_save().to_vec();
            // The image the worker answers with (none: it fails), then the rest of its script.
            let cases = [
                (
                    None,
                    "echo 'device=CPU id=CPU' >&2\necho 'error: bake target has no active UV map' >&2\nexit 3",
                    16,
                    "ba-cycles-worker exited with status 3: device=CPU id=CPU\nerror: bake target has no active UV map",
                ),
                (
                    Some("answer.png"),
                    "echo '{\"texels\":0}'",
                    16,
                    "ba-cycles-worker: bake wrote 0 texels",
                ),
                (
                    Some("answer.png"),
                    "echo done",
                    16,
                    "ba-cycles-worker: missing bake coverage",
                ),
                (
                    Some("answer.png"),
                    "echo '{\"texels\":5}'",
                    32,
                    "ba-cycles-worker: wrong lightmap dimensions",
                ),
                (
                    Some("eight.png"),
                    "echo '{\"texels\":5}'",
                    16,
                    "ba-cycles-worker: expected raw RGBA16 lightmap",
                ),
            ];
            for (image, body, resolution, message) in cases {
                let worker = match image {
                    Some(image) => answering(&tools, &tools.join(image), body),
                    None => script(&tools, body),
                };
                let mut host = TestHost::new(&out, Some(worker));
                for path in ["kept.png", "fresh/deep/map.png"] {
                    let params = json!({"object": "Cube", "path": path, "resolution": resolution});
                    let error = run(&mut engine, &mut host, &params).unwrap_err();
                    assert_eq!(error.code, ErrorCode::BlenderError, "{message}");
                    assert_eq!(error.message, message);
                    assert!(error.fix_hint.is_some());
                }
                assert_eq!(listing(&out), ["kept.png"]);
                assert_eq!(std::fs::read(out.join("kept.png")).unwrap(), b"previous");
                assert!(host.events.is_empty());
                assert_eq!(engine.exact_save(), before);
            }
        }

        #[test]
        fn cancelling_the_command_stops_the_worker() {
            let root = tempfile::tempdir().unwrap();
            let base = std::fs::canonicalize(root.path()).unwrap();
            let tools = base.join("tools");
            let out = base.join("out");
            std::fs::create_dir_all(&tools).unwrap();
            let worker = script(
                &tools,
                &format!(
                    "echo started > '{}/started'\nexec sleep 60",
                    tools.display()
                ),
            );
            let marker = tools.join("started");
            let mut engine = testing::factory();
            let params = json!({
                "object": "Cube", "path": "map.png", "resolution": 16, "device": "METAL",
            });

            // Cancelled before the worker would start: it never does.
            let mut host = TestHost::new(&out, Some(worker.clone()));
            host.cancelled.store(true, Ordering::SeqCst);
            let error = run(&mut engine, &mut host, &params).unwrap_err();
            assert_eq!(error.code, ErrorCode::JobCancelled);
            assert_eq!(error.message, "The bake was cancelled");
            assert!(!marker.exists());
            assert_eq!(host.slots, 0);

            // Cancelled once the worker runs: it is stopped long before it would end.
            let mut host = TestHost::new(&out, Some(worker));
            let cancel = Arc::clone(&host.cancelled);
            let watched = marker.clone();
            let watcher = std::thread::spawn(move || {
                let deadline = Instant::now() + Duration::from_secs(30);
                while !watched.is_file() && Instant::now() < deadline {
                    std::thread::sleep(Duration::from_millis(5));
                }
                cancel.store(true, Ordering::SeqCst);
            });
            let started = Instant::now();
            let error = run(&mut engine, &mut host, &params).unwrap_err();
            watcher.join().unwrap();
            assert_eq!(error.code, ErrorCode::JobCancelled);
            assert_eq!(error.message, "The bake was cancelled");
            assert!(marker.is_file());
            assert!(started.elapsed() < Duration::from_secs(40));
            assert_eq!(host.slots, 1);
            assert!(host.events.is_empty());
            assert!(!out.exists());
        }

        #[test]
        fn a_process_the_worker_leaves_behind_is_not_waited_for() {
            let root = tempfile::tempdir().unwrap();
            let base = std::fs::canonicalize(root.path()).unwrap();
            let tools = base.join("tools");
            let out = base.join("out");
            std::fs::create_dir_all(&tools).unwrap();
            png16(&tools.join("answer.png"), 16);
            // The background process keeps both output streams open after the worker ends.
            let worker = answering(
                &tools,
                &tools.join("answer.png"),
                "sleep 30 &\necho '{\"texels\":5}'",
            );
            let mut engine = testing::factory();
            let mut host = TestHost::new(&out, Some(worker));
            let started = Instant::now();
            let params = json!({"object": "Cube", "path": "map.png", "resolution": 16});
            let result = run(&mut engine, &mut host, &params).unwrap();
            assert!(started.elapsed() < Duration::from_secs(20));
            assert_eq!(result["texels"], 5);
            assert_eq!(listing(&out), ["map.png"]);
        }

        #[test]
        fn a_link_in_the_place_of_the_image_is_written_through_or_refused() {
            use std::os::unix::fs::symlink;
            let root = tempfile::tempdir().unwrap();
            let base = std::fs::canonicalize(root.path()).unwrap();
            let elsewhere = tempfile::tempdir().unwrap();
            let tools = base.join("tools");
            let out = base.join("out");
            std::fs::create_dir_all(&tools).unwrap();
            std::fs::create_dir_all(&out).unwrap();
            png16(&tools.join("answer.png"), 16);
            let worker = answering(&tools, &tools.join("answer.png"), "echo '{\"texels\":5}'");
            std::fs::write(out.join("real.png"), b"previous").unwrap();
            std::fs::write(out.join("file"), b"x").unwrap();
            symlink(out.join("real.png"), out.join("alias.png")).unwrap();
            symlink(elsewhere.path().join("stolen.png"), out.join("escape.png")).unwrap();
            symlink(elsewhere.path(), out.join("away")).unwrap();
            let mut engine = testing::factory();
            let mut host = TestHost::new(&out, Some(worker));

            // Nothing runs for a path that leads out of the root or cannot be a file.
            for path in ["escape.png", "away/map.png", "file/map.png"] {
                let params = json!({"object": "Cube", "path": path, "resolution": 16});
                let error = run(&mut engine, &mut host, &params).unwrap_err();
                assert_eq!(error.code, ErrorCode::ValidationError, "{path}");
            }
            assert!(!tools.join("argv").exists());
            assert!(host.events.is_empty());
            assert!(listing(elsewhere.path()).is_empty());

            let params = json!({"object": "Cube", "path": "alias.png", "resolution": 16});
            let result = run(&mut engine, &mut host, &params).unwrap();
            let real = out.join("real.png");
            assert_eq!(result["path"], json!(real.to_string_lossy()));
            assert_eq!(
                std::fs::read(&real).unwrap(),
                std::fs::read(tools.join("answer.png")).unwrap()
            );
            assert!(
                std::fs::symlink_metadata(out.join("alias.png"))
                    .unwrap()
                    .file_type()
                    .is_symlink()
            );
            assert_eq!(
                host.events,
                [("before", real.clone(), true), ("after", real, true)]
            );
        }

        #[test]
        fn the_host_hears_the_end_of_a_write_that_failed() {
            let root = tempfile::tempdir().unwrap();
            let base = std::fs::canonicalize(root.path()).unwrap();
            let tools = base.join("tools");
            let out = base.join("out");
            std::fs::create_dir_all(&tools).unwrap();
            png16(&tools.join("answer.png"), 16);
            let worker = answering(&tools, &tools.join("answer.png"), "echo '{\"texels\":5}'");
            let mut engine = testing::factory();
            let mut host = TestHost::new(&out, Some(worker));
            host.obstruct = true;
            let params = json!({"object": "Cube", "path": "maps/map.png", "resolution": 16});
            let error = run(&mut engine, &mut host, &params).unwrap_err();
            assert_eq!(error.code, ErrorCode::BlenderError);
            assert!(
                error.message.starts_with("Could not write bake '")
                    && error.message.ends_with("nothing was changed"),
                "{}",
                error.message
            );
            let path = out.join("maps/map.png");
            assert_eq!(
                host.events,
                [("before", path.clone(), false), ("after", path, true)]
            );
        }
    }

    #[test]
    fn a_camera_less_asset_gets_one_export_only_camera() {
        let root = tempfile::tempdir().unwrap();
        let mut engine = NativeEngine::new().unwrap();
        bare_quad(&mut engine, "Bare");
        let before = engine.exact_save().to_vec();
        let params = json!({"object":"Bare","path":"bare.png","type":"AO","unwrap":true});
        let exported = export(&engine, &request(root.path(), params)).unwrap();
        let scene = ba_core::scene::rebuild(&exported.snapshot).unwrap();
        assert_eq!(scene.cameras.len(), 1);
        let camera = &scene.cameras[&scene.render.camera];
        assert_ne!(camera.entity, exported.entity);
        assert!(scene.entities.contains_key(&camera.entity));
        assert!(engine.items(Kind::Camera).is_empty());
        assert_eq!(engine.exact_save(), before);
    }

    #[test]
    fn a_named_worker_bakes_the_factory_cube() {
        // Only a worker the environment names: one found on PATH or in a build folder may
        // be older than this scene format.
        let named = ["BA_CORE_CYCLES_WORKER", "BA_CYCLES_WORKER", "BA_CCL_WORKER"]
            .iter()
            .find_map(|key| std::env::var_os(key).filter(|value| !value.is_empty()));
        let Some(worker) = named.map(PathBuf::from) else {
            eprintln!("no ba-cycles-worker named in the environment; skipping the end-to-end bake");
            return;
        };
        let root = tempfile::tempdir().unwrap();
        let base = std::fs::canonicalize(root.path()).unwrap();
        let mut engine = testing::factory();
        let mut host = TestHost::new(&base, Some(worker));
        for (path, pass) in [("combined.png", "COMBINED"), ("ao.exr", "AO")] {
            let params = json!({
                "object": "Cube", "path": path, "type": pass, "resolution": 32, "samples": 1,
                "margin": 1,
            });
            let result = run(&mut engine, &mut host, &params).unwrap();
            let problems = crate::spec_abi::validate_params(&result, &result_schema());
            assert!(problems.is_empty(), "{problems:?}\n{result:#}");
            assert!(result["texels"].as_u64().unwrap() > 0);
            let image = image::open(base.join(path)).unwrap();
            assert_eq!((image.width(), image.height()), (32, 32));
            assert_eq!(
                result["bytes"].as_u64().unwrap(),
                std::fs::metadata(base.join(path)).unwrap().len()
            );
            let lit = image
                .to_rgba32f()
                .pixels()
                .any(|pixel| pixel.0[..3] != [0.; 3]);
            assert!(lit, "{pass} bake is black");
        }
        // A camera-less mesh without a UV map bakes into a generated atlas.
        let mut engine = NativeEngine::new().unwrap();
        bare_quad(&mut engine, "Bare");
        let params = json!({
            "object": "Bare", "path": "bare.png", "type": "AO", "resolution": 32, "samples": 1,
            "unwrap": true,
        });
        let result = run(&mut engine, &mut host, &params).unwrap();
        assert_eq!(result["uv"], "generated");
        assert!(result["texels"].as_u64().unwrap() > 0);
        assert_eq!(listing(&base), ["ao.exr", "bare.png", "combined.png"]);
    }

    #[test]
    fn a_corner_bake_samples_every_authored_corner_once() {
        let root = tempfile::tempdir().unwrap();
        let engine = testing::factory();
        let before = engine.exact_save().to_vec();
        let mut req = request(
            root.path(),
            json!({"object": "Cube", "path": "corners.exr", "samples": 2}),
        );
        let (exported, samples) = export_corners(&engine, &mut req).unwrap();
        // 24 corners need 5x5 texels.
        assert_eq!((req.width, req.height, samples.len()), (5, 5, 24));
        let cube = engine.evaluated_mesh_named("Cube").unwrap();
        let object = engine.find(Kind::Object, "Cube").unwrap();
        let authored = engine.mesh_read(object).unwrap();
        for (corner, &sample) in samples.iter().enumerate() {
            let vertex = cube.triangles[sample as usize / 3][sample as usize % 3];
            assert_eq!(vertex as i32, authored.corner_verts[corner]);
            // Quads are two triangles, and the first one that has the corner bakes it.
            assert_eq!(sample as usize / 6, corner / 4);
        }
        assert_eq!(samples.iter().filter(|&&s| s / 3 % 2 == 0).count(), 18);
        // The target is exported as it renders.
        let baked = ba_core::scene::rebuild(&exported.snapshot).unwrap();
        assert_eq!((baked.render.width, baked.render.height), (5, 5));
        let target = &baked.meshes[&cube.geometry];
        assert_eq!(target.uv, cube.uvs);
        assert_eq!(target.indices, cube.triangles);
        assert_eq!(engine.exact_save(), before);
    }

    #[test]
    fn faces_changed_by_a_modifier_have_no_corners_to_bake() {
        let root = tempfile::tempdir().unwrap();
        let mut engine = testing::factory();
        let cube = engine.find(Kind::Object, "Cube").unwrap();
        engine.create_modifier(cube, "SUBSURF", "Smooth").unwrap();
        let mut req = request(
            root.path(),
            json!({"object": "Cube", "path": "corners.exr"}),
        );
        let error = export_corners(&engine, &mut req).unwrap_err();
        assert_eq!(error.code, ErrorCode::InvalidState);
        assert!(
            error.message.contains("modifiers of object 'Cube'"),
            "{}",
            error.message
        );
    }

    #[test]
    fn pass_filter_width_height_and_named_uv_are_parsed() {
        let root = tempfile::tempdir().unwrap();
        let base = std::fs::canonicalize(root.path()).unwrap();
        let req = request(
            &base,
            json!({
                "object": "Cube", "path": "map.png", "type": "GLOSSY",
                "width": 512, "samples": 2, "margin": 3,
                "pass_filter": "DIRECT, COLOR, DIRECT",
                "uv_map": "LightmapUV",
            }),
        );
        assert_eq!(req.width, 512);
        assert_eq!(req.height, 1024);
        assert_eq!(req.pass_filter, "DIRECT,COLOR");
        assert_eq!(req.uv_map.as_deref(), Some("LightmapUV"));
        let req = request(
            &base,
            json!({
                "object": "Cube", "path": "map.png", "type": "SHADOW",
                "height": 64, "width": 128, "pass_filter": ["INDIRECT"],
                "uv_layer": "Atlas",
            }),
        );
        assert_eq!((req.width, req.height), (128, 64));
        assert_eq!(req.pass_filter, "INDIRECT");
        assert_eq!(req.uv_map.as_deref(), Some("Atlas"));

        let req_flags = request(
            &base,
            json!({
                "object": "Cube", "path": "a.exr",
                "pass_direct": true, "pass_indirect": true, "pass_color": false,
            }),
        );
        assert_eq!(req_flags.pass_filter, "DIRECT,INDIRECT");
        let mut args = arguments(
            &req,
            [7; 16],
            Path::new("a"),
            Path::new("b"),
            Path::new("c.png"),
        );
        let filter = args
            .iter()
            .position(|arg| arg == "--bake-pass-filter")
            .unwrap();
        assert_eq!(args[filter + 1], "INDIRECT");
        assert_eq!(args[filter + 2], "--out-png");
        args.clear();
        let error = parse(
            &DirectHost::rooted(&base),
            &json!({"object": "Cube", "path": "a.png", "pass_filter": "DIRECT,BOGUS"}),
        )
        .unwrap_err();
        assert_eq!(error.code, ErrorCode::ValidationError);
        assert!(error.message.contains("pass_filter"));
    }

    #[test]
    fn named_uv_material_rewrite_uses_attribute_and_prunes_old_nodes() {
        use std::collections::BTreeMap;
        let graph = MaterialGraph {
            nodes: BTreeMap::from([
                (
                    1,
                    Node {
                        ty: "texture_coordinate",
                        params: BTreeMap::new(),
                    },
                ),
                (
                    2,
                    Node {
                        ty: "image_texture",
                        params: BTreeMap::new(),
                    },
                ),
            ]),
            links: vec![
                Link {
                    src: 1,
                    out: "UV",
                    dst: 2,
                    inlet: "vector",
                },
                Link {
                    src: 2,
                    out: "Color",
                    dst: 0,
                    inlet: "surface",
                },
            ],
        };
        let rewritten = rewrite_graph(&graph, "UVMap").unwrap();
        let attr = rewritten
            .nodes
            .values()
            .find(|node| node.ty == "attribute")
            .unwrap();
        assert_eq!(
            attr.params.get("attribute"),
            Some(&ShaderValue::Str(".cycles.uv.UVMap".into()))
        );
        assert!(!rewritten.nodes.contains_key(&1));
        assert!(rewritten.nodes.contains_key(&2));
        assert!(rewritten.links.iter().any(|link| {
            link.dst == 2
                && link.inlet == "vector"
                && link.out == "vector"
                && rewritten.nodes[&link.src].ty == "attribute"
        }));
        assert!(rewrite_graph(&MaterialGraph::principled([0.5; 3]), "UVMap").is_none());
    }
}
