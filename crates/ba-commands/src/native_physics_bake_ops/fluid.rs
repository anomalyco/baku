//! GPU fluids: `fluid.solve`, `fluid.presets`, `fluid.import_sequence`,
//! `fluid.load_sequence_frame` and `bake.physics` with kind FLUID.
//!
//! The bake runs in the pure-Rust + standalone-WGSL `ba-fluid-gpu` solver.
//! This module translates the request: it builds a
//! `DomainConfig` (mode, preset, grid, bounds, gravity, fps, particle budget),
//! the emitters and the colliders from the flexible `gpu_fluid` JSON, steps a
//! `FluidSession` once per frame and writes the layered sequence cache.
//! Scene publication happens after the entire range has simulated successfully.
//!
//! Everything stays lazy: parsing, [`presets_json`] and [`shader_preset_json`]
//! (and building a session or its domain) never create a `wgpu` instance,
//! adapter or device. The GPU is acquired by `FluidSession::step_frame` on the
//! first simulated frame, so a session that never runs a GPU fluid bake never
//! initialises a graphics driver.
//!
//! Every directory a request names resolves through the host, and every cache or map file is
//! announced to it before it is replaced. A playback mesh carries the surface's positions and
//! smooth triangles; spray is a mesh of loose vertices.

pub(crate) mod material;
pub(crate) mod playback;
/// Synthetic sequences for tests and the property suite.
#[cfg(any(test, feature = "test-hooks"))]
pub mod synthetic;

use super::xform::M4;
use super::{Host, NativeContext, bake::PhysicsRequest, scene};
use crate::file_rollback::file_identity;
use ba_core::dom::{Kind, NativeEngine};
use ba_fluid_gpu::bench_scene;
use ba_fluid_gpu::collider::Collider;
use ba_fluid_gpu::config::{
    BoundaryMask, DomainConfig, GasConfig, GasPreset, LiquidPreset, SolverMode,
};
use ba_fluid_gpu::emitter::{EmitterKeyframe, GasEmitter, LiquidEmitter};
use ba_fluid_gpu::gpu_context::GpuContext;
use ba_fluid_gpu::precipitation::{RAIN_MANIFEST, RainConfig, RainSequence};
use ba_fluid_gpu::sequence::{Binding, Layer, MANIFEST, Output, Sequence, Sidecar};
use ba_fluid_gpu::session::FluidSession;
use ba_fluid_gpu::transform::DomainTransform;
use ba_fluid_gpu::{FluidError, LiquidRecipe, MAX_GRID_RES, MIN_GRID_RES};
use ba_core::engine_abi::{CommandError, ErrorCode};
use serde::{Deserialize, de::DeserializeOwned};
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// A 2 m custom liquid domain must pass its own 25 mm guard by default.
const DEFAULT_RESOLUTION: [u32; 3] = [80; 3];
/// Grid the canonical shorthand scenes build when `resolution` is absent.
const SCENE_RESOLUTION: [u32; 3] = [128, 128, 128];
/// Liquid particle budget the canonical shorthand scenes build with.
const SCENE_PARTICLES: u32 = ba_fluid_gpu::DEFAULT_PARTICLES;
/// Object the liquid surface is published to when `output_object` is absent.
///
/// The bake never writes over an object the request merely filtered on: `objects:
/// ["Hero"]` selects what to bake, not a mesh the solver may replace.
const DEFAULT_OUTPUT_OBJECT: &str = "FluidGPU";

/// Shape variants of `ba_fluid_gpu::emitter::LiquidEmitterShape`.
const LIQUID_SHAPES: [&str; 7] = [
    "Sphere",
    "Box",
    "Cylinder",
    "Jet",
    "CrownRing",
    "WallSplat",
    "MeshSurface",
];
/// Shape variants of `ba_fluid_gpu::emitter::GasEmitterShape`.
const GAS_SHAPES: [&str; 4] = ["Sphere", "Box", "Cylinder", "Jet"];
/// Shape variants of `ba_fluid_gpu::collider::ColliderShape`.
const COLLIDER_SHAPES: [&str; 6] = [
    "Plane",
    "Box",
    "Sphere",
    "Capsule",
    "Cylinder",
    "TriangleMesh",
];

/// Hint for an unknown liquid preset.
const LIQUID_PRESET_HINT: &str = "Liquid presets: water, blood (arterial_blood), thick_blood, slime, goo (ooze), honey, oil, milk, mercury, custom (gpu_fluid.preset).";
/// Hint for an unknown gas preset.
const GAS_PRESET_HINT: &str = "Gas presets: fire, smoke, explosion, steam (gpu_fluid.preset).";

// ---------------------------------------------------------------------------
// Preset introspection
// ---------------------------------------------------------------------------

/// Every built-in liquid, gas, adhesion and shader preset as one JSON value.
///
/// Pure data: no `wgpu` instance is created and no VRAM is allocated.
pub fn presets_json() -> Value {
    ba_fluid_gpu::list_presets_json()
}

/// One Cycles material preset (Beer-Lambert liquid or blackbody volume) by name.
///
/// Accepts the same aliases as `ba_fluid_gpu::materials::material_preset_by_name`
/// (`"Arterial Blood"`, `"arterial-blood"`, `"blood"`, `"fire"`, ...).
pub fn shader_preset_json(name: &str) -> Result<Value, CommandError> {
    let preset = ba_fluid_gpu::materials::material_preset_by_name(name).ok_or_else(|| {
        validation(
            format!("Unknown fluid material preset '{name}'"),
            "Use water, blood (arterial_blood), thick_blood, slime, goo (ooze), honey, oil, milk, mercury, custom, fire, smoke, explosion or steam.",
        )
    })?;
    serde_json::to_value(&preset).map_err(|error| {
        CommandError::new(
            ErrorCode::InternalError,
            format!("Cannot serialize fluid material preset '{name}': {error}"),
        )
    })
}

// ---------------------------------------------------------------------------
// Entry points
// ---------------------------------------------------------------------------

/// Every built-in preset, or the one material preset `name` selects.
///
/// `preset` is another spelling of `name`. Anything else in the request is refused, so a
/// misspelled key never answers with the whole catalogue.
pub fn handle_presets(_ctx: &mut NativeContext<'_>, params: &Value) -> Result<Value, CommandError> {
    const HINT: &str = "Pass {\"name\": \"arterial_blood\"}, or no name for every preset.";
    let empty = Map::new();
    let map = match params {
        Value::Null => &empty,
        Value::Object(map) => map,
        other => {
            return Err(validation(
                format!("'params' must be an object, got {other}"),
                HINT,
            ));
        }
    };
    let mut name: Option<&str> = None;
    for (key, value) in map {
        if !matches!(key.as_str(), "name" | "preset") {
            return Err(validation(format!("Unknown fluid.presets.{key}"), HINT));
        }
        let given = match value {
            Value::Null => continue,
            Value::String(given) => given.as_str(),
            other => {
                return Err(validation(
                    format!("'{key}' must be a string, got {other}"),
                    HINT,
                ));
            }
        };
        if name.is_some_and(|earlier| earlier != given) {
            return Err(validation("Conflicting 'name' and 'preset'", HINT));
        }
        name = Some(given);
    }
    match name {
        None => Ok(presets_json()),
        Some(name) => shader_preset_json(name),
    }
}

pub fn handle_solve(ctx: &mut NativeContext<'_>, params: &Value) -> Result<Value, CommandError> {
    run_gpu_fluid_script(ctx, params, None)
}

pub fn handle_import_sequence(
    ctx: &mut NativeContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    run_gpu_fluid_script(ctx, params, Some("import_sequence"))
}

pub fn handle_load_sequence_frame(
    ctx: &mut NativeContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    run_gpu_fluid_script(ctx, params, Some("load_sequence_frame"))
}

/// Bake a GPU fluid for `request`; `gpu_fluid` is the request's `gpu_fluid` object.
///
/// A fluid samples its output with `gpu_fluid.stride`; the request's frame step does not
/// apply and the result reports a step of 1. The result is a `bake.physics` result: the raw
/// map summaries are under `gpu_fluid` only, where `fluid.solve` repeats them at the top.
pub(crate) fn bake(
    ctx: &mut NativeContext<'_>,
    request: &PhysicsRequest,
    gpu_fluid: &Value,
) -> Result<Value, CommandError> {
    let mut result = run_gpu_fluid_bake(
        ctx,
        &request.objects,
        request.frame_start,
        request.frame_end,
        gpu_fluid,
        request.overwrite,
    )?;
    if let Some(map) = result.as_object_mut() {
        for key in SOLVE_ONLY_KEYS {
            map.remove(key);
        }
    }
    Ok(result)
}

/// Top-level result keys of `fluid.solve` that the `bake.physics` result has no place for.
const SOLVE_ONLY_KEYS: [&str; 2] = ["textures", "bake_uv"];

/// Shared script boundary for introspection, solving and playback.
///
/// `forced` is the action of the two playback functions; a solve reads `action` from the
/// request, where the introspection actions are pure data.
fn run_gpu_fluid_script(
    ctx: &mut NativeContext<'_>,
    params: &Value,
    forced: Option<&str>,
) -> Result<Value, CommandError> {
    let empty = Value::Object(Map::new());
    let params = if params.is_null() { &empty } else { params };
    let Some(map) = params.as_object() else {
        return Err(validation(
            "'params' must be an object",
            "Pass {\"action\": \"presets\"}, {\"action\": \"shader_preset\", \"name\": \"arterial_blood\"} or {\"action\": \"bake\", \"frame_start\": 1, \"frame_end\": 24, \"gpu_fluid\": {...}}.",
        ));
    };
    let action = match (forced, get(map, "action")) {
        (Some(action), _) => action,
        (None, None) => "solve",
        (None, Some(Value::String(action))) => action.trim(),
        (None, Some(other)) => {
            return Err(validation(
                format!("'action' must be a string, got {other}"),
                "Use action \"presets\", \"shader_preset\" or \"bake\".",
            ));
        }
    };
    match action {
        "presets" | "list_presets" => Ok(presets_json()),
        "shader_preset" | "preset" | "material" => {
            let Some(Value::String(name)) = get(map, "name").or_else(|| get(map, "preset")) else {
                return Err(validation(
                    "'name' is required for action \"shader_preset\"",
                    "Pass {\"action\": \"shader_preset\", \"name\": \"arterial_blood\"}.",
                ));
            };
            shader_preset_json(name)
        }
        "load_sequence_frame" | "import_sequence" => {
            let blend_file = ctx.engine.file_path();
            let paths = Paths {
                blend_file: &blend_file,
                host: Some(&*ctx.host),
            };
            let dir = directory(&paths, map, "sequence_dir", false)
                .map_err(CommandError::from)?
                .ok_or_else(|| {
                    validation(
                        "Missing sequence_dir",
                        "Pass the directory containing sequence.json or rain.json.",
                    )
                })?;
            playback::load(ctx, map, &dir, action == "import_sequence")
        }
        "bake" | "solve" => {
            let objects = match get(map, "objects") {
                None => Vec::new(),
                Some(value) => object_names(value)?,
            };
            let frame_start = match get(map, "frame_start") {
                None => 1,
                Some(value) => integer(value, "frame_start")?,
            };
            let frame_end = match get(map, "frame_end") {
                Some(value) => integer(value, "frame_end")?,
                None => match get(map, "frames") {
                    Some(value) => {
                        let count = integer(value, "frames")?;
                        if count < 1 {
                            return Err(validation("'frames' must be >= 1", "Pass frames >= 1."));
                        }
                        frame_start.checked_add(count - 1).ok_or_else(|| {
                            validation(
                                "Fluid frame range overflow",
                                "Choose a smaller frame_start or frames count.",
                            )
                        })?
                    }
                    None => frame_start,
                },
            };
            let gpu_fluid = match get(map, "gpu_fluid") {
                Some(v) => v.clone(),
                None => {
                    // Accept flat ba.fluid.solve({ scene, preset, resolution, output_object, ... }) directly
                    let mut flat = map.clone();
                    for meta in [
                        "action",
                        "objects",
                        "frame_start",
                        "frame_end",
                        "frames",
                        "overwrite",
                    ] {
                        flat.remove(meta);
                    }
                    Value::Object(flat)
                }
            };
            let overwrite = overwrite_flag(map, &gpu_fluid)?;
            run_gpu_fluid_bake(ctx, &objects, frame_start, frame_end, &gpu_fluid, overwrite)
        }
        other => Err(validation(
            format!("Unknown fluid action '{other}'"),
            "Use action \"presets\", \"shader_preset\" or \"bake\".",
        )),
    }
}

// ---------------------------------------------------------------------------
// Paths
// ---------------------------------------------------------------------------

/// Where a request's directories resolve: `~` and Blender's `//` are expanded against the
/// open document, then the host decides where the path may be read or written.
#[derive(Clone, Copy)]
struct Paths<'a> {
    blend_file: &'a str,
    host: Option<&'a dyn Host>,
}

/// Why a directory did not resolve.
enum PathError {
    /// The request spelled it in a way that cannot be expanded.
    Request(CommandError),
    /// The host refused it. The error keeps the host's code, hint and details.
    Host(CommandError),
}

impl From<PathError> for CommandError {
    fn from(error: PathError) -> Self {
        match error {
            PathError::Request(error) | PathError::Host(error) => error,
        }
    }
}

impl Paths<'_> {
    /// The directory `raw` names under `key`, for writing (`write`) or reading.
    fn resolve(&self, key: &str, raw: &str, write: bool) -> Result<PathBuf, PathError> {
        let expanded = expand_path(raw, self.blend_file).map_err(PathError::Request)?;
        let Some(host) = self.host else {
            return Ok(PathBuf::from(expanded));
        };
        host.resolve(Path::new(&expanded), write)
            .map_err(|mut error| {
                error.message = format!("{key} '{raw}': {}", error.message);
                PathError::Host(error)
            })
    }
}

/// A directory of a plan: a host's refusal ends the plan as the host's own error, and a
/// badly spelled request joins the plan's other errors.
fn settle<T>(
    result: Result<T, PathError>,
    errors: &mut Vec<String>,
) -> Result<Option<T>, CommandError> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(PathError::Host(error)) => Err(error),
        Err(PathError::Request(error)) => Ok(collect(Err(error), errors)),
    }
}

/// Expand a leading `~` and Blender's `//` (the open document's directory).
fn expand_path(raw: &str, blend_file: &str) -> Result<String, CommandError> {
    let mut path = raw.to_string();
    if (path == "~" || path.starts_with("~/") || (cfg!(windows) && path.starts_with("~\\")))
        && let Some(text) = ba_core::engine_abi::platform::expand_home(&path).to_str()
    {
        path = text.to_string();
    }
    if let Some(rest) = path.strip_prefix("//") {
        if blend_file.is_empty() {
            return Err(CommandError::new(
                ErrorCode::InvalidState,
                format!(
                    "Cannot resolve Blender-relative path '{raw}': no .blend file is open or saved yet"
                ),
            ));
        }
        let parent = Path::new(blend_file)
            .parent()
            .unwrap_or_else(|| Path::new(""));
        path = normalize_path(&parent.join(rest))
            .to_string_lossy()
            .into_owned();
    }
    Ok(path)
}

/// Resolve `.` and `..` lexically, as Blender does for a `//` path: no filesystem access, so a
/// symlink is never followed. `..` at a root (or after another `..`) stays put.
fn normalize_path(path: &Path) -> PathBuf {
    use std::path::Component;
    let mut out = PathBuf::new();
    for part in path.components() {
        match part {
            Component::CurDir => {}
            Component::ParentDir => {
                let last = out.components().next_back();
                match last {
                    Some(Component::Normal(_)) => {
                        out.pop();
                    }
                    Some(Component::RootDir) | Some(Component::Prefix(_)) => {}
                    _ => out.push(".."),
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
enum Playback {
    Keyed,
    Last,
    None,
}

// Raw data maps bypass scene display transforms. A single frame uses depth.png
// etc.; a range uses 000001.depth.png etc. PNG decodes as (code-bias)*scale.
// EXR is always signed float32 SI. The JSON sidecar is written last.
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
enum DataFormat {
    #[default]
    Png,
    Exr,
}

struct DataMaps {
    out_dir: PathBuf,
    format: DataFormat,
}

struct BakeUv {
    resolution: u32,
    out_dir: PathBuf,
    format: DataFormat,
    collider: Option<String>,
    object: Option<String>,
    receiver: Option<String>,
    /// Optional loop UVs for headless callers, in collider triangle order.
    corner_uvs: Option<Vec<[[f32; 2]; 3]>>,
}

// Recover independent output settings as well as the simulation leaves.
fn map_settings(value: &Value, path: &str, uv: bool, errors: &mut Vec<String>) -> Option<DataMaps> {
    let Some(fields) = value.as_object() else {
        errors.push(format!("{path} must be an object"));
        return None;
    };
    for key in fields.keys() {
        if !matches!(key.as_str(), "out_dir" | "format")
            && !(uv
                && matches!(
                    key.as_str(),
                    "collider" | "object" | "receiver" | "resolution" | "corner_uvs"
                ))
        {
            errors.push(format!("{path}.{key}: unknown field"));
        }
    }
    let format = match fields.get("format") {
        None => DataFormat::Png,
        Some(v) => DataFormat::deserialize(v).unwrap_or_else(|_| {
            errors.push(format!("{path}.format must be png or exr"));
            DataFormat::Png
        }),
    };
    let out_dir = fields
        .get("out_dir")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .trim();
    if out_dir.is_empty() {
        errors.push(format!("{path}.out_dir must be a nonempty path"));
    }
    Some(DataMaps {
        out_dir: out_dir.into(),
        format,
    })
}

fn wetting_settings(map: &Map<String, Value>, errors: &mut Vec<String>) -> Option<BakeUv> {
    let raw = get(map, "wetting")?;
    if let Some(obj) = raw.as_object() {
        for key in obj.keys().filter(|k| *k != "bake_uv") {
            errors.push(format!("wetting.{key}: unknown field"));
        }
    }
    let Some(value) = raw.get("bake_uv") else {
        errors.push("wetting.bake_uv is required".into());
        return None;
    };
    let maps = map_settings(value, "wetting.bake_uv", true, errors)?;
    let obj = value.as_object()?;
    let resolution = setting(obj, "resolution", errors).unwrap_or(0);
    let collider = setting(obj, "collider", errors);
    let object: Option<String> = setting(obj, "object", errors);
    let receiver: Option<String> = setting(obj, "receiver", errors);
    if let (Some(o), Some(r)) = (&object, &receiver)
        && o != r
    {
        errors.push("wetting.bake_uv.receiver conflicts with object".into());
    }
    let corner_uvs = setting(obj, "corner_uvs", errors);
    Some(BakeUv {
        resolution,
        collider,
        object,
        receiver,
        corner_uvs,
        out_dir: maps.out_dir,
        format: maps.format,
    })
}

fn setting<T: DeserializeOwned>(
    map: &Map<String, Value>,
    key: &str,
    errors: &mut Vec<String>,
) -> Option<T> {
    collect(option(map, key), errors).flatten()
}

/// Candidate UV-mapped mesh in the scene.
struct SceneUvCandidate {
    name: String,
    overlaps_domain: bool,
}

fn format_uv_candidates(candidates: &[SceneUvCandidate]) -> String {
    if candidates.is_empty() {
        " No UV-mapped mesh objects were found in the scene.".into()
    } else {
        let names: Vec<_> = candidates
            .iter()
            .map(|c| {
                if c.overlaps_domain {
                    format!("'{}'", c.name)
                } else {
                    format!("'{}' (outside domain)", c.name)
                }
            })
            .collect();
        format!(" Candidate UV-mapped scene meshes: {}.", names.join(", "))
    }
}

/// A world-space point of a row-major matrix transform.
fn world_point(world: &M4, [x, y, z]: [f32; 3]) -> glam::Vec3 {
    let p = [f64::from(x), f64::from(y), f64::from(z)];
    let row = |r: usize| {
        (world[r][0] * p[0] + world[r][1] * p[1] + world[r][2] * p[2] + world[r][3]) as f32
    };
    glam::Vec3::new(row(0), row(1), row(2))
}

/// Whether a world matrix mirrors, so triangle winding has to flip with it.
fn mirrors(world: &M4) -> bool {
    let m = world;
    let determinant = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    determinant < 0.0
}

/// The bridge marks collapsed entities invisible and substitutes an identity basis.
fn collapsed(engine: &NativeEngine, object: ba_core::dom::Handle) -> bool {
    if let Ok(name) = scene::name(engine, object)
        && let Ok(mesh) = engine.evaluated_mesh_named(&name)
    {
        return mesh.visibility == 0 && mesh.flags & ba_scene_graph::Entity::AUTHORED_HIDDEN == 0;
    }
    scene::world_matrix(engine, object).map_or(true, |m| {
        let det = super::xform::to_glam(m).determinant();
        !det.is_finite() || det == 0.
    })
}

/// Triangles of an authored mesh as face-corner indices, in face order.
fn corner_triangles(mesh: &ba_blend::mesh::Mesh) -> Result<Vec<[usize; 3]>, String> {
    let mut out = Vec::new();
    let mut local = Vec::new();
    for face in 0..mesh.face_count() {
        let start = usize::try_from(mesh.face_offsets[face]).map_err(|e| e.to_string())?;
        let end = usize::try_from(mesh.face_offsets[face + 1]).map_err(|e| e.to_string())?;
        let corners = mesh
            .corner_verts
            .get(start..end)
            .ok_or("mesh face is outside its corner table")?;
        if corners.len() < 3 {
            continue;
        }
        let point = |corner: usize| {
            usize::try_from(corners[corner])
                .ok()
                .and_then(|vertex| mesh.positions.get(vertex))
                .copied()
                .unwrap_or([f32::NAN; 3])
        };
        ba_blend::triangulate::triangles(corners.len(), point, &mut local)
            .map_err(|e| e.to_string())?;
        out.extend(local.iter().map(|tri| tri.map(|corner| start + corner)));
    }
    Ok(out)
}

fn scene_uv_candidates(
    engine: &NativeEngine,
    domain: &DomainConfig,
    output_object: &str,
) -> Vec<SceneUvCandidate> {
    let Ok(objects) = scene::scene_objects(engine) else {
        return Vec::new();
    };
    let lo = glam::Vec3::from(domain.domain_min);
    let hi = glam::Vec3::from(domain.domain_max);
    let out_prefix = format!("{output_object}.");
    let mut out = Vec::new();
    for (name, handle) in objects {
        if scene::object_type(engine, handle).is_ok_and(|kind| kind != "MESH") {
            continue;
        }
        if name == output_object || name.starts_with(&out_prefix) || collapsed(engine, handle) {
            continue;
        }
        let Ok(mesh) = engine.mesh_read(handle) else {
            continue;
        };
        if mesh.uvs.is_empty() {
            continue;
        }
        if corner_triangles(&mesh).is_ok_and(|tris| tris.is_empty()) {
            continue;
        }
        let overlaps_domain = (|| -> Option<bool> {
            let world = scene::world_matrix(engine, handle).ok()?;
            if mesh.positions.len() < 3 {
                return Some(false);
            }
            let mut bmin = glam::Vec3::splat(f32::INFINITY);
            let mut bmax = glam::Vec3::splat(f32::NEG_INFINITY);
            for &co in &mesh.positions {
                let p = world_point(&world, co);
                bmin = bmin.min(p);
                bmax = bmax.max(p);
            }
            Some(bmax.cmpge(lo).all() && bmin.cmple(hi).all())
        })()
        .unwrap_or(false);
        out.push(SceneUvCandidate {
            name,
            overlaps_domain,
        });
    }
    out
}

type CornerUvs = Vec<[[f32; 2]; 3]>;

/// The authored mesh of a scene object in world space, with the active UV map's
/// coordinates per triangle corner.
fn extract_scene_uv_mesh(
    engine: &NativeEngine,
    name: &str,
) -> Result<(ba_fluid_gpu::collider::TriangleMeshData, CornerUvs), String> {
    let handle = engine
        .find(Kind::Object, name)
        .map_err(|_| format!("scene object '{name}' not found"))?;
    let kind = scene::object_type(engine, handle).map_err(|e| e.message)?;
    if kind != "MESH" {
        return Err(format!("scene object '{name}' is {kind}, expected MESH"));
    }
    if collapsed(engine, handle) {
        return Err(format!(
            "scene object '{name}' or one of its parents has a zero scale, so it has no surface to wet"
        ));
    }
    let mesh = engine.mesh_read(handle).map_err(|e| e.to_string())?;
    if mesh.uvs.is_empty() {
        return Err(format!(
            "scene object '{name}' has no active UV layer; unwrap UVs or pass corner_uvs"
        ));
    }
    let world = scene::world_matrix(engine, handle).map_err(|e| e.message)?;
    let vertices: Vec<[f32; 3]> = mesh
        .positions
        .iter()
        .map(|&co| world_point(&world, co).to_array())
        .collect();
    let tris = corner_triangles(&mesh)?;
    if tris.is_empty() {
        return Err(format!("scene object '{name}' has no triangles"));
    }
    let flip = mirrors(&world);
    let mut triangles = Vec::with_capacity(tris.len());
    let mut corners = Vec::with_capacity(tris.len());
    for tri in tris {
        let mut verts = tri.map(|corner| mesh.corner_verts[corner] as u32);
        let mut face = [[0.; 2]; 3];
        for (dest, corner) in face.iter_mut().zip(tri) {
            *dest = *mesh.uvs.get(corner).ok_or("UV layer is missing a corner")?;
        }
        if flip {
            verts.swap(1, 2);
            face.swap(1, 2);
        }
        triangles.push(verts);
        corners.push(face);
    }
    Ok((
        ba_fluid_gpu::collider::TriangleMeshData {
            vertices,
            triangles,
        },
        corners,
    ))
}
impl BakeUv {
    fn target_name(&self) -> Option<&str> {
        self.object
            .as_deref()
            .or(self.receiver.as_deref())
            .or(self.collider.as_deref())
    }

    /// Resolve or auto-bind a sticky UV-mapped scene mesh when no matching
    /// `TriangleMesh` collider was supplied explicitly.
    #[allow(clippy::too_many_arguments)]
    fn resolve_scene_receiver(
        &mut self,
        engine: &NativeEngine,
        domain: &DomainConfig,
        output_object: &str,
        scene: Option<Scene>,
        explicit_colliders: bool,
        explicit_thin_film: bool,
        liquid: &[LiquidEmitter],
        colliders: &mut Vec<Collider>,
        thin_film: &mut Option<ba_fluid_gpu::thin_film::ThinFilmConfig>,
    ) -> Result<(), CommandError> {
        use ba_fluid_gpu::collider::ColliderShape;
        use ba_fluid_gpu::emitter::LiquidEmitterShape;
        if self.corner_uvs.is_some() {
            return Ok(());
        }
        let target = self.target_name().map(str::to_owned);
        let match_id = self.collider.as_deref().or(target.as_deref());
        // First check enabled TriangleMesh colliders without bypassing ambiguity
        // or letting an unrelated non-sticky obstacle mask a sticky receiver.
        match match_id {
            Some(id) => {
                if let Some(existing) = colliders.iter().find(|c| {
                    c.enabled && matches!(c.shape, ColliderShape::TriangleMesh(_)) && c.id == id
                }) {
                    if !existing.sticky {
                        return Err(validation(
                            format!("wetting.bake_uv: collider '{id}' is not sticky"),
                            "Set sticky: true on the receiver mesh collider.",
                        ));
                    }
                    if self.collider.is_none() {
                        self.collider = Some(existing.id.clone());
                    }
                    return Ok(());
                }
            }
            None => {
                let mut sticky_meshes = colliders.iter().filter(|c| {
                    c.enabled && c.sticky && matches!(c.shape, ColliderShape::TriangleMesh(_))
                });
                if let Some(_first) = sticky_meshes.next() {
                    if sticky_meshes.next().is_some() {
                        return Err(validation(
                            "wetting.bake_uv: ambiguous receiver; multiple sticky mesh colliders exist. Pass wetting.bake_uv.collider or wetting.bake_uv.object to select one.",
                            "Pass wetting.bake_uv.collider or wetting.bake_uv.object naming one sticky mesh collider.",
                        ));
                    }
                    return Ok(());
                }
                if explicit_colliders
                    && let Some(non_sticky) = colliders
                        .iter()
                        .find(|c| c.enabled && matches!(c.shape, ColliderShape::TriangleMesh(_)))
                {
                    return Err(validation(
                        format!(
                            "wetting.bake_uv: collider '{}' is not sticky",
                            non_sticky.id
                        ),
                        "Set sticky: true on the receiver mesh collider.",
                    ));
                }
            }
        }
        // No matching TriangleMesh collider exists yet. Inspect the scene.
        let candidates = scene_uv_candidates(engine, domain, output_object);
        let chosen = match target {
            Some(name) => Some(name),
            None => {
                let in_domain: Vec<_> = candidates
                    .iter()
                    .filter(|c| c.overlaps_domain)
                    .map(|c| c.name.clone())
                    .collect();
                match in_domain.len() {
                    1 => Some(in_domain[0].clone()),
                    0 => {
                        return Err(validation(
                            format!(
                                "wetting.bake_uv: missing receiver; pass wetting.bake_uv.object (or wetting.bake_uv.receiver) naming a UV-mapped scene mesh, or add a sticky mesh collider.{}",
                                format_uv_candidates(&candidates)
                            ),
                            "Name a UV-mapped scene mesh via wetting.bake_uv.object (e.g. object: \"Wall\") or add a sticky TriangleMesh collider.",
                        ));
                    }
                    _ => {
                        return Err(validation(
                            format!(
                                "wetting.bake_uv: ambiguous receiver; multiple UV-mapped scene meshes overlap the domain: {}. Pass wetting.bake_uv.object (or wetting.bake_uv.receiver) to select one.",
                                in_domain
                                    .iter()
                                    .map(|n| format!("'{n}'"))
                                    .collect::<Vec<_>>()
                                    .join(", ")
                            ),
                            "Pass wetting.bake_uv.object naming the receiver mesh.",
                        ));
                    }
                }
            }
        };
        let Some(name) = chosen else {
            return Ok(());
        };
        let (mut mesh, mut corners) = extract_scene_uv_mesh(engine, &name).map_err(|why| {
            validation(
                format!(
                    "wetting.bake_uv: {why}.{}",
                    format_uv_candidates(&candidates)
                ),
                "Pass wetting.bake_uv.object (or wetting.bake_uv.receiver) naming a UV-mapped scene mesh, or supply a sticky TriangleMesh collider with corner_uvs.",
            )
        })?;
        // For built-in wall-splat scenarios with no user-supplied colliders,
        // replace the synthetic placeholder Box wall ONLY when the scene mesh
        // actually intercepts the scenario's wall impact corridor.
        if !explicit_colliders
            && matches!(
                scene,
                Some(
                    Scene::Scenario(bench_scene::ScenarioPreset::WallSplatRivulets)
                        | Scene::BloodWallSplat
                        | Scene::AdhesionProbe
                )
            )
        {
            let mut bmin = glam::Vec3::splat(f32::INFINITY);
            let mut bmax = glam::Vec3::splat(f32::NEG_INFINITY);
            for &v in &mesh.vertices {
                let p = glam::Vec3::from(v);
                bmin = bmin.min(p);
                bmax = bmax.max(p);
            }
            let emitter_pos = liquid
                .first()
                .map(|e| match &e.shape {
                    LiquidEmitterShape::Sphere { center, .. }
                    | LiquidEmitterShape::Cylinder { center, .. }
                    | LiquidEmitterShape::CrownRing { center, .. } => glam::Vec3::from(*center),
                    LiquidEmitterShape::Box { min, max } => {
                        0.5 * (glam::Vec3::from(*min) + glam::Vec3::from(*max))
                    }
                    LiquidEmitterShape::Jet { origin, .. } => glam::Vec3::from(*origin),
                    LiquidEmitterShape::WallSplat { .. }
                    | LiquidEmitterShape::MeshSurface { .. } => glam::Vec3::new(0.10, 0.0, 1.38),
                })
                .unwrap_or(glam::Vec3::new(0.10, 0.0, 1.38));
            let box_bounds = colliders.iter().find_map(|c| match c.shape {
                ColliderShape::Box {
                    center,
                    half_extents,
                } => Some((
                    glam::Vec3::from(center) - glam::Vec3::from(half_extents),
                    glam::Vec3::from(center) + glam::Vec3::from(half_extents),
                )),
                _ => None,
            });
            let intercepts_wall = box_bounds.is_some_and(|(wmin, wmax)| {
                let wall_mid_z = wmin.z + 0.25 * (wmax.z - wmin.z);
                bmax.x > emitter_pos.x
                    && bmin.x <= domain.domain_max[0]
                    && bmax.y >= wmin.y
                    && bmin.y <= wmax.y
                    && bmax.z > wall_mid_z
                    && bmin.z <= wmax.z
            });
            if intercepts_wall {
                colliders.retain(|c| !matches!(c.shape, ColliderShape::Box { .. }));
                // If the user placed a single-sided planar sheet facing away from
                // the incoming slug (e.g. plane rotated +pi/2 instead of -pi/2),
                // flip triangle winding and corner UVs together so collision and
                // wetting face the impact while preserving the exact UV mapping.
                let mut ref_n: Option<(glam::Vec3, f32)> = None;
                let mut planar = !mesh.triangles.is_empty();
                let mut centroid = glam::Vec3::ZERO;
                let mut valid_tris = 0u32;
                for &[a, b, c] in &mesh.triangles {
                    let (Some(&pa), Some(&pb), Some(&pc)) = (
                        mesh.vertices.get(a as usize),
                        mesh.vertices.get(b as usize),
                        mesh.vertices.get(c as usize),
                    ) else {
                        planar = false;
                        break;
                    };
                    let va = glam::Vec3::from(pa);
                    let vb = glam::Vec3::from(pb);
                    let vc = glam::Vec3::from(pc);
                    let Some(n) = (vb - va).cross(vc - va).try_normalize() else {
                        continue;
                    };
                    let d = n.dot(va);
                    if let Some((rn, rd)) = ref_n {
                        if n.dot(rn) < 0.999 || (d - rd).abs() > 1e-3 {
                            planar = false;
                            break;
                        }
                    } else {
                        ref_n = Some((n, d));
                    }
                    centroid += (va + vb + vc) / 3.0;
                    valid_tris += 1;
                }
                if planar
                    && valid_tris > 0
                    && let Some((n, _)) = ref_n
                {
                    centroid /= valid_tris as f32;
                    if n.dot(emitter_pos - centroid) < 0.0 {
                        for (tri, face) in mesh.triangles.iter_mut().zip(&mut corners) {
                            tri.swap(1, 2);
                            face.swap(1, 2);
                        }
                    }
                }
                // Drop the preset's hardcoded x=0.55 thin_film sheet if the user's
                // receiver mesh is displaced or non-planar so it never floats mid-air.
                if !explicit_thin_film
                    && let Some(tf) = thin_film.as_ref()
                    && (!planar
                        || (bmin.x - tf.origin[0]).abs() > 0.02
                        || (bmax.x - tf.origin[0]).abs() > 0.02)
                {
                    *thin_film = None;
                }
            }
        }
        colliders.push(Collider {
            id: name.clone(),
            shape: ColliderShape::TriangleMesh(mesh),
            linear_velocity: [0.0; 3],
            angular_velocity: [0.0; 3],
            keyframes: Vec::new(),
            pivot: None,
            sticky: true,
            friction_override: None,
            adhesion_override: None,
            enabled: true,
        });
        self.collider = Some(name.clone());
        self.object = Some(name);
        self.corner_uvs = Some(corners);
        Ok(())
    }

    fn bind(
        &self,
        engine: &NativeEngine,
        session: &FluidSession,
    ) -> Result<(ba_fluid_gpu::wetting::UvBake, String), CommandError> {
        use ba_fluid_gpu::collider::ColliderShape;
        let fail = |message: String| {
            validation(
                format!("wetting.bake_uv: {message}"),
                "Pass wetting.bake_uv.object (or wetting.bake_uv.receiver) naming a UV-mapped scene mesh, or a sticky TriangleMesh collider with matching object/corner_uvs.",
            )
        };
        let filter_id = self.collider.as_deref().or_else(|| {
            if self.corner_uvs.is_none() {
                self.object.as_deref().or(self.receiver.as_deref())
            } else {
                None
            }
        });
        let mut selected = session.obstacles().iter().filter(|c| {
            c.sticky
                && c.enabled
                && matches!(c.shape, ColliderShape::TriangleMesh(_))
                && filter_id.is_none_or(|id| id == c.id)
        });
        let Some(c) = selected.next() else {
            return Err(fail(
                "missing receiver; pass wetting.bake_uv.object (or wetting.bake_uv.receiver) naming a UV-mapped scene mesh, or add a sticky TriangleMesh collider".into(),
            ));
        };
        if selected.next().is_some() {
            return Err(fail(
                "ambiguous receiver; pass wetting.bake_uv.collider or wetting.bake_uv.object to select one".into(),
            ));
        }
        let ColliderShape::TriangleMesh(mesh) = &c.shape else {
            unreachable!()
        };
        let read_uvs = || -> Result<Vec<[[f32; 2]; 3]>, String> {
            let name = self
                .object
                .as_deref()
                .or(self.receiver.as_deref())
                .unwrap_or(&c.id);
            let handle = engine
                .find(Kind::Object, name)
                .map_err(|_| format!("missing object '{name}'"))?;
            let data = engine.mesh_read(handle).map_err(|e| e.to_string())?;
            if data.uvs.is_empty() {
                return Err(format!(
                    "scene object '{name}' has no active UV layer; unwrap UVs or pass corner_uvs"
                ));
            }
            let tris = corner_triangles(&data)?;
            if !tris
                .iter()
                .flatten()
                .map(|&corner| data.corner_verts[corner] as u32)
                .eq(mesh.triangles.iter().flatten().copied())
            {
                return Err("object and collider triangle indices differ".into());
            }
            let mut corners = Vec::with_capacity(mesh.triangles.len());
            for tri in tris {
                let mut face = [[0.; 2]; 3];
                for (dest, corner) in face.iter_mut().zip(tri) {
                    *dest = *data.uvs.get(corner).ok_or("UV layer is missing a corner")?;
                }
                corners.push(face);
            }
            Ok(corners)
        };
        let owned;
        let corners = match &self.corner_uvs {
            Some(uv) => uv,
            None => {
                owned = read_uvs().map_err(fail)?;
                &owned
            }
        };
        let bake = ba_fluid_gpu::wetting::UvBake::new(session, &c.id, corners, self.resolution)
            .map_err(fluid_error)?;
        Ok((bake, c.id.clone()))
    }
}

impl DataFormat {
    fn ext(self) -> &'static str {
        match self {
            Self::Png => "png",
            Self::Exr => "exr",
        }
    }
}

fn map_path(dir: &Path, frame: Option<u32>, name: &str) -> PathBuf {
    dir.join(match frame {
        Some(f) => format!("{f:06}.{name}"),
        None => name.to_owned(),
    })
}

fn check_map(path: &Path, overwrite: bool) -> std::io::Result<bool> {
    match path.symlink_metadata() {
        Ok(meta) if overwrite && meta.is_file() => Ok(true),
        Ok(_) => Err(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            format!("cannot replace map {}", path.display()),
        )),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e),
    }
}

/// The directories `create_dir_all(dir)` would make, outermost first.
fn missing_dirs(dir: Option<&Path>) -> Vec<PathBuf> {
    let mut missing = Vec::new();
    let mut at = dir;
    while let Some(d) = at {
        if d.as_os_str().is_empty() || std::fs::symlink_metadata(d).is_ok() {
            break;
        }
        missing.push(d.to_path_buf());
        at = d.parent();
    }
    missing.reverse();
    missing
}

/// Directories one publication created. Unless it commits, the empty ones are removed
/// again; only mkdir calls this batch won are recorded.
#[derive(Default)]
struct CreatedDirs(Vec<PathBuf>);

impl CreatedDirs {
    fn create(&mut self, dir: &Path) -> std::io::Result<()> {
        for path in missing_dirs(Some(dir)) {
            match std::fs::create_dir(&path) {
                Ok(()) => self.0.push(path),
                Err(e)
                    if e.kind() == std::io::ErrorKind::AlreadyExists
                        && path.symlink_metadata()?.is_dir() => {}
                Err(e) => return Err(e),
            }
        }
        if !dir.as_os_str().is_empty() && !dir.is_dir() {
            return Err(std::io::Error::other(format!(
                "{} is not a directory",
                dir.display()
            )));
        }
        Ok(())
    }

    fn commit(mut self) {
        self.0.clear();
    }
}

impl Drop for CreatedDirs {
    fn drop(&mut self) {
        for path in self.0.iter().rev() {
            let _ = std::fs::remove_dir(path);
        }
    }
}

// All frames and both outputs share one rollback guard. Closed TempPaths
// avoid keeping several file descriptors per frame on long takes.
#[derive(Default)]
struct MapBatch {
    dirs: CreatedDirs,
    staged: Vec<(tempfile::TempPath, PathBuf)>,
    installed: Vec<Installed>,
    textures_files: Vec<String>,
    bake_uv_files: Vec<String>,
}
struct Installed {
    path: PathBuf,
    backup: Option<tempfile::TempPath>,
    identity: (u64, u64, u64),
}

impl MapBatch {
    fn preflight(
        sequence: &Sequence,
        water: Option<&DataMaps>,
        skin: Option<&BakeUv>,
        overwrite: bool,
    ) -> Result<(), CommandError> {
        if water.is_none() && skin.is_none() {
            return Ok(());
        }
        sequence.steps().map_err(fluid_error)?;
        let targets = [
            water.map(|m| {
                (
                    &m.out_dir,
                    m.format,
                    &["depth", "wetness", "flow", "flow_accum", "maps"][..],
                )
            }),
            skin.map(|m| (&m.out_dir, m.format, &["wetting", "wetting"][..])),
        ];
        for (dir, format, names) in targets.into_iter().flatten() {
            if !dir.exists() {
                continue;
            }
            if !dir.is_dir() {
                return Err(validation(
                    format!("{} is not a directory", dir.display()),
                    "Choose a texture directory.",
                ));
            }
            for f in
                (sequence.frame_start..=sequence.frame_end).step_by(sequence.output.stride as usize)
            {
                let frame = (sequence.frame_start != sequence.frame_end).then_some(f);
                for (i, name) in names.iter().enumerate() {
                    let suffix = if i + 1 == names.len() { ".json" } else { "" };
                    let path = map_path(dir, frame, &format!("{name}.{}{suffix}", format.ext()));
                    check_map(&path, overwrite).map_err(|e| {
                        validation(
                            e.to_string(),
                            "Choose an unused output directory or allow overwrite.",
                        )
                    })?;
                }
            }
        }
        Ok(())
    }

    fn writer<'a>(
        &'a mut self,
        dir: &'a Path,
        format: DataFormat,
        frame: Option<u32>,
        group: MapGroup,
    ) -> MapWriter<'a> {
        MapWriter {
            dir,
            format,
            frame,
            group,
            batch: self,
        }
    }

    fn restore(
        mut saved: tempfile::TempPath,
        path: &Path,
        replace_installed: bool,
    ) -> std::io::Result<()> {
        // The backup is now the sole copy. Disarm cleanup *before* the
        // rename, including when the OS refuses to change file attributes.
        saved.disable_cleanup(true);
        let result = if replace_installed {
            saved.persist(path)
        } else {
            saved.persist_noclobber(path)
        };
        result.map_err(|e| {
            std::io::Error::new(
                e.error.kind(),
                format!(
                    "Could not restore {}: {}; previous map retained at {}",
                    path.display(),
                    e.error,
                    e.path.display()
                ),
            )
        })
    }

    fn stage_cache(&mut self, source: &Path, dest: &Path) -> std::io::Result<()> {
        for entry in std::fs::read_dir(source)? {
            let entry = entry?;
            let path = entry.path();
            let file_type = entry.file_type()?;
            let target = dest.join(entry.file_name());
            if file_type.is_dir() {
                self.stage_cache(&path, &target)?;
            } else if file_type.is_file() {
                self.staged.push((tempfile::TempPath::try_from_path(path)?, target));
            } else {
                return Err(std::io::Error::other("expected a regular cache file"));
            }
        }
        Ok(())
    }

    fn install(&mut self, overwrite: bool) -> std::io::Result<()> {
        // Frames in name order, whatever order the directory listed them in; the manifest last.
        self.staged.sort_by(|(_, a), (_, b)| a.cmp(b));
        self.staged
            .sort_by_key(|(_, path)| path.ends_with(MANIFEST) || path.ends_with(RAIN_MANIFEST));
        for (file, path) in self.staged.drain(..) {
            self.dirs.create(path.parent().unwrap())?;
            let identity = file_identity(&file)
                .ok_or_else(|| std::io::Error::other("cannot identify staged cache file"))?;
            let backup = if check_map(&path, overwrite)? {
                let saved =
                    tempfile::NamedTempFile::new_in(path.parent().unwrap())?.into_temp_path();
                std::fs::rename(&path, &saved)?;
                Some(saved)
            } else {
                None
            };
            // Recheck at publication: a concurrent creator wins even
            // after a successful preflight and must not be unlinked.
            if let Err(e) = file.persist_noclobber(&path) {
                if let Some(saved) = backup {
                    Self::restore(saved, &path, false)?;
                }
                return Err(e.error);
            }
            self.installed.push(Installed {
                path,
                backup,
                identity,
            });
        }
        Ok(())
    }

    /// Keep cache files and scene publication in the same rollback scope: every destination
    /// is announced to the host before it is replaced, and a failed `apply` puts the files back.
    /// The host hears the end of the attempt for every file it was told about, after a
    /// failed attempt has been undone.
    fn publish<T>(
        mut self,
        ctx: &mut NativeContext<'_>,
        overwrite: bool,
        apply: impl FnOnce(&mut NativeContext<'_>) -> Result<T, CommandError>,
    ) -> Result<T, CommandError> {
        let mut targets: Vec<PathBuf> = self.staged.iter().map(|(_, path)| path.clone()).collect();
        targets.sort();
        targets.sort_by_key(|path| path.ends_with(MANIFEST) || path.ends_with(RAIN_MANIFEST));
        for path in &targets {
            if file_identity(path).is_some_and(|(_, _, n)| n > 1) {
                return Err(validation(
                    "Cache destination has multiple hard links",
                    "Use a private cache file.",
                ));
            }
            check_map(path, overwrite).map_err(|e| fluid_error(e.into()))?;
        }
        let mut announced = Vec::with_capacity(targets.len());
        let mut refused = Ok(());
        for path in &targets {
            if let Err(error) = ctx.host.before_write(path) {
                refused = Err(error);
                break;
            }
            announced.push(path);
        }
        let result = refused
            .and_then(|()| self.install(overwrite).map_err(|e| fluid_error(e.into())))
            .and_then(|()| apply(ctx));
        match &result {
            Ok(_) => self.commit(),
            Err(_) => drop(self),
        }
        for path in announced {
            ctx.host.after_write(path);
        }
        result
    }

    fn commit(mut self) {
        self.installed.clear();
        std::mem::take(&mut self.dirs).commit();
    }
}
impl Drop for MapBatch {
    fn drop(&mut self) {
        for Installed {
            path,
            backup,
            identity,
        } in self.installed.drain(..).rev()
        {
            // A competing publisher may already have replaced this name.
            // Never roll their file back along with our own.
            let ours = file_identity(&path) == Some(identity);
            if let Some(saved) = backup {
                if let Err(error) = Self::restore(saved, &path, ours) {
                    eprintln!("Cache rollback: {error}");
                }
            } else if ours {
                let _ = std::fs::remove_file(path);
            }
        }
    }
}

#[derive(Clone, Copy)]
enum MapGroup {
    Textures,
    BakeUv,
}

struct MapWriter<'a> {
    dir: &'a Path,
    format: DataFormat,
    frame: Option<u32>,
    group: MapGroup,
    batch: &'a mut MapBatch,
}
impl MapWriter<'_> {
    fn stage(
        &mut self,
        name: &str,
        write: impl FnOnce(&mut std::fs::File) -> std::io::Result<()>,
    ) -> std::io::Result<()> {
        let path = map_path(self.dir, self.frame, name);
        let rel = match self.frame {
            Some(f) => format!("{f:06}.{name}"),
            None => name.to_owned(),
        };
        let mut file = tempfile::NamedTempFile::new_in(staging_parent(self.dir)?)?;
        write(file.as_file_mut())?;
        self.batch.staged.push((file.into_temp_path(), path));
        match self.group {
            MapGroup::Textures => self.batch.textures_files.push(rel),
            MapGroup::BakeUv => self.batch.bake_uv_files.push(rel),
        }
        Ok(())
    }

    fn map<const CHANNELS: usize>(
        &mut self,
        name: &str,
        size: [u32; 2],
        pixels: &[[f32; 3]],
        signed: bool,
    ) -> std::io::Result<Value> {
        use std::io::{BufWriter, Write};
        let [w, h] = size;
        if u64::from(w) * u64::from(h) != pixels.len() as u64
            || !pixels.iter().flatten().all(|v| v.is_finite())
        {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("{name} requires a finite sample per texel"),
            ));
        }
        let rgb = CHANNELS != 1;
        if self.format == DataFormat::Exr {
            use exr::prelude::{Encoding, Image, SpecificChannels, WritableImage};
            let data = SpecificChannels::rgb(|p: exr::math::Vec2<usize>| {
                let [r, g, b] = pixels[p.1 * w as usize + p.0];
                (r, g, b)
            });
            let image = Image::from_encoded_channels(
                (w as usize, h as usize),
                Encoding::UNCOMPRESSED,
                data,
            );
            self.stage(&format!("{name}.exr"), |file| {
                let mut out = BufWriter::new(file);
                image
                    .write()
                    .to_buffered(&mut out)
                    .map_err(std::io::Error::other)?;
                out.flush()
            })?;
            return Ok(json!({"type":"float32","scale":[1,1,1],"bias":0}));
        }
        let bias = if signed { 32768. } else { 0. };
        let mut peak = [0f32; 3];
        for p in pixels {
            for i in 0..CHANNELS {
                peak[i] = peak[i].max(p[i].abs());
            }
        }
        // A mask is always UNORM, even when no pixel is fully wet.
        if matches!(name, "wetness" | "wetting") {
            peak[0] = 1.;
        }
        if signed {
            peak[0] = peak[0].max(peak[1]);
            peak[1] = peak[0];
        }
        let scale = peak.map(|p| if p > 0. { p / (65535. - bias) } else { 1. });
        if !scale.iter().all(|x| x.is_finite() && *x > 0.) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "unrepresentable PNG scale",
            ));
        }
        let mut codes = Vec::<u16>::with_capacity(pixels.len() * if rgb { 3 } else { 1 });
        for p in pixels {
            for i in 0..CHANNELS {
                codes.push((p[i] / scale[i] + bias + 0.5) as u16);
            }
            if CHANNELS == 2 {
                codes.push(0);
            }
        }
        self.stage(&format!("{name}.png"), |file| {
            use image::{
                ExtendedColorType as Color, ImageEncoder,
                codecs::png::{CompressionType, FilterType, PngEncoder},
            };
            let mut out = BufWriter::new(file);
            PngEncoder::new_with_quality(
                &mut out,
                CompressionType::Uncompressed,
                FilterType::NoFilter,
            )
            .write_image(
                bytemuck::cast_slice(&codes),
                w,
                h,
                if rgb { Color::Rgb16 } else { Color::L16 },
            )
            .map_err(std::io::Error::other)?;
            out.flush()
        })?;
        Ok(json!({"type":"uint16","scale":scale,"bias":bias}))
    }

    fn water(
        &mut self,
        cfg: &ba_fluid_gpu::shallow_water::ShallowWaterConfig,
        state: &[[f32; 4]],
        flow_accum: &[f32],
    ) -> std::io::Result<()> {
        let size = cfg.resolution;
        if state
            .iter()
            .any(|s| s[0] < 0. || !s.iter().all(|v| v.is_finite()))
            || flow_accum.len() != state.len()
            || flow_accum.iter().any(|&v| v < 0. || !v.is_finite())
        {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "invalid shallow-water data",
            ));
        }
        let mut pixels = Vec::with_capacity(state.len());
        pixels.extend(state.iter().map(|s| [s[0], 0., 0.]));
        let depth = self.map::<1>("depth", size, &pixels, false)?;
        for p in &mut pixels {
            p[0] = (p[0] * 3500.).clamp(0., 1.);
        }
        let wetness = self.map::<1>("wetness", size, &pixels, false)?;
        for (i, p) in pixels.iter_mut().enumerate() {
            let [u, v] = cfg.velocity(state, i);
            *p = [u, v, 0.];
        }
        let flow = self.map::<2>("flow", size, &pixels, true)?;
        for (p, &acc) in pixels.iter_mut().zip(flow_accum) {
            *p = [acc, 0., 0.];
        }
        let flow_accum_meta = self.map::<1>("flow_accum", size, &pixels, false)?;
        self.stage(&format!("maps.{}.json",self.format.ext()),|f|Ok(serde_json::to_writer(f,&json!({
            "resolution":size,"origin_xy":cfg.origin_xy,"size_xy":cfg.size_xy,"row_zero":"min_y",
            "color_space":"raw","decode":"(code - bias) * scale",
            "depth":depth,"wetness":wetness,"flow":flow,"flow_accum":flow_accum_meta,
            "channels":{
                "depth":"R m",
                "wetness":"R coverage",
                "flow":"RG xy m/s",
                "flow_accum":"R m^2"
            }
        }))?))
    }

    fn skin(&mut self, n: u32, pixels: &[[f32; 3]]) -> std::io::Result<()> {
        let wetting = self.map::<3>("wetting", [n, n], pixels, false)?;
        self.stage(&format!("wetting.{}.json",self.format.ext()),|f|Ok(serde_json::to_writer(f,&json!({
            "resolution":[n,n],"color_space":"raw","row_zero":"max_v","gutter_px":8,
            "channels":["wet_mask","thickness_m","runoff_m_s"],"wetting":wetting,"decode":"(code - bias) * scale"
        }))?))
    }
}

/// Where a raw map section's `out_dir` resolves for writing.
fn map_dir(paths: &Paths<'_>, key: &str, dir: &Path) -> Result<PathBuf, PathError> {
    let raw = dir.to_string_lossy();
    let raw = raw.trim();
    if raw.is_empty() {
        return Err(PathError::Request(validation(
            "Missing texture out_dir",
            "Choose a nonempty destination.",
        )));
    }
    paths.resolve(key, raw, true)
}

// Only used on an ill-typed section. Keep each good sibling for range
// validation, replacing invalid leaves in situ so array indices don't shift.
fn repair_record(value: &mut Value, example: &Value, path: &str, errors: &mut Vec<String>) {
    match (value, example) {
        (Value::Object(obj), Value::Object(schema)) => {
            obj.retain(|k, _| {
                if schema.contains_key(k) {
                    true
                } else {
                    errors.push(format!("{path}.{k}: unknown field"));
                    false
                }
            });
            for (key, fallback) in schema {
                let name = format!("{path}.{key}");
                if let Some(leaf) = obj.get_mut(key) {
                    repair_record(leaf, fallback, &name, errors);
                } else {
                    errors.push(format!("{name}: missing"));
                    obj.insert(key.clone(), fallback.clone());
                }
            }
        }
        (Value::Array(items), Value::Array(schema)) => {
            if items.len() != schema.len() {
                errors.push(format!("{path}: expected {} values", schema.len()));
                items.resize(schema.len(), Value::Null);
            }
            for (index, (v, default)) in items.iter_mut().zip(schema).enumerate() {
                repair_record(v, default, &format!("{path}[{index}]"), errors);
            }
        }
        (v, default) => {
            let valid = if default.is_u64() {
                v.as_u64()
                    .is_some_and(|n| path.ends_with(".seed") || u32::try_from(n).is_ok())
            } else if default.is_number() {
                v.as_f64().is_some_and(|n| (n as f32).is_finite())
            } else if default.is_string() {
                v.is_string()
            } else if default.is_boolean() {
                v.is_boolean()
            } else {
                false
            };
            if !valid {
                errors.push(format!("{path}: invalid value"));
                *v = default.clone();
            }
        }
    }
}

fn repair_capillary(fields: &mut Map<String, Value>, errors: &mut Vec<String>) {
    if let Some(v) = fields.get_mut("pool").filter(|v| !v.is_null()) {
        if let Some(obj) = v.as_object_mut()
            && obj.get("depth_m").is_some_and(Value::is_null)
        {
            obj.remove("depth_m");
        }
        let has_depth = v.as_object().is_some_and(|obj| obj.contains_key("depth_m"));
        let example = if has_depth {
            json!({"center":[0.,0.],"radii":[1.,1.],"depth_m":0.001})
        } else {
            json!({"center":[0.,0.],"radii":[1.,1.]})
        };
        repair_record(v, &example, "capillary.pool", errors);
    }
    if let Some(v) = fields.get_mut("grout").filter(|v| !v.is_null()) {
        if let Some(obj) = v.as_object_mut() {
            obj.entry("offset").or_insert(json!([0., 0.]));
        }
        let example = json!({"spacing":[1.,1.],"offset":[0.,0.],"width_m":0.005,"depth_m":0.001});
        repair_record(v, &example, "capillary.grout", errors);
    }
    if let Some(v) = fields.get_mut("rain").filter(|v| !v.is_null()) {
        if let Some(obj) = v.as_object_mut()
            && obj.get("total_depth_mm").is_some_and(Value::is_null)
        {
            obj.remove("total_depth_mm");
        }
        let has_total = v
            .as_object()
            .is_some_and(|obj| obj.contains_key("total_depth_mm"));
        if has_total {
            if let Some(obj) = v.as_object_mut() {
                for key in [
                    "rate_mm_hr",
                    "drop_radius_m",
                    "seed",
                    "start_frame",
                    "end_frame",
                ] {
                    if obj.get(key).is_some_and(Value::is_null) {
                        obj.remove(key);
                    }
                }
                let start = obj
                    .get("start_frame")
                    .and_then(Value::as_u64)
                    .unwrap_or(1)
                    .max(1);
                obj.entry("rate_mm_hr").or_insert(json!(0.));
                obj.entry("drop_radius_m").or_insert(json!(0.002));
                obj.entry("seed").or_insert(json!(0u64));
                obj.entry("start_frame").or_insert(json!(start));
                obj.entry("end_frame").or_insert(json!(start));
            }
            let example = json!({
                "start_frame":1,"end_frame":1,"rate_mm_hr":0.,"total_depth_mm":1.,
                "drop_radius_m":0.002,"seed":0
            });
            repair_record(v, &example, "capillary.rain", errors);
        } else {
            let example = json!({
                "start_frame":1,"end_frame":1,"rate_mm_hr":1.,"drop_radius_m":0.001,"seed":0
            });
            repair_record(v, &example, "capillary.rain", errors);
        }
    }
    if let Some(Value::Array(drops)) = fields.get_mut("drops") {
        let mut example =
            json!({"frame":1,"center":[0.,0.],"radius_m":0.001,"impulse_m_s":0.,"volume_ml":0.});
        for (index, drop) in drops.iter_mut().enumerate() {
            if let Some(obj) = drop.as_object_mut() {
                obj.entry("volume_ml").or_insert(json!(0.));
            }
            repair_record(drop, &example, &format!("capillary.drops[{index}]"), errors);
            example["frame"] = drop["frame"].clone();
        }
    }
}

fn collect<T>(result: Result<T, CommandError>, errors: &mut Vec<String>) -> Option<T> {
    result
        .map_err(|e| {
            if let Some(rows) = e
                .details
                .as_ref()
                .and_then(|v| v.get("errors"))
                .and_then(Value::as_array)
            {
                errors.extend(rows.iter().filter_map(Value::as_str).map(str::to_owned));
            } else {
                errors.push(e.message);
            }
        })
        .ok()
}

// Fast path: deserialize the whole section once. On malformed inputs,
// isolate individual bad fields and still range-check the remaining ones.
fn checked_patch<T: serde::Serialize + DeserializeOwned>(
    base: T,
    values: &Map<String, Value>,
    path: &str,
    errors: &mut Vec<String>,
) -> T {
    let defaults = json!(base);
    let merged = with_defaults(defaults.clone(), &Value::Object(values.clone()));
    if let Ok(result) = T::deserialize(&merged) {
        return result;
    }
    let mut repaired = defaults.clone();
    for key in values.keys() {
        let mut one = defaults.clone();
        one[key] = merged[key].clone();
        if key == "bed"
            && let Some(values) = one[key].as_array_mut()
        {
            for (i, v) in values.iter_mut().enumerate() {
                if !v.as_f64().is_some_and(|n| (n as f32).is_finite()) {
                    errors.push(format!("{path}.bed[{i}]: expected finite number"));
                    *v = json!(0.);
                }
            }
        } else if defaults[key].as_array().is_some_and(|a| !a.is_empty()) {
            repair_record(
                &mut one[key],
                &defaults[key],
                &format!("{path}.{key}"),
                errors,
            );
        }
        match T::deserialize(&one) {
            Ok(_) => repaired[key] = one[key].take(),
            Err(e) => errors.push(format!("{path}.{key}: {e}")),
        }
    }
    serde_json::from_value(repaired).unwrap_or(base)
}

fn water_patch(
    value: Option<&Value>,
    preset: Option<ba_fluid_gpu::shallow_water::ShallowWaterConfig>,
    inherited: ba_fluid_gpu::capillary::CapillaryConfig,
    textures: &mut Option<Value>,
    errors: &mut Vec<String>,
) -> Option<ba_fluid_gpu::shallow_water::ShallowWaterConfig> {
    let mut fields = match value {
        None => return preset,
        Some(Value::Bool(false)) => return None,
        Some(Value::Bool(true)) => return Some(preset.unwrap_or_default()),
        Some(Value::Object(obj)) => obj.clone(),
        _ => {
            errors.push("shallow_water must be a boolean or object".into());
            return None;
        }
    };
    let mut cfg = preset.unwrap_or_default();
    if let Some(maps) = fields.remove("textures") {
        *textures = Some(maps);
    }
    if let Some(settle) = fields.remove("settle_steps") {
        if fields.contains_key("warmup_steps") {
            errors.push("shallow_water.settle_steps conflicts with warmup_steps".into());
        } else {
            fields.insert("warmup_steps".into(), settle);
        }
    }
    let explicit_pos_base_depth = fields
        .get("base_depth_m")
        .and_then(Value::as_f64)
        .is_some_and(|v| v > 0.0);
    let mut cap = fields.remove("capillary");
    let explicit_local_depth = fields.get("local_depth_m").is_some_and(|v| !v.is_null())
        || cap
            .as_ref()
            .and_then(|c| c.get("local_depth_m"))
            .is_some_and(|v| !v.is_null());
    if explicit_pos_base_depth && explicit_local_depth {
        errors.push(
            "shallow_water.base_depth_m conflicts with local_depth_m; set base_depth_m: 0 or omit it when using local_depth_m"
                .into(),
        );
    }
    for name in ["rain", "local_depth_m"] {
        if let Some(item) = fields.remove(name) {
            let entry = cap.get_or_insert_with(|| json!({}));
            if !entry.is_object() || entry.get(name).is_some() {
                errors.push(format!("shallow_water.{name} conflicts with capillary"));
            } else {
                entry[name] = item;
            }
        }
    }
    if let Some(Value::Array(sinks)) = fields.get_mut("sinks") {
        for (index, sink) in sinks.iter_mut().enumerate() {
            if let Some(obj) = sink.as_object_mut()
                && obj.get("rate_m_s").is_some_and(Value::is_null)
            {
                obj.remove("rate_m_s");
            }
            let has_rate = sink
                .as_object()
                .is_some_and(|obj| obj.contains_key("rate_m_s"));
            let example = if has_rate {
                json!({"center":[0.,0.],"radius_m":0.1,"rate_m_s":0.01})
            } else {
                json!({"center":[0.,0.],"radius_m":0.1})
            };
            repair_record(
                sink,
                &example,
                &format!("shallow_water.sinks[{index}]"),
                errors,
            );
        }
    }
    cfg = checked_patch(cfg, &fields, "shallow_water", errors);
    if let Some(mut cap) = cap {
        if let Some(fields) = cap.as_object_mut() {
            if let Some(maps) = fields.remove("textures")
                && textures.replace(maps).is_some()
            {
                errors.push("specify textures once".into());
            }
            // Allow `local_depth_m` (including 0 for a dry sloped bed) to combine
            // with `pool.depth_m`, adding the localized pool on top of the film.
            // When `local_depth_m` is absent, keep legacy normalization into
            // `local_depth_m` so single-pool configs stay backwards-compatible.
            if !fields.get("local_depth_m").is_some_and(|v| !v.is_null())
                && let Some(depth) = fields
                    .get_mut("pool")
                    .and_then(Value::as_object_mut)
                    .and_then(|p| p.remove("depth_m"))
            {
                fields.insert("local_depth_m".into(), depth);
            }
            if (fields.get("pool").is_some_and(Value::is_object)
                || fields.contains_key("bed")
                || !cfg.bed.is_empty())
                && let Some(depth) = fields.get("depth_m").cloned()
            {
                fields.entry("local_depth_m").or_insert(depth);
            }
            // When `rain.total_depth_mm` omits `end_frame` alongside `warmup_steps`,
            // distribute the storm across warmup steps if `start_frame <= warmup_steps`;
            // otherwise default `end_frame` to `start_frame` so valid later starts work.
            if let Some(rain) = fields.get_mut("rain").and_then(Value::as_object_mut)
                && rain.get("total_depth_mm").is_some_and(|v| !v.is_null())
            {
                for key in ["start_frame", "end_frame"] {
                    if rain.get(key).is_some_and(Value::is_null) {
                        rain.remove(key);
                    }
                }
                if !rain.contains_key("end_frame") {
                    let start = rain
                        .get("start_frame")
                        .and_then(Value::as_u64)
                        .unwrap_or(1)
                        .max(1);
                    rain.entry("start_frame").or_insert(json!(start));
                    let end = if cfg.warmup_steps > 0 && start <= u64::from(cfg.warmup_steps) {
                        u64::from(cfg.warmup_steps)
                    } else {
                        start
                    };
                    rain.insert("end_frame".into(), json!(end));
                }
            }
            repair_capillary(fields, errors);
            cfg.capillary = Some(checked_patch(inherited, fields, "capillary", errors));
        } else if cap.is_null() {
            cfg.capillary = None;
        } else {
            errors.push("shallow_water.capillary must be an object".into());
        }
    }
    errors.extend(cfg.issues());
    Some(cfg)
}

/// Whether the request asks for the precipitation solver.
fn rain_requested(map: &Map<String, Value>) -> bool {
    map.contains_key("rain")
        || ["scenario", "scene"]
            .iter()
            .any(|key| get(map, key).is_some_and(rain_is))
}

fn rain_is(value: &Value) -> bool {
    value
        .as_str()
        .is_some_and(|s| s.trim().eq_ignore_ascii_case("rain"))
}

fn rain_check_empty(dir: &Path) -> Result<(), CommandError> {
    let conflict = || {
        validation(
            format!("Rain cache directory '{}' is in use", dir.display()),
            "Use a new or empty sequence_dir.",
        )
    };
    match dir.symlink_metadata() {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(fluid_error(error.into())),
        Ok(meta) if !meta.is_dir() => return Err(conflict()),
        Ok(_) => {}
    }
    if std::fs::read_dir(dir)
        .map_err(|error| fluid_error(error.into()))?
        .next()
        .is_some()
    {
        return Err(conflict());
    }
    Ok(())
}

fn run_rain_bake(
    ctx: &mut NativeContext<'_>,
    objects: &[String],
    first: u32,
    last: u32,
    map: &Map<String, Value>,
    overwrite: bool,
) -> Result<Value, CommandError> {
    for (key, value) in map {
        match key.as_str() {
            "rain" | "playback" | "sequence_dir" | "output_object" | "overwrite" => {}
            "scenario" | "scene"
                if rain_is(value)
                    && !(map.contains_key("scenario") && map.contains_key("scene")) => {}
            _ => {
                return Err(validation(
                    format!("Invalid gpu_fluid.{key} for rain"),
                    "Use scenario: \"rain\" and put the preset and physical settings inside rain: {...}.",
                ));
            }
        }
    }
    if first == 0 {
        return Err(validation(
            "Rain starts at frame 1",
            "Use frame_start >= 1.",
        ));
    }
    let cfg = RainConfig::resolve(map.get("rain").unwrap_or(&json!({}))).map_err(fluid_error)?;
    let base = output_name(map, "output_object")?;
    let playback: Playback = option(map, "playback")?.unwrap_or(if first == last {
        Playback::Last
    } else {
        Playback::Keyed
    });
    if playback != Playback::None {
        playback::check_limits(&base, last)?;
    }
    let blend_file = ctx.engine.file_path();
    let root = {
        let paths = Paths {
            blend_file: &blend_file,
            host: Some(&*ctx.host),
        };
        directory(&paths, map, "sequence_dir", true).map_err(CommandError::from)?
    }
    .map(std::path::absolute)
    .transpose()
    .map_err(|error| fluid_error(error.into()))?;
    let started = Instant::now();
    if !overwrite
        && let Some(dir) = &root
        && dir.join(RAIN_MANIFEST).exists()
    {
        let seq = RainSequence::open(dir).map_err(fluid_error)?;
        if seq.first != first || seq.last != last || seq.config != cfg {
            return Err(validation(
                "Rain cache does not match this solve",
                "Choose a new sequence_dir.",
            ));
        }
        for frame in first..=last {
            if ctx.host.cancelled() {
                return Err(fluid_error(FluidError::Cancelled));
            }
            seq.load(dir, frame).map_err(fluid_error)?;
        }
        let elapsed = round_ms(started.elapsed().as_secs_f64() * 1000.0);
        return Ok(json!({
            "count": 0, "baked": [],
            "skipped": [{"object": base, "kind": "FLUID", "reason": "already_baked"}],
            "errors": [], "frame_start": first, "frame_end": last, "frame_step": 1,
            "total_frames": 0, "types": ["fluid"], "requested_objects": objects, "solver": "GPU",
            "gpu_fluid": {
                "mode": "rain", "output_object": base, "overwrite": false,
                "manifest": dir.join(RAIN_MANIFEST), "sequence_dir": dir,
                "layers": seq.summary(), "upload_ms": 0.0,
            },
            "elapsed_ms": elapsed,
        }));
    }
    if !ctx.host.gpu_enabled() {
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            "GPU fluid needs a GPU, and this session has none enabled",
        )
        .with_hint("Enable the GPU for this session, then run the bake again."));
    }
    let scratch = match &root {
        Some(dir) => {
            rain_check_empty(dir)?;
            staging_parent(dir).and_then(tempfile::tempdir_in)
        }
        None => tempfile::tempdir(),
    }
    .map_err(|error| fluid_error(error.into()))?;
    let slot = ctx.host.gpu_slot()?;
    let device = if cfg.surface_drops.is_some() && playback != Playback::None {
        Some(GpuContext::acquire().map_err(fluid_error)?)
    } else {
        None
    };
    let host = &*ctx.host;
    let seq = RainSequence::bake(&cfg, first, last, scratch.path(), || host.cancelled())
        .map_err(fluid_error)?;
    if device.is_none() {
        drop(slot);
    }
    let mut batch = MapBatch::default();
    if let Some(dir) = &root {
        rain_check_empty(dir)?;
        batch
            .stage_cache(scratch.path(), dir)
            .map_err(|error| fluid_error(error.into()))?;
    }
    let out_dir = root.as_deref().unwrap_or(scratch.path());
    let result = batch.publish(ctx, overwrite, |ctx| {
        if ctx.host.cancelled() {
            return Err(fluid_error(FluidError::Cancelled));
        }
        playback::publish_rain(ctx, out_dir, &seq, &base, playback, None, device.clone())
    })?;
    let elapsed = round_ms(started.elapsed().as_secs_f64() * 1000.0);
    let frames = last - first + 1;
    let layers = seq.summary();
    let mesh = result.mesh_stats(json!({ "frames": frames, "overflow": false }));
    let details = json!({
        "mode": "rain", "preset": cfg.preset, "rain": cfg, "fps": cfg.fps,
        "drops": cfg.drops, "output_object": base,
        "collection": (playback == Playback::Keyed).then_some(&base),
        "playback": playback, "steps": frames, "stride": 1,
        "sequence_dir": root,
        "manifest": root.as_ref().map(|dir| dir.join(RAIN_MANIFEST)),
        "layers": layers, "streaks": layers["rain"]["streaks"],
        "upload_ms": result.upload_ms, "decode_ms": result.decode_ms,
        "publish_ms": result.upload_ms + result.decode_ms,
        "avg_frame_ms": elapsed / f64::from(frames),
        "mesh": mesh,
    });
    let baked = json!([{
        "object": base, "objects": result.names, "kind": "FLUID",
        "frame_start": first, "frame_end": last, "frame_count": frames,
        "elapsed_ms": elapsed,
    }]);
    Ok(json!({
        "count": 1, "baked": baked, "skipped": [], "errors": [],
        "frame_start": first, "frame_end": last, "frame_step": 1,
        "total_frames": frames, "types": ["fluid"],
        "requested_objects": objects, "solver": "GPU",
        "gpu_fluid": details, "elapsed_ms": elapsed,
    }))
}

fn config_errors(errors: Vec<String>) -> CommandError {
    validation(errors.join("; "), "Correct all listed fields and retry.")
        .with_details(json!({"source":"ba-fluid-gpu","errors":errors}))
}

/// One fully configured GPU fluid bake, ready for a lazy `FluidSession`.
struct GpuFluidPlan {
    scene: Option<Scene>,
    explicit_colliders: bool,
    explicit_thin_film: bool,
    textures: Option<DataMaps>,
    bake_uv: Option<BakeUv>,
    domain: DomainConfig,
    liquid: Vec<LiquidEmitter>,
    gas: Vec<GasEmitter>,
    colliders: Vec<Collider>,
    thin_film: Option<ba_fluid_gpu::thin_film::ThinFilmConfig>,
    shallow_water: Option<ba_fluid_gpu::shallow_water::ShallowWaterConfig>,
    allow_overlap: bool,
    allow_coarse: bool,
    output_object: String,
    vdb_dir: Option<PathBuf>,
    bfluid_dir: Option<PathBuf>,
    output: Output,
    playback: Option<Playback>,
    auto_material: bool,
    receivers: Option<Vec<ba_fluid_gpu::wetting::Receiver>>,
    materials: BTreeMap<Layer, String>,
}

/// Simulate `frame_start..=frame_end` with the GPU fluid solver and return a
/// `bake.physics` result object.
///
/// `gpu_fluid` is read flexibly (see `gpu_fluid_plan`): every key is optional,
/// and emitters/colliders accept both the crate's serialized form and a friendly
/// `{"shape": {"type": "sphere", ...}}` tag.
///
/// With `overwrite: false` a cache that already holds every requested frame is left
/// exactly as it is and reported as skipped, and the scene is never touched before the
/// whole range has simulated and its cache files have been written.
fn run_gpu_fluid_bake(
    ctx: &mut NativeContext<'_>,
    objects: &[String],
    frame_start: i64,
    frame_end: i64,
    gpu_fluid: &Value,
    overwrite: bool,
) -> Result<Value, CommandError> {
    let (frame_count, first_frame) = frame_window(frame_start, frame_end)?;

    if let Some(map) = gpu_fluid.as_object()
        && rain_requested(map)
    {
        let first = u32::try_from(frame_start)
            .map_err(|_| validation("Rain starts at frame 1", "Use frame_start >= 1."))?;
        let last = u32::try_from(frame_end)
            .map_err(|_| validation("Rain frame range overflow", "Use a smaller frame_end."))?;
        return run_rain_bake(ctx, objects, first, last, map, overwrite);
    }

    let blend_file = ctx.engine.file_path();
    let plan = gpu_fluid_plan(
        &Paths {
            blend_file: &blend_file,
            host: Some(&*ctx.host),
        },
        Some(&*ctx.engine),
        gpu_fluid,
    )?;
    let GpuFluidPlan {
        scene,
        explicit_colliders,
        explicit_thin_film,
        textures,
        mut bake_uv,
        mut domain,
        mut liquid,
        mut gas,
        mut colliders,
        mut thin_film,
        shallow_water,
        allow_overlap,
        allow_coarse,
        output_object,
        vdb_dir,
        bfluid_dir,
        output,
        playback,
        auto_material,
        receivers,
        materials,
    } = plan;
    let mode = domain.mode;
    let voxel_mm = domain.voxel_size() * 1000.0;
    let requested_scale = domain.meshing.surface_scale;
    let warning = domain.resolution_warning();
    if let Some(issue) = &warning
        && !allow_coarse
    {
        return Err(validation(
            format!("[{}] {}", issue.code, issue.message),
            &issue.fix_hint,
        ));
    }
    let include_velocity = output.include_velocity;
    let layered = thin_film.is_some()
        || shallow_water.is_some()
        || colliders.iter().any(|c| !c.keyframes.is_empty())
        || (mode != SolverMode::Gas && domain.liquid.uses_whitewater());
    // Presets already use solver time (the wall/lake impact fires exactly once
    // at step 0). Only caller-authored windows are in scene coordinates.
    let origin = frame_start - i64::from(output.preroll);
    let witness = domain.dry_witness;
    if let Some(region) = &mut domain.dry_witness {
        if region.through < first_frame || i64::from(region.through) > frame_end {
            return Err(validation(
                "dry_witness.through outside the shot",
                "Use the final closed frame in the bake range.",
            ));
        }
        region.through = (i64::from(region.through) - origin + 1)
            .try_into()
            .map_err(|_| validation("dry_witness frame overflow", "Reduce preroll."))?;
    }
    if gpu_fluid.get("emitters").is_some_and(|v| !v.is_null()) {
        for emitter in &mut liquid {
            if !shift_window(&mut emitter.start_frame, &mut emitter.end_frame, origin) {
                emitter.enabled = false;
            }
            shift_keys(&mut emitter.keyframes, origin)?;
        }
    }
    if gpu_fluid.get("gas_emitters").is_some_and(|v| !v.is_null()) {
        for emitter in &mut gas {
            if !shift_window(&mut emitter.start_frame, &mut emitter.end_frame, origin) {
                emitter.enabled = false;
            }
        }
    }

    // Each session samples key i at the END of its ith step. Preserve
    // keys before the range for interpolation (including physical preroll).
    for collider in &mut colliders {
        for key in &mut collider.keyframes {
            key.frame = (i64::from(key.frame) - frame_start + i64::from(output.preroll) + 1)
                .try_into()
                .map_err(|_| {
                    validation(
                        "Collider frame outside the source clock",
                        "Use keys in the signed 32-bit frame range.",
                    )
                })?;
        }
    }

    let resolution = domain.resolution;
    let domain_min = domain.domain_min;
    let domain_max = domain.domain_max;
    let gravity = domain.gravity;
    let fps = domain.fps;
    let max_particles = domain.liquid.max_particles;
    let preset = json!({"liquid": domain.liquid.preset, "gas": domain.gas.preset});

    // A brand-new session is completely lazy: no instance, adapter or device exists
    // until step_frame. init_domain and add_* only validate and store plain data.
    let mut session = FluidSession::new();
    session.init_domain(domain.clone()).map_err(fluid_error)?;
    for emitter in liquid {
        session.add_emitter(emitter).map_err(fluid_error)?;
    }
    for emitter in gas {
        session.add_gas_emitter(emitter).map_err(fluid_error)?;
    }
    if let Some(bake) = &mut bake_uv {
        bake.resolve_scene_receiver(
            ctx.engine,
            &domain,
            &output_object,
            scene,
            explicit_colliders,
            explicit_thin_film,
            session.liquid_emitters(),
            &mut colliders,
            &mut thin_film,
        )?;
    }
    for collider in colliders {
        session.add_obstacle(collider).map_err(fluid_error)?;
    }
    if let Some(faces) = receivers {
        session.set_receivers(&faces).map_err(fluid_error)?;
    } else if mode != SolverMode::Gas
        && bake_uv.is_none()
        && output
            .layers
            .as_ref()
            .is_some_and(|layers| !layers.contains(&Layer::Wetting))
    {
        session.set_receivers(&[]).map_err(fluid_error)?;
    }
    if let Some(film_cfg) = thin_film {
        session.attach_thin_film(film_cfg).map_err(fluid_error)?;
    }
    let map_config = textures.as_ref().and(shallow_water.as_ref()).cloned();
    if let Some(sw_cfg) = shallow_water {
        session.attach_shallow_water(sw_cfg).map_err(fluid_error)?;
    }
    if !allow_overlap {
        let issues = session.validate_scene().map_err(fluid_error)?.issues;
        if let Some(first) = issues.first() {
            let messages: Vec<_> = issues
                .iter()
                .map(|issue| format!("[{}] {}", issue.code, issue.message))
                .collect();
            return Err(config_errors(messages).with_hint(&first.fix_hint));
        }
    }
    let liquid_emitters = session.liquid_emitters().len();
    let gas_emitters = session.gas_emitters().len();
    let collider_count = session.obstacles().len();

    let bound_uv = bake_uv
        .as_ref()
        .map(|b| b.bind(ctx.engine, &session))
        .transpose()?;
    let bound_receiver = bound_uv.as_ref().map(|(_, id)| id.clone());
    let uv = bound_uv.map(|(u, _)| u);
    let maps_only = (textures.is_some() || bake_uv.is_some())
        && bfluid_dir.is_none()
        && vdb_dir.is_none()
        && (playback == Some(Playback::None)
            || (playback.is_none()
                && gpu_fluid.get("output_object").is_none()
                && output.layers.is_none()));
    let mut sequence =
        Sequence::new(&session, first_frame, frame_end as u32, output).map_err(fluid_error)?;
    MapBatch::preflight(&sequence, textures.as_ref(), bake_uv.as_ref(), overwrite)?;
    // Declared before everything staged below it, so the directories it made are emptied
    // before a failed bake removes them again.
    let mut staging_dirs = CreatedDirs::default();
    let mut map_batch = MapBatch::default();
    sequence.auto_material = Some(auto_material);
    if vdb_dir.is_none() {
        sequence.layers.remove(&Layer::Vdb);
    }
    // A data-only bake avoids contouring and uploading a mesh every frame.
    if maps_only {
        sequence.layers.clear();
    }
    // A gas-only take records its gas preset as the look so material resolution
    // can build the matching Principled Volume optics when it is loaded again.
    if mode != SolverMode::Liquid
        && !sequence.layers.is_empty()
        && sequence.layers.keys().all(|&layer| layer == Layer::Vdb)
    {
        sequence.look = Some(gas_preset_name(domain.gas.preset).to_owned());
        sequence.optics = None;
    }
    let layers: Vec<_> = sequence.layers.keys().copied().collect();
    let has_mesh = layers.iter().any(|&layer| layer != Layer::Vdb);
    // Explicit cache-only output suppresses both mesh and volume publication.
    // Coupled bakes keep the liquid's object name for the surface.
    let volume = vdb_dir
        .as_deref()
        .filter(|_| layers.contains(&Layer::Vdb) && playback != Some(Playback::None));
    let volume_object: Option<String> = volume.map(|_| {
        if has_mesh || mode == SolverMode::Coupled {
            format!("{output_object}.gas")
        } else {
            output_object.clone()
        }
    });
    let playback = if !has_mesh {
        Playback::None
    } else if let Some(playback) = playback {
        playback
    } else if frame_count > 1
        && (layered
            || layers.contains(&Layer::Wetting)
            || gpu_fluid.get("sequence_dir").is_some_and(Value::is_string))
    {
        Playback::Keyed
    } else {
        Playback::Last
    };
    if playback != Playback::None {
        sequence.binding = Some(Binding {
            output_object: output_object.clone(),
            keyed: playback == Playback::Keyed,
            materials: materials.clone(),
        });
    }
    if !overwrite && has_mesh && bfluid_dir.is_none() && layers.contains(&Layer::Vdb) {
        return Err(validation(
            "Cannot verify a mixed cache with only vdb_dir",
            "Use sequence_dir to index both tracks, supply bfluid_dir, or select only vdb.",
        ));
    }
    let root = if has_mesh {
        bfluid_dir.as_deref()
    } else {
        vdb_dir.as_deref()
    };
    if !overwrite
        && let Some(dir) = root
        && dir.join(MANIFEST).exists()
    {
        if textures.is_some() || bake_uv.is_some() {
            return Err(validation(
                "Cached sequences do not track raw texture outputs",
                "Use a new directory or set overwrite: true.",
            ));
        }
        let existing = Sequence::open(dir).map_err(fluid_error)?;
        if existing.recipe != sequence.recipe
            || existing.auto_material != sequence.auto_material
            || existing.binding != sequence.binding
            || !existing.layers.keys().eq(sequence.layers.keys())
        {
            return Err(validation(
                "Cached fluid recipe does not match this solve",
                "Choose a new directory or set overwrite: true.",
            ));
        }
        existing
            .verify(dir, vdb_dir.as_deref())
            .map_err(fluid_error)?;
        let layers = existing.summary();
        return Ok(json!({
            "count": 0, "baked": [], "skipped": [{
                "object": output_object, "kind": "FLUID", "reason": "already_baked",
            }],
            "errors": [], "frame_start": frame_start, "frame_end": frame_end,
            "frame_step": 1, "total_frames": 0, "types": ["fluid"],
            "requested_objects": objects, "solver": "GPU",
            "gpu_fluid": {
                "mode": mode, "output_object": output_object, "overwrite": false,
                "manifest": dir.join(MANIFEST), "layers": layers,
                "vdb": vdb_dir.as_ref().map(|dir| json!({"dir":dir,"object":volume_object, "frames":layers["vdb"]["frames"]})),
                "bfluid": bfluid_dir.as_ref().map(|dir| json!({"dir":dir, "frames":layers["liquid"]["frames"]})),
            },
            "elapsed_ms": 0.0,
        }));
    }
    // Names are checked before the solve: publication must not fail on one afterwards.
    match playback {
        Playback::Keyed => playback::check_limits(&output_object, frame_end as u32)?,
        Playback::Last => playback::check_last_names(&output_object, &layers)?,
        Playback::None => {}
    }
    if !ctx.host.gpu_enabled() {
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            "GPU fluid needs a GPU, and this session has none enabled",
        )
        .with_hint("Enable the GPU for this session, then run the bake again."));
    }
    let slot = ctx.host.gpu_slot()?;
    // Drop GPU buffers before releasing admission, including on cancellation.
    let mut session = session;
    // Nothing is written before the session may solve. Staged files then stay where the
    // host lets this bake write.
    for dir in [
        bfluid_dir.as_deref().filter(|_| has_mesh),
        vdb_dir.as_deref().filter(|_| layers.contains(&Layer::Vdb)),
        textures.as_ref().map(|maps| maps.out_dir.as_path()),
        bake_uv.as_ref().map(|bake| bake.out_dir.as_path()),
    ]
    .into_iter()
    .flatten()
    {
        confine_staging(&*ctx.host, dir, &mut staging_dirs).map_err(|e| fluid_error(e.into()))?;
    }
    // Stage a keyed bake without a requested cache on scratch disk, keeping
    // only one decoded sample in memory. The resulting .blend is self-contained.
    let scratch = (playback == Playback::Keyed && bfluid_dir.is_none())
        .then(tempfile::tempdir)
        .transpose()
        .map_err(|e| fluid_error(e.into()))?;
    let mesh_dir = bfluid_dir
        .as_deref()
        .or_else(|| scratch.as_ref().map(|d| d.path()));
    // Write cache samples into private trees on the output volumes.
    // Publish all layers and maps together, with the manifest last.
    let stage = |dir: &Path| {
        staging_parent(dir)
            .and_then(tempfile::tempdir_in)
            .map_err(|e| fluid_error(e.into()))
    };
    let staged_mesh = bfluid_dir
        .as_deref()
        .filter(|_| has_mesh)
        .map(stage)
        .transpose()?;
    let staged_vdb = vdb_dir
        .as_deref()
        .filter(|_| layers.contains(&Layer::Vdb))
        .map(stage)
        .transpose()?;
    let sample_mesh = staged_mesh.as_ref().map(|d| d.path()).or(mesh_dir);
    let sample_vdb = staged_vdb.as_ref().map(|d| d.path());

    let started = Instant::now();
    let mut step_ms = 0.0f64;
    let mut mesh_ms = 0.0f64;
    let mut peak_particles = 0u32;
    let mut peak_whitewater = 0u32;
    let mut speed_peak = 0f32;
    let mut speed_clamps = 0u64;
    let mut cfl_limited = 0u32;
    let mut dry_steps = 0u64;
    let mut dry_frames = 0u64;
    let mut rejected = 0u64;
    let mut initial_volume = None;
    let mut last_volume = None;
    let mut worst_drift = 0.0_f64;
    let mut oldest_drop = 0.0_f32;
    let mut spray_samples = 0usize;
    let mut peak_bricks = 0u32;
    let mut max_temp_k = 0.0f32;
    let mut sparse_active_bricks = 0u32;
    let mut sparse_total_bricks = 0u64;
    let mut grid_vram_bytes = 0u64;
    let mut window_shift_events = 0u64;
    let mut surface_frames = 0u32;
    let mut final_surfaces = BTreeMap::new();
    let mut live_counts = BTreeMap::<Layer, u32>::new();
    let mut vertices = 0usize;
    let mut triangles = 0usize;
    let mut overflow = false;
    while session.warmup_shallow_water_step().map_err(fluid_error)? {
        if ctx.host.cancelled() {
            return Err(fluid_error(FluidError::Cancelled));
        }
    }
    let steps = sequence.steps().map_err(fluid_error)?;
    for step in 0..steps {
        if ctx.host.cancelled() {
            return Err(fluid_error(FluidError::Cancelled));
        }
        if !allow_overlap
            && let Some(issue) = session.moving_source_overlap().map_err(fluid_error)?
        {
            return Err(validation(
                format!("[{}] {}", issue.code, issue.message),
                issue.fix_hint,
            ));
        }
        let telemetry = session.step_frame().map_err(fluid_error)?;
        if let Some(liquid) = &telemetry.liquid {
            step_ms += liquid.step_ms;
            peak_particles = peak_particles.max(liquid.particle_count);
            peak_whitewater = peak_whitewater.max(liquid.whitewater_count);
            speed_peak = speed_peak.max(liquid.max_speed);
            speed_clamps += u64::from(liquid.primary_speed_clamps);
            cfl_limited += u32::from(liquid.requested_substeps > liquid.substeps);
            if witness.is_some_and(|w| i64::from(step) + origin <= i64::from(w.through)) {
                dry_steps += u64::from(liquid.substeps);
            }
            rejected += u64::from(liquid.whitewater_rejected);
        }
        if let Some(sw) = &telemetry.shallow_water {
            step_ms += sw.step_ms;
        }
        if let Some(film) = &telemetry.thin_film {
            step_ms += film.step_ms;
        }
        if let Some(gas) = &telemetry.gas {
            step_ms += gas.step_ms;
            peak_bricks = peak_bricks.max(gas.active_bricks);
            max_temp_k = max_temp_k.max(gas.max_temp_k);
        }
        if let Some(stats) = session.sparse_stats() {
            sparse_active_bricks = sparse_active_bricks.max(stats.active_bricks);
            sparse_total_bricks = sparse_total_bricks.max(stats.total_domain_bricks);
            grid_vram_bytes = grid_vram_bytes.max(stats.gpu_grid_bytes);
        }
        if let Some(window) = session.last_window_stats() {
            window_shift_events = window_shift_events.max(window.shift_events);
        }
        // Advance the welded film on the solver clock even on skipped frames.
        let wet_cells = uv
            .as_ref()
            .map(|_| session.wetting_state())
            .transpose()
            .map_err(fluid_error)?;
        let Some(frame) = sequence.frame_at(step) else {
            continue;
        };
        let sample = (frame_count > 1).then_some(frame);
        if let (Some(maps), Some(cfg)) = (&textures, &map_config) {
            let state = session.shallow_water_state().map_err(fluid_error)?;
            let flow_accum = session.shallow_water_flow_accum().map_err(fluid_error)?;
            map_batch
                .writer(&maps.out_dir, maps.format, sample, MapGroup::Textures)
                .water(cfg, &state, &flow_accum)
                .map_err(|e| fluid_error(e.into()))?;
        }
        if let (Some(bake), Some(uv), Some(cells)) = (&bake_uv, &uv, &wet_cells) {
            let pixels = uv.sample(cells).map_err(fluid_error)?;
            map_batch
                .writer(&bake.out_dir, bake.format, sample, MapGroup::BakeUv)
                .skin(bake.resolution, &pixels)
                .map_err(|e| fluid_error(e.into()))?;
        }

        for &layer in &layers {
            let dir = if layer == Layer::Vdb {
                sample_vdb
            } else {
                sample_mesh
            };
            let tessellate_spray = playback == Playback::Last && sample_mesh.is_none();
            let Some(surface) = sequence
                .capture_with_options(&mut session, layer, frame, dir, tessellate_spray)
                .map_err(fluid_error)?
            else {
                continue;
            };
            let mesh = &surface.mesh;
            mesh_ms += mesh.extract_ms;
            if mesh.positions.is_empty() {
                // An explicitly empty final sample replaces the previous
                // one. Do not introduce objects for never-populated layers.
                if playback == Playback::Last && final_surfaces.contains_key(&layer) {
                    final_surfaces.insert(layer, surface);
                }
                continue;
            }
            *live_counts.entry(layer).or_default() += 1;
            if layer == Layer::Liquid {
                if witness.is_some_and(|w| frame <= w.through) {
                    dry_frames += 1;
                }
                let v = mesh.signed_volume();
                let first = *initial_volume.get_or_insert(v);
                if first > 0.0 {
                    worst_drift = worst_drift.max((v / first - 1.0).abs());
                }
                last_volume = Some(v);
                surface_frames += 1;
                vertices = mesh.vertex_count();
                triangles = mesh.triangle_count();
                overflow |= mesh.vertex_overflow || mesh.triangle_overflow;
            }
            if layer == Layer::Spray {
                let drops = if mesh.triangle_count() > 0
                    && mesh
                        .vertex_count()
                        .is_multiple_of(ba_fluid_gpu::sequence::Surface::DROPLET_VERTICES)
                {
                    mesh.vertex_count() / ba_fluid_gpu::sequence::Surface::DROPLET_VERTICES
                } else {
                    mesh.vertex_count()
                };
                spray_samples += drops;
                if let Some((_, age)) = surface.scalars.iter().find(|(name, _)| *name == "age") {
                    oldest_drop = age.iter().copied().fold(oldest_drop, f32::max);
                }
            }
            if playback == Playback::Last {
                final_surfaces.insert(layer, surface);
            }
        }
    }

    if let Some(stats) = session.sparse_stats() {
        sparse_active_bricks = sparse_active_bricks.max(stats.active_bricks);
        sparse_total_bricks = sparse_total_bricks.max(stats.total_domain_bricks);
        grid_vram_bytes = grid_vram_bytes.max(stats.gpu_grid_bytes);
    }
    grid_vram_bytes = grid_vram_bytes.max(session.grid_vram_bytes());
    if let Some(window) = session.last_window_stats() {
        window_shift_events = window_shift_events.max(window.shift_events);
    }
    let adapter = session.adapter_summary();
    let fallback = adapter.as_ref().and_then(|gpu| {
        domain.surface_fallback(gpu.max_storage_buffer_binding_size, gpu.max_buffer_size)
    });
    let surface_scale = session.surface_scale();
    let surface_mm = voxel_mm / surface_scale as f32;
    let buffer_bytes = session.liquid_buffer_bytes();
    let live_bytes = session.liquid_live_bytes();
    let band = session.band_summary().cloned();
    drop(session);
    drop(slot);

    if mode == SolverMode::Liquid && layers.contains(&Layer::Liquid) && live_counts.is_empty() {
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            format!(
                "The GPU liquid bake produced no surface mesh over frames {frame_start}..{frame_end}"
            ),
        )
        .with_hint("Check that the emitters lie inside domain_min..domain_max, that their frame window overlaps the bake range, and that the preset actually seeds particles.")
        .with_details(json!({
            "mode": "liquid",
            "resolution": resolution,
            "frame_start": frame_start,
            "frame_end": frame_end,
            "emitters": liquid_emitters,
            "colliders": collider_count,
        })));
    }

    if root.is_some() {
        let dir = if has_mesh { sample_mesh } else { sample_vdb };
        sequence
            .seal(dir.expect("a staged cache root"))
            .map_err(fluid_error)?;
    }
    for (staged, dest) in [
        (staged_mesh.as_ref(), mesh_dir),
        (staged_vdb.as_ref(), vdb_dir.as_deref()),
    ] {
        if let (Some(staged), Some(dest)) = (staged, dest) {
            map_batch
                .stage_cache(staged.path(), dest)
                .map_err(|e| fluid_error(e.into()))?;
        }
    }
    let textures_files = std::mem::take(&mut map_batch.textures_files);
    let bake_uv_files = std::mem::take(&mut map_batch.bake_uv_files);
    let (published, publish_start) = map_batch.publish(ctx, overwrite, |ctx| {
        let publish_start = Instant::now();
        let mut published = match playback {
            Playback::Keyed => playback::keyed(
                ctx,
                mesh_dir.expect("keyed bake stages its frames"),
                &sequence,
                &output_object,
                &materials,
                vdb_dir.as_deref(),
            )?,
            Playback::Last if !final_surfaces.is_empty() => {
                let mut surfaces = final_surfaces;
                let mut liquid_spheres: Option<(
                    Vec<ba_fluid_gpu::mesher::BallisticSphere>,
                    ba_fluid_gpu::sequence::PointFields,
                )> = None;
                if let Some(dir) = mesh_dir {
                    // Publish the exact decoded cache representation when a
                    // cache was written so scene geometry matches disk replay.
                    for (&layer, slot) in &mut surfaces {
                        if let Some(sample) = sequence.layers.get(&layer).and_then(|s| s.last()) {
                            if layer == Layer::Liquid {
                                let parts = sequence
                                    .load_liquid_parts(dir, sample.frame)
                                    .map_err(fluid_error)?;
                                *slot = parts.surface;
                                liquid_spheres = Some((parts.spheres, parts.sphere_scalars));
                            } else {
                                *slot = sequence
                                    .load(dir, layer, sample.frame)
                                    .map_err(fluid_error)?;
                            }
                        }
                    }
                } else if domain.liquid.v6
                    && let Some(slot) = surfaces.get_mut(&Layer::Liquid)
                {
                    let (mc_v, mc_i, spheres) =
                        ba_fluid_gpu::mesher::split_trailing_ballistic_spheres(
                            &slot.mesh,
                            &domain.transform,
                            false,
                        );
                    if !spheres.is_empty() {
                        let stride = ba_fluid_gpu::mesher::BALLISTIC_SPHERE_VERTICES;
                        slot.mesh.positions.truncate(mc_v);
                        slot.mesh.normals.truncate(mc_v);
                        slot.mesh.velocities.truncate(mc_v);
                        slot.mesh.indices.truncate(mc_i);
                        let mut tail = Vec::with_capacity(slot.scalars.len());
                        for (name, values) in &mut slot.scalars {
                            if values.len() == mc_v + spheres.len() * stride {
                                let raw = values.split_off(mc_v);
                                let per_sphere = raw.into_iter().step_by(stride).collect();
                                tail.push((*name, per_sphere));
                            }
                        }
                        liquid_spheres = Some((spheres, tail));
                    }
                }
                playback::last(
                    ctx,
                    &sequence,
                    &output_object,
                    surfaces,
                    liquid_spheres.as_ref(),
                    &materials,
                )?
            }
            _ => vec![],
        };
        if playback != Playback::Keyed
            && let (Some(vol_name), Some(vdb_out)) = (&volume_object, vdb_dir.as_deref())
        {
            let first_vdb = vdb_out.join(Layer::Vdb.file(first_frame));
            let vol_err =
                |e: ba_core::dom::ShimError| CommandError::new(ErrorCode::BlenderError, e.message);
            let user = material::user_material(ctx.engine, vol_name);
            if let Ok(old_ob) = ctx.engine.find(ba_core::dom::Kind::Object, vol_name) {
                ctx.engine
                    .remove_object_unlinking(old_ob)
                    .map_err(vol_err)?;
            }
            if let Ok(old_vol) = ctx.engine.find(ba_core::dom::Kind::Volume, vol_name) {
                ctx.engine.remove(old_vol).map_err(vol_err)?;
            }
            let vol_h = ctx
                .engine
                .create(ba_core::dom::Kind::Volume, vol_name)
                .map_err(vol_err)?;
            ctx.engine
                .set_volume_filepath(vol_h, &first_vdb.to_string_lossy())
                .map_err(vol_err)?;
            ctx.engine
                .set_bool(vol_h, "is_sequence", frame_count > 1)
                .map_err(vol_err)?;
            ctx.engine
                .set_i32(vol_h, "frame_start", first_frame as i32)
                .map_err(vol_err)?;
            ctx.engine
                .set_i32(vol_h, "frame_duration", frame_count as i32)
                .map_err(vol_err)?;
            ctx.engine
                .set_i32(vol_h, "frame_offset", first_frame as i32 - 1)
                .map_err(vol_err)?;
            ctx.engine
                .set_str(vol_h, "sequence_mode", "EXTEND")
                .map_err(vol_err)?;
            ctx.engine
                .create_object(vol_name, Some(vol_h))
                .map_err(vol_err)?;
            let resolved = material::Materials::resolve(ctx.engine, &sequence, &materials)
                .map_err(|message| {
                    CommandError::new(
                        ErrorCode::InvalidState,
                        format!("Fluid playback: {message}"),
                    )
                })?;
            resolved
                .bind(ctx.engine, vol_name, Layer::Vdb, user)
                .map_err(|message| {
                    CommandError::new(
                        ErrorCode::InvalidState,
                        format!("Fluid playback: {message}"),
                    )
                })?;
            published.push(vol_name.clone());
        }
        Ok((published, publish_start))
    })?;
    staging_dirs.commit();
    let publish_ms = round_ms(publish_start.elapsed().as_secs_f64() * 1000.0);
    let mut layers = sequence.summary();
    if mesh_dir.is_none() {
        for &layer in sequence.layers.keys().filter(|&&l| l != Layer::Vdb) {
            layers[layer.name()]["frames"] = json!(frame_count.div_ceil(sequence.output.stride));
            layers[layer.name()]["nonempty"] = json!(live_counts.get(&layer).copied().unwrap_or(0));
        }
    }
    let elapsed_ms = round_ms(started.elapsed().as_secs_f64() * 1000.0);
    let frames = f64::from(steps);
    let adapter = adapter.map(|summary| {
        json!({
            "name": summary.name,
            "backend": summary.backend,
            "device_type": summary.device_type,
        })
    });
    let mut details = json!({
        "mode": mode,
        "preset": preset,
        "resolution": resolution,
        "domain_min": domain_min,
        "domain_max": domain_max,
        "gravity": gravity,
        "fps": fps,
        "max_particles": max_particles,
        "emitters": liquid_emitters,
        "gas_emitters": gas_emitters,
        "colliders": collider_count,
        "output_object": output_object,
        "playback": playback,
        "auto_material": auto_material,
        "look": sequence.look,
        "voxel_mm": voxel_mm,
        "surface_mm": surface_mm,
        "dry_witness": witness.map(|w| json!({
            "through": w.through,
            "substeps_checked": dry_steps,
            "meshes_checked": dry_frames,
            "status": "dry",
        })),
        "warnings": warning.iter().collect::<Vec<_>>(),
        "collection": (playback == Playback::Keyed).then_some(&output_object),
        "publish_ms": publish_ms, "steps": steps,
        "sequence_dir": root, "manifest": root.map(|d| d.join(MANIFEST)),
        "layers": layers, "preroll":sequence.output.preroll, "stride":sequence.output.stride,
        "mesh": {
            "frames": surface_frames,
            "uploads": published.len(),
            "vertices": vertices,
            "triangles": triangles,
            "overflow": overflow,
            "first_volume_m3": initial_volume,
            "last_volume_m3": last_volume,
            "max_abs_change_percent": 100.0 * worst_drift,
            "avg_ms": mesh_ms / frames,
        },
        "vdb": vdb_dir.as_ref().filter(|_| sequence.layers.contains_key(&Layer::Vdb)).map(|dir| json!({
            "dir": dir.display().to_string(),
            "object": volume_object,
            "frames": layers["vdb"]["frames"],
            "bytes": layers["vdb"]["bytes"],
            "include_velocity": include_velocity,
        })),
        "bfluid": bfluid_dir.as_ref().filter(|_| sequence.layers.contains_key(&Layer::Liquid)).map(|dir| json!({
            "dir": dir.display().to_string(),
            "frames": layers["liquid"]["frames"],
            "bytes": layers["liquid"]["bytes"],
        })),
        "adapter": adapter,
        "gas": {
            "active_bricks_peak": peak_bricks,
            "max_temp_k": max_temp_k,
        },
        "avg_step_ms": step_ms / frames,
        "avg_frame_ms": elapsed_ms / frames,
    });
    details["liquid"] = json!({
        "particles_peak": peak_particles,
        "narrow_band":band,"reserved_bytes":buffer_bytes,"live_buffer_bytes":live_bytes,
        "whitewater_peak": peak_whitewater,
        "max_speed_m_s": speed_peak,
        "primary_speed_clamps": speed_clamps,
        "cfl_limited_frames": cfl_limited,
        "rejected_births": rejected,
        "spray_samples": spray_samples,
        "oldest_spray_s": oldest_drop,
    });
    let map_frames = frame_count.div_ceil(sequence.output.stride);
    let textures_summary = textures.map(|maps| {
        json!({
            "out_dir": maps.out_dir,
            "format": maps.format.ext(),
            "frames": map_frames,
            "maps": ["depth", "wetness", "flow", "flow_accum"],
            "files": textures_files,
        })
    });
    if let Some(summary) = &textures_summary {
        details["textures"] = summary.clone();
    }
    let bake_uv_summary = bake_uv.map(|bake| {
        json!({
            "out_dir": bake.out_dir,
            "format": bake.format.ext(),
            "resolution": bake.resolution,
            "receiver": bound_receiver,
            "frames": map_frames,
            "maps": ["wetting"],
            "files": bake_uv_files,
        })
    });
    if let Some(summary) = &bake_uv_summary {
        details["bake_uv"] = summary.clone();
    }
    details["optics"] = json!(sequence.optics);
    details["surface_scale"] = json!(surface_scale);
    details["requested_surface_scale"] = json!(requested_scale);
    if sparse_active_bricks > 0 || sparse_total_bricks > 0 || domain.liquid.sparse.enabled {
        details["sparse_active_bricks"] = json!(sparse_active_bricks);
        details["sparse_total_bricks"] = json!(sparse_total_bricks);
        details["grid_vram_bytes"] = json!(grid_vram_bytes);
    }
    if domain.window.enabled || window_shift_events > 0 {
        details["window_shift_events"] = json!(window_shift_events);
    }
    if surface_scale < requested_scale
        && let Some(reason) = fallback
        && let Some(warnings) = details["warnings"].as_array_mut()
    {
        warnings.push(json!({
            "code": "SURFACE_SCALE_FALLBACK",
            "message": format!("meshing.surface_scale {requested_scale}: {reason}; the surface was built at scale {surface_scale} ({surface_mm} mm)"),
            "fix_hint": reason.fix_hint(),
        }));
    }

    let mut out = json!({
        "count": 1,
        "baked": [json!({
            "object": output_object,
            "objects": published,
            "kind": "FLUID",
            "frame_start": frame_start,
            "frame_end": frame_end,
            "frame_count": frame_count,
            "elapsed_ms": elapsed_ms,
        })],
        "skipped": [],
        "errors": [],
        "frame_start": frame_start,
        "frame_end": frame_end,
        "frame_step": 1,
        "total_frames": frame_count,
        "types": ["fluid"],
        "requested_objects": objects,
        "solver": "GPU",
        "gpu_fluid": details,
        "elapsed_ms": elapsed_ms,
    });
    if let Some(summary) = textures_summary {
        out["textures"] = summary;
    }
    if let Some(summary) = bake_uv_summary {
        out["bake_uv"] = summary;
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Request parsing
// ---------------------------------------------------------------------------

/// Validate the requested frame window and return `(frame_count, first_frame)`.
///
/// Both ends must fit the solver's `u32` clock, and the inclusive count is derived with
/// checked arithmetic: `frame_end` at `u32::MAX` makes `0..=frame_end` one frame longer
/// than a `u32` holds, which used to wrap the count instead of failing.
fn frame_window(frame_start: i64, frame_end: i64) -> Result<(u32, u32), CommandError> {
    if frame_start < 0 {
        return Err(validation(
            format!("frame_start ({frame_start}) must be >= 0 for solver=GPU"),
            "The GPU solver starts at frame 0; pass frame_start: 0 or later.",
        ));
    }
    if frame_end < frame_start {
        return Err(validation(
            format!("frame_end ({frame_end}) must be >= frame_start ({frame_start})"),
            "For a single-frame bake pass frame_start: 12, frame_end: 12.",
        ));
    }
    let convert = |label: &str, frame: i64| {
        u32::try_from(frame).map_err(|_| {
            validation(
                format!("{label} ({frame}) is beyond the GPU solver's frame range"),
                "Bake a range inside 0..=4294967295.",
            )
        })
    };
    let first = convert("frame_start", frame_start)?;
    let last = convert("frame_end", frame_end)?;
    let count = (last - first).checked_add(1).ok_or_else(|| {
        validation(
            format!(
                "The frame range {first}..={last} holds more frames than the GPU solver can count"
            ),
            "Bake at most 4294967295 frames.",
        )
    })?;
    Ok((count, first))
}

// ---------------------------------------------------------------------------
// Cache resume, emitter windows and overwrite
// ---------------------------------------------------------------------------

/// Move an explicit emitter window onto the bake's frame range.
///
/// Emitters count frames from the session's own clock, which starts at 0, so a bake over
/// `12..=12` steps session frame 0 and a window written for the scene (`start_frame:
/// 12`) would never match. Shifting the window down by the range's first frame makes it
/// mean scene frames again; a window that had already closed before the range emits on
/// no frame at all, which `false` reports so the caller can disable the emitter.
fn shift_window(start_frame: &mut u32, end_frame: &mut Option<u32>, frame_start: i64) -> bool {
    if end_frame.is_some_and(|end| i64::from(end) < frame_start) {
        return false;
    }
    // Zero is the source sentinel for a fill at the start of preroll.
    let step = |frame: u32| (i64::from(frame) - frame_start).clamp(0, i64::from(u32::MAX)) as u32;
    if *start_frame != 0 {
        *start_frame = step(*start_frame);
    }
    if let Some(end) = end_frame {
        *end = step(*end);
    }
    true
}

/// Move nozzle keys onto the session's clock. They share the colliders'
/// convention: scene frame `f` is the end of the step that produces it.
fn shift_keys(keys: &mut [EmitterKeyframe], frame_start: i64) -> Result<(), CommandError> {
    for key in keys {
        key.frame = (i64::from(key.frame) - frame_start + 1)
            .try_into()
            .map_err(|_| {
                validation(
                    "Emitter keyframe outside the source clock",
                    "Use keys in the signed 32-bit frame range.",
                )
            })?;
    }
    Ok(())
}

/// `overwrite` for a script bake: the flat `ba.fluid.solve({overwrite: false})` form,
/// or the nested `gpu_fluid.overwrite`; the default bakes and rewrites.
fn overwrite_flag(map: &Map<String, Value>, gpu_fluid: &Value) -> Result<bool, CommandError> {
    let value = get(map, "overwrite").or_else(|| {
        gpu_fluid
            .as_object()
            .and_then(|object| get(object, "overwrite"))
    });
    match value {
        None => Ok(true),
        Some(Value::Bool(flag)) => Ok(*flag),
        Some(other) => Err(validation(
            format!("'overwrite' must be a boolean, got {other}"),
            "Pass overwrite: true (default) to rewrite existing cache frames, or false to keep a complete cache and report it skipped.",
        )),
    }
}

/// Resolve `gpu_fluid` into a fully validated plan (no GPU work).
fn gpu_fluid_plan(
    paths: &Paths<'_>,
    engine: Option<&NativeEngine>,
    params: &Value,
) -> Result<GpuFluidPlan, CommandError> {
    let empty = Value::Object(Map::new());
    let params = if params.is_null() { &empty } else { params };
    let Some(map) = params.as_object() else {
        return Err(validation(
            "'gpu_fluid' must be an object",
            "Pass gpu_fluid: {\"mode\": \"liquid\", \"preset\": \"arterial_blood\", \"resolution\": [80, 80, 80]} or omit it.",
        ));
    };

    // A misspelled control must not run a full bake on the default
    // physics. The script wrapper has already stripped its clock fields.
    const KEYS: &[&str] = &[
        "scenario",
        "scene",
        "mode",
        "preset",
        "resolution",
        "domain_min",
        "domain_max",
        "gravity",
        "fps",
        "min_substeps",
        "max_substeps",
        "dry_witness",
        "memory_budget",
        "boundaries",
        "emitters",
        "gas_emitters",
        "colliders",
        "thin_film",
        "shallow_water",
        "wetting",
        "output_object",
        "vdb_dir",
        "bfluid_dir",
        "sequence_dir",
        "include_velocity",
        "allow_overlap",
        "allow_coarse",
        "format",
        "layers",
        "preroll",
        "stride",
        "playback",
        "materials",
        "auto_material",
        "receivers",
        "overwrite",
        "domain_origin",
        "rotation",
        "domain_rotation",
        "rotation_quat",
        "domain_object",
        "window",
        "nested",
    ];
    let mut errors = map
        .keys()
        .filter(|k| !KEYS.contains(&k.as_str()) && !LiquidRecipe::is_field(k))
        .map(|k| format!("Unknown gpu_fluid.{k}"))
        .collect::<Vec<_>>();
    if get(map, "scenario").is_some() && get(map, "scene").is_some() {
        errors.push("Conflicting gpu_fluid.scenario and gpu_fluid.scene".into());
    }
    let scene = get(map, "scenario")
        .or_else(|| get(map, "scene"))
        .and_then(|v| {
            let scene = v.as_str().and_then(Scene::parse);
            if scene.is_none() {
                errors.push(format!("Unknown fluid scenario/scene {v}"));
            }
            scene
        });
    let default_mode = if scene.is_some_and(Scene::is_gas) {
        SolverMode::Gas
    } else {
        SolverMode::Liquid
    };
    let mode = match get(map, "mode") {
        None => default_mode,
        Some(Value::String(raw)) => collect(parse_mode(raw), &mut errors).unwrap_or(default_mode),
        Some(_) => {
            errors.push("mode must be liquid, gas or coupled".into());
            default_mode
        }
    };
    if let Some(scene) = scene
        && !scene.supports(mode)
    {
        errors.push(format!(
            "mode {mode:?} cannot run the {} scene",
            scene.label()
        ));
    }

    let mut domain = DomainConfig::default();
    let mut liquid: Vec<LiquidEmitter> = Vec::new();
    let mut gas: Vec<GasEmitter> = Vec::new();
    let mut colliders: Vec<Collider> = Vec::new();
    let mut thin_film: Option<ba_fluid_gpu::thin_film::ThinFilmConfig> = None;
    let mut shallow_water: Option<ba_fluid_gpu::shallow_water::ShallowWaterConfig> = None;
    match scene {
        None => {
            domain.resolution = if mode == SolverMode::Gas {
                [64; 3]
            } else {
                DEFAULT_RESOLUTION
            };
            domain.boundaries = match mode {
                SolverMode::Liquid => BoundaryMask::all_closed(),
                SolverMode::Gas => BoundaryMask::open_sides_and_top(),
                SolverMode::Coupled => BoundaryMask::open_top(),
            };
        }
        Some(Scene::Scenario(preset)) => {
            let bundle = bench_scene::build_scenario(preset, SCENE_RESOLUTION, SCENE_PARTICLES);
            domain = bundle.domain;
            liquid = bundle.liquid_emitters;
            gas = bundle.gas_emitters;
            colliders = bundle.colliders;
            thin_film = bundle.thin_film;
            shallow_water = bundle.shallow_water;
        }
        Some(Scene::BloodWallSplat) => {
            let (built, emitters, obstacles) =
                bench_scene::blood_wall_splat_and_crown_splash(SCENE_RESOLUTION, SCENE_PARTICLES);
            domain = built;
            liquid = emitters;
            colliders = obstacles;
        }
        Some(Scene::AdhesionProbe) => {
            let (built, emitters, obstacles) = bench_scene::vertical_wall_adhesion_probe(true);
            domain = built;
            liquid = emitters;
            colliders = obstacles;
        }
    }
    domain.mode = mode;
    // A coupled solve meshes the liquid phase, so choosing it enables meshing: the fireball
    // scene builds with meshing off (a gas-only bake has no surface), which must not carry
    // over and silently deny the coupled bake its surface.
    if mode == SolverMode::Coupled {
        domain.meshing.enabled = true;
    }

    let mut fields: Map<_, _> = map
        .iter()
        .filter(|(k, v)| k.as_str() != "sparse" && LiquidRecipe::is_field(k) && !v.is_null())
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    collect(
        (|| {
            if let Some(value) = get(map, "preset") {
                let name = value
                    .as_str()
                    .ok_or_else(|| validation("'preset' must be a string", LIQUID_PRESET_HINT))?;
                if mode == SolverMode::Gas
                    || (mode == SolverMode::Coupled && LiquidPreset::parse(name).is_none())
                {
                    domain.gas = GasConfig::from_preset(gas_preset(name).ok_or_else(|| {
                        validation(format!("Unknown gas preset '{name}'"), GAS_PRESET_HINT)
                    })?);
                } else {
                    if LiquidPreset::parse(name).is_none() {
                        return Err(validation(
                            format!("Unknown liquid preset '{name}'"),
                            LIQUID_PRESET_HINT,
                        ));
                    }
                    fields.insert("preset".into(), value.clone());
                }
            }
            Ok(())
        })(),
        &mut errors,
    );
    // An authored scenario supplies its own base. A bare set of raw
    // controls is exactly {preset: "custom", ...}; the empty legacy
    // shorthand retains its historical default.
    let base = (scene.is_some() || fields.is_empty() || mode == SolverMode::Gas)
        .then(|| LiquidRecipe::from_domain(&domain));
    match LiquidRecipe::resolve(base.clone(), Value::Object(fields.clone())) {
        Ok(recipe) => recipe.apply(&mut domain),
        Err(e) => {
            errors.push(e.to_string());
            for (key, value) in fields {
                if let Err(reason) =
                    LiquidRecipe::resolve(base.clone(), json!({(key.clone()):value}))
                {
                    errors.push(format!("{key}: {reason}"));
                }
            }
        }
    }

    if let Some(value) = get(map, "resolution")
        && let Some(v) = collect(resolution(value), &mut errors)
    {
        domain.resolution = v;
    }
    for (name, dest) in [
        ("domain_min", &mut domain.domain_min),
        ("domain_max", &mut domain.domain_max),
        ("gravity", &mut domain.gravity),
    ] {
        if let Some(value) = get(map, name)
            && let Some(v) = collect(vec3(value, name), &mut errors)
        {
            *dest = v;
        }
    }
    if let Some(v) = get(map, "fps")
        && let Some(fps) = collect(number(v, "fps"), &mut errors)
    {
        if !(1.0..=1000.).contains(&fps) {
            errors.push("fps must be in 1..=1000".into());
        } else {
            domain.fps = fps;
        }
    }
    for (name, dest) in [
        ("min_substeps", &mut domain.min_substeps),
        ("max_substeps", &mut domain.max_substeps),
    ] {
        if let Some(v) = get(map, name)
            && let Some(n) = collect(count(v, name), &mut errors)
        {
            if !(1..=64).contains(&n) {
                errors.push(format!("{name} must be in 1..=64"));
            } else {
                *dest = n;
            }
        }
    }
    domain.dry_witness = collect(option(map, "dry_witness"), &mut errors).flatten();
    if let Some(value) = collect(option(map, "memory_budget"), &mut errors).flatten() {
        domain.memory_budget = value;
    }
    let explicit_boundaries = get(map, "boundaries").is_some();
    if let Some(value) = collect(option(map, "boundaries"), &mut errors).flatten() {
        domain.boundaries = value;
    }
    domain.transform = transform_settings(map, engine, &mut errors);
    if let Some(value) = get(map, "sparse") {
        match value {
            Value::Bool(enabled) => domain.liquid.sparse.enabled = *enabled,
            Value::Object(fields) => {
                domain.liquid.sparse =
                    checked_patch(domain.liquid.sparse, fields, "sparse", &mut errors);
            }
            _ => errors.push("sparse must be a boolean or object".into()),
        }
    }
    if let Some(value) = get(map, "window") {
        match value {
            Value::Bool(enabled) => domain.window.enabled = *enabled,
            Value::Object(fields) => {
                domain.window = checked_patch(domain.window.clone(), fields, "window", &mut errors);
            }
            _ => errors.push("window must be a boolean or object".into()),
        }
        if domain.window.enabled && !explicit_boundaries {
            domain.boundaries = BoundaryMask::open_all();
        }
    }
    if let Some(value) = get(map, "nested") {
        match value {
            Value::Bool(enabled) => domain.nested.enabled = *enabled,
            Value::Object(fields) => {
                domain.nested = checked_patch(domain.nested.clone(), fields, "nested", &mut errors);
            }
            _ => errors.push("nested must be a boolean or object".into()),
        }
    }
    if let Some(value) = get(map, "emitters") {
        liquid = collect(liquid_emitters(value), &mut errors).unwrap_or_default();
    }
    if let Some(value) = get(map, "gas_emitters") {
        gas = collect(gas_emitters(value), &mut errors).unwrap_or_default();
    }
    if let Some(value) = get(map, "colliders") {
        colliders = collect(colliders_from(value), &mut errors).unwrap_or_default();
    }
    // Physical sheet coefficients inherit the same raw recipe. Its
    // own local overrides take precedence, down to individual leaves.
    let physics = &domain.liquid;
    let cap = ba_fluid_gpu::capillary::CapillaryConfig {
        density_kg_m3: physics.rest_density,
        viscosity: physics.viscosity,
        sigma_n_m: physics.surface_tension,
        yield_pa: physics.adhesion.yield_stress.max(physics.yield_stress),
        ..Default::default()
    };
    if get(map, "thin_film")
        .and_then(|v| v.get("capillary"))
        .is_some_and(Value::is_object)
    {
        let cfg = thin_film.get_or_insert_default();
        cfg.capillary = Some(cap.clone());
        cfg.density = physics.rest_density;
        cfg.viscosity = physics.viscosity;
        cfg.surface_tension = physics.surface_tension;
        cfg.yield_stress = physics.yield_stress;
        cfg.contact_angle_deg = physics.adhesion.contact_angle_deg;
    }
    let mut raw_maps = None;
    shallow_water = water_patch(
        get(map, "shallow_water"),
        shallow_water,
        cap,
        &mut raw_maps,
        &mut errors,
    );
    let mut textures = raw_maps
        .as_ref()
        .and_then(|v| map_settings(v, "shallow_water.textures", false, &mut errors));
    let mut bake_uv = wetting_settings(map, &mut errors);
    if let Some(bake) = &mut bake_uv {
        if !(8..=4096).contains(&bake.resolution) {
            errors.push("wetting.bake_uv.resolution must be in 8..=4096".into());
        }
        if mode == SolverMode::Gas || get(map, "receivers").is_some_and(Value::is_array) {
            errors.push("wetting.bake_uv requires automatic liquid receivers".into());
        }
        let dir = map_dir(paths, "wetting.bake_uv.out_dir", &bake.out_dir);
        if let Some(path) = settle(dir, &mut errors)? {
            bake.out_dir = path;
        }
    }
    if let Some(maps) = &mut textures {
        let dir = map_dir(paths, "shallow_water.textures.out_dir", &maps.out_dir);
        if let Some(path) = settle(dir, &mut errors)? {
            maps.out_dir = path;
        }
    }
    thin_film = film_patch(get(map, "thin_film"), thin_film, &mut errors);
    if mode == SolverMode::Gas && (thin_film.is_some() || shallow_water.is_some()) {
        errors.push("2D surfaces require a liquid or coupled domain".into());
    }
    // Only an explicit `gpu_fluid.output_object` names the object the surface replaces.
    // The `objects` filter says what to bake, never consent to overwriting one of those
    // meshes: without `output_object` the surface goes to its own dedicated object.
    let output_object = collect(output_name(map, "output_object"), &mut errors).unwrap_or_default();
    let dirs = settle(cache_dirs(paths, map, mode), &mut errors)?.unwrap_or_default();
    let explicit_colliders = get(map, "colliders").is_some();
    let explicit_thin_film = get(map, "thin_film").is_some();
    finish_plan(
        scene,
        explicit_colliders,
        explicit_thin_film,
        textures,
        bake_uv,
        domain,
        liquid,
        gas,
        colliders,
        thin_film,
        shallow_water,
        output_object,
        dirs,
        map,
        errors,
    )
}

fn option<T: DeserializeOwned>(
    map: &Map<String, Value>,
    key: &str,
) -> Result<Option<T>, CommandError> {
    get(map, key)
        .map(|value| {
            serde_json::from_value(value.clone()).map_err(|e| {
                validation(
                    format!("Invalid {key}: {e}"),
                    "See ba describe bake.physics --full.",
                )
            })
        })
        .transpose()
}

fn transform_settings(
    map: &Map<String, Value>,
    engine: Option<&NativeEngine>,
    errors: &mut Vec<String>,
) -> DomainTransform {
    let mut origin = [0.0f32; 3];
    let mut rotation = [0.0f32, 0.0, 0.0, 1.0];
    let mut touched = false;
    if let Some(value) = get(map, "domain_object") {
        let Some(name) = value.as_str().filter(|name| !name.trim().is_empty()) else {
            errors.push("domain_object must be a non-empty object name".into());
            return DomainTransform::identity();
        };
        touched = true;
        let Some(engine) = engine else {
            errors.push("domain_object requires a scene".into());
            return DomainTransform::identity();
        };
        match engine.find(Kind::Object, name) {
            Ok(handle) => match scene::world_matrix(engine, handle) {
                Ok(matrix) => {
                    let (location, quat_wxyz, _) = super::xform::decompose(matrix);
                    if location.iter().all(|v| v.is_finite())
                        && quat_wxyz.iter().all(|v| v.is_finite())
                    {
                        origin = [
                            location[0] as f32,
                            location[1] as f32,
                            location[2] as f32,
                        ];
                        rotation = [
                            quat_wxyz[1] as f32,
                            quat_wxyz[2] as f32,
                            quat_wxyz[3] as f32,
                            quat_wxyz[0] as f32,
                        ];
                    } else {
                        errors.push(format!("domain_object '{name}' has a non-finite transform"));
                        touched = false;
                    }
                }
                Err(error) => {
                    errors.push(format!("domain_object '{name}': {}", error.message));
                    touched = false;
                }
            },
            Err(_) => {
                errors.push(format!("domain_object '{name}' was not found"));
                touched = false;
            }
        }
    }
    if let Some(value) = get(map, "domain_origin")
        && let Some(v) = collect(vec3(value, "domain_origin"), errors)
    {
        origin = v;
        touched = true;
    }
    let rotation_euler = match (get(map, "rotation"), get(map, "domain_rotation")) {
        (Some(a), Some(b)) if a != b => {
            errors.push("gpu_fluid.rotation conflicts with gpu_fluid.domain_rotation".into());
            None
        }
        (Some(a), _) => collect(vec3(a, "rotation"), errors),
        (None, Some(b)) => collect(vec3(b, "domain_rotation"), errors),
        (None, None) => None,
    };
    let rotation_quat = get(map, "rotation_quat")
        .and_then(|value| collect(vec4(value, "rotation_quat"), errors));
    if rotation_euler.is_some() && rotation_quat.is_some() {
        errors.push("gpu_fluid.rotation conflicts with gpu_fluid.rotation_quat".into());
    }
    let result = if let Some(quat) = rotation_quat.filter(|_| rotation_euler.is_none()) {
        DomainTransform::from_origin_quat_xyzw(origin, quat)
    } else if let Some(euler) = rotation_euler {
        DomainTransform::from_euler_xyz(origin, euler)
    } else if touched {
        DomainTransform::from_origin_quat_xyzw(origin, rotation)
    } else {
        Ok(DomainTransform::identity())
    };
    match result {
        Ok(transform) => transform,
        Err(error) => {
            errors.push(format!("domain transform: {error}"));
            DomainTransform::identity()
        }
    }
}

fn output_name(map: &Map<String, Value>, key: &str) -> Result<String, CommandError> {
    let name: String = option(map, key)?.unwrap_or_else(|| DEFAULT_OUTPUT_OBJECT.to_owned());
    let name = name.trim();
    if name.is_empty() || name.len() > 255 || name.contains('\0') {
        return Err(validation(
            format!("Invalid '{key}'"),
            "Use a non-empty Blender object name (max 255 bytes).",
        ));
    }
    Ok(name.to_owned())
}

fn film_patch(
    value: Option<&Value>,
    preset: Option<ba_fluid_gpu::thin_film::ThinFilmConfig>,
    errors: &mut Vec<String>,
) -> Option<ba_fluid_gpu::thin_film::ThinFilmConfig> {
    let mut fields = match value {
        None => return preset,
        Some(Value::Bool(false)) => return None,
        Some(Value::Bool(true)) => return Some(preset.unwrap_or_default()),
        Some(Value::Object(obj)) => obj.clone(),
        _ => {
            errors.push("thin_film must be a boolean or object".into());
            return None;
        }
    };
    let mut cfg = preset.unwrap_or_default();
    if let Some(mut cap) = fields.remove("capillary") {
        if let Some(props) = cap.as_object_mut() {
            let mut nested = vec![];
            repair_capillary(props, &mut nested);
            cfg.capillary = Some(checked_patch(
                cfg.capillary.unwrap_or_default(),
                props,
                "capillary",
                &mut nested,
            ));
            errors.extend(nested.into_iter().map(|e| format!("thin_film.{e}")));
        } else if cap.is_null() {
            cfg.capillary = None;
        } else {
            errors.push("thin_film.capillary must be an object".into());
        }
    }
    cfg = checked_patch(cfg, &fields, "thin_film", errors);
    errors.extend(cfg.issues());
    Some(cfg)
}

/// The `vdb_dir` / `bfluid_dir` of a plan, resolved for writing. `sequence_dir` is the
/// root of both tracks.
fn cache_dirs(
    paths: &Paths<'_>,
    map: &Map<String, Value>,
    mode: SolverMode,
) -> Result<(Option<PathBuf>, Option<PathBuf>), PathError> {
    let vdb_dir = directory(paths, map, "vdb_dir", true)?;
    let bfluid_dir = directory(paths, map, "bfluid_dir", true)?;
    let sequence = directory(paths, map, "sequence_dir", true)?;
    if sequence.is_some() && bfluid_dir.is_some() {
        return Err(PathError::Request(validation(
            "Conflicting cache directories",
            "Pass sequence_dir or bfluid_dir, not both.",
        )));
    }
    let volume = sequence
        .as_ref()
        .filter(|_| mode != SolverMode::Liquid)
        .cloned();
    let mesh = sequence.filter(|_| mode != SolverMode::Gas);
    Ok((vdb_dir.or(volume), bfluid_dir.or(mesh)))
}

/// Validate the domain and finish the plan.
// The parsed parts of one bake plan, assembled at its single call site.
#[allow(clippy::too_many_arguments)]
fn finish_plan(
    scene: Option<Scene>,
    explicit_colliders: bool,
    explicit_thin_film: bool,
    textures: Option<DataMaps>,
    bake_uv: Option<BakeUv>,
    domain: DomainConfig,
    liquid: Vec<LiquidEmitter>,
    gas: Vec<GasEmitter>,
    colliders: Vec<Collider>,
    thin_film: Option<ba_fluid_gpu::thin_film::ThinFilmConfig>,
    shallow_water: Option<ba_fluid_gpu::shallow_water::ShallowWaterConfig>,
    output_object: String,
    caches: (Option<PathBuf>, Option<PathBuf>),
    map: &Map<String, Value>,
    mut errors: Vec<String>,
) -> Result<GpuFluidPlan, CommandError> {
    let (vdb_dir, bfluid_dir) = caches;
    if vdb_dir.is_some() && domain.mode == SolverMode::Liquid {
        errors.push("vdb_dir needs gas or coupled mode".into());
    }
    if bfluid_dir.is_some() && domain.mode == SolverMode::Gas {
        errors.push("bfluid_dir needs liquid or coupled mode".into());
    }

    let include_velocity = setting(map, "include_velocity", &mut errors).unwrap_or(true);
    let allow_overlap = setting(map, "allow_overlap", &mut errors).unwrap_or(false);
    let sidecar = match get(map, "format").and_then(Value::as_str) {
        Some("obj") => Some(Sidecar::Obj),
        Some("ply") => Some(Sidecar::Ply),
        Some("bfluid") if domain.mode != SolverMode::Gas => None,
        Some("vdb") if domain.mode == SolverMode::Gas => None,
        None if get(map, "format").is_none() => None,
        _ => {
            errors.push("Invalid fluid format: choose bfluid, obj, ply or vdb".into());
            None
        }
    };
    let output = Output {
        include_velocity,
        sidecar,
        layers: setting(map, "layers", &mut errors),
        preroll: setting(map, "preroll", &mut errors).unwrap_or(0),
        stride: setting(map, "stride", &mut errors).unwrap_or(1),
        ..Default::default()
    };
    if output.stride == 0 {
        errors.push("stride must be positive".into());
    }
    let playback = setting(map, "playback", &mut errors);
    if (sidecar.is_some()
        || (playback == Some(Playback::None) && textures.is_none() && bake_uv.is_none()))
        && bfluid_dir.is_none()
        && domain.mode != SolverMode::Gas
    {
        errors.push("Disk export needs a directory: set sequence_dir".into());
    }
    if output
        .layers
        .as_ref()
        .is_some_and(|l| l.contains(&Layer::Vdb))
        && vdb_dir.is_none()
    {
        errors.push("The vdb layer needs vdb_dir or sequence_dir".into());
    }
    if domain.mode == SolverMode::Gas && (sidecar.is_some() || playback == Some(Playback::Keyed)) {
        errors.push("Gas has no mesh playback".into());
    }
    let allow_coarse = setting(map, "allow_coarse", &mut errors).unwrap_or(false);
    let materials = setting(map, "materials", &mut errors).unwrap_or_default();
    let auto_material = setting(map, "auto_material", &mut errors).unwrap_or(true);
    let receivers = match get(map, "receivers") {
        None => None,
        Some(Value::String(name)) if name == "auto" => None,
        Some(Value::Array(_)) => setting(map, "receivers", &mut errors),
        _ => {
            errors.push("receivers must be auto or an array".into());
            None
        }
    };
    if let Err(e) = domain.validate() {
        if errors.is_empty() {
            return Err(fluid_error(e));
        }
        errors.push(e.to_string());
    }
    if !errors.is_empty() {
        return Err(config_errors(errors));
    }
    Ok(GpuFluidPlan {
        scene,
        explicit_colliders,
        explicit_thin_film,
        textures,
        bake_uv,
        domain,
        liquid,
        gas,
        colliders,
        thin_film,
        shallow_water,
        allow_overlap,
        allow_coarse,
        output_object,
        vdb_dir,
        bfluid_dir,
        output,
        playback,
        materials,
        auto_material,
        receivers,
    })
}

/// Canonical high-level scenarios & legacy shorthand scenes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Scene {
    Scenario(bench_scene::ScenarioPreset),
    BloodWallSplat,
    AdhesionProbe,
}

impl Scene {
    fn parse(raw: &str) -> Option<Self> {
        if let Some(preset) = bench_scene::ScenarioPreset::parse(raw) {
            return Some(Self::Scenario(preset));
        }
        Some(match normalize_key(raw).as_str() {
            "bloodwallsplat" | "blood" => Self::BloodWallSplat,
            "adhesionprobe" | "adhesion" => Self::AdhesionProbe,
            _ => return None,
        })
    }

    fn is_gas(self) -> bool {
        matches!(self, Self::Scenario(s) if s.is_gas())
    }

    fn supports(self, mode: SolverMode) -> bool {
        if self.is_gas() {
            mode != SolverMode::Liquid
        } else {
            mode != SolverMode::Gas
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Scenario(s) => s.name(),
            Self::BloodWallSplat => "blood_wall_splat",
            Self::AdhesionProbe => "adhesion_probe",
        }
    }
}

// ---------------------------------------------------------------------------
// Emitters and colliders
// ---------------------------------------------------------------------------

/// Liquid emitters from `gpu_fluid.emitters` (defaults fill every omitted key).
fn liquid_emitters(value: &Value) -> Result<Vec<LiquidEmitter>, CommandError> {
    let items = as_array(value, "emitters")?;
    let mut out = Vec::with_capacity(items.len());
    for (index, item) in items.iter().enumerate() {
        let defaults = json!({
            "id": format!("liquid_emitter_{}", index + 1),
            "initial_velocity": [0.0, 0.0, 0.0],
            "continuous": false,
            "particles_per_cell": 2,
            "start_frame": 0,
            "end_frame": null,
            "jitter": 0.25,
            "enabled": true,
        });
        let filled = with_defaults(defaults, item);
        let tagged = tagged_shape(&filled, &LIQUID_SHAPES, "emitters", index)?;
        out.push(from_json(tagged, "emitters", index)?);
    }
    Ok(out)
}

/// Gas emitters from `gpu_fluid.gas_emitters` (defaults fill every omitted key).
fn gas_emitters(value: &Value) -> Result<Vec<GasEmitter>, CommandError> {
    let items = as_array(value, "gas_emitters")?;
    let mut out = Vec::with_capacity(items.len());
    for (index, item) in items.iter().enumerate() {
        let defaults = json!({
            "id": format!("gas_emitter_{}", index + 1),
            "density": 1.0,
            "temperature_k": 1800.0,
            "fuel": 1.0,
            "speed": 2.0,
            "emission_rate": 1.0,
            "start_frame": 0,
            "end_frame": null,
            "enabled": true,
        });
        let filled = with_defaults(defaults, item);
        let tagged = tagged_shape(&filled, &GAS_SHAPES, "gas_emitters", index)?;
        out.push(from_json(tagged, "gas_emitters", index)?);
    }
    Ok(out)
}

/// Colliders from `gpu_fluid.colliders` (defaults fill every omitted key).
fn colliders_from(value: &Value) -> Result<Vec<Collider>, CommandError> {
    let items = as_array(value, "colliders")?;
    let mut out = Vec::with_capacity(items.len());
    for (index, item) in items.iter().enumerate() {
        let defaults = json!({
            "id": format!("collider_{}", index + 1),
            "linear_velocity": [0.0, 0.0, 0.0],
            "angular_velocity": [0.0, 0.0, 0.0],
            "sticky": false,
            "friction_override": null,
            "adhesion_override": null,
            "enabled": true,
        });
        let filled = with_defaults(defaults, item);
        let tagged = tagged_shape(&filled, &COLLIDER_SHAPES, "colliders", index)?;
        out.push(from_json(tagged, "colliders", index)?);
    }
    Ok(out)
}

/// Overlay `given` onto `defaults` (both must be objects to merge).
fn with_defaults(defaults: Value, given: &Value) -> Value {
    let (Value::Object(mut out), Value::Object(given)) = (defaults, given) else {
        return given.clone();
    };
    for (key, item) in given {
        let merged = match out.get(key) {
            Some(existing) if existing.is_object() && item.is_object() => {
                with_defaults(existing.clone(), item)
            }
            _ => item.clone(),
        };
        out.insert(key.clone(), merged);
    }
    Value::Object(out)
}

/// Rewrite a friendly `{"shape": {"type": "sphere", ...}}` into the crate's
/// externally tagged `{"shape": {"Sphere": {...}}}` form, leaving an already
/// tagged shape alone.
fn tagged_shape(
    value: &Value,
    variants: &[&str],
    key: &str,
    index: usize,
) -> Result<Value, CommandError> {
    let Some(object) = value.as_object() else {
        return Err(validation(
            format!("{key}[{index}] must be an object, got {value}"),
            "Each entry is an object with a shape, e.g. {\"shape\": {\"type\": \"sphere\", \"center\": [0, 0, 1], \"radius\": 0.25}}.",
        ));
    };
    let Some(shape) = object.get("shape").and_then(Value::as_object) else {
        // Missing or malformed shapes are reported by the typed deserialiser.
        return Ok(value.clone());
    };
    let friendly = shape
        .get("type")
        .or_else(|| shape.get("kind"))
        .and_then(Value::as_str)
        .map(str::to_string);
    let (tag, friendly) = match friendly {
        Some(tag) => (tag, true),
        None if shape.len() == 1 => match shape.keys().next() {
            Some(tag) => (tag.clone(), false),
            None => return Ok(value.clone()),
        },
        None => return Ok(value.clone()),
    };
    let fields = if friendly {
        let mut fields = shape.clone();
        fields.remove("type");
        fields.remove("kind");
        fields
    } else {
        // Already externally tagged: the variant's value holds the fields.
        match shape.get(&tag) {
            Some(Value::Object(fields)) => fields.clone(),
            Some(_) | None => return Ok(value.clone()),
        }
    };
    // The friendly Wall and Mesh spellings map to real solver shapes,
    // so the visible receiver and collider cannot silently diverge.
    let alias = if key == "colliders" {
        match normalize_key(&tag).as_str() {
            "wall" if fields.contains_key("half_extents") => Some("Box"),
            "wall" => Some("Plane"),
            "mesh" => Some("TriangleMesh"),
            _ => None,
        }
    } else {
        None
    };
    let Some(variant) = alias.or_else(|| canonical_variant(&tag, variants)) else {
        return Err(validation(
            format!("{key}[{index}]: unknown shape '{tag}'"),
            format!("Use one of {variants:?} (e.g. \"type\": \"sphere\")."),
        ));
    };
    let mut shape = Map::new();
    shape.insert(variant.to_string(), Value::Object(fields));
    let mut out = object.clone();
    out.insert("shape".to_string(), Value::Object(shape));
    Ok(Value::Object(out))
}

/// The shape variant named by `tag`, matched case-, `-`- and `_`-insensitively.
fn canonical_variant<'a>(tag: &str, variants: &[&'a str]) -> Option<&'a str> {
    let key = normalize_key(tag);
    variants
        .iter()
        .copied()
        .find(|variant| normalize_key(variant) == key)
}

/// Lowercase ASCII alphanumerics only, so `crown_ring`, `Crown Ring` and
/// `crownRing` all name the same thing.
fn normalize_key(raw: &str) -> String {
    raw.chars()
        .filter(char::is_ascii_alphanumeric)
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

fn from_json<T: DeserializeOwned>(
    value: Value,
    key: &str,
    index: usize,
) -> Result<T, CommandError> {
    serde_json::from_value(value).map_err(|error| {
        validation(
            format!("{key}[{index}]: {error}"),
            format!("{key}[{index}] takes the ba-fluid-gpu emitter/collider fields, e.g. {{\"shape\": {{\"type\": \"sphere\", \"center\": [0, 0, 1], \"radius\": 0.25}}}}."),
        )
    })
}

// ---------------------------------------------------------------------------
// Presets and modes
// ---------------------------------------------------------------------------

fn parse_mode(raw: &str) -> Result<SolverMode, CommandError> {
    Ok(match normalize_key(raw).as_str() {
        "liquid" => SolverMode::Liquid,
        "gas" => SolverMode::Gas,
        "coupled" => SolverMode::Coupled,
        _ => {
            return Err(validation(
                format!("Unknown fluid mode '{raw}'"),
                "Use mode: \"liquid\", \"gas\" or \"coupled\".",
            ));
        }
    })
}

fn gas_preset(name: &str) -> Option<GasPreset> {
    Some(match normalize_key(name).as_str() {
        "fire" => GasPreset::Fire,
        "smoke" => GasPreset::Smoke,
        "explosion" => GasPreset::Explosion,
        "steam" => GasPreset::Steam,
        _ => return None,
    })
}

fn gas_preset_name(preset: GasPreset) -> &'static str {
    match preset {
        GasPreset::Smoke => "smoke",
        GasPreset::Fire => "fire",
        GasPreset::Explosion => "explosion",
        GasPreset::Steam => "steam",
        GasPreset::Custom => "fire",
    }
}

// ---------------------------------------------------------------------------
// Parameter readers
// ---------------------------------------------------------------------------

/// A present, non-null value of `key`.
fn get<'a>(map: &'a Map<String, Value>, key: &str) -> Option<&'a Value> {
    map.get(key).filter(|value| !value.is_null())
}

fn as_array<'a>(value: &'a Value, key: &str) -> Result<&'a [Value], CommandError> {
    value.as_array().map(Vec::as_slice).ok_or_else(|| {
        validation(
            format!("'{key}' must be an array, got {value}"),
            format!("Pass {key}: [ ... ] or omit it."),
        )
    })
}

fn object_names(value: &Value) -> Result<Vec<String>, CommandError> {
    let items = as_array(value, "objects")?;
    let mut names = Vec::with_capacity(items.len());
    for item in items {
        let Some(name) = item.as_str() else {
            return Err(validation(
                format!("'objects' must contain only strings, got {item}"),
                "Object names are exact Blender object names, e.g. \"FluidGPU\".",
            ));
        };
        if name.trim().is_empty() {
            return Err(validation(
                "'objects' contains an empty object name",
                "Use exact non-empty object names, or omit objects.",
            ));
        }
        names.push(name.to_string());
    }
    Ok(names)
}

fn integer(value: &Value, key: &str) -> Result<i64, CommandError> {
    value.as_i64().ok_or_else(|| {
        validation(
            format!("'{key}' must be an integer, got {value}"),
            "Frames are whole numbers, e.g. frame_start: 1.",
        )
    })
}

fn number(value: &Value, key: &str) -> Result<f32, CommandError> {
    let parsed = value.as_f64().ok_or_else(|| {
        validation(
            format!("'{key}' must be a number, got {value}"),
            format!("{key} is a scalar, e.g. {key}: 24."),
        )
    })?;
    let parsed = parsed as f32;
    if !parsed.is_finite() {
        return Err(validation(
            format!("'{key}' must be finite, got {value}"),
            format!("{key} is a finite scalar, e.g. {key}: 24."),
        ));
    }
    Ok(parsed)
}

fn count(value: &Value, key: &str) -> Result<u32, CommandError> {
    value
        .as_u64()
        .and_then(|n| u32::try_from(n).ok())
        .ok_or_else(|| {
            validation(
                format!("'{key}' must be a non-negative integer, got {value}"),
                format!("{key} is a whole particle/iteration count, e.g. {key}: 500000."),
            )
        })
}

fn vec3(value: &Value, key: &str) -> Result<[f32; 3], CommandError> {
    let items = as_array(value, key)?;
    if items.len() != 3 {
        return Err(validation(
            format!("'{key}' must hold exactly 3 numbers, got {}", items.len()),
            format!("Pass {key}: [x, y, z], e.g. [0.0, 0.0, -9.81]."),
        ));
    }
    let mut out = [0.0f32; 3];
    let mut errors = vec![];
    for (axis, item) in items.iter().enumerate() {
        if let Some(v) = collect(number(item, &format!("{key}[{axis}]")), &mut errors) {
            out[axis] = v;
        }
    }
    if errors.is_empty() {
        Ok(out)
    } else {
        Err(config_errors(errors))
    }
}

fn vec4(value: &Value, key: &str) -> Result<[f32; 4], CommandError> {
    let items = as_array(value, key)?;
    if items.len() != 4 {
        return Err(validation(
            format!("'{key}' must hold exactly 4 numbers, got {}", items.len()),
            format!("Pass {key}: [x, y, z, w] as a unit quaternion."),
        ));
    }
    let mut out = [0.0f32; 4];
    let mut errors = vec![];
    for (axis, item) in items.iter().enumerate() {
        if let Some(v) = collect(number(item, &format!("{key}[{axis}]")), &mut errors) {
            out[axis] = v;
        }
    }
    if errors.is_empty() {
        Ok(out)
    } else {
        Err(config_errors(errors))
    }
}

fn resolution(value: &Value) -> Result<[u32; 3], CommandError> {
    let items = as_array(value, "resolution")?;
    if items.len() != 3 {
        return Err(validation(
            format!(
                "'resolution' must hold exactly 3 integers, got {}",
                items.len()
            ),
            "Pass resolution: [nx, ny, nz], e.g. [80, 80, 80].",
        ));
    }
    let mut out = [0u32; 3];
    let mut errors = vec![];
    for (axis, item) in items.iter().enumerate() {
        if let Some(dimension) = collect(count(item, &format!("resolution[{axis}]")), &mut errors) {
            if !(MIN_GRID_RES..=MAX_GRID_RES).contains(&dimension) {
                errors.push(format!(
                    "resolution[{axis}]={dimension} must be in {MIN_GRID_RES}..={MAX_GRID_RES}"
                ));
            }
            out[axis] = dimension;
        }
    }
    if errors.is_empty() {
        Ok(out)
    } else {
        Err(config_errors(errors))
    }
}

fn directory(
    paths: &Paths<'_>,
    map: &Map<String, Value>,
    key: &str,
    write: bool,
) -> Result<Option<PathBuf>, PathError> {
    let Some(value) = get(map, key) else {
        return Ok(None);
    };
    let Some(raw) = value.as_str() else {
        return Err(PathError::Request(validation(
            format!("'{key}' must be a directory path, got {value}"),
            format!("Pass {key}: \"//fluid_frames\" or an absolute path, or omit it."),
        )));
    };
    let raw = raw.trim();
    if raw.is_empty() {
        return Ok(None);
    }
    paths.resolve(key, raw, write).map(Some)
}

/// Keep the files staged for `dir` where the host allows writing. Staging uses the nearest
/// existing directory above `dir`; when the host refuses that one, as it does while its
/// root does not exist yet, `dir` is created and staging happens inside it.
fn confine_staging(host: &dyn Host, dir: &Path, created: &mut CreatedDirs) -> std::io::Result<()> {
    if host.resolve(&staging_parent(dir)?, true).is_ok() {
        return Ok(());
    }
    created.create(dir)
}

/// The nearest existing directory at or above `dir`, on the volume its files will be on.
fn staging_parent(dir: &Path) -> std::io::Result<PathBuf> {
    let absolute = std::path::absolute(dir)?;
    absolute
        .ancestors()
        .find(|p| p.is_dir())
        .map(Path::to_owned)
        .ok_or_else(|| std::io::Error::other(format!("no output volume for {}", dir.display())))
}

// ---------------------------------------------------------------------------
// Errors and numbers
// ---------------------------------------------------------------------------

fn validation(message: impl Into<String>, hint: impl Into<String>) -> CommandError {
    CommandError::new(ErrorCode::ValidationError, message).with_hint(hint)
}

fn round_ms(ms: f64) -> f64 {
    (ms * 1000.0).round() / 1000.0
}

/// Map a solver failure onto the protocol's error codes, keeping the reason.
fn fluid_error(error: FluidError) -> CommandError {
    let kind = fluid_error_kind(&error);
    let (code, hint) = match &error {
        FluidError::InvalidConfig(_) | FluidError::InvalidGeometry(_) => {
            (ErrorCode::ValidationError, None)
        }
        FluidError::InvalidState(_) => (ErrorCode::InvalidState, None),
        FluidError::Cancelled => (
            ErrorCode::JobCancelled,
            Some("The bake was cancelled; run it again to finish the frame range."),
        ),
        FluidError::MemoryBudgetExceeded { .. } => (
            ErrorCode::ValidationError,
            Some("Lower resolution or max_particles, or raise the domain's memory budget."),
        ),
        FluidError::GpuUnavailable(_) => (
            ErrorCode::InvalidState,
            Some("Run it on a machine with a working Vulkan, Metal or DX12 adapter."),
        ),
        FluidError::GpuExecution(_) => (ErrorCode::InternalError, None),
        FluidError::BufferOverflow { .. } => (
            ErrorCode::InternalError,
            Some("Lower resolution or max_particles so the GPU buffers fit the adapter."),
        ),
        FluidError::Io(_) => (ErrorCode::InternalError, None),
    };
    let mut error = CommandError::new(code, error.to_string())
        .with_details(json!({"source": "ba-fluid-gpu", "kind": kind}));
    if let Some(hint) = hint {
        error = error.with_hint(hint);
    }
    error
}

fn fluid_error_kind(error: &FluidError) -> &'static str {
    match error {
        FluidError::InvalidConfig(_) => "invalid_config",
        FluidError::InvalidState(_) => "invalid_state",
        FluidError::MemoryBudgetExceeded { .. } => "memory_budget_exceeded",
        FluidError::GpuUnavailable(_) => "gpu_unavailable",
        FluidError::GpuExecution(_) => "gpu_execution",
        FluidError::BufferOverflow { .. } => "buffer_overflow",
        FluidError::InvalidGeometry(_) => "invalid_geometry",
        FluidError::Cancelled => "cancelled",
        FluidError::Io(_) => "io",
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing::{self, Session};
    use super::*;
    use ba_fluid_gpu::collider::ColliderShape;
    use ba_fluid_gpu::emitter::{GasEmitterShape, LiquidEmitterShape};

    #[test]
    fn cache_and_map_install_rollback_prunes_only_new_directories() {
        let root = tempfile::tempdir().unwrap();
        let original = root.path().join("frame.vdb");
        std::fs::write(&original, b"original").unwrap();
        let nested = root.path().join("new/sub");
        {
            let mut batch = MapBatch::default();
            for path in [
                original.clone(),
                nested.join("map.png"),
                nested.join(MANIFEST),
            ] {
                let f = tempfile::NamedTempFile::new_in(root.path()).unwrap();
                std::fs::write(f.path(), b"replacement").unwrap();
                batch.staged.push((f.into_temp_path(), path));
            }
            batch.install(true).unwrap();
            assert!(nested.join(MANIFEST).is_file());
            // A playback failure after publication drops the entire batch.
        }
        assert_eq!(std::fs::read(original).unwrap(), b"original");
        assert!(!root.path().join("new").exists());
    }

    #[test]
    fn failed_playback_preserves_a_concurrent_replacement() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("frame.vdb");
        let mut batch = MapBatch::default();
        let temp = tempfile::NamedTempFile::new_in(dir.path()).unwrap();
        batch.staged.push((temp.into_temp_path(), path.clone()));
        batch.install(false).unwrap();
        let other = tempfile::NamedTempFile::new_in(dir.path()).unwrap();
        std::fs::write(other.path(), b"another publisher").unwrap();
        other.persist(&path).unwrap();
        drop(batch);
        assert_eq!(std::fs::read(path).unwrap(), b"another publisher");
    }

    #[test]
    fn failed_map_restore_retains_backup_and_concurrent_file() {
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("depth.png");
        let saved = tempfile::NamedTempFile::new_in(dir.path())
            .unwrap()
            .into_temp_path();
        let original = saved.to_path_buf();
        std::fs::write(&original, b"previous").unwrap();
        // Another writer won the name between backup and installation.
        std::fs::write(&dest, b"concurrent").unwrap();
        let e = MapBatch::restore(saved, &dest, false).unwrap_err();
        assert!(e.to_string().contains(&original.display().to_string()));
        assert_eq!(std::fs::read(&original).unwrap(), b"previous");
        assert_eq!(std::fs::read(&dest).unwrap(), b"concurrent");

        // A later rollback can also be obstructed by a directory.
        let previous = tempfile::NamedTempFile::new_in(dir.path())
            .unwrap()
            .into_temp_path();
        let original = previous.to_path_buf();
        std::fs::write(&original, b"other").unwrap();
        let mut batch = MapBatch::default();
        batch.installed.push(Installed {
            path: dir.path().to_owned(),
            backup: Some(previous),
            identity: file_identity(&dest).unwrap(),
        });
        drop(batch);
        assert_eq!(std::fs::read(original).unwrap(), b"other");
    }

    #[test]
    fn heightfield_map_rollback_and_preflight() {
        let dir = tempfile::tempdir().unwrap();
        let mut session = FluidSession::new();
        session.init_domain(DomainConfig::default()).unwrap();
        let cfg = ba_fluid_gpu::shallow_water::ShallowWaterConfig {
            resolution: [8; 2],
            bed: vec![0.; 64],
            ..Default::default()
        };
        session.attach_shallow_water(cfg.clone()).unwrap();
        let seq = Sequence::new(&session, 1, 3, Output::default()).unwrap();
        assert!(!seq.layers.contains_key(&Layer::Liquid));
        let maps = DataMaps {
            out_dir: dir.path().to_owned(),
            format: DataFormat::Png,
        };
        let previous = dir.path().join("000003.flow.png");
        std::fs::write(&previous, b"previous").unwrap();
        assert!(MapBatch::preflight(&seq, Some(&maps), None, false).is_err());
        let cells = [[0.001, 0.001, 0., 0.]; 64];
        let accum = [0.0f32; 64];
        for overwrite in [false, true] {
            let mut batch = MapBatch::default();
            for frame in 1..=3 {
                batch
                    .writer(dir.path(), maps.format, Some(frame), MapGroup::Textures)
                    .water(&cfg, &cells, &accum)
                    .unwrap();
            }
            assert_eq!(batch.install(overwrite).is_ok(), overwrite);
            // Simulate a later playback or sequence error, even after
            // the last file was installed over an existing map.
            drop(batch);
            assert_eq!(std::fs::read(&previous).unwrap(), b"previous");
            assert_eq!(dir.path().read_dir().unwrap().count(), 1);
        }
        let mut batch = MapBatch::default();
        let mut invalid = cells;
        invalid[7][1] = f32::MAX;
        assert!(
            batch
                .writer(dir.path(), maps.format, None, MapGroup::Textures)
                .water(&cfg, &invalid, &accum)
                .is_err()
        );
        drop(batch);
        assert_eq!(dir.path().read_dir().unwrap().count(), 1);
    }

    #[test]
    fn heightfield_leaf_errors_keep_indices() {
        let e = validation_error(
            json!({"fps":"bad","resolution":[2,3,4],"gravity":["bad",1,2],"thin_film":{"width_m":-1,"height_m":"no","capillary":{"damping_s":-1}},"wetting":{"bake_uv":{"out_dir":42,"resolution":3,"format":"tga"}},
            "shallow_water":{"resolution":[2,"x"],"bed":["x",0],"capillary":{
                "viscosity":"bad","pool":{"radii":[-2,"bad"],"center":["bad",1]},
                "rain":{"rate_mm_hr":-1,"drop_radius_m":"bad","start_frame":0,"end_frame":1},
                "drops":[{"frame":"bad","center":[0,"x"],"radius_m":-1,"impulse_m_s":7},
                    {"frame":2,"center":[0,1],"radius_m":0.002,"volume_ml":-1,"impulse_m_s":0}]}}}),
        );
        for leaf in [
            "fps",
            "gravity",
            "resolution[0]",
            "resolution[1]",
            "bed[0]",
            "pool.radii",
            "pool.center[0]",
            "rain.seed",
            "rain.drop_radius_m",
            "rain.rate_mm_hr",
            "rain.start_frame",
            "drops[0].frame",
            "drops[0].center[1]",
            "drops[0].radius_m",
            "drops[0].impulse_m_s",
            "drops[1].volume_ml",
            "thin_film.width_m",
            "thin_film.height_m",
            "thin_film.capillary.damping_s",
            "wetting.bake_uv.out_dir",
            "wetting.bake_uv.resolution",
            "wetting.bake_uv.format",
        ] {
            assert!(e.message.contains(leaf), "missing {leaf}: {e}");
        }
    }

    #[test]
    fn heightfield_plan_reports_independent_errors() {
        let err = validation_error(json!({"typo":1,"shallow_water":{
            "bed":[0.],"resolution":[3,5],"gravity":-1,"drag_rate":"bad",
            "rain":{"start_frame":0,"end_frame":0,"drop_radius_m":-1,"rate_mm_hr":-2,"seed":1},
            "capillary":{"pool":{"center":[0,0],"radii":[-1,1]},"viscosity":-1},
            "textures":{"out_dir":"foo","format":"jpeg"}
        }}));
        let details = err.details.unwrap();
        for key in [
            "typo",
            "resolution[0]",
            "resolution[1]",
            "bed",
            "gravity",
            "drag_rate",
            "rain.start_frame",
            "rain.rate_mm_hr",
            "rain.drop_radius_m",
            "pool.radii",
            "viscosity",
            "textures",
        ] {
            assert!(
                details["errors"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|e| e.as_str().unwrap().contains(key)),
                "{key}: {details}"
            );
        }
        let p=plan(json!({"shallow_water":{"resolution":[8,8],"bed":vec![0.3;64],
            "capillary":{"pool":{"center":[0,0],"radii":[1000,0.001],"depth_m":0.003}},
            "rain":{"rate_mm_hr":10,"drop_radius_m":0.002,"seed":9,"start_frame":1,"end_frame":9}
        }})).unwrap();
        let cap = p.shallow_water.unwrap().capillary.unwrap();
        assert!(cap.rain.is_some());
        assert_eq!(cap.local_depth_m, Some(0.003));
        for (params, depth) in [(json!({}), None), (json!({"depth_m":0.0015}), Some(0.0015))] {
            let p = plan(
                json!({"shallow_water":{"resolution":[8,8],"bed":vec![0.3;64],
                "base_depth_m":0.0011,"capillary":params}}),
            )
            .unwrap();
            assert_eq!(
                p.shallow_water.unwrap().capillary.unwrap().local_depth_m,
                depth
            );
        }
    }

    fn read_exr(path: &Path) -> Vec<[f32; 3]> {
        exr::prelude::read_first_rgba_layer_from_file(
            path,
            |size, _| vec![vec![[0.; 3]; size.width()]; size.height()],
            |rows, p, (r, g, b, _): (f32, f32, f32, f32)| rows[p.y()][p.x()] = [r, g, b],
        )
        .unwrap()
        .layer_data
        .channel_data
        .pixels
        .into_iter()
        .flatten()
        .collect()
    }

    #[test]
    fn heightfield_raw_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = ba_fluid_gpu::shallow_water::ShallowWaterConfig {
            resolution: [2, 1],
            ..Default::default()
        };
        let state = [[0.000125, 0.00025, -0.0000625, 0.], [0.001, 0., -0.002, 0.]];
        let flow_accum = [0.0005f32, 0.002f32];
        for format in [DataFormat::Png, DataFormat::Exr] {
            let mut batch = MapBatch::default();
            batch
                .writer(dir.path(), format, None, MapGroup::Textures)
                .water(&cfg, &state, &flow_accum)
                .unwrap();
            batch.install(false).unwrap();
            batch.commit();
            let meta: Value = serde_json::from_slice(
                &std::fs::read(dir.path().join(format!("maps.{}.json", format.ext()))).unwrap(),
            )
            .unwrap();
            assert_eq!(meta["color_space"], "raw");
            if format == DataFormat::Png {
                let depth = image::open(dir.path().join("depth.png")).unwrap();
                assert_eq!(depth.as_luma16().unwrap().as_raw(), &[8192, 65535]);
                let wet = image::open(dir.path().join("wetness.png")).unwrap();
                assert_eq!(wet.as_luma16().unwrap().as_raw(), &[28672, 65535]);
                let flow = image::open(dir.path().join("flow.png")).unwrap();
                assert_eq!(
                    flow.as_rgb16().unwrap().as_raw(),
                    &[65535, 24576, 0, 32768, 1, 0]
                );
                assert_eq!(meta["flow"]["scale"][0], json!(2.0f32 / 32767.));
                let accum = image::open(dir.path().join("flow_accum.png")).unwrap();
                assert_eq!(accum.as_luma16().unwrap().as_raw(), &[16384, 65535]);
                assert_eq!(meta["flow_accum"]["scale"][0], json!(0.002f32 / 65535.));
            } else {
                assert_eq!(
                    read_exr(&dir.path().join("depth.exr")),
                    [[0.000125, 0., 0.], [0.001, 0., 0.]]
                );
                assert_eq!(
                    read_exr(&dir.path().join("wetness.exr")),
                    [[0.000125f32 * 3500., 0., 0.], [1., 0., 0.]]
                );
                assert_eq!(
                    read_exr(&dir.path().join("flow.exr")),
                    [[2., -0.5, 0.], [0., -2., 0.]]
                );
                assert_eq!(
                    read_exr(&dir.path().join("flow_accum.exr")),
                    [[0.0005, 0., 0.], [0.002, 0., 0.]]
                );
            }
        }
        for ext in ["png", "exr"] {
            assert!(dir.path().join(format!("maps.{ext}.json")).exists());
        }
    }

    #[test]
    fn heightfield_uv_weld_and_gutter() {
        let dir = tempfile::tempdir().unwrap();
        let plan=plan(json!({"colliders":[{"id":"road","sticky":true,"shape":{"type":"mesh",
            "vertices":[[0,0,1],[0.02,0,1],[0,0.02,1],[0.02,0,1],[0.02,0.02,1],[0,0.02,1]],
            "triangles":[[0,1,2],[3,4,5]]}}],
            "wetting":{"bake_uv":{"out_dir":dir.path(),"resolution":64,
                "corner_uvs":[[[0.25,0.25],[0.75,0.25],[0.25,0.75]],[[0.75,0.25],[0.75,0.75],[0.25,0.75]]]}}
        })).unwrap();
        let mut session = FluidSession::new();
        session.init_domain(plan.domain).unwrap();
        session
            .add_obstacle(plan.colliders.into_iter().next().unwrap())
            .unwrap();
        let engine = super::super::testing::factory();
        let (bake, receiver) = plan.bake_uv.unwrap().bind(&engine, &session).unwrap();
        assert_eq!(receiver, "road");
        let texels = bake.sample(&[[0.001, 0.003, 0., 0.5]; 512]).unwrap();
        assert_eq!(texels[32 * 64 + 7], [0.; 3]);
        for x in 8..56 {
            assert!((texels[32 * 64 + x][0] - 0.5).abs() < 1e-6);
        }
        let mut batch = MapBatch::default();
        batch
            .writer(dir.path(), DataFormat::Exr, None, MapGroup::BakeUv)
            .skin(64, &texels)
            .unwrap();
        batch.install(false).unwrap();
        batch.commit();
        assert_eq!(read_exr(&dir.path().join("wetting.exr")), texels);
    }

    /// Paths of an unsaved document without a host: only `//` and `~` are expanded.
    fn document(blend_file: &str) -> Paths<'_> {
        Paths {
            blend_file,
            host: None,
        }
    }

    fn plan(params: Value) -> Result<GpuFluidPlan, CommandError> {
        gpu_fluid_plan(&document(""), None, &params)
    }

    fn validation_error(params: Value) -> CommandError {
        let error = plan(params).err().expect("expected a validation error");
        assert_eq!(error.code, ErrorCode::ValidationError, "{error:?}");
        error
    }

    #[test]
    fn presets_and_shader_presets_are_pure_data() {
        let presets = presets_json();
        assert_eq!(presets["crate"], "ba-fluid-gpu");
        assert_eq!(presets["liquid_presets"].as_array().map(Vec::len), Some(10));
        assert_eq!(presets["gas_presets"].as_array().map(Vec::len), Some(5));
        assert_eq!(
            presets["adhesion_presets"].as_array().map(Vec::len),
            Some(5)
        );
        assert_eq!(
            presets["shaders"].as_array().map(Vec::len),
            Some(ba_fluid_gpu::shaders::SHADER_COUNT)
        );

        let blood = shader_preset_json("Arterial Blood").unwrap();
        assert_eq!(blood["kind"], "liquid");
        assert_eq!(blood["name"], "arterial_blood");
        assert_eq!(shader_preset_json("fire").unwrap()["kind"], "volume");
        assert_eq!(shader_preset_json("honey").unwrap()["name"], "honey");
        let error = shader_preset_json("lava").unwrap_err();
        assert_eq!(error.code, ErrorCode::ValidationError);
        assert!(error.message.contains("lava"));
        // Neither call above may have created a wgpu instance, adapter or device.
    }

    #[test]
    fn omitted_gpu_fluid_defaults_to_a_resolved_arterial_blood_bake() {
        let plan = plan(Value::Null).unwrap();
        assert_eq!(plan.domain.mode, SolverMode::Liquid);
        assert_eq!(plan.domain.resolution, DEFAULT_RESOLUTION);
        assert!(plan.domain.resolution_warning().is_none());
        assert_eq!(plan.domain.liquid.preset, LiquidPreset::ArterialBlood);
        assert_eq!(plan.domain.boundaries, BoundaryMask::all_closed());
        assert_eq!(plan.domain.fps, 24.0);
        assert_eq!(plan.output_object, "FluidGPU");
        assert!(plan.liquid.is_empty());
        assert!(plan.gas.is_empty());
        assert!(plan.colliders.is_empty());
        assert!(plan.vdb_dir.is_none());
        assert!(plan.bfluid_dir.is_none());
        assert!(plan.output.include_velocity);
    }

    #[test]
    fn preset_and_domain_overrides_reach_the_config() {
        let plan = plan(json!({
            "preset": "Thick Blood",
            "resolution": [32, 24, 16],
            "domain_min": [-2.0, -2.0, 0.0],
            "domain_max": [2.0, 2.0, 4.0],
            "gravity": [0.0, 0.0, -3.5],
            "fps": 48,
            "max_particles": 9000,
        }))
        .unwrap();
        assert_eq!(plan.domain.resolution, [32, 24, 16]);
        assert_eq!(plan.domain.domain_min, [-2.0, -2.0, 0.0]);
        assert_eq!(plan.domain.domain_max, [2.0, 2.0, 4.0]);
        assert_eq!(plan.domain.gravity, [0.0, 0.0, -3.5]);
        assert_eq!(plan.domain.fps, 48.0);
        assert_eq!(plan.domain.liquid.preset, LiquidPreset::ThickBlood);
        assert_eq!(plan.domain.liquid.max_particles, 9_000);
        assert!(plan.domain.liquid.viscosity > 0.3);
    }

    #[test]
    fn named_and_raw_recipes_match_the_solver_and_authenticate_optics() {
        let data = json!({"preset":"blood","viscosity":0.012,"surface_tension":0.045,
            "optics":{"roughness":0.031},"adhesion":{"strength":8.0}});
        let parsed = plan(data).unwrap();
        let mut expected = LiquidRecipe::from_preset(LiquidPreset::ArterialBlood);
        expected.physics.viscosity = 0.012;
        expected.physics.surface_tension = 0.045;
        expected.physics.adhesion.strength = 8.;
        expected.optics.roughness = 0.031;
        assert_eq!(LiquidRecipe::from_domain(&parsed.domain), expected);
        let raw = plan(json!({"viscosity":0.7,"ior":1.44})).unwrap();
        let explicit = plan(json!({"preset":"custom","viscosity":0.7,"ior":1.44})).unwrap();
        assert_eq!(raw.domain, explicit.domain);
        assert_eq!(raw.domain.liquid.preset, LiquidPreset::Custom);
    }

    #[test]
    fn gas_mode_opens_the_top_and_parses_gas_emitters() {
        let plan = plan(json!({
            "mode": "Gas",
            "preset": "smoke",
            "gas_emitters": [{
                "shape": {"type": "sphere", "center": [0.0, 0.0, 1.0], "radius": 0.2},
                "temperature_k": 450.0,
            }],
        }))
        .unwrap();
        assert_eq!(plan.domain.mode, SolverMode::Gas);
        assert_eq!(plan.domain.gas.preset, GasPreset::Smoke);
        assert_eq!(plan.domain.boundaries, BoundaryMask::open_sides_and_top());
        assert_eq!(plan.gas.len(), 1);
        assert!(matches!(plan.gas[0].shape, GasEmitterShape::Sphere { .. }));
        assert_eq!(plan.gas[0].id, "gas_emitter_1");
        assert_eq!(plan.gas[0].temperature_k, 450.0);
        assert_eq!(plan.gas[0].emission_rate, 1.0);
        assert!(plan.gas[0].enabled);
    }

    #[test]
    fn liquid_emitters_accept_friendly_and_serialized_shapes() {
        let plan = plan(json!({
            "emitters": [
                {
                    "shape": {
                        "type": "wall_splat",
                        "origin": [0.0, 0.0, 1.0],
                        "target_normal": [1.0, 0.0, 0.0],
                        "radius": 0.2,
                        "speed": 3.0,
                        "spread_angle_rad": 0.2,
                    },
                },
                {
                    "shape": {"Sphere": {"center": [0.0, 0.0, 1.0], "radius": 0.25}},
                    "jitter": 0.5,
                },
            ],
        }))
        .unwrap();
        assert_eq!(plan.liquid.len(), 2);
        assert!(matches!(
            plan.liquid[0].shape,
            LiquidEmitterShape::WallSplat { .. }
        ));
        assert!(matches!(
            plan.liquid[1].shape,
            LiquidEmitterShape::Sphere { .. }
        ));
        assert_eq!(plan.liquid[0].id, "liquid_emitter_1");
        assert_eq!(plan.liquid[1].jitter, 0.5);
        assert!(!plan.liquid[1].continuous);
        assert_eq!(plan.liquid[1].particles_per_cell, 2);
    }

    #[test]
    fn a_jet_takes_nozzle_keys_and_whitewater_takes_air_shear() {
        let mut hose = plan(json!({
            "preset": "blood",
            "whitewater": {"air_shear": {"rate": 120}},
            "emitters": [{
                "shape": {"type": "jet", "origin": [0, 0, 1], "direction": [1, 0, 0], "radius": 0.1},
                "continuous": true,
                "keyframes": [
                    {"frame": 12, "speed": 20, "turbulence": 0.06},
                    {"frame": 16, "origin": [-0.1, 0, 1], "direction": [1, 0, 0.2], "speed": 24, "spread": 0.01},
                ],
            }],
        }))
        .unwrap();
        let shear = hose.domain.liquid.whitewater.air_shear.unwrap();
        assert_eq!((shear.rate, shear.weber, shear.eject), (120.0, 40.0, 0.12));
        let keys = &mut hose.liquid[0].keyframes;
        assert_eq!(keys[0].turbulence, Some(0.06));
        assert_eq!(keys[1].origin, Some([-0.1, 0.0, 1.0]));
        // A bake of 12.. with two frames of preroll starts its clock at 10:
        // the key of scene frame 12 is the end of the third step.
        shift_keys(keys, 10).unwrap();
        assert_eq!((keys[0].frame, keys[1].frame), (3, 7));
        // The session refuses keys on anything but a jet when it takes the emitter.
        let ball = plan(json!({
            "emitters": [{
                "shape": {"type": "sphere", "center": [0, 0, 1], "radius": 0.1},
                "keyframes": [{"frame": 1, "speed": 2}],
            }],
        }))
        .unwrap();
        let error = ball.liquid[0].validate().unwrap_err().to_string();
        assert!(error.contains("use shape Jet"), "{error}");
        let error = validation_error(json!({"whitewater": {"air_shear": {"speed": 1}}}));
        assert!(error.message.contains("speed"), "{error:?}");
    }

    #[test]
    fn colliders_accept_friendly_shapes_and_fill_defaults() {
        let plan = plan(json!({
            "colliders": [{
                "shape": {"type": "box", "center": [0.7, 0.0, 1.0], "half_extents": [0.15, 0.95, 1.0]},
                "sticky": true,
            }],
        }))
        .unwrap();
        assert_eq!(plan.colliders.len(), 1);
        assert!(matches!(plan.colliders[0].shape, ColliderShape::Box { .. }));
        assert!(plan.colliders[0].sticky);
        assert_eq!(plan.colliders[0].id, "collider_1");
        assert_eq!(plan.colliders[0].linear_velocity, [0.0, 0.0, 0.0]);
        assert!(plan.colliders[0].friction_override.is_none());
    }

    #[test]
    fn keyed_mesh_aliases_share_the_rigid_clock() {
        let colliders = colliders_from(&json!([{
            "shape":{"type":"mesh","vertices":[[0,0,0],[1,0,0],[0,1,0]],"triangles":[[0,1,2]]},
            "sticky":true,
            "keyframes":[{"frame":1,"position":[1,0,0]}, {"frame":3,"translation":[2,0,0],"rotation":[0,0,0,1]}]
        }])).unwrap();
        let mesh = &colliders[0];
        mesh.validate().unwrap();
        assert!(mesh.sticky && matches!(&mesh.shape, ColliderShape::TriangleMesh(_)));
        let pose = mesh.pose(2., 0.5);
        assert_eq!(pose.translation.to_array(), [1.5, 0., 0.]);
        assert_eq!(pose.linear_velocity.to_array(), [1., 0., 0.]);
    }

    #[test]
    fn scenes_build_their_canonical_setup() {
        let blood = plan(json!({"scene": "blood_wall_splat"})).unwrap();
        assert_eq!(blood.domain.mode, SolverMode::Liquid);
        assert_eq!(blood.domain.resolution, SCENE_RESOLUTION);
        assert_eq!(blood.liquid.len(), 3);
        assert_eq!(blood.colliders.len(), 1);
        // The wall splat is the arterial jet: a nozzle at the back of the domain firing
        // (+X) into the sticky glass wall, not a disc lying on the wall itself.
        let splat = blood
            .liquid
            .iter()
            .find(|emitter| emitter.id == "wall_splat_burst")
            .expect("the canonical wall splat emitter");
        let LiquidEmitterShape::Jet {
            origin,
            direction,
            radius,
        } = splat.shape
        else {
            panic!("the wall splat is a Jet, got {:?}", splat.shape);
        };
        assert!(origin[0] < 0.55, "{origin:?} starts behind the wall");
        assert!(direction[0] > 0.0, "{direction:?} fires +X into the wall");
        assert!(radius > 0.0);
        assert!(splat.continuous);
        assert_eq!(splat.end_frame, Some(12));

        let fireball = plan(json!({"scene": "fireball", "resolution": [48, 48, 48]})).unwrap();
        assert_eq!(fireball.domain.mode, SolverMode::Gas);
        assert_eq!(fireball.domain.gas.preset, GasPreset::Explosion);
        assert_eq!(fireball.domain.resolution, [48, 48, 48]);
        assert_eq!(fireball.gas.len(), 1);
        assert_eq!(fireball.colliders.len(), 1);

        let adhesion = plan(json!({"scene": "adhesion_probe", "preset": "ooze"})).unwrap();
        assert_eq!(adhesion.domain.liquid.preset, LiquidPreset::Ooze);
        assert_eq!(adhesion.domain.resolution, [48, 48, 48]);
        assert_eq!(adhesion.liquid.len(), 1);
    }

    #[test]
    fn a_coupled_bake_enables_liquid_meshing() {
        // The fireball scene disables meshing (a gas-only bake has no surface); running it
        // coupled wants the liquid surface, so choosing Coupled turns meshing back on.
        let coupled = plan(json!({"scene": "fireball", "mode": "coupled"})).unwrap();
        assert_eq!(coupled.domain.mode, SolverMode::Coupled);
        assert!(coupled.domain.meshing.enabled);
        let gas = plan(json!({"scene": "fireball"})).unwrap();
        assert_eq!(gas.domain.mode, SolverMode::Gas);
        assert!(!gas.domain.meshing.enabled);
    }

    #[test]
    fn output_object_is_never_a_requested_object_unless_named() {
        // `objects: ["Hero"]` filters what to bake; it is not permission to replace the
        // Hero mesh with the surface, so the surface gets its own object instead.
        let explicit = plan(json!({})).unwrap();
        assert_eq!(explicit.output_object, DEFAULT_OUTPUT_OBJECT);
        assert_eq!(explicit.output_object, "FluidGPU");
        let chosen = plan(json!({"output_object": "Splash"})).unwrap();
        assert_eq!(chosen.output_object, "Splash");
        assert_eq!(
            plan(json!({"output_object": " "}))
                .err()
                .map(|error| error.code),
            Some(ErrorCode::ValidationError)
        );
    }

    #[test]
    fn blend_relative_cache_directories_are_expanded() {
        let request = json!({"mode": "gas", "vdb_dir": "//fluid_cache"});
        let plan = gpu_fluid_plan(&document("/tmp/hero.blend"), None, &request).unwrap();
        assert_eq!(plan.vdb_dir.as_deref(), Some(Path::new("/tmp/fluid_cache")));
        assert!(plan.bfluid_dir.is_none());
        let unsaved = validation_error(request.clone());
        assert_eq!(unsaved.code, ErrorCode::ValidationError);
        assert!(unsaved.message.contains("no .blend file"), "{unsaved:?}");
        // The host decides where a directory lands: a relative one goes under its root and
        // one that leaves the root is refused, naming the key.
        let root = tempfile::tempdir().unwrap();
        let host = super::super::DirectHost::rooted(root.path());
        let rooted = Paths {
            blend_file: "",
            host: Some(&host),
        };
        let plan =
            gpu_fluid_plan(&rooted, None, &json!({"mode": "gas", "vdb_dir": "run/vdb"})).unwrap();
        let expected = host.resolve(Path::new("run/vdb"), true).unwrap();
        assert_eq!(plan.vdb_dir, Some(expected));
        let error = gpu_fluid_plan(&rooted, None, &json!({"sequence_dir": "../elsewhere"}))
            .err()
            .expect("a directory outside the root is refused");
        assert_eq!(error.code, ErrorCode::ValidationError);
        assert!(
            error.message.contains("sequence_dir '../elsewhere'"),
            "{error:?}"
        );
    }

    #[test]
    fn incompatible_modes_and_unknown_values_are_validation_errors() {
        for params in [
            json!({"mode": "plasma"}),
            json!({"mode": "gas", "preset": "arterial_blood"}),
            json!({"mode": "liquid", "preset": "fire"}),
            json!({"scene": "blood_wall_splat", "mode": "gas"}),
            json!({"scene": "fireball", "mode": "liquid"}),
            json!({"scene": "unknown"}),
            json!({"preset": "lava"}),
            json!({"resolution": [7, 64, 64]}),
            json!({"resolution": [64, 64]}),
            json!({"domain_max": [-1.0, 1.0, 2.0]}),
            json!({"gravity": [0.0, 0.0, "down"]}),
            json!({"emitters": [{"shape": {"type": "blob"}}]}),
            json!({"colliders": ["wall"]}),
            json!({"vdb_dir": "/tmp/vdb"}),
            json!({"mode": "gas", "bfluid_dir": "/tmp/cache"}),
            json!({"max_particles": 0}),
        ] {
            validation_error(params);
        }
    }

    #[test]
    fn oriented_domain_and_advanced_features_are_parsed() {
        let parsed = plan(json!({
            "domain_origin": [1.0, 2.0, 3.0],
            "rotation": [0.0, 0.0, 0.0],
            "sparse": {"enabled": true, "ghost_bricks": 2},
            "window": {
                "enabled": true,
                "keyframes": [{"frame": 0, "center": [0.0, 0.0, 1.0]}],
                "sponge_cells": 3,
            },
            "nested": {"enabled": true, "band_cells": 2, "relax_rate": 0.5},
        }))
        .unwrap();
        assert_eq!(parsed.domain.transform.origin, [1.0, 2.0, 3.0]);
        assert!(parsed.domain.liquid.sparse.enabled);
        assert_eq!(parsed.domain.liquid.sparse.ghost_bricks, 2);
        assert!(parsed.domain.window.enabled);
        assert_eq!(parsed.domain.window.sponge_cells, 3);
        assert_eq!(parsed.domain.boundaries, BoundaryMask::open_all());
        assert!(parsed.domain.nested.enabled);
        assert_eq!(parsed.domain.nested.band_cells, 2);
        validation_error(json!({"rotation_quat": [0.0, 0.0, 0.0, 2.0]}));
    }

    #[test]
    fn frame_window_rejects_negative_and_inverted_ranges() {
        assert_eq!(frame_window(1, 24).unwrap(), (24, 1));
        assert_eq!(frame_window(0, 0).unwrap(), (1, 0));
        assert_eq!(frame_window(12, 12).unwrap(), (1, 12));
        for (start, end) in [(-1, 4), (4, 3)] {
            let error = frame_window(start, end).unwrap_err();
            assert_eq!(error.code, ErrorCode::ValidationError);
        }
        // 0..=u32::MAX holds one frame more than a u32 counts, and a frame_end past
        // u32::MAX is outside the solver's clock: both are refused, never wrapped.
        for (start, end) in [(0, i64::from(u32::MAX)), (0, i64::from(u32::MAX) + 1)] {
            let error = frame_window(start, end).unwrap_err();
            assert_eq!(error.code, ErrorCode::ValidationError, "{start}..={end}");
        }
        assert_eq!(
            frame_window(0, i64::from(u32::MAX) - 1).unwrap(),
            (u32::MAX, 0)
        );
    }

    #[test]
    fn emitter_windows_shift_onto_the_bake_range() {
        // A bake over 12..=12 steps session frame 0: a window starting at scene frame
        // 12 emits on that first stepped frame instead of never matching.
        let mut start = 12u32;
        let mut end = Some(12u32);
        assert!(shift_window(&mut start, &mut end, 12));
        assert_eq!((start, end), (0, Some(0)));

        let mut start = 10;
        let mut end = Some(11);
        assert!(shift_window(&mut start, &mut end, -9));
        assert_eq!((start, end), (19, Some(20)));

        // A window that had already closed before the range emits on nothing.
        let mut start = 2u32;
        let mut end = Some(5u32);
        assert!(!shift_window(&mut start, &mut end, 6));

        // An open-ended window keeps its length, clamped onto the first baked frame.
        let mut start = 3u32;
        let mut end = None;
        assert!(shift_window(&mut start, &mut end, 1));
        assert_eq!((start, end), (2, None));
    }

    #[test]
    fn layers_inherit_preset_values_and_reject_typos() {
        let p = plan(json!({"scene":"swamp_plunge","shallow_water":{"resolution":[32,64]},"layers":["shallow_water"]})).unwrap();
        let cfg = p.shallow_water.unwrap();
        assert_eq!(cfg.resolution, [32, 64]);
        assert_eq!(
            cfg.drag_rate,
            ba_fluid_gpu::shallow_water::ShallowWaterConfig::swamp_plunge().drag_rate
        );
        assert_eq!(p.output.layers, Some(vec![Layer::ShallowWater]));
        for invalid in [
            json!({"layers":["rivulets"]}),
            json!({"thin_film":{"viscosyty":0.07}}),
            json!({"meshing":{"surface_scal":2}}),
            json!({"whitewater":{"life_time":1.0}}),
            json!({"presure_iters":30}),
            json!({"scene":"lake_splash","scenario":"fireball"}),
            json!({"playback":"movie"}),
        ] {
            assert_eq!(validation_error(invalid).code, ErrorCode::ValidationError);
        }
    }

    #[test]
    fn automatic_receivers_are_the_default_and_explicit_lists_replace_them() {
        let wall = json!({"shape":{"type":"wall","normal":[0,0,1],"offset":0},"sticky":true});
        for cfg in [
            json!({"colliders":[wall]}),
            json!({"colliders":[wall],"receivers":"auto","thin_film":true}),
        ] {
            let p = plan(cfg).unwrap();
            assert!(p.receivers.is_none());
            assert!(matches!(p.colliders[0].shape, ColliderShape::Plane { .. }));
        }
        assert!(
            plan(json!({"receivers":[]}))
                .unwrap()
                .receivers
                .unwrap()
                .is_empty()
        );
        let p = plan(json!({"receivers":[{"collider":"floor","face":"+z","resolution":[80,160]}]}))
            .unwrap();
        assert_eq!(p.receivers.unwrap()[0].resolution, [80, 160]);
        assert!(
            validation_error(json!({"receivers":"all"}))
                .message
                .contains("receivers")
        );
    }

    #[test]
    fn heightfield_feedback_plan_parsing_and_validation() {
        // 1. Dry sloped bed (local_depth_m: 0) + localized pool (pool.depth_m: 0.05).
        let bed: Vec<f32> = (0..64).map(|i| -0.03 * (i % 8) as f32).collect();
        let p = plan(json!({
            "shallow_water": {
                "resolution": [8, 8],
                "origin_xy": [0, 0],
                "size_xy": [8, 8],
                "surface_z": 0,
                "base_depth_m": 0,
                "bed": bed,
                "local_depth_m": 0,
                "capillary": {
                    "pool": { "center": [2, 4], "radii": [1.5, 1.5], "depth_m": 0.05 }
                }
            }
        }))
        .unwrap();
        let cap = p.shallow_water.unwrap().capillary.unwrap();
        assert_eq!(cap.local_depth_m, Some(0.0));
        assert_eq!(cap.pool.unwrap().depth_m, Some(0.05));

        // Ambiguous nonzero base_depth_m + local_depth_m must be rejected cleanly.
        let err = validation_error(json!({
            "shallow_water": {
                "resolution": [8, 8],
                "base_depth_m": 0.1,
                "local_depth_m": 0.0
            }
        }));
        assert!(
            err.message
                .contains("base_depth_m conflicts with local_depth_m"),
            "{err}"
        );

        // 2. Pool radii on 153.6 x 22.2 m and 320 x 320 m sheets accept 120 m / 150 m / 1000 m.
        for (size_xy, radii) in [
            ([153.6, 22.2], [119.99, 20.0]),
            ([153.6, 22.2], [120.0, 20.0]),
            ([320.0, 320.0], [150.0, 150.0]),
            ([320.0, 320.0], [1000.0, 1000.0]),
        ] {
            assert!(
                plan(json!({
                    "shallow_water": {
                        "resolution": [16, 16],
                        "size_xy": size_xy,
                        "capillary": {
                            "pool": { "center": [0, 0], "radii": radii, "depth_m": 0.01 }
                        }
                    }
                }))
                .is_ok(),
                "expected size_xy={size_xy:?} radii={radii:?} to validate"
            );
        }

        // 3. Sinks, warmup_steps / settle_steps alias, and rain.total_depth_mm.
        let p = plan(json!({
            "shallow_water": {
                "resolution": [16, 16],
                "settle_steps": 32,
                "sinks": [
                    { "center": [1.0, 2.0], "radius_m": 0.25 },
                    { "center": [3.0, 2.0], "radius_m": 0.3, "rate_m_s": 0.02 }
                ],
                "rain": { "total_depth_mm": 10.0, "seed": 5 }
            }
        }))
        .unwrap();
        let sw = p.shallow_water.unwrap();
        assert_eq!(sw.warmup_steps, 32);
        assert_eq!(sw.sinks.len(), 2);
        assert_eq!(sw.sinks[0].rate_m_s, None);
        assert_eq!(sw.sinks[1].rate_m_s, Some(0.02));
        let rain = sw.capillary.unwrap().rain.unwrap();
        assert_eq!(rain.total_depth_mm, Some(10.0));
        assert_eq!((rain.start_frame, rain.end_frame), (1, 32));

        // Conflict checks for settle_steps+warmup_steps, total_depth_mm+rate_mm_hr, and bad sinks.
        assert!(
            validation_error(json!({
                "shallow_water": { "warmup_steps": 4, "settle_steps": 4 }
            }))
            .message
            .contains("settle_steps conflicts with warmup_steps")
        );
        assert!(
            validation_error(json!({
                "shallow_water": {
                    "rain": { "rate_mm_hr": 10, "total_depth_mm": 5 }
                }
            }))
            .message
            .contains("total_depth_mm conflicts with rate_mm_hr")
        );
        let sink_err = validation_error(json!({
            "shallow_water": {
                "sinks": [{ "center": [0, 0], "radius_m": -1, "rate_m_s": 0 }]
            }
        }));
        assert!(sink_err.message.contains("sinks[0].radius_m"), "{sink_err}");
        assert!(sink_err.message.contains("sinks[0].rate_m_s"), "{sink_err}");

        // 4. wetting.bake_uv accepts receiver alias and rejects mismatch with object.
        let p = plan(json!({
            "scenario": "wall_splat_rivulets",
            "wetting": {
                "bake_uv": {
                    "out_dir": "/tmp/wet",
                    "format": "png",
                    "resolution": 128,
                    "receiver": "Wall"
                }
            }
        }))
        .unwrap();
        assert_eq!(p.bake_uv.unwrap().receiver.as_deref(), Some("Wall"));
        assert!(
            validation_error(json!({
                "wetting": {
                    "bake_uv": {
                        "out_dir": "/tmp/wet",
                        "resolution": 64,
                        "object": "Wall",
                        "receiver": "Other"
                    }
                }
            }))
            .message
            .contains("receiver conflicts with object")
        );

        // 5. P1-1 & P2-1 regressions: start_frame > warmup_steps, start_frame > 1 without warmup,
        // and explicit JSON nulls on optional fields must not produce bogus errors.
        let p_later = plan(json!({
            "shallow_water": {
                "resolution": [8, 8],
                "warmup_steps": 10,
                "rain": { "total_depth_mm": 5.0, "start_frame": 15, "end_frame": null },
                "sinks": [{ "center": [0, 0], "radius_m": 0.2, "rate_m_s": null }],
                "capillary": { "pool": { "center": [0, 0], "radii": [1, 1], "depth_m": null } }
            }
        }))
        .unwrap();
        let rain_later = p_later
            .shallow_water
            .unwrap()
            .capillary
            .unwrap()
            .rain
            .unwrap();
        assert_eq!((rain_later.start_frame, rain_later.end_frame), (15, 15));

        let p_no_warmup = plan(json!({
            "shallow_water": {
                "resolution": [8, 8],
                "rain": { "total_depth_mm": 3.0, "start_frame": 5 }
            }
        }))
        .unwrap();
        let rain_nw = p_no_warmup
            .shallow_water
            .unwrap()
            .capillary
            .unwrap()
            .rain
            .unwrap();
        assert_eq!((rain_nw.start_frame, rain_nw.end_frame), (5, 5));

        // 6. P1-2 regressions: two sticky mesh colliders stay ambiguous; non-sticky mesh does not mask sticky mesh.
        let tri_mesh = |id: &str, sticky: bool| {
            json!({
                "id": id,
                "sticky": sticky,
                "shape": {
                    "type": "mesh",
                    "vertices": [[0,0,1],[0.2,0,1],[0,0.2,1]],
                    "triangles": [[0,1,2]]
                }
            })
        };
        let mut p_ambig = plan(json!({
            "colliders": [tri_mesh("A", true), tri_mesh("B", true)],
            "wetting": { "bake_uv": { "out_dir": "/tmp/wet", "resolution": 32 } }
        }))
        .unwrap();
        let err = p_ambig
            .bake_uv
            .as_mut()
            .unwrap()
            .resolve_scene_receiver(
                &super::super::testing::factory(),
                &p_ambig.domain,
                &p_ambig.output_object,
                p_ambig.scene,
                p_ambig.explicit_colliders,
                p_ambig.explicit_thin_film,
                &p_ambig.liquid,
                &mut p_ambig.colliders,
                &mut p_ambig.thin_film,
            )
            .unwrap_err();
        assert!(err.message.contains("ambiguous receiver"), "{err:?}");

        let mut p_mixed = plan(json!({
            "colliders": [tri_mesh("Funnel", false), tri_mesh("Receiver", true)],
            "wetting": { "bake_uv": { "out_dir": "/tmp/wet", "resolution": 32 } }
        }))
        .unwrap();
        p_mixed
            .bake_uv
            .as_mut()
            .unwrap()
            .resolve_scene_receiver(
                &super::super::testing::factory(),
                &p_mixed.domain,
                &p_mixed.output_object,
                p_mixed.scene,
                p_mixed.explicit_colliders,
                p_mixed.explicit_thin_film,
                &p_mixed.liquid,
                &mut p_mixed.colliders,
                &mut p_mixed.thin_film,
            )
            .unwrap();
    }

    /// The smallest liquid bake: a water drop falling in a one-metre box.
    fn splash(extra: Value) -> Value {
        let mut params = json!({"preset": "water", "resolution": [40, 40, 40], "fps": 60,
            "domain_min": [-0.5, -0.5, 0.0], "domain_max": [0.5, 0.5, 1.0],
            "max_particles": 20000,
            "emitters": [{"shape": {"type": "sphere", "center": [0, 0, 0.7], "radius": 0.1},
                "initial_velocity": [0, 0, -3], "start_frame": 1}]});
        for (key, value) in extra.as_object().unwrap() {
            params[key] = value.clone();
        }
        params
    }

    fn files(dir: &Path) -> BTreeMap<String, Vec<u8>> {
        std::fs::read_dir(dir)
            .unwrap()
            .map(|entry| {
                let entry = entry.unwrap();
                (
                    entry.file_name().to_string_lossy().into_owned(),
                    std::fs::read(entry.path()).unwrap(),
                )
            })
            .collect()
    }

    #[test]
    fn a_liquid_solve_writes_a_readable_cache_and_leaves_the_scene_alone() {
        if !testing::gpu() {
            return;
        }
        let root = tempfile::tempdir().unwrap();
        let mut session = Session::rooted(testing::factory(), root.path());
        let before = session.engine.exact_save().to_vec();
        let request = splash(json!({"frames": 4, "sequence_dir": "cache", "playback": "none"}));
        let result = session.run("fluid.solve", request.clone()).unwrap();
        assert_eq!(session.engine.exact_save(), before);
        assert_eq!(result["count"], 1);
        assert_eq!(result["solver"], "GPU");
        assert_eq!(result["total_frames"], 4);
        assert_eq!(result["baked"][0]["objects"], json!([]));
        assert_eq!(result["baked"][0]["kind"], "FLUID");
        let details = &result["gpu_fluid"];
        assert_eq!(details["playback"], "none");
        assert_eq!(details["mode"], "liquid");
        assert_eq!(details["layers"]["liquid"]["frames"], 4);
        assert_eq!(details["steps"], 4);
        assert!(
            details["liquid"]["particles_peak"].as_u64().unwrap() > 100,
            "{}",
            details["liquid"]
        );
        assert!(details["adapter"]["name"].is_string());

        let dir = root.path().join("cache");
        assert_eq!(details["sequence_dir"], json!(dir));
        assert_eq!(details["manifest"], json!(dir.join(MANIFEST)));
        let sequence = Sequence::open(&dir).unwrap();
        sequence.verify(&dir, None).unwrap();
        // Water carries whitewater, so the take has a spray track beside the surface.
        assert_eq!(
            sequence.layers.keys().copied().collect::<Vec<_>>(),
            [Layer::Liquid, Layer::Spray]
        );
        for track in sequence.layers.values() {
            let frames: Vec<u32> = track.iter().map(|sample| sample.frame).collect();
            assert_eq!(frames, [1, 2, 3, 4]);
        }
        let take = synthetic::read(&dir);
        assert!(take.liquid.iter().all(|frame| frame.triangles.len() > 20));
        for frame in &take.liquid {
            let cache =
                ba_fluid_gpu::export::read_bfluid_file(&dir.join(Layer::Liquid.file(frame.frame)))
                    .unwrap();
            assert_eq!(cache.frame, frame.frame);
            assert_eq!(cache.mesh.positions, frame.positions);
        }
        let mut expected = vec![MANIFEST.to_owned()];
        for frame in 1..=4 {
            for stem in ["frame", "spray"] {
                expected.push(format!("{stem}_{frame:04}.bfluid"));
                expected.push(format!("{stem}_{frame:04}.scalars"));
            }
        }
        expected.sort();
        assert_eq!(files(&dir).into_keys().collect::<Vec<_>>(), expected);

        // overwrite: false keeps a complete cache and reports it skipped.
        let kept = files(&dir);
        let mut again = request.clone();
        again["overwrite"] = json!(false);
        let skipped = session.run("fluid.solve", again.clone()).unwrap();
        assert_eq!(skipped["count"], 0);
        assert_eq!(skipped["total_frames"], 0);
        assert_eq!(skipped["skipped"][0]["reason"], "already_baked");
        assert_eq!(skipped["gpu_fluid"]["layers"]["liquid"]["frames"], 4);
        assert_eq!(files(&dir), kept);
        // Another recipe over that cache is refused instead of mixed in.
        again["preset"] = json!("honey");
        let error = session.run("fluid.solve", again).unwrap_err();
        assert_eq!(error.code, ErrorCode::ValidationError);
        assert!(error.message.contains("does not match"), "{error:?}");
        assert_eq!(files(&dir), kept);

        // The same request solves to the same surface on one device, but not to the same
        // bytes: the mesher numbers its vertices in the order the GPU compacts them, and
        // coordinates differ in their last bit. Counts, sorted positions and the enclosed
        // volume agree.
        let mut second = request.clone();
        second["sequence_dir"] = json!("again");
        session.run("fluid.solve", second).unwrap();
        let repeat = synthetic::read(&root.path().join("again"));
        let volume = |frame: &synthetic::Frame| -> f64 {
            frame
                .triangles
                .iter()
                .map(|tri| {
                    let [a, b, c] =
                        tri.map(|v| glam::Vec3::from(frame.positions[v as usize]).as_dvec3());
                    a.dot(b.cross(c)) / 6.0
                })
                .sum()
        };
        for (first, second) in take.liquid.iter().zip(&repeat.liquid) {
            let mut a = first.positions.clone();
            let mut b = second.positions.clone();
            a.sort_by(|x, y| x.partial_cmp(y).unwrap());
            b.sort_by(|x, y| x.partial_cmp(y).unwrap());
            let worst = a
                .iter()
                .zip(&b)
                .flat_map(|(x, y)| (0..3).map(|i| (x[i] - y[i]).abs()))
                .fold(0.0f32, f32::max);
            let frame = first.frame;
            assert_eq!(a.len(), b.len(), "frame {frame}");
            assert_eq!(
                first.triangles.len(),
                second.triangles.len(),
                "frame {frame}"
            );
            assert!(worst < 1e-6, "frame {frame}: {worst}");
            let (v1, v2) = (volume(first), volume(second));
            assert!(
                v1 > 1e-3 && (v1 / v2 - 1.0).abs() < 1e-6,
                "frame {frame}: {v1} {v2}"
            );
        }

        // Mesh sidecars ride along with the cache and are part of its manifest.
        let mut sidecars = request.clone();
        sidecars["sequence_dir"] = json!("obj");
        sidecars["format"] = json!("obj");
        sidecars["frames"] = json!(2);
        session.run("fluid.solve", sidecars).unwrap();
        let dir = root.path().join("obj");
        Sequence::open(&dir).unwrap().verify(&dir, None).unwrap();
        let obj = std::fs::read_to_string(dir.join("frame_0002.obj")).unwrap();
        assert!(obj.lines().filter(|line| line.starts_with("v ")).count() > 20);
        assert_eq!(session.engine.exact_save(), before);
    }

    #[test]
    fn shallow_water_solve_and_seek_carry_all_point_attributes() {
        if !testing::gpu() {
            return;
        }
        let root = tempfile::tempdir().unwrap();
        let mut session = Session::rooted(testing::factory(), root.path());
        session
            .run(
                "fluid.solve",
                json!({
                    "frames": 2, "output_object": "Water", "sequence_dir": "water-cache",
                    "playback": "none", "layers": ["shallow_water"],
                    "shallow_water": {
                        "resolution": [24, 24], "origin_xy": [-0.12, -0.12],
                        "size_xy": [0.24, 0.24], "surface_z": 0.01, "base_depth_m": 0.01,
                        "capillary": {
                            "rain": { "rate_mm_hr": 200.0, "drop_radius_m": 0.002,
                                "seed": 3, "start_frame": 1, "end_frame": 2 },
                            "drops": [{
                                "frame": 1, "center": [0.0, 0.0], "radius_m": 0.03,
                                "impulse_m_s": -1.5, "volume_ml": 0.05
                            }]
                        }
                    }
                }),
            )
            .unwrap();
        let seek = session
            .run(
                "fluid.load_sequence_frame",
                json!({
                    "sequence_dir": "water-cache", "frame": 2,
                    "layer": "shallow_water", "object": "Seek"
                }),
            )
            .unwrap();
        assert!(seek["vertices"].as_u64().unwrap() > 0, "{seek}");
        assert!(seek["triangles"].as_u64().unwrap() > 0, "{seek}");
        let attributes = seek["attributes"].as_array().unwrap();
        for name in ["thickness", "wet_mask", "height", "foam", "velocity", "custom_normal"] {
            assert!(
                attributes.iter().any(|attr| attr == name),
                "missing attribute {name}: {seek}"
            );
        }
        for frame in [1u32, 2, 1] {
            let result = session
                .run(
                    "fluid.load_sequence_frame",
                    json!({
                        "sequence_dir": "water-cache", "frame": frame,
                        "layer": "shallow_water", "object": "Seek"
                    }),
                )
                .unwrap();
            assert!(result["vertices"].as_u64().unwrap() > 0, "{result}");
            let attrs = result["attributes"].as_array().unwrap();
            for name in ["thickness", "wet_mask", "height", "foam", "velocity", "custom_normal"] {
                assert!(attrs.iter().any(|attr| attr == name), "frame {frame} missing {name}: {result}");
            }
        }
    }

    #[test]
    fn spray_frames_seek_as_3d_droplets_with_attributes() {
        if !testing::gpu() {
            return;
        }
        let root = tempfile::tempdir().unwrap();
        let mut session = Session::rooted(testing::factory(), root.path());
        session
            .run(
                "fluid.solve",
                json!({
                    "preset": "water", "resolution": [40, 40, 40], "fps": 60,
                    "domain_min": [-0.5, -0.5, 0.0],
                    "domain_max": [0.5, 0.5, 1.0],
                    "max_particles": 20000,
                    "emitters": [{
                        "shape": {"type": "sphere", "center": [0, 0, 0.28], "radius": 0.08},
                        "initial_velocity": [0, 0, -12], "start_frame": 1
                    }],
                    "whitewater": {"air_shear": {"rate": 160, "weber": 40, "eject": 0.2}},
                    "frames": 4, "sequence_dir": "spray", "playback": "none"
                }),
            )
            .unwrap();
        let take = synthetic::read(&root.path().join("spray"));
        let frame = take
            .spray
            .iter()
            .find(|frame| !frame.triangles.is_empty())
            .expect("a solved spray frame");
        assert_eq!(frame.triangles.len() % 8, 0);
        let result = session
            .run(
                "fluid.load_sequence_frame",
                json!({"sequence_dir": "spray", "layer": "spray",
                    "frame": frame.frame, "object": "Drops"}),
            )
            .unwrap();
        assert_eq!(result["vertices"], frame.positions.len());
        assert_eq!(result["triangles"], frame.triangles.len());
        assert!(frame.positions.len() >= 6);
        let attributes = result["attributes"].as_array().unwrap();
        for name in ["velocity", "radius", "age", "lifetime", "kind", "slot"] {
            assert!(
                attributes.iter().any(|attr| attr == name),
                "{name}: {result}"
            );
        }
        let handle = session.engine.find(Kind::Object, "Drops").unwrap();
        let carried = session.engine.mesh_attributes(handle).unwrap();
        for name in ["velocity", "radius", "age", "lifetime", "kind", "slot"] {
            let attribute = carried
                .iter()
                .find(|attribute| attribute.name == name)
                .unwrap_or_else(|| panic!("missing {name}: {carried:?}"));
            assert_eq!(attribute.len, frame.positions.len());
            assert_eq!(attribute.domain, "POINT");
        }
        synthetic::assert_geometry(&session.engine, "Drops", frame);
        let slot = session.engine.material_slots(handle).unwrap()[0].expect("droplet material");
        let name = session.engine.value(slot).unwrap().id_name().to_owned();
        assert!(name.starts_with("BA drops p1 · "), "{name}");
        let distance = |a: [f32; 3], b: [f32; 3]| {
            ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
        };
        let along = distance(frame.positions[0], frame.positions[1]);
        let across = distance(frame.positions[2], frame.positions[3]);
        assert!(along >= across, "{along} < {across}");
        assert!(
            along > 2.0 * 0.001,
            "spray droplets keep a 3D radius: {along}"
        );
        // Seeking a different frame changes the topology and attributes together.
        let other = take
            .spray
            .iter()
            .find(|other| other.positions.len() != frame.positions.len())
            .unwrap_or(frame);
        let result = session
            .run(
                "fluid.load_sequence_frame",
                json!({"sequence_dir": "spray", "layer": "spray",
                    "frame": other.frame, "object": "Drops"}),
            )
            .unwrap();
        assert_eq!(result["vertices"], other.positions.len());
        let carried = session.engine.mesh_attributes(handle).unwrap();
        for name in ["radius", "age", "lifetime", "kind", "slot"] {
            let attribute = carried
                .iter()
                .find(|attribute| attribute.name == name)
                .unwrap();
            assert_eq!(attribute.len, other.positions.len());
        }
    }

    #[test]
    fn rain_solve_writes_a_rain_cache_and_publishes_its_layers() {
        if !testing::gpu() {
            return;
        }
        let root = tempfile::tempdir().unwrap();
        let mut session = Session::rooted(testing::factory(), root.path());
        let before = session.engine.exact_save().to_vec();
        let mut request = json!({
            "scenario": "rain", "frames": 2, "frame_start": 1,
            "output_object": "Rain", "sequence_dir": "rain-cache",
            "rain": {
                "preset": "steady_rain", "drops": 128, "fps": 24,
                "rate_mm_hr": 10.0, "min_mm": 1.0, "max_mm": 2.0,
                "wind": [0.0, 1.0], "gust": 0.0, "shear": 0.0,
                "domain_min": [-2.0, -2.0, 0.0], "domain_max": [2.0, 2.0, 3.0],
                "puddle": {
                    "resolution": 32, "center": [0.0, 0.0], "radius": [0.7, 0.6],
                    "preroll_frames": 1, "depth_mm": 5.0, "shape_noise": 0.1,
                    "wet_rim_m": 0.05
                },
                "surface_drops": {
                    "preset": "glass_rain", "origin": [-0.5, 0.5, 0.4],
                    "width_m": 0.8, "height_m": 0.6, "count": 64, "sliding": 8,
                    "min_mm": 0.5, "max_mm": 2.0, "subdivisions": 8,
                    "preroll_frames": 1
                }
            }
        });
        let result = session.run("fluid.solve", request.clone()).unwrap();
        assert_eq!(result["solver"], "GPU");
        assert_eq!(result["gpu_fluid"]["mode"], "rain");
        assert_eq!(result["gpu_fluid"]["playback"], "keyed");
        assert_eq!(result["gpu_fluid"]["layers"]["rain"]["frames"], 2);
        assert_eq!(result["gpu_fluid"]["layers"]["shallow_water"]["frames"], 2);
        let objects = result["baked"][0]["objects"].as_array().unwrap();
        assert!(
            objects.contains(&json!("Rain.shallow_water.0001")),
            "{objects:?}"
        );
        assert!(
            objects.contains(&json!("Rain.shallow_water.0002")),
            "{objects:?}"
        );
        let dir = root.path().join("rain-cache");
        assert!(dir.join(RAIN_MANIFEST).is_file());
        assert!(dir.join("rain_0001.bin").is_file());
        assert!(dir.join("rain_0002.bin").is_file());
        let sequence = RainSequence::open(&dir).unwrap();
        assert_eq!((sequence.first, sequence.last), (1, 2));
        sequence.load(&dir, 1).unwrap();
        sequence.load(&dir, 2).unwrap();

        // Overwrite off keeps the same cache and reports it skipped.
        request["overwrite"] = json!(false);
        let skipped = session.run("fluid.solve", request).unwrap();
        assert_eq!(skipped["count"], 0);
        assert_eq!(skipped["skipped"][0]["reason"], "already_baked");
        assert_eq!(skipped["gpu_fluid"]["mode"], "rain");

        // A native seek of the puddle carries every receiver attribute.
        let seek = session
            .run(
                "fluid.load_sequence_frame",
                json!({
                    "sequence_dir": "rain-cache", "frame": 2,
                    "layer": "shallow_water", "object": "Puddle"
                }),
            )
            .unwrap();
        assert_eq!(seek["layer"], "shallow_water");
        assert!(seek["vertices"].as_u64().unwrap() > 0);
        assert!(seek["triangles"].as_u64().unwrap() > 0);
        assert_eq!(
            seek["attributes"],
            json!([
                "custom_normal",
                "velocity",
                "height",
                "foam",
                "thickness",
                "wet_mask",
                "rain_rim"
            ])
        );
        let handle = session.engine.find(Kind::Object, "Puddle").unwrap();
        let carried: Vec<String> = session
            .engine
            .mesh_attributes(handle)
            .unwrap()
            .into_iter()
            .map(|attribute| attribute.name)
            .collect();
        for name in ["thickness", "wet_mask", "height", "foam", "rain_rim"] {
            assert!(
                carried.iter().any(|found| found == name),
                "{name}: {carried:?}"
            );
        }
        let drops = session
            .run(
                "fluid.load_sequence_frame",
                json!({
                    "sequence_dir": "rain-cache", "frame": 1,
                    "layer": "surface_drops", "object": "Glass"
                }),
            )
            .unwrap();
        assert_eq!(drops["layer"], "surface_drops");
        assert!(drops["triangles"].as_u64().unwrap() > 0);
        assert_eq!(
            drops["attributes"],
            json!([
                "custom_normal",
                "rain_clear",
                "rain_path_m",
                "material_index"
            ])
        );
        let handle = session.engine.find(Kind::Object, "Glass").unwrap();
        let carried: Vec<String> = session
            .engine
            .mesh_attributes(handle)
            .unwrap()
            .into_iter()
            .map(|attribute| attribute.name)
            .collect();
        for name in ["rain_clear", "rain_path_m", "material_index"] {
            assert!(
                carried.iter().any(|found| found == name),
                "{name}: {carried:?}"
            );
        }
        let slots = session.engine.material_slots(handle).unwrap();
        assert_eq!(slots.iter().filter(|slot| slot.is_some()).count(), 4);
        // The cache imports as a keyed take too.
        let imported = session
            .run(
                "fluid.import_sequence",
                json!({"sequence_dir": "rain-cache", "output_object": "Imported"}),
            )
            .unwrap();
        assert_eq!(imported["frame_start"], 1);
        assert_eq!(imported["frame_end"], 2);
        assert!(imported["uploads"].as_u64().unwrap() >= 2);
        let _ = before;
    }

    #[test]
    fn playback_publishes_the_cache_exactly() {
        if !testing::gpu() {
            return;
        }
        let root = tempfile::tempdir().unwrap();
        let mut session = Session::rooted(testing::factory(), root.path());

        // last: the final sample, in one object that carries the look.
        let result = session
            .run(
                "fluid.solve",
                splash(
                    json!({"frames": 4, "sequence_dir": "last", "playback": "last",
                    "output_object": "Splash"}),
                ),
            )
            .unwrap();
        assert_eq!(result["baked"][0]["objects"], json!(["Splash"]));
        assert_eq!(result["gpu_fluid"]["playback"], "last");
        assert_eq!(result["gpu_fluid"]["collection"], Value::Null);
        assert_eq!(result["gpu_fluid"]["mesh"]["uploads"], 1);
        let take = synthetic::read(&root.path().join("last"));
        let last = take.liquid.last().unwrap();
        synthetic::assert_geometry(&session.engine, "Splash", last);
        assert_eq!(
            result["gpu_fluid"]["mesh"]["vertices"],
            last.positions.len()
        );
        assert_eq!(
            result["gpu_fluid"]["mesh"]["triangles"],
            last.triangles.len()
        );
        let splash_object = session.engine.find(Kind::Object, "Splash").unwrap();
        let look = session.engine.material_slots(splash_object).unwrap()[0].unwrap();
        let look = session.engine.value(look).unwrap().id_name().to_owned();
        assert!(look.starts_with("BA Fluid p1 · "), "{look}");

        // keyed: a multi-frame bake with a sequence directory keys every sample.
        let request = splash(
            json!({"frames": 4, "sequence_dir": "keyed", "output_object": "Take",
            "auto_material": false}),
        );
        let result = session.run("fluid.solve", request.clone()).unwrap();
        assert_eq!(result["gpu_fluid"]["playback"], "keyed");
        assert_eq!(result["gpu_fluid"]["collection"], "Take");
        let take = synthetic::read(&root.path().join("keyed"));
        let uploads = synthetic::assert_keyed(&session.engine, "Take", &take);
        assert_eq!(uploads, 4);
        assert_eq!(
            result["baked"][0]["objects"],
            json!([
                "Take.liquid.0001",
                "Take.liquid.0002",
                "Take.liquid.0003",
                "Take.liquid.0004"
            ])
        );
        // The scene is on frame 1, so the first sample is the one left visible.
        for (name, hidden) in [("Take.liquid.0001", false), ("Take.liquid.0002", true)] {
            let object = session.engine.find(Kind::Object, name).unwrap();
            for property in ["hide_render", "hide_viewport"] {
                assert_eq!(
                    session.engine.get_json(object, property).unwrap(),
                    json!(hidden),
                    "{name} {property}"
                );
            }
        }
        // Importing that cache elsewhere gives the same take.
        session
            .run(
                "fluid.import_sequence",
                json!({"sequence_dir": "keyed", "output_object": "Copy"}),
            )
            .unwrap();
        synthetic::assert_keyed(&session.engine, "Copy", &take);

        // Without a cache directory the keyed take is staged on scratch disk only.
        let result = session
            .run(
                "fluid.solve",
                splash(
                    json!({"frames": 2, "playback": "keyed", "output_object": "Loose",
                    "auto_material": false}),
                ),
            )
            .unwrap();
        assert_eq!(result["gpu_fluid"]["sequence_dir"], Value::Null);
        assert_eq!(result["gpu_fluid"]["layers"]["liquid"]["frames"], 2);
        assert_eq!(
            result["baked"][0]["objects"],
            json!(["Loose.liquid.0001", "Loose.liquid.0002"])
        );
        let loose = session
            .engine
            .find(Kind::Object, "Loose.liquid.0002")
            .unwrap();
        assert!(
            !session
                .engine
                .mesh_geometry(loose)
                .unwrap()
                .positions
                .is_empty()
        );

        // bake.physics reaches the same bake and honours its contract.
        let gpu_fluid = splash(json!({"sequence_dir": "physics", "output_object": "Baked",
            "auto_material": false}));
        let physics = PhysicsRequest {
            objects: vec!["Cube".into()],
            frame_start: 3,
            frame_end: 5,
            frame_step: 1,
            overwrite: true,
        };
        let mut ctx = NativeContext {
            engine: &mut session.engine,
            host: &mut session.host,
            hooks: &mut session.hooks,
        };
        let result = bake(&mut ctx, &physics, &gpu_fluid).unwrap();
        testing::assert_contract(
            "bake.physics",
            &json!({"kind": "FLUID", "solver": "GPU", "objects": ["Cube"], "frame_start": 3,
                "frame_end": 5, "gpu_fluid": gpu_fluid}),
            &result,
        );
        assert_eq!(result["requested_objects"], json!(["Cube"]));
        assert_eq!(result["frame_start"], 3);
        assert_eq!(result["frame_end"], 5);
        assert_eq!(result["frame_step"], 1);
        assert_eq!(result["baked"][0]["frame_count"], 3);
        let take = synthetic::read(&root.path().join("physics"));
        assert_eq!((take.frame_start, take.frame_end), (3, 5));
        synthetic::assert_keyed(&session.engine, "Baked", &take);
        // The skipped form of the result honours the contract too.
        let mut ctx = NativeContext {
            engine: &mut session.engine,
            host: &mut session.host,
            hooks: &mut session.hooks,
        };
        let kept = PhysicsRequest {
            overwrite: false,
            ..physics
        };
        let skipped = bake(&mut ctx, &kept, &gpu_fluid).unwrap();
        testing::assert_contract(
            "bake.physics",
            &json!({"kind": "FLUID", "solver": "GPU", "frame_start": 3, "frame_end": 5,
                "overwrite": false, "gpu_fluid": gpu_fluid}),
            &skipped,
        );
        assert_eq!(skipped["skipped"][0]["object"], "Baked");
    }

    /// A host whose session has no GPU.
    struct NoGpu(super::super::DirectHost);

    impl Host for NoGpu {
        fn resolve(&self, path: &Path, write: bool) -> Result<PathBuf, CommandError> {
            self.0.resolve(path, write)
        }
        fn gpu_enabled(&self) -> bool {
            false
        }
    }

    #[test]
    fn unavailable_options_fail_closed_before_anything_is_written() {
        let root = tempfile::tempdir().unwrap();
        let mut session = Session::rooted(testing::factory(), root.path());
        let before = session.engine.exact_save().to_vec();
        for (params, code, needle) in [
            (
                json!({"scenario": "rain", "frame_start": 0, "frames": 2}),
                ErrorCode::ValidationError,
                "Rain starts at frame 1",
            ),
            (
                json!({"scenario": "rain", "frames": 2, "wat": 1}),
                ErrorCode::ValidationError,
                "Invalid gpu_fluid.wat for rain",
            ),
            (
                json!({"rain": {}, "typo": 1, "frames": 2}),
                ErrorCode::ValidationError,
                "Invalid gpu_fluid.typ",
            ),
        ] {
            let error = session.run("fluid.solve", params.clone()).unwrap_err();
            assert_eq!(error.code, code, "{params}: {error:?}");
            assert!(error.message.contains(needle), "{params}: {error:?}");
            assert!(error.fix_hint.is_some(), "{params}");
        }
        let error = session
            .run(
                "fluid.solve",
                json!({"scenario": "rain", "rain": {"drops": 0}, "frames": 2}),
            )
            .unwrap_err();
        assert_eq!(error.code, ErrorCode::ValidationError);
        assert!(error.message.contains("drops"), "{error:?}");
        let mut host = NoGpu(super::super::DirectHost::rooted(root.path()));
        let mut ctx = NativeContext {
            engine: &mut session.engine,
            host: &mut host,
            hooks: &mut session.hooks,
        };
        let error = super::super::dispatch(
            &mut ctx,
            "fluid.solve",
            &splash(json!({"frames": 2, "sequence_dir": "cache", "playback": "none"})),
        )
        .unwrap_err();
        assert_eq!(error.code, ErrorCode::InvalidState);
        assert!(error.message.contains("needs a GPU"), "{error:?}");
        // A directory outside the root is refused with its key, before any solve.
        let error = session
            .run(
                "fluid.solve",
                splash(json!({"frames": 2, "sequence_dir": "../escape", "playback": "none"})),
            )
            .unwrap_err();
        assert_eq!(error.code, ErrorCode::ValidationError);
        assert!(
            error.message.contains("sequence_dir '../escape'"),
            "{error:?}"
        );
        assert_eq!(session.engine.exact_save(), before);
        assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 0);
        // The script actions that only read data.
        let presets = session.run("fluid.presets", json!({})).unwrap();
        assert_eq!(presets, presets_json());
        assert!(presets["liquid_presets"].as_array().unwrap().len() > 5);
        let blood = session
            .run("fluid.presets", json!({"name": "arterial_blood"}))
            .unwrap();
        assert_eq!(blood, shader_preset_json("blood").unwrap());
        assert_eq!(
            session
                .run("fluid.solve", json!({"action": "presets"}))
                .unwrap(),
            presets
        );
        assert_eq!(
            session
                .run(
                    "fluid.solve",
                    json!({"action": "shader_preset", "name": "blood"})
                )
                .unwrap(),
            blood
        );
        for (command, params) in [
            ("fluid.presets", json!({"name": "lava"})),
            ("fluid.presets", json!({"name": 3})),
            ("fluid.solve", json!({"action": "dance"})),
            ("fluid.solve", json!({"action": 4})),
            ("fluid.solve", json!([1, 2])),
            ("fluid.solve", json!({"frames": 0})),
            ("fluid.solve", json!({"overwrite": "yes"})),
        ] {
            let error = session.run(command, params.clone()).unwrap_err();
            assert_eq!(
                error.code,
                ErrorCode::ValidationError,
                "{params}: {error:?}"
            );
        }
    }

    #[test]
    fn raw_maps_and_uv_wetting_bake_from_a_scene_collider() {
        if !testing::gpu() {
            return;
        }
        let root = tempfile::tempdir().unwrap();
        let mut session = Session::rooted(testing::factory(), root.path());
        // Give each face of the scene's cube its own cell of a 3 x 2 atlas.
        let cube = session.engine.find(Kind::Object, "Cube").unwrap();
        let mut geometry = session.engine.mesh_geometry(cube).unwrap();
        assert_eq!(geometry.uvs.len(), 24);
        for (corner, uv) in geometry.uvs.iter_mut().enumerate() {
            let face = corner / 4;
            *uv = [
                ((face % 3) as f32 + 0.05 + 0.9 * uv[0]) / 3.0,
                ((face / 3) as f32 + 0.05 + 0.9 * uv[1]) / 2.0,
            ];
        }
        session.engine.mesh_replace(cube, &geometry).unwrap();
        let before = session.engine.exact_save().to_vec();
        // The collider is that cube, a tenth of its size and half a metre up; its UVs are
        // read from the object of the collider's name.
        let cube = session.engine.find(Kind::Object, "Cube").unwrap();
        let mesh = session.engine.mesh_read(cube).unwrap();
        let vertices: Vec<[f32; 3]> = mesh
            .positions
            .iter()
            .map(|[x, y, z]| [x * 0.1, y * 0.1, z * 0.1 + 0.5])
            .collect();
        let triangles: Vec<[u32; 3]> = corner_triangles(&mesh)
            .unwrap()
            .into_iter()
            .map(|tri| tri.map(|corner| mesh.corner_verts[corner] as u32))
            .collect();
        assert_eq!(triangles.len(), 12);
        let params = json!({"frames":8,"preset":"water","resolution":[40,40,40],"fps":60,
            "domain_min":[-0.5,-0.5,0.0],"domain_max":[0.5,0.5,1.0],"max_particles":20000,
            "colliders":[{"id":"Cube","sticky":true,"shape":{"type":"mesh","vertices":vertices,"triangles":triangles}}],
            "emitters":[{"shape":{"type":"sphere","center":[0,0,0.74],"radius":0.05},"initial_velocity":[0,0,-3],"start_frame":1}],
            "wetting":{"bake_uv":{"resolution":128,"out_dir":"maps","format":"exr"}},
            "shallow_water":{"resolution":[32,16],"bed":vec![0.1;512],"capillary":{"local_depth_m":0.004},
                "textures":{"out_dir":"maps"}}
        });
        let dir = root.path().join("maps");
        let result = session.run("fluid.solve", params.clone()).unwrap();
        // A bake that only asks for maps publishes no mesh.
        assert_eq!(session.engine.exact_save(), before);
        assert_eq!(result["gpu_fluid"]["textures"]["frames"], 8);
        assert_eq!(result["textures"]["frames"], 8);
        assert_eq!(result["textures"]["format"], "png");
        assert_eq!(result["textures"]["out_dir"], json!(dir));
        assert_eq!(
            result["textures"]["maps"],
            json!(["depth", "wetness", "flow", "flow_accum"])
        );
        let tex_files = result["textures"]["files"].as_array().unwrap();
        assert_eq!(tex_files.len(), 8 * 5);
        assert!(tex_files.iter().any(|f| f == "000008.flow_accum.png"));
        assert!(tex_files.iter().any(|f| f == "000008.maps.png.json"));
        assert_eq!(result["bake_uv"]["frames"], 8);
        assert_eq!(result["bake_uv"]["format"], "exr");
        assert_eq!(result["bake_uv"]["resolution"], 128);
        assert_eq!(result["bake_uv"]["receiver"], "Cube");
        assert_eq!(result["bake_uv"]["maps"], json!(["wetting"]));
        let uv_files = result["bake_uv"]["files"].as_array().unwrap();
        assert_eq!(uv_files.len(), 8 * 2);
        assert!(uv_files.iter().any(|f| f == "000008.wetting.exr"));
        let pixels = read_exr(&dir.join("000008.wetting.exr"));
        assert!(pixels.iter().any(|[mask, h, _]| *mask > 0. && *h > 0.));
        assert!(dir.join("000008.depth.png").exists());
        assert!(dir.join("000008.flow_accum.png").exists());
        // bake.physics has no top-level place for the map summaries: the same bake through
        // it reports them under gpu_fluid only, and its result honours the contract.
        let mut gpu_fluid = params.clone();
        gpu_fluid.as_object_mut().unwrap().remove("frames");
        let physics = PhysicsRequest {
            objects: Vec::new(),
            frame_start: 1,
            frame_end: 2,
            frame_step: 1,
            overwrite: true,
        };
        let mut ctx = NativeContext {
            engine: &mut session.engine,
            host: &mut session.host,
            hooks: &mut session.hooks,
        };
        let baked = bake(&mut ctx, &physics, &gpu_fluid).unwrap();
        testing::assert_contract(
            "bake.physics",
            &json!({"kind": "FLUID", "solver": "GPU", "frame_start": 1, "frame_end": 2,
                "gpu_fluid": gpu_fluid}),
            &baked,
        );
        for key in ["textures", "bake_uv"] {
            assert!(baked.get(key).is_none(), "{key}");
            assert_eq!(baked["gpu_fluid"][key]["frames"], 2, "{key}");
            assert_eq!(baked["gpu_fluid"][key]["out_dir"], json!(dir), "{key}");
            // fluid.solve repeats exactly that summary at the top.
            assert_eq!(result[key], result["gpu_fluid"][key], "{key}");
        }
        // Existing maps are kept unless the bake may overwrite them.
        let mut kept = params.clone();
        kept["overwrite"] = json!(false);
        let error = session.run("fluid.solve", kept).unwrap_err();
        assert_eq!(error.code, ErrorCode::ValidationError);
        assert!(error.message.contains("cannot replace map"), "{error:?}");
        // A named object explicitly requests mesh publication even without
        // a sequence. A UV bake also needs contacts without a 3-D source.
        let mut rain = params.clone();
        rain["frames"] = json!(1);
        rain["emitters"] = json!([]);
        rain["output_object"] = json!("RainSurface");
        rain["layers"] = json!(["shallow_water"]);
        rain["shallow_water"]["rain"] =
            json!({"start_frame":1,"end_frame":1,"drop_radius_m":0.002,"rate_mm_hr":50,"seed":12});
        let result = session.run("fluid.solve", rain.clone()).unwrap();
        assert_eq!(
            result["baked"][0]["objects"],
            json!(["RainSurface.shallow_water"])
        );
        assert!(dir.join("wetting.exr.json").is_file());
        let surface = session
            .engine
            .evaluated_mesh_named("RainSurface.shallow_water")
            .unwrap();
        assert_eq!(result["gpu_fluid"]["layers"]["shallow_water"]["frames"], 1);
        assert!(
            surface.triangles.len() >= 31 * 15 * 2,
            "{}",
            surface.triangles.len()
        );
        rain.as_object_mut().unwrap().remove("layers");
        rain.as_object_mut().unwrap().remove("wetting");
        rain["output_object"] = json!("NamedWater");
        let result = session.run("fluid.solve", rain).unwrap();
        assert!(
            result["baked"][0]["objects"]
                .as_array()
                .unwrap()
                .iter()
                .any(|v| v == "NamedWater.shallow_water")
        );
    }

    /// Replace the cube with a UV-mapped 1.9 m plane named Wall at x = 0.55, turned about
    /// Y by `turn`.
    fn wall(engine: &mut NativeEngine, turn: f32) {
        if let Ok(cube) = engine.find(Kind::Object, "Cube") {
            engine.remove(cube).unwrap();
        }
        let corners = [
            [-0.95, -0.95, 0.0],
            [0.95, -0.95, 0.0],
            [0.95, 0.95, 0.0],
            [-0.95, 0.95, 0.0],
        ];
        if engine.find(Kind::Object, "Wall").is_err() {
            engine
                .mesh_upload("Wall", corners.as_flattened(), &[0, 1, 2, 3], &[4], false)
                .unwrap();
            let wall = engine.find(Kind::Object, "Wall").unwrap();
            let mut geometry = engine.mesh_geometry(wall).unwrap();
            geometry.uvs = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
            engine.mesh_replace(wall, &geometry).unwrap();
        }
        let wall = engine.find(Kind::Object, "Wall").unwrap();
        engine.set_vec(wall, "location", &[0.55, 0.0, 1.0]).unwrap();
        let wall = engine.find(Kind::Object, "Wall").unwrap();
        engine
            .set_vec(wall, "rotation_euler", &[0.0, turn, 0.0])
            .unwrap();
    }

    #[test]
    fn wall_splat_rivulets_binds_a_scene_wall_and_writes_uv_wetting() {
        if !testing::gpu() {
            return;
        }
        let root = tempfile::tempdir().unwrap();
        let mut session = Session::rooted(testing::factory(), root.path());
        wall(&mut session.engine, -std::f32::consts::FRAC_PI_2);
        let request = |frames: u32, bake_uv: Value| {
            json!({"scenario": "wall_splat_rivulets", "allow_coarse": true,
                "resolution": [48, 48, 48], "max_particles": 25000, "frames": frames,
                "playback": "none", "wetting": {"bake_uv": bake_uv}})
        };

        // 1. Explicit object: "Wall" writes non-blank PNG UV maps.
        let res_obj = session
            .run(
                "fluid.solve",
                request(
                    10,
                    json!({"out_dir": "obj", "format": "png", "resolution": 128,
                    "object": "Wall"}),
                ),
            )
            .unwrap();
        assert_eq!(res_obj["bake_uv"]["receiver"], "Wall");
        assert_eq!(res_obj["bake_uv"]["format"], "png");
        assert_eq!(res_obj["bake_uv"]["resolution"], 128);
        assert_eq!(res_obj["bake_uv"]["frames"], 10);
        assert_eq!(res_obj["gpu_fluid"]["bake_uv"], res_obj["bake_uv"]);
        let png = image::open(root.path().join("obj/000010.wetting.png")).unwrap();
        let rgb = png.as_rgb16().unwrap().as_raw();
        let wet_pixels = rgb
            .as_chunks::<3>()
            .0
            .iter()
            .filter(|p| p[0] > 0 && p[1] > 0)
            .count();
        assert!(
            wet_pixels > 20,
            "expected non-blank UV wetting on Wall, got {wet_pixels} wet texels"
        );

        // 2. Auto-discovery with no object, receiver or collider when Wall is the sole
        // UV-mapped scene mesh.
        let res_auto = session
            .run(
                "fluid.solve",
                request(
                    10,
                    json!({"out_dir": "auto", "format": "exr", "resolution": 64}),
                ),
            )
            .unwrap();
        assert_eq!(res_auto["bake_uv"]["receiver"], "Wall");
        let exr_pixels = read_exr(&root.path().join("auto/000010.wetting.exr"));
        assert!(
            exr_pixels.iter().any(|[mask, h, _]| *mask > 0. && *h > 0.),
            "expected non-blank auto-bound EXR wetting on Wall"
        );

        // 3. A missing receiver lists the candidate UV-mapped scene meshes.
        let err = session
            .run(
                "fluid.solve",
                request(
                    2,
                    json!({"out_dir": "miss", "format": "png", "resolution": 64,
                    "object": "MissingWall"}),
                ),
            )
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::ValidationError);
        assert!(err.message.contains("MissingWall"), "{err:?}");
        assert!(err.message.contains("'Wall'"), "{err:?}");
        assert!(!root.path().join("miss").exists());

        // 4. A back-facing planar wall still stops the slug and wets cleanly.
        wall(&mut session.engine, std::f32::consts::FRAC_PI_2);
        let res_back = session
            .run(
                "fluid.solve",
                request(
                    10,
                    json!({"out_dir": "back", "format": "exr", "resolution": 64,
                    "object": "Wall"}),
                ),
            )
            .unwrap();
        assert_eq!(res_back["bake_uv"]["receiver"], "Wall");
        let back_pixels = read_exr(&root.path().join("back/000010.wetting.exr"));
        assert!(
            back_pixels.iter().any(|[mask, h, _]| *mask > 0. && *h > 0.),
            "expected back-facing Wall plane to auto-orient and capture UV wetting"
        );
    }

    /// A host that records the files a command announces.
    struct Journal {
        host: super::super::DirectHost,
        before: Vec<PathBuf>,
        after: Vec<PathBuf>,
    }

    impl Host for Journal {
        fn resolve(&self, path: &Path, write: bool) -> Result<PathBuf, CommandError> {
            self.host.resolve(path, write)
        }
        fn before_write(&mut self, path: &Path) -> Result<(), CommandError> {
            assert!(
                !path.exists(),
                "{} is announced before it exists",
                path.display()
            );
            self.before.push(path.to_owned());
            Ok(())
        }
        fn after_write(&mut self, path: &Path) {
            assert!(path.is_file(), "{} was published", path.display());
            self.after.push(path.to_owned());
        }
    }

    #[test]
    fn a_gas_solve_writes_vdb_frames_without_a_scene_object() {
        if !testing::gpu() {
            return;
        }
        let root = tempfile::tempdir().unwrap();
        let mut session = Session::rooted(testing::factory(), root.path());
        let mut host = Journal {
            host: super::super::DirectHost::rooted(root.path()),
            before: Vec::new(),
            after: Vec::new(),
        };
        let before = session.engine.exact_save().to_vec();
        let gpu_fluid = json!({"scenario": "smoke_plume", "resolution": [32, 32, 32],
            "allow_coarse": true, "vdb_dir": "smoke", "playback": "none"});
        let physics = PhysicsRequest {
            objects: Vec::new(),
            frame_start: 1,
            frame_end: 3,
            frame_step: 1,
            overwrite: true,
        };
        let mut ctx = NativeContext {
            engine: &mut session.engine,
            host: &mut host,
            hooks: &mut session.hooks,
        };
        let result = bake(&mut ctx, &physics, &gpu_fluid).unwrap();
        testing::assert_contract(
            "bake.physics",
            &json!({"kind": "FLUID", "solver": "GPU", "frame_start": 1, "frame_end": 3,
                "gpu_fluid": gpu_fluid}),
            &result,
        );
        assert_eq!(session.engine.exact_save(), before);
        let dir = host.host.resolve(Path::new("smoke"), true).unwrap();
        // Every file of the cache went through the host, the manifest last.
        let mut announced = host.before.clone();
        announced.sort();
        let mut on_disk: Vec<PathBuf> = files(&dir).keys().map(|name| dir.join(name)).collect();
        on_disk.sort();
        assert_eq!(announced, on_disk);
        assert_eq!(host.before, host.after);
        assert_eq!(host.before.last(), Some(&dir.join(MANIFEST)));
        assert_eq!(host.before.len(), 4);
        assert_eq!(result["gpu_fluid"]["mode"], "gas");
        assert_eq!(result["gpu_fluid"]["playback"], "none");
        assert_eq!(result["gpu_fluid"]["vdb"]["dir"], json!(dir));
        assert_eq!(result["gpu_fluid"]["vdb"]["object"], Value::Null);
        assert_eq!(result["gpu_fluid"]["vdb"]["frames"], 3);
        assert_eq!(result["baked"][0]["objects"], json!([]));
        let sequence = Sequence::open(&dir).unwrap();
        sequence.verify(&dir, Some(&dir)).unwrap();
        assert_eq!(
            sequence.layers.keys().copied().collect::<Vec<_>>(),
            [Layer::Vdb]
        );
        for frame in 1..=3 {
            let bytes = std::fs::read(dir.join(Layer::Vdb.file(frame))).unwrap();
            assert!(bytes.len() > 64, "frame {frame}: {} bytes", bytes.len());
        }

        // A root that does not exist yet is created by the bake, with nothing left
        // beside it.
        let fresh = root.path().join("later/root");
        let mut host = super::super::DirectHost::rooted(&fresh);
        let mut ctx = NativeContext {
            engine: &mut session.engine,
            host: &mut host,
            hooks: &mut session.hooks,
        };
        bake(&mut ctx, &physics, &gpu_fluid).unwrap();
        let dir = fresh.join("smoke");
        Sequence::open(&dir)
            .unwrap()
            .verify(&dir, Some(&dir))
            .unwrap();
        assert_eq!(files(&dir).len(), 4);
        assert_eq!(std::fs::read_dir(&fresh).unwrap().count(), 1);
        assert_eq!(
            std::fs::read_dir(root.path().join("later"))
                .unwrap()
                .count(),
            1
        );
    }

    #[test]
    fn fluid_presets_refuses_what_it_does_not_understand() {
        let mut session = Session::new(testing::factory());
        let water = shader_preset_json("water").unwrap();
        for params in [
            json!({"name": "water"}),
            json!({"preset": "water"}),
            json!({"name": "water", "preset": "water"}),
            json!({"name": "water", "preset": null}),
        ] {
            assert_eq!(session.run("fluid.presets", params).unwrap(), water);
        }
        assert_eq!(
            session.run("fluid.presets", Value::Null).unwrap(),
            presets_json()
        );
        for (params, needle) in [
            (json!("arterial_blood"), "'params' must be an object"),
            (json!(["arterial_blood"]), "'params' must be an object"),
            (
                json!({"shader": "arterial_blood"}),
                "Unknown fluid.presets.shader",
            ),
            (
                json!({"name": "water", "preset": 123}),
                "'preset' must be a string",
            ),
            (json!({"name": "water", "preset": "milk"}), "Conflicting"),
            (json!({"name": 3}), "'name' must be a string"),
        ] {
            let error = session.run("fluid.presets", params.clone()).unwrap_err();
            assert_eq!(
                error.code,
                ErrorCode::ValidationError,
                "{params}: {error:?}"
            );
            assert!(error.message.contains(needle), "{params}: {error:?}");
        }
    }

    /// A host that refuses every write with its own error.
    struct ReadOnly(super::super::DirectHost);

    impl Host for ReadOnly {
        fn resolve(&self, path: &Path, write: bool) -> Result<PathBuf, CommandError> {
            if write {
                return Err(
                    CommandError::new(ErrorCode::ScriptError, "the store is read-only")
                        .with_hint("Write somewhere else.")
                        .with_details(json!({"store": "extensions"})),
                );
            }
            self.0.resolve(path, write)
        }
    }

    #[test]
    fn a_hosts_refusal_of_a_directory_is_the_commands_error() {
        let root = tempfile::tempdir().unwrap();
        let mut session = Session::rooted(testing::factory(), root.path());
        let mut host = ReadOnly(super::super::DirectHost::rooted(root.path()));
        for (key, params) in [
            (
                "sequence_dir",
                json!({"sequence_dir": "cache", "resolution": "bad"}),
            ),
            ("vdb_dir", json!({"mode": "gas", "vdb_dir": "cache"})),
            ("bfluid_dir", json!({"bfluid_dir": "cache"})),
            (
                "shallow_water.textures.out_dir",
                json!({"shallow_water": {"resolution": [8, 8], "textures": {"out_dir": "cache"}}}),
            ),
            (
                "wetting.bake_uv.out_dir",
                json!({"wetting": {"bake_uv": {"out_dir": "cache", "resolution": 32}}}),
            ),
        ] {
            let mut ctx = NativeContext {
                engine: &mut session.engine,
                host: &mut host,
                hooks: &mut session.hooks,
            };
            let error = super::super::dispatch(&mut ctx, "fluid.solve", &params).unwrap_err();
            assert_eq!(error.code, ErrorCode::ScriptError, "{key}: {error:?}");
            assert_eq!(
                error.message,
                format!("{key} 'cache': the store is read-only")
            );
            assert_eq!(error.fix_hint.as_deref(), Some("Write somewhere else."));
            assert_eq!(error.details, Some(json!({"store": "extensions"})));
        }
        // A directory the request spells badly is still one of the plan's listed errors.
        let error = session
            .run(
                "fluid.solve",
                json!({"sequence_dir": 4, "resolution": "bad"}),
            )
            .unwrap_err();
        assert_eq!(error.code, ErrorCode::ValidationError);
        assert!(
            error.message.contains("'sequence_dir' must be"),
            "{error:?}"
        );
        assert!(error.message.contains("resolution"), "{error:?}");
    }

    /// A host that records what it is told about files and can refuse one of them.
    #[derive(Default)]
    struct Ledger {
        before: Vec<PathBuf>,
        after: Vec<PathBuf>,
        /// Contents of each file when the host heard its attempt had ended.
        seen: Vec<Option<Vec<u8>>>,
        refuse: Option<PathBuf>,
    }

    impl Host for Ledger {
        fn resolve(&self, path: &Path, _write: bool) -> Result<PathBuf, CommandError> {
            Ok(path.to_owned())
        }
        fn before_write(&mut self, path: &Path) -> Result<(), CommandError> {
            if self.refuse.as_deref() == Some(path) {
                return Err(CommandError::new(
                    ErrorCode::ScriptError,
                    "the journal is full",
                ));
            }
            self.before.push(path.to_owned());
            Ok(())
        }
        fn after_write(&mut self, path: &Path) {
            self.after.push(path.to_owned());
            self.seen.push(std::fs::read(path).ok());
        }
    }

    #[test]
    fn the_host_hears_the_end_of_every_announced_write() {
        let root = tempfile::tempdir().unwrap();
        let names = ["frame_0002.bfluid", "frame_0001.bfluid", MANIFEST];
        let targets: Vec<PathBuf> = ["frame_0001.bfluid", "frame_0002.bfluid", MANIFEST]
            .iter()
            .map(|name| root.path().join("cache").join(name))
            .collect();
        let batch = || {
            let mut batch = MapBatch::default();
            for name in names {
                let file = tempfile::NamedTempFile::new_in(root.path()).unwrap();
                std::fs::write(file.path(), b"fresh").unwrap();
                batch
                    .staged
                    .push((file.into_temp_path(), root.path().join("cache").join(name)));
            }
            batch
        };
        let mut engine = testing::factory();
        let mut hooks = super::super::GpuHooks::default();
        let mut run = |host: &mut Ledger, fail: bool| {
            let mut ctx = NativeContext {
                engine: &mut engine,
                host,
                hooks: &mut hooks,
            };
            batch().publish(&mut ctx, true, |_| {
                if fail {
                    Err(validation("playback failed", "Retry."))
                } else {
                    Ok(7)
                }
            })
        };

        // Publication fails after the files were installed: they are gone again before
        // the host hears about them, in the order it was told.
        let mut host = Ledger::default();
        let error = run(&mut host, true).unwrap_err();
        assert_eq!(error.message, "playback failed");
        assert_eq!(host.before, targets);
        assert_eq!(host.after, targets);
        assert_eq!(host.seen, [None, None, None]);
        assert!(!root.path().join("cache").exists());

        // The host refuses the second file: nothing is installed, and the one file it
        // was told about is closed.
        let mut host = Ledger {
            refuse: Some(targets[1].clone()),
            ..Ledger::default()
        };
        let error = run(&mut host, false).unwrap_err();
        assert_eq!(error.code, ErrorCode::ScriptError);
        assert_eq!(host.before, targets[..1]);
        assert_eq!(host.after, targets[..1]);
        assert!(!root.path().join("cache").exists());

        // A destination that cannot be replaced fails before anything is announced.
        std::fs::create_dir_all(&targets[0]).unwrap();
        let mut host = Ledger::default();
        run(&mut host, false).unwrap_err();
        assert!(host.before.is_empty() && host.after.is_empty());
        std::fs::remove_dir_all(root.path().join("cache")).unwrap();

        // Success: every file is in place when the host hears it.
        let mut host = Ledger::default();
        assert_eq!(run(&mut host, false).unwrap(), 7);
        assert_eq!(host.before, targets);
        assert_eq!(host.after, targets);
        assert_eq!(host.seen, vec![Some(b"fresh".to_vec()); 3]);
    }

    #[test]
    fn staging_stays_inside_a_root_that_does_not_exist_yet() {
        let above = tempfile::tempdir().unwrap();
        let root = above.path().join("project/root");
        let host = super::super::DirectHost::rooted(&root);
        let dir = host.resolve(Path::new("cache/take"), true).unwrap();
        // The nearest existing directory is above the root, where the host allows nothing.
        let outside = staging_parent(&dir).unwrap();
        assert!(host.resolve(&outside, true).is_err());
        {
            let mut created = CreatedDirs::default();
            confine_staging(&host, &dir, &mut created).unwrap();
            let inside = staging_parent(&dir).unwrap();
            assert_eq!(inside, std::path::absolute(&dir).unwrap());
            host.resolve(&inside, true).unwrap();
            // A bake that fails drops the directories it made.
        }
        assert!(!above.path().join("project").exists());
        // An existing root is staged in as before, and nothing is created.
        std::fs::create_dir_all(&root).unwrap();
        let mut created = CreatedDirs::default();
        confine_staging(&host, &dir, &mut created).unwrap();
        assert!(!root.join("cache").exists());
        assert_eq!(std::fs::read_dir(&root).unwrap().count(), 0);
    }

    #[cfg(unix)]
    #[test]
    fn a_session_without_a_gpu_is_refused_before_anything_is_staged() {
        use std::os::unix::fs::PermissionsExt;
        let root = tempfile::tempdir().unwrap();
        let mut session = Session::rooted(testing::factory(), root.path());
        let mut host = NoGpu(super::super::DirectHost::rooted(root.path()));
        // Nothing can be created in the root, so staging there would fail first.
        std::fs::set_permissions(root.path(), std::fs::Permissions::from_mode(0o555)).unwrap();
        let mut ctx = NativeContext {
            engine: &mut session.engine,
            host: &mut host,
            hooks: &mut session.hooks,
        };
        let error = super::super::dispatch(
            &mut ctx,
            "fluid.solve",
            &splash(json!({"frames": 2, "sequence_dir": "cache", "playback": "keyed"})),
        );
        std::fs::set_permissions(root.path(), std::fs::Permissions::from_mode(0o755)).unwrap();
        let error = error.unwrap_err();
        assert_eq!(error.code, ErrorCode::InvalidState, "{error:?}");
        assert!(error.message.contains("needs a GPU"), "{error:?}");
    }

    #[test]
    fn a_scene_mesh_with_a_zero_scale_is_not_a_receiver() {
        let mut engine = testing::factory();
        let domain = DomainConfig {
            domain_min: [-2.0; 3],
            domain_max: [2.0; 3],
            ..DomainConfig::default()
        };
        let names = |engine: &NativeEngine| -> Vec<String> {
            scene_uv_candidates(engine, &domain, "FluidGPU")
                .into_iter()
                .map(|candidate| candidate.name)
                .collect()
        };
        assert_eq!(names(&engine), ["Cube"]);
        let (mesh, corners) = extract_scene_uv_mesh(&engine, "Cube").unwrap();
        assert_eq!((mesh.triangles.len(), corners.len()), (12, 12));
        let checkpoint = engine.checkpoint();
        let cube = engine.find(Kind::Object, "Cube").unwrap();
        engine.keyframe_insert(cube, "scale", -1, Some(1.)).unwrap();
        engine.set_vec(cube, "scale", &[0., 1., 1.]).unwrap();
        engine.keyframe_insert(cube, "scale", -1, Some(2.)).unwrap();
        engine.frame_set(1).unwrap();
        assert_eq!(names(&engine), ["Cube"]);
        engine.set_vec(cube, "scale", &[1.; 3]).unwrap();
        engine.frame_set(2).unwrap();
        assert!(names(&engine).is_empty());
        engine.restore(&checkpoint).unwrap();
        // A parent with a zero scale collapses the cube as well.
        engine.create_object("Parent", None).unwrap();
        let cube = engine.find(Kind::Object, "Cube").unwrap();
        let parent = engine.find(Kind::Object, "Parent").unwrap();
        engine.set_ptr(cube, "parent", Some(parent)).unwrap();
        assert_eq!(names(&engine), ["Cube"]);
        for (object, path) in [
            ("Cube", "scale"),
            ("Cube", "delta_scale"),
            ("Parent", "scale"),
        ] {
            let checkpoint = engine.checkpoint();
            let handle = engine.find(Kind::Object, object).unwrap();
            engine.set_vec(handle, path, &[1.0, 0.0, 1.0]).unwrap();
            assert!(names(&engine).is_empty(), "{object}.{path}");
            let error = extract_scene_uv_mesh(&engine, "Cube").unwrap_err();
            assert!(error.contains("zero scale"), "{object}.{path}: {error}");
            engine.restore(&checkpoint).unwrap();
        }
    }

    #[test]
    fn object_names_too_long_to_publish_fail_before_the_solve() {
        let root = tempfile::tempdir().unwrap();
        let mut session = Session::rooted(testing::factory(), root.path());
        let before = session.engine.exact_save().to_vec();
        let water = json!({"resolution": [16, 16]});
        for (params, needle) in [
            (
                splash(json!({"frames": 2, "playback": "keyed", "output_object": "x".repeat(228)})),
                "Sequence exceeds Blender frame or name limits",
            ),
            (
                splash(
                    json!({"frames": 1, "playback": "last", "shallow_water": water,
                    "output_object": "x".repeat(242)}),
                ),
                "Layer object names exceed Blender name limits",
            ),
        ] {
            let error = session.run("fluid.solve", params).unwrap_err();
            assert_eq!(error.code, ErrorCode::ValidationError, "{error:?}");
            assert_eq!(error.message, needle);
        }
        assert_eq!(session.engine.exact_save(), before);
    }
}
