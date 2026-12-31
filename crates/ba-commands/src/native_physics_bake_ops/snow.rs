//! GPU snow: `snow.solve` and `bake.physics` with kind SNOW.
//!
//! Receivers and volumes are sampled from the evaluated scene, rigid solids are keyed from
//! their world transforms, and the solver writes one binary .bsnow frame per frame through
//! `ba_snow_gpu::cache::Writer`. Playback reads those frames back into mesh objects with a
//! `snow_state` colour attribute and the managed Cycles snow material.

use super::fluid::material;
use super::xform::{self, M4};
use super::{Host, NativeContext, bake::PhysicsRequest, scene};
use ba_core::dom::{
    Handle, Kind, MeshAttributeDomain, MeshAttributeType, MeshAttributeValues, NativeEngine,
};
use ba_fluid_gpu::collider::{ColliderKeyframe, ColliderShape, TriangleMeshData};
use ba_core::engine_abi::{CommandError, ErrorCode};
use ba_snow_gpu::cache::{self, Writer};
use ba_snow_gpu::cover::CoverConfig;
use ba_snow_gpu::{
    Cover, PowderConfig, SnowCollider, SnowConfig, SnowError, SnowMaterial, SnowMesh,
    SnowSceneConfig, SnowSession, SnowfallConfig, Surface, Volume, VolumeShape, WindConfig,
};
use glam::{Quat, Vec3};
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

const DEFAULT_OUTPUT_OBJECT: &str = "SnowGPU";
const OWNER: &str = "baku_snow_sequence";
const VISIBILITY: [&str; 2] = ["hide_render", "hide_viewport"];
const SOLVE_ONLY_KEYS: [&str; 4] = ["output_dir", "particles", "active", "ms_per_frame"];

const SOLVE_KEYS: &[&str] = &[
    "action",
    "receivers",
    "solids",
    "volumes",
    "material",
    "material_overrides",
    "cell",
    "bounds",
    "depth_m",
    "cover",
    "wind",
    "fall",
    "powder",
    "frame_start",
    "frame_end",
    "frames",
    "overwrite",
    "output_dir",
    "output_object",
    "frame",
    "object",
];
const MATERIAL_FIELDS: &[&str] = &[
    "density",
    "youngs",
    "poisson",
    "stiffening",
    "crush",
    "crush_hardening",
    "tensile",
    "cohesion",
    "strength_hardening",
    "friction_deg",
    "crack_opening",
    "crack_slip",
    "healing",
    "sinter_time",
    "residual",
    "displacement",
    "damping",
    "variation",
    "wetness",
];

// ---------------------------------------------------------------------------
// Entry points
// ---------------------------------------------------------------------------

/// `snow.solve`: solve frames to a .bsnow directory, or import/load cached frames.
pub fn handle_solve(ctx: &mut NativeContext<'_>, params: &Value) -> Result<Value, CommandError> {
    let empty = Map::new();
    let map = match params {
        Value::Null => &empty,
        Value::Object(map) => map,
        other => {
            return Err(validation(
                format!("'params' must be an object, got {other}"),
                r#"Pass named parameters such as {"action": "solve", "receivers": ["Floor"], "output_dir": "snow"}."#,
            ));
        }
    };
    let action = match map.get("action") {
        None | Some(Value::Null) => "solve",
        Some(Value::String(raw)) => match raw.trim().to_ascii_lowercase().as_str() {
            "solve" | "bake" => "solve",
            "import_sequence" | "import" => "import_sequence",
            "load_sequence_frame" | "load_frame" | "load" => "load_sequence_frame",
            _ => {
                return Err(validation(
                    format!("Unknown snow action '{raw}'"),
                    r#"Use action "solve", "import_sequence" or "load_sequence_frame"."#,
                ));
            }
        },
        Some(other) => {
            return Err(validation(
                format!("'action' must be a string, got {other}"),
                r#"Use action "solve", "import_sequence" or "load_sequence_frame"."#,
            ));
        }
    };
    match action {
        "solve" => {
            let plan = plan_solve(ctx.engine, map, &[], None)?;
            run_solve(ctx, plan)
        }
        "import_sequence" => import_sequence(ctx, map),
        _ => load_sequence_frame(ctx, map),
    }
}

/// `bake.physics` with kind SNOW: the request range and object filter frame `gpu_snow`.
pub(crate) fn bake(
    ctx: &mut NativeContext<'_>,
    request: &PhysicsRequest,
    options: &Value,
) -> Result<Value, CommandError> {
    let empty = Value::Object(Map::new());
    let options = if options.is_null() { &empty } else { options };
    let map = options.as_object().ok_or_else(|| {
        validation(
            "'gpu_snow' must be an object",
            r#"Pass gpu_snow: {"receivers": ["Floor"], "output_dir": "snow"}."#,
        )
    })?;
    let plan = plan_solve(
        ctx.engine,
        map,
        &request.objects,
        Some((
            request.frame_start,
            request.frame_end,
            request.frame_step,
            request.overwrite,
        )),
    )?;
    let mut result = run_solve(ctx, plan)?;
    if let Some(map) = result.as_object_mut() {
        for key in SOLVE_ONLY_KEYS {
            map.remove(key);
        }
    }
    Ok(result)
}

// ---------------------------------------------------------------------------
// Solve
// ---------------------------------------------------------------------------

type Bounds = ([f32; 3], [f32; 3]);

struct SolvePlan {
    receivers: Vec<String>,
    solids: Vec<String>,
    volumes: Vec<String>,
    material: SnowMaterial,
    cell: f32,
    bounds: Option<Bounds>,
    depth_m: f32,
    cover: CoverConfig,
    wind: Option<WindConfig>,
    fall: Option<SnowfallConfig>,
    powder: Option<PowderConfig>,
    output_dir: String,
    frame_start: i64,
    frame_end: i64,
    overwrite: bool,
}

struct SampledScene {
    cover: Vec<Surface>,
    volumes: Vec<Volume>,
    colliders: Vec<SnowCollider>,
    min: Option<[f32; 3]>,
    max: Option<[f32; 3]>,
}

fn plan_solve(
    engine: &NativeEngine,
    map: &Map<String, Value>,
    objects_filter: &[String],
    fixed_range: Option<(i64, i64, i64, bool)>,
) -> Result<SolvePlan, CommandError> {
    check_keys(map, SOLVE_KEYS, "snow.solve")?;
    let mut receivers = names(map.get("receivers"), "receivers")?;
    let solids = names(map.get("solids"), "solids")?;
    let volumes = names(map.get("volumes"), "volumes")?;
    if receivers.is_empty() && !objects_filter.is_empty() {
        receivers = objects_filter.to_vec();
    }
    if receivers.is_empty() && volumes.is_empty() {
        return Err(validation(
            "snow.solve needs at least one receiver or volume object",
            "Name cover-receiving mesh objects in receivers, or loose-snow mesh objects in volumes.",
        ));
    }
    let material = parse_material(map.get("material"), map.get("material_overrides"))?;
    let cell = match map.get("cell") {
        None | Some(Value::Null) => 0.02,
        Some(v) => positive(v, "cell")?,
    };
    let depth_m = match map.get("depth_m") {
        None | Some(Value::Null) => 0.05,
        Some(v) => positive(v, "depth_m")?,
    };
    let cover = parse_cover(map.get("cover"), depth_m)?;
    let wind = parse_wind(map.get("wind"))?;
    let fall = parse_fall(map.get("fall"))?;
    let powder = parse_powder(map.get("powder"))?;
    let bounds = parse_bounds(map.get("bounds"))?;
    let output_dir = map
        .get("output_dir")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            validation(
                "Missing output_dir",
                r#"Pass output_dir: "//snow_frames" or an absolute directory for the .bsnow frames."#,
            )
        })?
        .to_owned();
    let (frame_start, frame_end, frame_step, overwrite) = match fixed_range {
        Some(range) => range,
        None => {
            let (scene_start, scene_end) = scene::frame_range(engine);
            let start = match map.get("frame_start") {
                None | Some(Value::Null) => scene_start,
                Some(v) => integer(v, "frame_start")?,
            };
            let end = match map.get("frame_end") {
                Some(v) if !v.is_null() => integer(v, "frame_end")?,
                _ => match map.get("frames") {
                    None | Some(Value::Null) => scene_end,
                    Some(v) => {
                        let count = integer(v, "frames")?;
                        if count < 1 {
                            return Err(validation("'frames' must be >= 1", "Pass frames >= 1."));
                        }
                        start.checked_add(count - 1).ok_or_else(|| {
                            validation(
                                "Snow frame range overflow",
                                "Choose a smaller frame_start or frames count.",
                            )
                        })?
                    }
                },
            };
            let overwrite = match map.get("overwrite") {
                None | Some(Value::Null) => true,
                Some(Value::Bool(flag)) => *flag,
                Some(other) => {
                    return Err(validation(
                        format!("'overwrite' must be a boolean, got {other}"),
                        "Use true or false.",
                    ));
                }
            };
            (start, end, 1, overwrite)
        }
    };
    if frame_step != 1 {
        return Err(validation(
            "GPU snow requires frame_step: 1",
            "Pass frame_step: 1 or omit it.",
        ));
    }
    frame_window(frame_start, frame_end)?;
    Ok(SolvePlan {
        receivers,
        solids,
        volumes,
        material,
        cell,
        bounds,
        depth_m,
        cover,
        wind,
        fall,
        powder,
        output_dir,
        frame_start,
        frame_end,
        overwrite,
    })
}

fn run_solve(ctx: &mut NativeContext<'_>, plan: SolvePlan) -> Result<Value, CommandError> {
    let (frame_count, _) = frame_window(plan.frame_start, plan.frame_end)?;
    let out_dir = resolve_dir(ctx, &plan.output_dir, true)?;
    let frames: Vec<i64> = (plan.frame_start..=plan.frame_end).collect();
    let named = frame_names(&frames);
    if !plan.overwrite {
        let present = named
            .iter()
            .filter(|(_, file)| out_dir.join(file).is_file())
            .count();
        if present == named.len() {
            return Ok(skipped_result(&out_dir, plan.frame_start, plan.frame_end));
        }
        if present > 0 {
            return Err(validation(
                "Snow cache is incomplete",
                "Set overwrite: true to replace the existing frames.",
            ));
        }
    }
    let sampled = sample_scene(ctx.engine, &plan, &frames)?;
    let (min, max) = match plan.bounds {
        Some((min, max)) => (min, max),
        None => {
            let (Some(mut min), Some(mut max)) = (sampled.min, sampled.max) else {
                return Err(validation(
                    "Cannot derive snow bounds from empty objects",
                    "Pass bounds: {min: [x, y, z], max: [x, y, z]} explicitly.",
                ));
            };
            let pad = plan.depth_m + 4.0 * plan.cell;
            for axis in 0..3 {
                min[axis] -= pad;
                max[axis] += pad;
            }
            (min, max)
        }
    };
    let fps = scene::fps(ctx.engine) as f32;
    let solver = SnowConfig {
        cell: plan.cell,
        fps,
        min,
        max,
        gravity: scene::gravity(ctx.engine),
        materials: vec![plan.material],
        colliders: sampled.colliders,
        ..Default::default()
    };
    solver.validate().map_err(snow_error)?;
    let scene_config = SnowSceneConfig {
        solver,
        covers: if sampled.cover.is_empty() {
            Vec::new()
        } else {
            vec![Cover {
                surfaces: sampled.cover,
                config: plan.cover,
            }]
        },
        volumes: sampled.volumes,
        wind: plan.wind,
        fall: plan.fall,
        powder: plan.powder,
    };
    if !ctx.host.gpu_enabled() {
        return Err(state(
            "GPU snow needs a GPU, and this session has none enabled",
            "Enable the GPU for this session, then run the bake again.",
        ));
    }
    let slot = ctx.host.gpu_slot()?;
    let mut session = SnowSession::new(scene_config).map_err(snow_error)?;
    let parent = staging_parent(&out_dir)?;
    let stage = tempfile::tempdir_in(&parent).map_err(|error| {
        CommandError::new(
            ErrorCode::InternalError,
            format!("Creating the snow staging directory: {error}"),
        )
    })?;
    let mut writer = Writer::new(stage.path());
    let started = Instant::now();
    let mut peak_particles = 0u32;
    let mut peak_active = 0u32;
    let mut max_substeps = 0u32;
    let mut max_speed = 0.0f32;
    let mut escaped = 0u32;
    let mut frame_ms = 0.0f64;
    for index in 0..frame_count {
        if ctx.host.cancelled() {
            return Err(cancelled());
        }
        let tick = Instant::now();
        let stats = session.step().map_err(snow_error)?;
        let mut frame = session.frame().map_err(snow_error)?;
        let scene_frame = plan.frame_start + i64::from(index);
        frame.frame = u32::try_from(scene_frame).map_err(|_| {
            validation(
                format!("Frame {scene_frame} is beyond the snow cache range"),
                "Use frames inside 0..=4294967295.",
            )
        })?;
        writer.submit(frame).map_err(snow_error)?;
        frame_ms += tick.elapsed().as_secs_f64() * 1000.0;
        peak_particles = peak_particles.max(stats.particles);
        peak_active = peak_active.max(stats.active);
        max_substeps = max_substeps.max(stats.substeps);
        max_speed = max_speed.max(stats.max_speed);
        escaped = stats.escaped;
    }
    let written = writer.finish().map_err(snow_error)?;
    if written != frame_count {
        return Err(CommandError::new(
            ErrorCode::InternalError,
            format!("Snow writer wrote {written} frames for a {frame_count}-frame bake"),
        ));
    }
    drop(session);
    drop(slot);
    publish_frames(ctx.host, stage.path(), &out_dir, plan.overwrite)?;
    let elapsed_ms = round_ms(started.elapsed().as_secs_f64() * 1000.0);
    let ms_per_frame = round_ms(frame_ms / f64::from(frame_count));
    let objects = unique_names([
        plan.receivers.as_slice(),
        plan.solids.as_slice(),
        plan.volumes.as_slice(),
    ]);
    let output = out_dir.to_string_lossy().into_owned();
    Ok(json!({
        "count": 1,
        "baked": [{
            "object": "Snow",
            "objects": objects,
            "kind": "SNOW",
            "frame_start": plan.frame_start,
            "frame_end": plan.frame_end,
            "frame_count": frame_count,
            "elapsed_ms": elapsed_ms,
        }],
        "skipped": [],
        "errors": [],
        "frame_start": plan.frame_start,
        "frame_end": plan.frame_end,
        "frame_step": 1,
        "total_frames": frame_count,
        "types": ["snow"],
        "requested_objects": objects,
        "solver": "GPU",
        "output_dir": output,
        "particles": peak_particles,
        "active": peak_active,
        "ms_per_frame": ms_per_frame,
        "gpu_snow": {
            "output_dir": output,
            "frame_count": frame_count,
            "particles": peak_particles,
            "active": peak_active,
            "ms_per_frame": ms_per_frame,
            "max_substeps": max_substeps,
            "escaped": escaped,
            "max_speed": max_speed,
        },
        "elapsed_ms": elapsed_ms,
    }))
}

fn skipped_result(out_dir: &Path, frame_start: i64, frame_end: i64) -> Value {
    let output = out_dir.to_string_lossy().into_owned();
    json!({
        "count": 0,
        "baked": [],
        "skipped": [{
            "object": "Snow",
            "kind": "SNOW",
            "reason": "already_baked",
        }],
        "errors": [],
        "frame_start": frame_start,
        "frame_end": frame_end,
        "frame_step": 1,
        "total_frames": 0,
        "types": ["snow"],
        "requested_objects": [],
        "solver": "GPU",
        "output_dir": output,
        "particles": 0,
        "active": 0,
        "ms_per_frame": 0.0,
        "gpu_snow": {
            "output_dir": output,
            "frame_count": 0,
            "particles": 0,
            "active": 0,
            "ms_per_frame": 0.0,
            "max_substeps": 0,
            "escaped": 0,
            "max_speed": 0.0,
        },
        "elapsed_ms": 0.0,
    })
}

// ---------------------------------------------------------------------------
// Scene sampling
// ---------------------------------------------------------------------------

fn sample_scene(
    engine: &mut NativeEngine,
    plan: &SolvePlan,
    frames: &[i64],
) -> Result<SampledScene, CommandError> {
    let all = unique_names([
        plan.receivers.as_slice(),
        plan.solids.as_slice(),
        plan.volumes.as_slice(),
    ]);
    let matrices = scene::world_matrices(engine, &all, frames)?;
    let mut cached = scene::at_frames(engine, &[plan.frame_start], |engine, _| {
        let mut out = BTreeMap::new();
        for name in &all {
            let mesh = scene::evaluated_mesh(engine, name)?;
            out.insert(name.clone(), (mesh.positions, mesh.triangles));
        }
        Ok(out)
    })?;
    let meshes = cached
        .pop()
        .ok_or_else(|| scene::internal("No snow scene sample"))?;
    let bind = matrices
        .first()
        .ok_or_else(|| scene::internal("No snow frame matrices"))?;
    let mut min: Option<[f32; 3]> = None;
    let mut max: Option<[f32; 3]> = None;
    let mut add_bounds = |points: &[[f32; 3]]| {
        for p in points {
            let lo = min.get_or_insert(*p);
            let hi = max.get_or_insert(*p);
            for axis in 0..3 {
                lo[axis] = lo[axis].min(p[axis]);
                hi[axis] = hi[axis].max(p[axis]);
            }
        }
    };
    let mut cover = Vec::new();
    for name in &plan.receivers {
        let (local, triangles) = meshes
            .get(name)
            .ok_or_else(|| scene::internal(format!("Missing snow receiver mesh '{name}'")))?;
        let matrix = bind
            .get(name)
            .copied()
            .ok_or_else(|| scene::internal(format!("Missing snow receiver matrix '{name}'")))?;
        let (vertices, triangles) = transform_mesh(local, triangles, matrix);
        add_bounds(&vertices);
        cover.push(Surface {
            vertices,
            triangles,
            holds_snow: true,
        });
    }
    let mut volumes = Vec::new();
    for name in &plan.volumes {
        let (local, triangles) = meshes
            .get(name)
            .ok_or_else(|| scene::internal(format!("Missing snow volume mesh '{name}'")))?;
        let matrix = bind
            .get(name)
            .copied()
            .ok_or_else(|| scene::internal(format!("Missing snow volume matrix '{name}'")))?;
        let (vertices, triangles) = transform_mesh(local, triangles, matrix);
        add_bounds(&vertices);
        volumes.push(Volume {
            shape: VolumeShape::Mesh(Surface {
                vertices,
                triangles,
                holds_snow: true,
            }),
            velocity: [0.0; 3],
            material: 0,
            at_rest: false,
        });
    }
    let mut colliders = Vec::new();
    for name in &plan.solids {
        let (local, local_triangles) = meshes
            .get(name)
            .ok_or_else(|| scene::internal(format!("Missing snow solid mesh '{name}'")))?;
        let bind_matrix = *bind
            .get(name)
            .ok_or_else(|| scene::internal(format!("Missing snow solid matrix '{name}'")))?;
        let (vertices, triangles) = transform_mesh(local, local_triangles, bind_matrix);
        add_bounds(&vertices);
        let (t0, q0, _) = xform::decompose(bind_matrix);
        let t0 = to_vec3(t0);
        let q0 = to_quat(q0);
        let mut keys = Vec::with_capacity(frames.len());
        let mut moves = false;
        for (index, frame_matrices) in matrices.iter().enumerate() {
            let matrix = *frame_matrices
                .get(name)
                .ok_or_else(|| scene::internal(format!("Missing snow solid matrix '{name}'")))?;
            let (tf, qf, _) = xform::decompose(matrix);
            let qf = to_quat(qf);
            let relative_q = (qf * q0.conjugate()).normalize();
            let translation = to_vec3(tf) - relative_q * t0;
            if relative_q.angle_between(Quat::IDENTITY).abs() > 1e-5 || translation.length() > 1e-5
            {
                moves = true;
            }
            keys.push(ColliderKeyframe {
                frame: i32::try_from(index + 1).map_err(|_| {
                    validation("Snow solid keyframe overflow", "Bake fewer frames.")
                })?,
                translation: translation.to_array(),
                rotation: relative_q.to_array(),
            });
            let world = xform::to_glam(matrix).as_mat4();
            let moved: Vec<[f32; 3]> = local
                .iter()
                .map(|&p| world.transform_point3(Vec3::from(p)).to_array())
                .collect();
            add_bounds(&moved);
        }
        let mut collider = SnowCollider::new(
            name.clone(),
            ColliderShape::TriangleMesh(TriangleMeshData {
                vertices,
                triangles,
            }),
        );
        if moves {
            collider = collider.keys(keys);
        }
        colliders.push(collider);
    }
    Ok(SampledScene {
        cover,
        volumes,
        colliders,
        min,
        max,
    })
}

fn transform_mesh(
    local: &[[f32; 3]],
    triangles: &[[u32; 3]],
    matrix: M4,
) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let world = xform::to_glam(matrix);
    let mirrored = world.determinant() < 0.0;
    let m = world.as_mat4();
    let vertices = local
        .iter()
        .map(|&p| m.transform_point3(Vec3::from(p)).to_array())
        .collect();
    let triangles = if mirrored {
        triangles.iter().map(|&[a, b, c]| [a, c, b]).collect()
    } else {
        triangles.to_vec()
    };
    (vertices, triangles)
}

fn to_vec3(v: [f64; 3]) -> Vec3 {
    Vec3::new(v[0] as f32, v[1] as f32, v[2] as f32)
}

fn to_quat(q: [f64; 4]) -> Quat {
    Quat::from_xyzw(q[1] as f32, q[2] as f32, q[3] as f32, q[0] as f32).normalize()
}

// ---------------------------------------------------------------------------
// Playback / import
// ---------------------------------------------------------------------------

fn load_sequence_frame(
    ctx: &mut NativeContext<'_>,
    map: &Map<String, Value>,
) -> Result<Value, CommandError> {
    check_keys(
        map,
        &["action", "output_dir", "frame", "object"],
        "snow.solve",
    )?;
    let raw_dir = required_dir(map)?;
    let dir = resolve_dir(ctx, raw_dir, false)?;
    let frame = map
        .get("frame")
        .ok_or_else(|| validation("Missing frame", "Pass frame: 1."))
        .and_then(|v| u32_param(v, "frame"))?;
    let object = output_name(map, "object")?;
    let started = Instant::now();
    let snow = cache::read_frame(&dir, frame).map_err(snow_error)?;
    if snow.frame != frame {
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            format!(
                "Snow frame file for frame {frame} holds frame {}",
                snow.frame
            ),
        ));
    }
    let decoded = started.elapsed();
    let mat = snow_material(ctx.engine)?;
    upload_snow_mesh(ctx.engine, &object, &snow.mesh, &mat)?;
    let elapsed = started.elapsed();
    let attributes = attribute_names(ctx.engine, &object)?;
    let carried: Vec<&str> = ["snow_state", "snow_stain", "snow_glaze", "custom_normal"]
        .into_iter()
        .filter(|name| attributes.iter().any(|found| found == name))
        .collect();
    Ok(json!({
        "object": object,
        "frame": frame,
        "vertices": snow.mesh.positions.len(),
        "triangles": snow.mesh.indices.len() / 3,
        "attributes": carried,
        "bounds": bounds_of(&snow.mesh.positions),
        "material": mat,
        "uploads": 1,
        "decode_ms": round_ms(decoded.as_secs_f64() * 1000.0),
        "upload_ms": round_ms((elapsed - decoded).as_secs_f64() * 1000.0),
        "elapsed_ms": round_ms(elapsed.as_secs_f64() * 1000.0),
    }))
}

fn import_sequence(
    ctx: &mut NativeContext<'_>,
    map: &Map<String, Value>,
) -> Result<Value, CommandError> {
    check_keys(
        map,
        &["action", "output_dir", "output_object"],
        "snow.solve",
    )?;
    let raw_dir = required_dir(map)?;
    let dir = resolve_dir(ctx, raw_dir, false)?;
    let base = output_name(map, "output_object")?;
    let started = Instant::now();
    let frames = scan_frames(&dir)?;
    if frames.is_empty() {
        return Err(validation(
            format!("No .bsnow frames found in '{}'", dir.display()),
            "Run snow.solve first, or point output_dir at a snow cache directory.",
        ));
    }
    let names: Vec<String> = frames
        .iter()
        .map(|&frame| format!("{base}.{frame:04}"))
        .collect();
    let mat = snow_material(ctx.engine)?;
    remove_previous_take(ctx.engine, &base)?;
    for name in &names {
        if ctx.engine.find(Kind::Object, name).is_ok() {
            return Err(state(
                format!("Object '{name}' is in use; choose a new output_object"),
                "Pass an output_object whose name is not already taken.",
            ));
        }
    }
    scene::ensure_collection(ctx.engine, &base)?;
    set_owner(ctx.engine, Kind::Collection, &base, &base)?;
    for (index, &frame) in frames.iter().enumerate() {
        if ctx.host.cancelled() {
            return Err(cancelled());
        }
        let name = &names[index];
        upload_snow_mesh(ctx.engine, name, &SnowMesh::default(), &mat)?;
        scene::move_to_collection(ctx.engine, name, &base)?;
        set_owner(ctx.engine, Kind::Object, name, &base)?;
        let after = frames.get(index + 1).copied().unwrap_or(frame + 1);
        visibility(ctx.engine, name, frame, after)?;
    }
    for (index, &frame) in frames.iter().enumerate() {
        if ctx.host.cancelled() {
            return Err(cancelled());
        }
        let snow = cache::read_frame(&dir, frame).map_err(snow_error)?;
        upload_snow_mesh(ctx.engine, &names[index], &snow.mesh, &mat)?;
    }
    let mut patches = ctx.engine.field_edits();
    for name in &names {
        scene::shape_keys(
            ctx.engine,
            &mut patches,
            name,
            &VISIBILITY,
            scene::KeyShape::Constant,
        )?;
    }
    ctx.engine
        .apply_fields(patches)
        .map_err(|error| scene::shim("making snow visibility keys hold", error))?;
    let frame_start = frames[0];
    let frame_end = *frames.last().unwrap_or(&frames[0]);
    let elapsed = started.elapsed();
    Ok(json!({
        "collection": base,
        "uploads": names.len(),
        "frame_start": frame_start,
        "frame_end": frame_end,
        "frames": frames.len(),
        "objects": names,
        "material": mat,
        "elapsed_ms": round_ms(elapsed.as_secs_f64() * 1000.0),
    }))
}

fn snow_material(engine: &mut NativeEngine) -> Result<String, CommandError> {
    material::snow(engine).map_err(|message| {
        CommandError::new(
            ErrorCode::InternalError,
            format!("Building the snow material: {message}"),
        )
    })
}

fn upload_snow_mesh(
    engine: &mut NativeEngine,
    name: &str,
    mesh: &SnowMesh,
    material_name: &str,
) -> Result<(), CommandError> {
    if let Ok(object) = engine.find(Kind::Object, name)
        && scene::object_type(engine, object)? != "MESH"
    {
        return Err(state(
            format!("Object '{name}' must be a mesh object"),
            "Pass the name of a mesh object.",
        ));
    }
    let vertex_count = mesh.positions.len();
    if mesh.normals.len() != vertex_count
        || mesh.surface.len() != vertex_count
        || !mesh.indices.len().is_multiple_of(3)
    {
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            "Snow mesh arrays are inconsistent",
        ));
    }
    let corners: Vec<i32> = mesh
        .indices
        .iter()
        .map(|&index| i32::try_from(index))
        .collect::<Result<_, _>>()
        .map_err(|_| {
            CommandError::new(
                ErrorCode::InvalidState,
                "Snow mesh index exceeds Blender limits",
            )
        })?;
    let face_count = mesh.indices.len() / 3;
    let upload_res = match engine.find(Kind::Object, name) {
        Ok(existing) => {
            let face_offsets = if face_count == 0 {
                Vec::new()
            } else {
                (0..=face_count).map(|i| (i * 3) as i32).collect()
            };
            let geometry = ba_core::dom::mesh::MeshGeometry {
                positions: mesh.positions.clone(),
                face_offsets,
                corner_verts: corners,
                sharp_face: vec![false; face_count],
                ..Default::default()
            };
            engine.mesh_replace_dropping_attrs(existing, &geometry)
        }
        Err(err) if err.code == ba_core::dom::BA_ERR_NOT_FOUND => {
            let sizes = vec![3; face_count];
            engine.mesh_upload(name, mesh.positions.as_flattened(), &corners, &sizes, true)
        }
        Err(err) => Err(err),
    };
    upload_res.map_err(|error| scene::shim(&format!("uploading snow mesh '{name}'"), error))?;
    let object = scene::object(engine, name)?;
    if vertex_count > 0 {
        engine
            .mesh_attribute_set(
                object,
                "snow_state",
                MeshAttributeDomain::Point,
                MeshAttributeType::FloatColor,
                MeshAttributeValues::Floats(mesh.surface.as_flattened()),
            )
            .map_err(|error| scene::shim("setting snow_state", error))?;
        if mesh.stain.len() == vertex_count {
            engine
                .mesh_attribute_set(
                    object,
                    "snow_stain",
                    MeshAttributeDomain::Point,
                    MeshAttributeType::FloatColor,
                    MeshAttributeValues::Floats(mesh.stain.as_flattened()),
                )
                .map_err(|error| scene::shim("setting snow_stain", error))?;
        }
        if mesh.glaze.len() == vertex_count {
            let glaze_rgba: Vec<[f32; 4]> = mesh.glaze.iter().map(|&g| [g, g, g, g]).collect();
            engine
                .mesh_attribute_set(
                    object,
                    "snow_glaze",
                    MeshAttributeDomain::Point,
                    MeshAttributeType::FloatColor,
                    MeshAttributeValues::Floats(glaze_rgba.as_flattened()),
                )
                .map_err(|error| scene::shim("setting snow_glaze", error))?;
        }
        if mesh.normals.len() == vertex_count {
            engine
                .mesh_attribute_set(
                    object,
                    "custom_normal",
                    MeshAttributeDomain::Point,
                    MeshAttributeType::FloatVector,
                    MeshAttributeValues::Floats(mesh.normals.as_flattened()),
                )
                .map_err(|error| scene::shim("setting snow normals", error))?;
        }
    }
    let material = engine
        .find(Kind::Material, material_name)
        .map_err(|error| scene::shim("finding the snow material", error))?;
    match engine
        .material_slots(object)
        .map_err(|error| scene::shim("reading snow material slots", error))?
        .first()
    {
        None => engine
            .append_material(object, material)
            .map_err(|error| scene::shim("assigning the snow material", error))?,
        Some(Some(current)) if *current == material => {}
        Some(_) => engine
            .set_material_slot(object, 0, Some(material))
            .map_err(|error| scene::shim("assigning the snow material", error))?,
    }
    Ok(())
}

fn attribute_names(engine: &NativeEngine, object: &str) -> Result<Vec<String>, CommandError> {
    let handle = scene::object(engine, object)?;
    let value = engine
        .value(handle)
        .map_err(|error| scene::shim("reading the snow object", error))?;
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

fn bounds_of(positions: &[[f32; 3]]) -> Option<[[f32; 3]; 2]> {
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

fn scan_frames(dir: &Path) -> Result<Vec<u32>, CommandError> {
    let entries = std::fs::read_dir(dir).map_err(|error| {
        if error.kind() == std::io::ErrorKind::NotFound {
            CommandError::new(
                ErrorCode::NotFound,
                format!("Snow directory '{}' not found", dir.display()),
            )
        } else {
            CommandError::new(
                ErrorCode::InternalError,
                format!("Reading snow directory '{}': {error}", dir.display()),
            )
        }
    })?;
    let mut frames = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|error| {
            CommandError::new(
                ErrorCode::InternalError,
                format!("Reading snow directory '{}': {error}", dir.display()),
            )
        })?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        let Some(stem) = name
            .strip_prefix("snow_")
            .and_then(|rest| rest.strip_suffix(".bsnow"))
        else {
            continue;
        };
        if let Ok(frame) = stem.parse::<u32>() {
            frames.push(frame);
        }
    }
    frames.sort_unstable();
    frames.dedup();
    Ok(frames)
}

fn remove_previous_take(engine: &mut NativeEngine, base: &str) -> Result<(), CommandError> {
    let Ok(group) = engine.find(Kind::Collection, base) else {
        return Ok(());
    };
    if !owned(engine, group, base) {
        return Err(state(
            format!("Collection '{base}' is in use; choose a new output_object"),
            "Pass a new output_object name.",
        ));
    }
    let objects = engine
        .collection_items(group, "objects")
        .map_err(|error| scene::shim("reading the previous snow take", error))?;
    for object in objects {
        remove_owned_object(engine, object)?;
    }
    engine
        .remove(group)
        .map_err(|error| scene::shim("removing the previous snow take", error))
}

fn remove_owned_object(engine: &mut NativeEngine, object: Handle) -> Result<(), CommandError> {
    let value = engine
        .value(object)
        .map_err(|error| scene::shim("reading a snow take object", error))?;
    let mesh = value.ptr("data");
    let action = value.follow("adt").map_or(0, |adt| adt.ptr("action"));
    engine
        .remove(object)
        .map_err(|error| scene::shim("removing a snow take object", error))?;
    for (kind, id) in [(Kind::Mesh, mesh), (Kind::Action, action)] {
        if id == 0 {
            continue;
        }
        let Some(handle) = engine.items(kind).into_iter().find(|h| h.old() == id) else {
            continue;
        };
        let used = engine.items(Kind::Object).into_iter().any(|other| {
            engine.value(other).is_ok_and(|other| match kind {
                Kind::Mesh => other.ptr("data") == id,
                Kind::Action => other
                    .follow("adt")
                    .is_some_and(|adt| adt.ptr("action") == id),
                _ => false,
            })
        });
        if !used {
            engine
                .remove(handle)
                .map_err(|error| scene::shim("removing a snow take datablock", error))?;
        }
    }
    Ok(())
}

fn owned(engine: &NativeEngine, id: Handle, base: &str) -> bool {
    engine.value(id).is_ok_and(|value| value.ptr("id.lib") == 0)
        && engine
            .idprop_get(id, OWNER)
            .is_ok_and(|value| value.as_str() == Some(base))
}

fn set_owner(
    engine: &mut NativeEngine,
    kind: Kind,
    name: &str,
    base: &str,
) -> Result<(), CommandError> {
    let id = engine
        .find(kind, name)
        .map_err(|error| scene::shim("finding a snow take datablock", error))?;
    engine
        .idprop_set(id, OWNER, Value::String(base.to_owned()))
        .map_err(|error| scene::shim("tagging a snow take datablock", error))
}

fn visibility(
    engine: &mut NativeEngine,
    object: &str,
    first: u32,
    after: u32,
) -> Result<(), CommandError> {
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
            let handle = scene::object(engine, object)?;
            engine
                .set_bool(handle, property, *hidden)
                .map_err(|error| scene::shim("setting snow visibility", error))?;
            for &frame in frames {
                let handle = scene::object(engine, object)?;
                engine
                    .keyframe_insert(handle, property, -1, Some(frame as f64))
                    .map_err(|error| scene::shim("keying snow visibility", error))?;
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Files
// ---------------------------------------------------------------------------

fn frame_name(frame: u32) -> String {
    format!("snow_{frame:06}.bsnow")
}

fn frame_names(frames: &[i64]) -> Vec<(i64, String)> {
    frames
        .iter()
        .map(|&frame| {
            let long = u32::try_from(frame).expect("frame_window validated every frame");
            (frame, frame_name(long))
        })
        .collect()
}

fn staging_parent(dir: &Path) -> Result<PathBuf, CommandError> {
    let absolute = std::path::absolute(dir).map_err(|error| {
        CommandError::new(
            ErrorCode::InternalError,
            format!("Resolving '{}': {error}", dir.display()),
        )
    })?;
    absolute
        .ancestors()
        .find(|path| path.is_dir())
        .map(Path::to_owned)
        .ok_or_else(|| {
            CommandError::new(
                ErrorCode::InternalError,
                format!("No output volume for '{}'", dir.display()),
            )
        })
}

fn publish_frames(
    host: &mut dyn Host,
    stage: &Path,
    dest: &Path,
    overwrite: bool,
) -> Result<Vec<String>, CommandError> {
    std::fs::create_dir_all(dest).map_err(|error| {
        CommandError::new(
            ErrorCode::InternalError,
            format!(
                "Creating snow output directory '{}': {error}",
                dest.display()
            ),
        )
    })?;
    let mut staged = Vec::new();
    let entries = std::fs::read_dir(stage).map_err(|error| {
        CommandError::new(
            ErrorCode::InternalError,
            format!("Reading snow staging directory: {error}"),
        )
    })?;
    for entry in entries {
        let entry = entry.map_err(|error| {
            CommandError::new(
                ErrorCode::InternalError,
                format!("Reading snow staging directory: {error}"),
            )
        })?;
        let name = entry.file_name().to_string_lossy().into_owned();
        staged.push((name, entry.path()));
    }
    staged.sort_by(|a, b| a.0.cmp(&b.0));
    let keep: BTreeSet<&str> = staged.iter().map(|(name, _)| name.as_str()).collect();
    if overwrite {
        let existing = std::fs::read_dir(dest).map_err(|error| {
            CommandError::new(
                ErrorCode::InternalError,
                format!(
                    "Reading snow output directory '{}': {error}",
                    dest.display()
                ),
            )
        })?;
        for entry in existing {
            let entry = entry.map_err(|error| {
                CommandError::new(
                    ErrorCode::InternalError,
                    format!("Reading snow output directory: {error}"),
                )
            })?;
            let name = entry.file_name().to_string_lossy().into_owned();
            if !name.starts_with("snow_")
                || !name.ends_with(".bsnow")
                || keep.contains(name.as_str())
            {
                continue;
            }
            let path = entry.path();
            host.before_write(&path)?;
            std::fs::remove_file(&path).map_err(|error| {
                CommandError::new(
                    ErrorCode::InternalError,
                    format!("Removing stale snow frame '{}': {error}", path.display()),
                )
            })?;
            host.after_write(&path);
        }
    }
    let mut files = Vec::with_capacity(staged.len());
    for (name, source) in staged {
        let target = dest.join(&name);
        if source.is_dir() && name == "chunks" {
            std::fs::create_dir_all(&target).map_err(|error| {
                CommandError::new(
                    ErrorCode::InternalError,
                    format!("Creating snow chunk directory '{}': {error}", target.display()),
                )
            })?;
            let chunks = std::fs::read_dir(&source).map_err(|error| {
                CommandError::new(
                    ErrorCode::InternalError,
                    format!("Reading staged snow chunks: {error}"),
                )
            })?;
            for chunk in chunks {
                let chunk = chunk.map_err(|error| {
                    CommandError::new(
                        ErrorCode::InternalError,
                        format!("Reading staged snow chunk: {error}"),
                    )
                })?;
                let dst_chunk = target.join(chunk.file_name());
                if dst_chunk.is_file() {
                    continue;
                }
                std::fs::rename(chunk.path(), &dst_chunk).map_err(|error| {
                    CommandError::new(
                        ErrorCode::InternalError,
                        format!("Publishing snow chunk '{}': {error}", dst_chunk.display()),
                    )
                })?;
            }
            continue;
        }
        host.before_write(&target)?;
        std::fs::rename(&source, &target).map_err(|error| {
            CommandError::new(
                ErrorCode::InternalError,
                format!("Publishing snow frame '{}': {error}", target.display()),
            )
        })?;
        host.after_write(&target);
        files.push(target.to_string_lossy().into_owned());
    }
    Ok(files)
}

fn resolve_dir(
    ctx: &mut NativeContext<'_>,
    raw: &str,
    write: bool,
) -> Result<PathBuf, CommandError> {
    let blend_file = ctx.engine.file_path();
    let expanded = expand_path(raw, &blend_file)?;
    ctx.host
        .resolve(Path::new(&expanded), write)
        .map_err(|mut error| {
            error.message = format!("output_dir '{raw}': {}", error.message);
            error
        })
}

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
        path = parent.join(rest).to_string_lossy().into_owned();
    }
    Ok(path)
}

// ---------------------------------------------------------------------------
// Parameters
// ---------------------------------------------------------------------------

fn required_dir(map: &Map<String, Value>) -> Result<&str, CommandError> {
    map.get("output_dir")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            validation(
                "Missing output_dir",
                "Pass the directory holding the .bsnow frames.",
            )
        })
}

fn output_name(map: &Map<String, Value>, key: &str) -> Result<String, CommandError> {
    let name = match map.get(key) {
        None | Some(Value::Null) => DEFAULT_OUTPUT_OBJECT.to_owned(),
        Some(Value::String(name)) => name.trim().to_owned(),
        Some(other) => {
            return Err(validation(
                format!("'{key}' must be a non-empty string, got {other}"),
                "Pass an object name.",
            ));
        }
    };
    if name.is_empty() {
        return Err(validation(
            format!("'{key}' must not be empty"),
            "Pass an object name.",
        ));
    }
    if name.len() > 255 {
        return Err(validation(
            format!("'{key}' is longer than Blender's 255-byte name limit"),
            "Use a shorter object name.",
        ));
    }
    Ok(name)
}

fn check_keys(
    map: &Map<String, Value>,
    allowed: &[&str],
    prefix: &str,
) -> Result<(), CommandError> {
    if let Some(key) = map.keys().find(|key| !allowed.contains(&key.as_str())) {
        return Err(validation(
            format!("Unknown {prefix}.{key}"),
            format!("Allowed parameters: {}.", allowed.join(", ")),
        ));
    }
    Ok(())
}

fn parse_object<'a>(value: &'a Value, path: &str) -> Result<&'a Map<String, Value>, CommandError> {
    value.as_object().ok_or_else(|| {
        validation(
            format!("'{path}' must be an object, got {value}"),
            format!("Pass {path} as a JSON object."),
        )
    })
}

fn names(value: Option<&Value>, key: &str) -> Result<Vec<String>, CommandError> {
    let Some(value) = value else {
        return Ok(Vec::new());
    };
    if value.is_null() {
        return Ok(Vec::new());
    }
    let items = value.as_array().ok_or_else(|| {
        validation(
            format!("'{key}' must be an array of object names"),
            format!(r#"Pass {key}: ["Cube"] or omit it."#),
        )
    })?;
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let Some(name) = item.as_str() else {
            return Err(validation(
                format!("'{key}' must contain only strings"),
                "Object names are exact scene object names.",
            ));
        };
        if name.trim().is_empty() {
            return Err(validation(
                format!("'{key}' contains an empty object name"),
                "Use exact non-empty object names.",
            ));
        }
        if !out.iter().any(|seen| seen == name) {
            out.push(name.to_owned());
        }
    }
    Ok(out)
}

fn parse_material(
    preset: Option<&Value>,
    overrides: Option<&Value>,
) -> Result<SnowMaterial, CommandError> {
    let mut material = match preset {
        None | Some(Value::Null) => SnowMaterial::packed(),
        Some(Value::String(name)) => {
            SnowMaterial::named(&name.trim().to_ascii_lowercase()).map_err(snow_error)?
        }
        Some(other) => {
            return Err(validation(
                format!("'material' must be a preset name, got {other}"),
                "Use powder, packed, slush or crust.",
            ));
        }
    };
    if let Some(value) = overrides
        && !value.is_null()
    {
        let map = parse_object(value, "material_overrides")?;
        for (key, value) in map {
            if !MATERIAL_FIELDS.contains(&key.as_str()) {
                return Err(validation(
                    format!("Unknown material_overrides.{key}"),
                    format!("Allowed fields: {}.", MATERIAL_FIELDS.join(", ")),
                ));
            }
            if key == "sinter_time" && value.is_null() {
                material.sinter_time = f32::INFINITY;
                continue;
            }
            let number = as_f32(value, &format!("material_overrides.{key}"))?;
            let field = match key.as_str() {
                "density" => &mut material.density,
                "youngs" => &mut material.youngs,
                "poisson" => &mut material.poisson,
                "stiffening" => &mut material.stiffening,
                "crush" => &mut material.crush,
                "crush_hardening" => &mut material.crush_hardening,
                "tensile" => &mut material.tensile,
                "cohesion" => &mut material.cohesion,
                "strength_hardening" => &mut material.strength_hardening,
                "friction_deg" => &mut material.friction_deg,
                "crack_opening" => &mut material.crack_opening,
                "crack_slip" => &mut material.crack_slip,
                "healing" => &mut material.healing,
                "sinter_time" => &mut material.sinter_time,
                "residual" => &mut material.residual,
                "displacement" => &mut material.displacement,
                "damping" => &mut material.damping,
                "variation" => &mut material.variation,
                "wetness" => &mut material.wetness,
                _ => unreachable!("material field was checked"),
            };
            *field = number;
        }
    }
    material.validate().map_err(snow_error)?;
    Ok(material)
}

fn parse_cover(value: Option<&Value>, depth_m: f32) -> Result<CoverConfig, CommandError> {
    let mut config = CoverConfig {
        depth_m,
        ..Default::default()
    };
    let Some(value) = value else {
        return Ok(config);
    };
    if value.is_null() {
        return Ok(config);
    }
    let map = parse_object(value, "cover")?;
    check_keys(
        map,
        &[
            "max_slope_deg",
            "edge_rounding_m",
            "overhang_m",
            "undulation",
            "undulation_scale_m",
            "grain",
            "clearance_m",
            "sky_exposure",
            "wind",
            "seed",
        ],
        "cover",
    )?;
    for (key, field) in [
        ("max_slope_deg", &mut config.max_slope_deg),
        ("edge_rounding_m", &mut config.edge_rounding_m),
        ("overhang_m", &mut config.overhang_m),
        ("undulation", &mut config.undulation),
        ("undulation_scale_m", &mut config.undulation_scale_m),
        ("grain", &mut config.grain),
        ("clearance_m", &mut config.clearance_m),
        ("sky_exposure", &mut config.sky_exposure),
    ] {
        if let Some(v) = map.get(key) {
            *field = as_f32(v, &format!("cover.{key}"))?;
        }
    }
    if let Some(v) = map.get("wind") {
        config.wind = as_vec::<2>(v, "cover.wind")?;
    }
    if let Some(v) = map.get("seed") {
        config.seed = as_u32(v, "cover.seed")?;
    }
    Ok(config)
}

fn parse_wind(value: Option<&Value>) -> Result<Option<WindConfig>, CommandError> {
    let Some(value) = value else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let map = parse_object(value, "wind")?;
    check_keys(
        map,
        &["velocity", "gust", "turbulence", "eddy", "cell", "seed"],
        "wind",
    )?;
    let mut config = WindConfig::default();
    if let Some(v) = map.get("velocity") {
        config.velocity = as_vec::<3>(v, "wind.velocity")?;
    }
    for (key, field) in [
        ("gust", &mut config.gust),
        ("turbulence", &mut config.turbulence),
        ("eddy", &mut config.eddy),
        ("cell", &mut config.cell),
    ] {
        if let Some(v) = map.get(key) {
            *field = as_f32(v, &format!("wind.{key}"))?;
        }
    }
    if let Some(v) = map.get("seed") {
        config.seed = as_u32(v, "wind.seed")?;
    }
    Ok(Some(config))
}

fn parse_fall(value: Option<&Value>) -> Result<Option<SnowfallConfig>, CommandError> {
    let Some(value) = value else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let map = parse_object(value, "fall")?;
    check_keys(
        map,
        &["flakes", "size", "mix", "accumulation", "material", "seed"],
        "fall",
    )?;
    let mut config = SnowfallConfig::default();
    if let Some(v) = map.get("flakes") {
        config.flakes = as_u32(v, "fall.flakes")?;
    }
    if let Some(v) = map.get("size") {
        config.size = as_vec::<2>(v, "fall.size")?;
    }
    if let Some(v) = map.get("mix") {
        config.mix = as_vec::<4>(v, "fall.mix")?;
    }
    if let Some(v) = map.get("accumulation") {
        config.accumulation = non_negative(v, "fall.accumulation")?;
    }
    if let Some(v) = map.get("material") {
        config.material = as_u32(v, "fall.material")?;
    }
    if let Some(v) = map.get("seed") {
        config.seed = as_u32(v, "fall.seed")?;
    }
    Ok(Some(config))
}

fn parse_powder(value: Option<&Value>) -> Result<Option<PowderConfig>, CommandError> {
    let Some(value) = value else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let map = parse_object(value, "powder")?;
    check_keys(
        map,
        &["capacity", "threshold", "rate", "radius", "seed"],
        "powder",
    )?;
    let mut config = PowderConfig::default();
    if let Some(v) = map.get("capacity") {
        config.capacity = as_u32(v, "powder.capacity")?;
    }
    for (key, field) in [
        ("threshold", &mut config.threshold),
        ("rate", &mut config.rate),
    ] {
        if let Some(v) = map.get(key) {
            *field = non_negative(v, &format!("powder.{key}"))?;
        }
    }
    if let Some(v) = map.get("radius") {
        config.radius = as_vec::<2>(v, "powder.radius")?;
    }
    if let Some(v) = map.get("seed") {
        config.seed = as_u32(v, "powder.seed")?;
    }
    Ok(Some(config))
}

fn parse_bounds(value: Option<&Value>) -> Result<Option<Bounds>, CommandError> {
    let Some(value) = value else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let map = parse_object(value, "bounds")?;
    check_keys(map, &["min", "max"], "bounds")?;
    let min = map
        .get("min")
        .ok_or_else(|| validation("Missing bounds.min", "Pass min: [x, y, z]."))
        .and_then(|v| as_vec::<3>(v, "bounds.min"))?;
    let max = map
        .get("max")
        .ok_or_else(|| validation("Missing bounds.max", "Pass max: [x, y, z]."))
        .and_then(|v| as_vec::<3>(v, "bounds.max"))?;
    for axis in 0..3 {
        if max[axis] <= min[axis] {
            return Err(validation(
                format!("bounds.max[{axis}] must exceed bounds.min[{axis}]"),
                "Pass finite bounds with max greater than min on every axis.",
            ));
        }
    }
    Ok(Some((min, max)))
}

fn as_f32(value: &Value, path: &str) -> Result<f32, CommandError> {
    let number = value.as_f64().filter(|n| n.is_finite()).ok_or_else(|| {
        validation(
            format!("'{path}' must be a finite number, got {value}"),
            "Pass a finite number.",
        )
    })?;
    let number = number as f32;
    if !number.is_finite() {
        return Err(validation(
            format!("'{path}' is out of range"),
            "Pass a finite 32-bit float.",
        ));
    }
    Ok(number)
}

fn positive(value: &Value, key: &str) -> Result<f32, CommandError> {
    let number = as_f32(value, key)?;
    if number <= 0.0 {
        return Err(validation(
            format!("'{key}' must be positive, got {number}"),
            "Pass a value greater than zero.",
        ));
    }
    Ok(number)
}

fn non_negative(value: &Value, key: &str) -> Result<f32, CommandError> {
    let number = as_f32(value, key)?;
    if number < 0.0 {
        return Err(validation(
            format!("'{key}' must be zero or more, got {number}"),
            "Pass a value >= 0.",
        ));
    }
    Ok(number)
}

fn as_vec<const N: usize>(value: &Value, path: &str) -> Result<[f32; N], CommandError> {
    let items = value
        .as_array()
        .filter(|items| items.len() == N)
        .ok_or_else(|| {
            validation(
                format!("'{path}' must be an array of {N} numbers, got {value}"),
                format!("Pass {path} with exactly {N} finite numbers."),
            )
        })?;
    let mut out = [0.0f32; N];
    for (index, item) in items.iter().enumerate() {
        out[index] = as_f32(item, &format!("{path}[{index}]"))?;
    }
    Ok(out)
}

fn as_u32(value: &Value, path: &str) -> Result<u32, CommandError> {
    let number = value
        .as_u64()
        .and_then(|n| u32::try_from(n).ok())
        .ok_or_else(|| {
            validation(
                format!("'{path}' must be an integer in 0..=4294967295, got {value}"),
                "Pass a non-negative whole number.",
            )
        })?;
    Ok(number)
}

fn u32_param(value: &Value, path: &str) -> Result<u32, CommandError> {
    as_u32(value, path)
}

fn integer(value: &Value, key: &str) -> Result<i64, CommandError> {
    value.as_i64().ok_or_else(|| {
        validation(
            format!("'{key}' must be an integer, got {value}"),
            "Frames are whole numbers.",
        )
    })
}

fn frame_window(frame_start: i64, frame_end: i64) -> Result<(u32, i64), CommandError> {
    if frame_start < 0 {
        return Err(validation(
            format!("frame_start ({frame_start}) must be >= 0"),
            "The snow cache starts at frame 0 or later.",
        ));
    }
    if frame_end < frame_start {
        return Err(validation(
            format!("frame_end ({frame_end}) must be >= frame_start ({frame_start})"),
            "For a single-frame bake pass frame_start: 12, frame_end: 12.",
        ));
    }
    let first = u32::try_from(frame_start).map_err(|_| {
        validation(
            "frame_start is beyond the snow cache range",
            "Use 0..=4294967295.",
        )
    })?;
    let last = u32::try_from(frame_end).map_err(|_| {
        validation(
            "frame_end is beyond the snow cache range",
            "Use 0..=4294967295.",
        )
    })?;
    let count = (last - first).checked_add(1).ok_or_else(|| {
        validation(
            "Snow frame range overflow",
            "Bake a finite range inside 0..=4294967295.",
        )
    })?;
    Ok((count, frame_start))
}

fn unique_names<const N: usize>(lists: [&[String]; N]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for list in lists {
        for name in list {
            if !out.iter().any(|seen| seen == name) {
                out.push(name.clone());
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

fn validation(message: impl Into<String>, hint: impl Into<String>) -> CommandError {
    CommandError::new(ErrorCode::ValidationError, message).with_hint(hint)
}

fn state(message: impl Into<String>, hint: impl Into<String>) -> CommandError {
    CommandError::new(ErrorCode::InvalidState, message).with_hint(hint)
}

fn cancelled() -> CommandError {
    CommandError::new(ErrorCode::JobCancelled, "The snow bake was cancelled")
        .with_hint("Run it again to finish the frame range.")
}

fn round_ms(ms: f64) -> f64 {
    (ms * 1000.0).round() / 1000.0
}

fn snow_error(error: SnowError) -> CommandError {
    let kind = match &error {
        SnowError::InvalidConfig(_) => "invalid_config",
        SnowError::InvalidGeometry(_) => "invalid_geometry",
        SnowError::Overflow { .. } => "overflow",
        SnowError::Corrupt(_) => "corrupt",
        SnowError::Gpu(_) => "gpu",
        SnowError::Io(_) => "io",
    };
    let (code, hint) = match &error {
        SnowError::InvalidConfig(_) | SnowError::InvalidGeometry(_) => {
            (ErrorCode::ValidationError, None)
        }
        SnowError::Overflow { .. } => (
            ErrorCode::InvalidState,
            Some("Increase cell size or tighten the snow bounds."),
        ),
        SnowError::Corrupt(_) => (ErrorCode::InternalError, None),
        SnowError::Gpu(gpu) => match gpu {
            ba_fluid_gpu::FluidError::GpuUnavailable(_) => (
                ErrorCode::InvalidState,
                Some("Run it on a machine with a working Vulkan, Metal or DX12 adapter."),
            ),
            _ => (ErrorCode::InternalError, None),
        },
        SnowError::Io(error) if error.kind() == std::io::ErrorKind::NotFound => {
            (ErrorCode::NotFound, None)
        }
        SnowError::Io(_) => (ErrorCode::InternalError, None),
    };
    let mut mapped = CommandError::new(code, error.to_string())
        .with_details(json!({"source": "ba-snow-gpu", "kind": kind}));
    if let Some(hint) = hint {
        mapped = mapped.with_hint(hint);
    }
    mapped
}

#[cfg(test)]
mod tests {
    use super::super::testing::{self, Session};
    use super::*;
    use ba_snow_gpu::SnowFrame;

    fn write_frames(dir: &Path) {
        let mesh = |x: f32| SnowMesh {
            positions: vec![[x, 0.0, 0.0], [x + 1.0, 0.0, 0.0], [x, 1.0, 0.0]],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            indices: vec![0, 1, 2],
            surface: vec![
                [0.1, 0.0, 0.0, 1.0],
                [0.5, 0.2, 0.0, 0.8],
                [0.9, 0.4, 0.0, 0.6],
            ],
            velocities: vec![[0.0; 3]; 3],
            stain: Vec::new(),
            glaze: Vec::new(),
        };
        for frame in [1, 2] {
            cache::write_frame(
                dir,
                &SnowFrame {
                    frame,
                    mesh: mesh(frame as f32),
                    air: Vec::new(),
                    ..Default::default()
                },
            )
            .unwrap();
        }
    }

    fn node_count(engine: &NativeEngine, material: &str, idname: &str) -> usize {
        let mat = engine.find(Kind::Material, material).unwrap();
        let tree = engine.node_tree(mat).unwrap().unwrap();
        engine
            .nodes(tree)
            .unwrap()
            .into_iter()
            .filter(|node| {
                engine
                    .value(*node)
                    .is_ok_and(|value| value.string("idname") == idname)
            })
            .count()
    }

    #[test]
    fn solve_parameters_are_validated_before_any_gpu_work() {
        let root = tempfile::tempdir().unwrap();
        let mut session = Session::rooted(testing::factory(), root.path());
        let cases = [
            (json!({"output_dir": "snow"}), "receiver or volume"),
            (
                json!({"output_dir": "snow", "receivers": ["Cube"], "cell": 0}),
                "cell",
            ),
            (
                json!({
                    "output_dir": "snow",
                    "receivers": ["Cube"],
                    "material": "marshmallow"
                }),
                "unknown snow",
            ),
            (
                json!({
                    "output_dir": "snow",
                    "receivers": ["Cube"],
                    "bounds": {"min": [1, 1, 1], "max": [0, 0, 0]}
                }),
                "bounds",
            ),
            (
                json!({"output_dir": "snow", "receivers": ["Cube"], "bogus": true}),
                "Unknown snow.solve.bogus",
            ),
            (
                json!({"action": "load_sequence_frame", "output_dir": "snow"}),
                "frame",
            ),
        ];
        for (params, needle) in cases {
            let error = session.run("snow.solve", params).unwrap_err();
            assert_eq!(error.code, ErrorCode::ValidationError, "{error:?}");
            assert!(
                error.message.contains(needle),
                "expected '{needle}' in {}",
                error.message
            );
        }
        let error = session
            .run(
                "snow.solve",
                json!({
                    "output_dir": "snow",
                    "receivers": ["Cube"],
                    "material_overrides": {"density": -1}
                }),
            )
            .unwrap_err();
        assert_eq!(error.code, ErrorCode::ValidationError);
    }

    #[test]
    fn playback_import_and_seek_round_trip_frames_and_material() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path().join("snow");
        std::fs::create_dir_all(&dir).unwrap();
        write_frames(&dir);
        let mut session = Session::rooted(testing::factory(), root.path());
        let load = json!({
            "action": "load_sequence_frame",
            "output_dir": "snow",
            "frame": 1,
            "object": "SnowMesh"
        });
        let result = session.run("snow.solve", load.clone()).unwrap();
        testing::assert_contract("snow.solve", &load, &result);
        assert_eq!(result["object"], "SnowMesh");
        assert_eq!(result["frame"], 1);
        assert_eq!(result["vertices"], 3);
        assert_eq!(result["triangles"], 1);
        let material = result["material"].as_str().unwrap().to_owned();
        assert_eq!(
            node_count(&session.engine, &material, "ShaderNodeBsdfPrincipled"),
            1
        );
        assert_eq!(
            node_count(&session.engine, &material, "ShaderNodeTexNoise"),
            4
        );
        assert_eq!(node_count(&session.engine, &material, "ShaderNodeBump"), 5);
        assert_eq!(
            node_count(&session.engine, &material, "ShaderNodeMapRange"),
            27
        );
        assert_eq!(
            node_count(&session.engine, &material, "ShaderNodeSeparateColor"),
            3
        );
        assert_eq!(
            node_count(&session.engine, &material, "ShaderNodeValToRGB"),
            1
        );
        assert_eq!(
            node_count(&session.engine, &material, "ShaderNodeTexVoronoi"),
            3
        );
        assert_eq!(
            node_count(&session.engine, &material, "ShaderNodeBsdfGlossy"),
            1
        );
        assert_eq!(
            node_count(&session.engine, &material, "ShaderNodeAddShader"),
            1
        );
        assert_eq!(
            node_count(&session.engine, &material, "ShaderNodeMixShader"),
            0
        );
        let mat_handle = session.engine.find(Kind::Material, &material).unwrap();
        let tree = session.engine.node_tree(mat_handle).unwrap().unwrap();
        assert!(session.engine.nodes(tree).unwrap().iter().any(|node| {
            session
                .engine
                .value(*node)
                .is_ok_and(|v| v.string("idname") == "ShaderNodeAttribute")
                && session
                    .engine
                    .get_json(*node, "attribute_name")
                    .ok()
                    .and_then(|v| v.as_str().map(str::to_owned))
                    .as_deref()
                    == Some("snow_state")
        }));
        let frame_id = session
            .engine
            .material_frame_id(mat_handle)
            .unwrap()
            .expect("lowered snow material");
        let evaluated = ba_core::scene::rebuild(&session.engine.snapshot()).unwrap();
        let surface = evaluated
            .materials
            .get(&frame_id)
            .expect("lowered snow surface");
        assert!(surface.nodes.values().any(|n| n.ty == "noise_texture"));
        assert!(surface.nodes.values().any(|n| n.ty == "bump"));
        assert!(surface.nodes.values().any(|n| {
            n.ty == "principled_bsdf"
                && n.params.get("subsurface_method")
                    == Some(&ba_data_abi::scene_graph::shader::Value::Enum(
                        "random_walk".to_owned(),
                    ))
        }));
        let attributes = attribute_names(&session.engine, "SnowMesh").unwrap();
        assert!(attributes.iter().any(|name| name == "snow_state"));
        let evaluated = session.engine.evaluated_mesh_named("SnowMesh").unwrap();
        assert_eq!(evaluated.positions[0], [1.0, 0.0, 0.0]);
        assert_eq!(evaluated.triangles.len(), 1);

        let load_two = json!({
            "action": "load_sequence_frame",
            "output_dir": "snow",
            "frame": 2,
            "object": "SnowMesh"
        });
        let second = session.run("snow.solve", load_two.clone()).unwrap();
        testing::assert_contract("snow.solve", &load_two, &second);
        let evaluated = session.engine.evaluated_mesh_named("SnowMesh").unwrap();
        assert_eq!(evaluated.positions[0], [2.0, 0.0, 0.0]);

        let import = json!({
            "action": "import_sequence",
            "output_dir": "snow",
            "output_object": "Take"
        });
        let imported = session.run("snow.solve", import.clone()).unwrap();
        testing::assert_contract("snow.solve", &import, &imported);
        assert_eq!(imported["collection"], "Take");
        assert_eq!(imported["uploads"], 2);
        assert_eq!(imported["frame_start"], 1);
        assert_eq!(imported["frame_end"], 2);
        for name in ["Take.0001", "Take.0002"] {
            let handle = session.engine.find(Kind::Object, name).unwrap();
            let attributes = attribute_names(&session.engine, name).unwrap();
            assert!(attributes.iter().any(|attr| attr == "snow_state"));
            assert_eq!(session.engine.material_slots(handle).unwrap().len(), 1);
        }
        // A retake replaces the take without leaking objects.
        let again = session.run("snow.solve", import).unwrap();
        assert_eq!(again["uploads"], 2);
        let collection = session.engine.find(Kind::Collection, "Take").unwrap();
        assert_eq!(
            session
                .engine
                .collection_items(collection, "objects")
                .unwrap()
                .len(),
            2
        );
        let reopened = NativeEngine::from_bytes(session.engine.exact_save()).unwrap();
        assert!(reopened.find(Kind::Object, "Take.0001").is_ok());
        assert!(reopened.find(Kind::Material, &material).is_ok());
    }

    #[test]
    fn a_tiny_gpu_bake_writes_bsnow_frames_and_stats() {
        if !testing::gpu() {
            return;
        }
        let root = tempfile::tempdir().unwrap();
        let mut session = Session::rooted(testing::factory(), root.path());
        let params = json!({
            "receivers": ["Cube"],
            "cell": 0.15,
            "depth_m": 0.05,
            "frame_start": 1,
            "frame_end": 2,
            "output_dir": "snow"
        });
        let result = session.run("snow.solve", params.clone()).unwrap();
        testing::assert_contract("snow.solve", &params, &result);
        assert_eq!(result["types"][0], "snow");
        assert_eq!(result["baked"][0]["kind"], "SNOW");
        assert!(result["particles"].as_u64().unwrap() > 0);
        assert!(result["ms_per_frame"].as_f64().unwrap() >= 0.0);
        let dir = root.path().join("snow");
        for frame in [1u32, 2] {
            let frame_data = cache::read_frame(&dir, frame).unwrap();
            assert_eq!(frame_data.frame, frame);
        }
        assert!(result["output_dir"].as_str().unwrap().ends_with("snow"));
        // A second bake with overwrite=false skips complete caches.
        let mut skip = params;
        skip["overwrite"] = json!(false);
        let skipped = session.run("snow.solve", skip.clone()).unwrap();
        testing::assert_contract("snow.solve", &skip, &skipped);
        assert_eq!(skipped["count"], 0);
        assert_eq!(skipped["skipped"][0]["reason"], "already_baked");
    }

    #[test]
    fn bake_physics_kind_snow_validates_its_gpu_snow_object() {
        let root = tempfile::tempdir().unwrap();
        let mut session = Session::rooted(testing::factory(), root.path());
        let error = session
            .run(
                "bake.physics",
                json!({"kind": "snow", "frame_start": 1, "frame_end": 1}),
            )
            .unwrap_err();
        assert_eq!(error.code, ErrorCode::ValidationError);
        let error = session
            .run(
                "bake.physics",
                json!({"kind": "SNOW", "frame_start": 1, "frame_end": 1, "gpu_snow": {}}),
            )
            .unwrap_err();
        assert_eq!(error.code, ErrorCode::ValidationError);
    }
}
