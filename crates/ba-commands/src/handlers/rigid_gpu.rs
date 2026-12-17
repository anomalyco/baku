//! Rigid-body GPU bake integration: `rigid.solve`, `rigid.presets`, and the GPU
//! backend behind `bake.physics` for `kind=RIGIDBODY` / `kind=RIGID_BODY`.
//!
//! The scene is translated to `ba-rigid-gpu` bodies (world-space transforms, local collision
//! shapes, animated PASSIVE/kinematic keyframes), solved on the daemon's shared
//! `ba-fluid-gpu` wgpu context, and the resulting motion is written through the existing RNA
//! keyframe writer in `bake.rs`. Unsupported collision shapes and constraints fail closed;
//! solver AUTO lets the caller fall back to Blender's Bullet point-cache bake instead.

use super::bake::{self, BakeRequest, RigidPreset};
use crate::CommandContext;
use crate::handlers::asset::{Handles, rna::R};
use ba_protocol::{CommandError, ErrorCode};
use glam::{Quat, Vec3};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::time::Instant;

/// Collision shapes the GPU solver understands (Blender's collision_shape enum names).
const SUPPORTED_SHAPES: [&str; 5] = ["BOX", "SPHERE", "CAPSULE", "CONVEX_HULL", "MESH"];
/// Rigid-body features the GPU path implements.
const SUPPORTED_FEATURES: [&str; 4] = ["BOX", "SPHERE", "CAPSULE", "CONVEX_HULL/MESH"];

fn presets_value() -> Value {
    json!({"presets": ["preview", "balanced", "quality"]})
}

/// `rigid.presets`: the available quality presets. Pure data, no GPU initialisation.
pub fn presets_json() -> Value {
    presets_value()
}

pub fn handle_presets(
    _ctx: &mut CommandContext<'_>,
    _params: &Value,
) -> Result<Value, CommandError> {
    Ok(presets_value())
}

/// `rigid.solve`: bake the scene's rigid-body world, forcing `kind=RIGIDBODY`, defaulting
/// `to_keyframes` to true and `solver` to AUTO.
pub fn handle_solve(ctx: &mut CommandContext<'_>, params: &Value) -> Result<Value, CommandError> {
    let mut map = match params {
        Value::Null => serde_json::Map::new(),
        Value::Object(map) => map.clone(),
        other => {
            return Err(CommandError::new(
                ErrorCode::ValidationError,
                format!("`rigid.solve` expects an object of parameters, got {other}"),
            )
            .with_hint("Pass {\"frame_start\": 1, \"frame_end\": 48} or {}."));
        }
    };
    map.remove("all");
    map.remove("types");
    map.remove("type");
    map.insert("kind".into(), json!("RIGIDBODY"));
    if map.get("to_keyframes").is_none_or(Value::is_null) {
        map.insert("to_keyframes".into(), json!(true));
    }
    if map.get("solver").is_none_or(Value::is_null) {
        map.insert("solver".into(), json!("AUTO"));
    }
    let params = Value::Object(map);
    super::bake::handle_physics(ctx, &params)
}

fn rna_err(what: &str, error: String) -> CommandError {
    CommandError::new(
        ErrorCode::BlenderError,
        format!("Rigid-body GPU {what}: {error}"),
    )
}

fn unsupported(
    message: impl Into<String>,
    hint: impl Into<String>,
    details: Value,
) -> CommandError {
    let mut value = details;
    if let Some(map) = value.as_object_mut() {
        map.insert("solver".into(), json!("GPU"));
        map.insert("supported_shapes".into(), json!(SUPPORTED_SHAPES));
        map.insert("supported_features".into(), json!(SUPPORTED_FEATURES));
    }
    CommandError::new(ErrorCode::InvalidState, message)
        .with_hint(hint)
        .with_details(value)
}

fn shape_hint() -> String {
    format!(
        "Supported collision shapes for the GPU rigid solver: {}.",
        SUPPORTED_SHAPES.join(", ")
    )
}

struct BodySample {
    name: String,
    scale: [f64; 3],
}

fn pose_quat_wxyz(q: &Quat) -> [f64; 4] {
    let (x, y, z, w) = (q.x as f64, q.y as f64, q.z as f64, q.w as f64);
    let len = (x * x + y * y + z * z + w * w).sqrt();
    if len > 1e-12 {
        [w / len, x / len, y / len, z / len]
    } else {
        [1.0, 0.0, 0.0, 0.0]
    }
}

fn matrix_from_pose(pose: ba_rigid_gpu::Pose, scale: [f64; 3]) -> [[f64; 4]; 4] {
    let q = pose_quat_wxyz(&pose.rotation);
    let r = bake::mat3_from_quat(q);
    let p = [
        pose.position.x as f64,
        pose.position.y as f64,
        pose.position.z as f64,
    ];
    let mut m = [[0.0f64; 4]; 4];
    for row in 0..3 {
        for col in 0..3 {
            m[row][col] = r[row][col] * scale[col];
        }
        m[row][3] = p[row];
    }
    m[3][3] = 1.0;
    m
}

fn mesh_triangles(data: R, what: &str) -> Result<Vec<[u32; 3]>, CommandError> {
    data.invoke("calc_loop_triangles")
        .map_err(|error| rna_err(what, format!("cannot triangulate mesh: {error}")))?;
    let raw = data
        .ptr("loop_triangles")
        .and_then(|tris| tris.ints("vertices", 3))
        .map_err(|error| rna_err(what, format!("cannot read mesh triangles: {error}")))?;
    if raw.len() % 3 != 0 {
        return Err(rna_err(
            what,
            "mesh triangle index array is not a multiple of 3".into(),
        ));
    }
    let mut faces = Vec::with_capacity(raw.len() / 3);
    for chunk in raw.as_chunks::<3>().0 {
        let face = [
            u32::try_from(chunk[0]).map_err(|_| rna_err(what, "negative triangle index".into()))?,
            u32::try_from(chunk[1]).map_err(|_| rna_err(what, "negative triangle index".into()))?,
            u32::try_from(chunk[2]).map_err(|_| rna_err(what, "negative triangle index".into()))?,
        ];
        if face[0] == face[1] || face[1] == face[2] || face[0] == face[2] {
            return Err(rna_err(what, "degenerate mesh triangle".into()));
        }
        faces.push(face);
    }
    if faces.is_empty() {
        return Err(unsupported(
            format!("{what}: GPU rigid hull/mesh shape has no faces"),
            "Use a mesh with at least one face, or a primitive collision shape.",
            json!({"object": what, "shape": "MESH"}),
        ));
    }
    Ok(faces)
}

fn signed_volume(vertices: &[Vec3], faces: &[[u32; 3]]) -> f64 {
    let mut volume = 0.0f64;
    for face in faces {
        let (Some(a), Some(b), Some(c)) = (
            vertices.get(face[0] as usize),
            vertices.get(face[1] as usize),
            vertices.get(face[2] as usize),
        ) else {
            continue;
        };
        let a = a.as_dvec3();
        let b = b.as_dvec3();
        let c = c.as_dvec3();
        volume += a.dot(b.cross(c)) / 6.0;
    }
    volume
}

fn read_mesh_vertices(ob: R, name: &str, scale: [f64; 3]) -> Result<(Vec<Vec3>, R), CommandError> {
    let object_type = ob
        .string("type")
        .map_err(|error| rna_err(name, format!("cannot read object type: {error}")))?;
    if object_type != "MESH" {
        return Err(unsupported(
            format!("{name}: GPU rigid bodies require MESH objects, got {object_type}"),
            "Use a mesh object for rigid-body collision shapes.",
            json!({"object": name, "type": object_type}),
        ));
    }
    let data = ob
        .ptr("data")
        .map_err(|error| rna_err(name, format!("cannot read mesh data: {error}")))?;
    let coords = data
        .ptr("vertices")
        .and_then(|vertices| vertices.floats("co", 3))
        .map_err(|error| rna_err(name, format!("cannot read mesh vertices: {error}")))?;
    if coords.len() < 3 || coords.len() % 3 != 0 {
        return Err(unsupported(
            format!("{name}: GPU rigid body has an empty or malformed mesh"),
            "Give the object a non-empty mesh, or use a primitive collision shape.",
            json!({"object": name}),
        ));
    }
    let sx = scale[0] as f32;
    let sy = scale[1] as f32;
    let sz = scale[2] as f32;
    let mut vertices = Vec::with_capacity(coords.len() / 3);
    for chunk in coords.as_chunks::<3>().0 {
        let v = Vec3::new(chunk[0] * sx, chunk[1] * sy, chunk[2] * sz);
        if !v.is_finite() {
            return Err(unsupported(
                format!("{name}: mesh vertex is not finite"),
                "Remove NaN/Inf vertices before baking.",
                json!({"object": name}),
            ));
        }
        vertices.push(v);
    }
    Ok((vertices, data))
}

fn shape_for_body(
    ob: R,
    name: &str,
    shape_name: &str,
    scale: [f64; 3],
    mass: f32,
) -> Result<ba_rigid_gpu::Shape, CommandError> {
    let (vertices, data) = read_mesh_vertices(ob, name, scale)?;
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = Vec3::splat(f32::NEG_INFINITY);
    for v in &vertices {
        min = min.min(*v);
        max = max.max(*v);
    }
    let half = (max - min) * 0.5;
    let shape = match shape_name {
        "BOX" => {
            if half.x <= 0.0 || half.y <= 0.0 || half.z <= 0.0 {
                return Err(unsupported(
                    format!("{name}: BOX collision shape has degenerate dimensions"),
                    "Give the mesh positive extent in all three axes.",
                    json!({"object": name, "shape": shape_name}),
                ));
            }
            ba_rigid_gpu::Shape::Box { half }
        }
        "SPHERE" => {
            let radius = half.x.max(half.y).max(half.z);
            if radius <= 0.0 {
                return Err(unsupported(
                    format!("{name}: SPHERE collision shape has zero radius"),
                    "Give the mesh positive extent.",
                    json!({"object": name, "shape": shape_name}),
                ));
            }
            ba_rigid_gpu::Shape::Sphere { radius }
        }
        "CAPSULE" => {
            // ba-rigid-gpu capsules use local Z as their long axis.
            let radius = half.x.min(half.y);
            if radius <= 0.0 {
                return Err(unsupported(
                    format!("{name}: CAPSULE collision shape has degenerate radius"),
                    "Give the mesh positive X/Y extent.",
                    json!({"object": name, "shape": shape_name}),
                ));
            }
            let half_segment = (half.z - radius).max(0.0);
            ba_rigid_gpu::Shape::Capsule {
                radius,
                half_segment,
            }
        }
        "CONVEX_HULL" => ba_rigid_gpu::Shape::convex_hull(&vertices).map_err(|error| {
            unsupported(
                format!("{name}: {error}"),
                "Use a simpler collision mesh or solver BULLET.",
                json!({"object":name}),
            )
        })?,
        "MESH" => {
            let mut faces = mesh_triangles(data, name)?;
            let volume = signed_volume(&vertices, &faces);
            if volume < 0.0 {
                for face in &mut faces {
                    face.swap(1, 2);
                }
            }
            ba_rigid_gpu::Shape::Mesh { vertices, faces }
        }
        other => {
            return Err(unsupported(
                format!("{name}: GPU rigid solver does not support collision_shape {other}"),
                shape_hint(),
                json!({"object": name, "shape": other, "mass": mass}),
            ));
        }
    };
    Ok(shape)
}

fn same_pose(a: ba_rigid_gpu::Pose, b: ba_rigid_gpu::Pose) -> bool {
    (a.position - b.position).length() <= 1e-6 && a.rotation.abs_diff_eq(b.rotation, 1e-6)
}

pub(super) fn run_rigid_gpu_bake(
    ctx: &mut CommandContext<'_>,
    request: &BakeRequest<'_>,
    keyed_objects: &[String],
    preset: &RigidPreset,
) -> Result<Value, CommandError> {
    let started = Instant::now();
    let engine = ctx.engine;
    let _handles = Handles::acquire().map_err(|error| rna_err("RNA handles", error))?;
    let scene = R::context()
        .and_then(|context| context.ptr("scene"))
        .map_err(|error| rna_err("scene", error))?;
    let world = scene
        .opt("rigidbody_world")
        .map_err(|error| rna_err("rigid-body world", error))?
        .ok_or_else(|| {
            CommandError::new(
                ErrorCode::InvalidState,
                "GPU rigid bake requires a rigid-body world",
            )
            .with_hint("Create a rigid-body world and add rigid bodies to it.")
        })?;

    if !request.overwrite
        && world
            .ptr("point_cache")
            .and_then(|cache| cache.boolean("is_baked"))
            .unwrap_or(true)
    {
        return Err(unsupported(
            "The rigid-body cache is already baked",
            "Use BULLET to keep it or set overwrite: true.",
            json!({"already_baked":true}),
        ));
    }
    if let Ok(Some(constraints)) = world.opt("constraints")
        && constraints.len().unwrap_or(0) > 0
    {
        return Err(unsupported(
            "GPU rigid solver does not support rigid-body constraints",
            "Remove rigid-body constraints, or use solver: \"BULLET\" / \"AUTO\" to bake with Blender's Bullet.",
            json!({"constraints": constraints.len().unwrap_or(0)}),
        ));
    }
    let scene_objects = scene
        .ptr("objects")
        .and_then(|objects| objects.items())
        .map_err(|error| rna_err("scene objects", error))?;
    for ob in &scene_objects {
        if let Ok(Some(_)) = ob.opt("rigid_body_constraint") {
            let name = ob.string("name").unwrap_or_default();
            return Err(unsupported(
                format!("GPU rigid solver does not support rigid-body constraint '{name}'"),
                "Remove rigid-body constraints, or use solver: \"BULLET\" / \"AUTO\" to bake with Blender's Bullet.",
                json!({"object": name}),
            ));
        }
    }

    let world_objects = world
        .ptr("collection")
        .and_then(|collection| collection.ptr("objects"))
        .and_then(|objects| objects.items())
        .map_err(|error| rna_err("rigid-body collection", error))?;
    let mut body_objects: Vec<(R, String)> = Vec::new();
    for ob in world_objects {
        let name = ob
            .string("name")
            .map_err(|error| rna_err("object name", error))?;
        match ob.opt("rigid_body") {
            Ok(Some(_)) => body_objects.push((ob, name)),
            Ok(None) => continue,
            Err(error) => return Err(rna_err(&name, format!("cannot read rigid_body: {error}"))),
        }
    }
    if body_objects.is_empty() {
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            "GPU rigid bake found no rigid bodies in the scene's rigid-body world",
        )
        .with_hint("Add objects to the rigid-body world with bpy.ops.rigidbody.object_add()."));
    }
    let names: Vec<String> = body_objects.iter().map(|(_, name)| name.clone()).collect();
    let frames = bake::request_frames(request);
    let frame_count = frames.len();
    let simulation_frames = (frame_count - 1) * request.frame_step as usize + 1;
    if simulation_frames > 16384 {
        return Err(unsupported(
            "Rigid GPU frame range exceeds 16384",
            "Use a shorter range or BULLET.",
            json!({"frames":simulation_frames}),
        ));
    }
    let frame_count_u32 = u32::try_from(simulation_frames).map_err(|_| {
        CommandError::new(
            ErrorCode::ValidationError,
            format!(
                "GPU rigid bake frame count {frame_count} exceeds the solver's u32 frame limit"
            ),
        )
    })?;
    let sampled = bake::world_matrices(engine, &names, &frames[..1])?;

    let gravity = match world.array("gravity") {
        Ok(values) if values.len() >= 3 => Vec3::new(values[0], values[1], values[2]),
        _ => match scene.boolean("use_gravity") {
            Ok(false) => Vec3::ZERO,
            _ => match scene.array("gravity") {
                Ok(values) if values.len() >= 3 => Vec3::new(values[0], values[1], values[2]),
                _ => Vec3::new(0.0, 0.0, -9.81),
            },
        },
    };
    let render = scene
        .ptr("render")
        .map_err(|error| rna_err("render settings", error))?;
    let fps = render.num("fps").unwrap_or(24.0);
    let fps_base = render.num("fps_base").unwrap_or(1.0).max(1e-6);
    let time_scale = world.num("time_scale").unwrap_or(1.0).max(1e-6);
    let fps = fps / (fps_base * time_scale);

    let mut bodies: Vec<ba_rigid_gpu::Body> = Vec::with_capacity(body_objects.len());
    let mut samples: Vec<BodySample> = Vec::with_capacity(body_objects.len());
    let mut passive_indices = Vec::new();

    let mut common_groups = u32::MAX;
    for (bi, (ob, name)) in body_objects.iter().enumerate() {
        let rb = ob
            .ptr("rigid_body")
            .map_err(|error| rna_err(name, format!("cannot read rigid_body: {error}")))?;
        if !rb.boolean("enabled").unwrap_or(true) {
            return Err(unsupported(
                format!("{name}: disabled rigid bodies are not supported by the GPU solver"),
                "Enable the rigid body or remove it from the rigid-body world.",
                json!({"object": name}),
            ));
        }
        let body_type = rb
            .string("type")
            .map_err(|error| rna_err(name, format!("cannot read rigid_body.type: {error}")))?;
        let kinematic = rb.boolean("kinematic").unwrap_or(false);
        let is_active = body_type == "ACTIVE" && !kinematic;
        let groups = rb
            .array("collision_collections")
            .map_err(|e| rna_err(name, e))?;
        common_groups &= groups
            .iter()
            .take(32)
            .enumerate()
            .fold(0u32, |mask, (i, &enabled)| {
                mask | (u32::from(enabled != 0.) << i)
            });
        if common_groups == 0
            || rb.boolean("use_start_deactivated").unwrap_or(false)
            || (kinematic && body_type == "ACTIVE")
            || (rb.string("mesh_source").as_deref() != Ok("BASE")
                && ob.ptr("modifiers").and_then(|m| m.len()).unwrap_or(1) > 0)
        {
            return Err(unsupported(
                format!(
                    "{name}: unsupported collision filtering, deactivation, animated ACTIVE body or evaluated geometry"
                ),
                "Use solver BULLET for this rigid-body world.",
                json!({"object":name}),
            ));
        }
        let mass = if is_active {
            rb.num("mass")
                .map_err(|error| rna_err(name, format!("cannot read mass: {error}")))?
        } else {
            0.0
        };
        let shape_name = rb
            .string("collision_shape")
            .map_err(|error| rna_err(name, format!("cannot read collision_shape: {error}")))?;
        let initial = sampled
            .first()
            .and_then(|frame| frame.get(name))
            .copied()
            .ok_or_else(|| {
                CommandError::new(
                    ErrorCode::InternalError,
                    format!(
                        "No evaluated transform for rigid body '{name}' at frame {}",
                        frames[0]
                    ),
                )
            })?;
        let (position, rotation, scale) = bake::decompose(initial);
        let scale = [scale[0], scale[1], scale[2]];
        let shape = shape_for_body(*ob, name, &shape_name, scale, mass)?;
        let mut body = ba_rigid_gpu::Body::new(
            shape,
            Vec3::new(position[0] as f32, position[1] as f32, position[2] as f32),
            mass,
        );
        body.rotation = Quat::from_xyzw(
            rotation[1] as f32,
            rotation[2] as f32,
            rotation[3] as f32,
            rotation[0] as f32,
        )
        .normalize();
        body.friction = rb.num("friction").unwrap_or(0.5);
        body.restitution = rb.num("restitution").unwrap_or(0.0);
        body.linear_damping = rb.num("linear_damping").unwrap_or(0.0);
        body.angular_damping = rb.num("angular_damping").unwrap_or(0.0);
        bodies.push(body);
        samples.push(BodySample {
            name: name.clone(),
            scale,
        });
        if mass == 0.0
            && (kinematic
                || ob.opt("animation_data").ok().flatten().is_some()
                || ob.opt("parent").ok().flatten().is_some()
                || ob.ptr("constraints").and_then(|c| c.len()).unwrap_or(0) > 0)
        {
            passive_indices.push(bi);
        }
    }

    // Animated PASSIVE / kinematic bodies become solver keyframes; static ones stay static.
    if !passive_indices.is_empty() {
        let animated: Vec<_> = passive_indices.iter().map(|&i| names[i].clone()).collect();
        let timeline: Vec<_> = (0..simulation_frames)
            .map(|i| frames[0] + i as f64)
            .collect();
        let sampled = bake::world_matrices(engine, &animated, &timeline)?;
        for bi in passive_indices {
            let name = samples[bi].name.clone();
            let mut poses = Vec::with_capacity(frame_count);
            for frame in &sampled {
                let matrix = frame.get(&name).copied().ok_or_else(|| {
                    CommandError::new(
                        ErrorCode::InternalError,
                        format!("No evaluated transform for rigid body '{name}'"),
                    )
                })?;
                let (position, rotation, _) = bake::decompose(matrix);
                poses.push(ba_rigid_gpu::Pose {
                    position: Vec3::new(position[0] as f32, position[1] as f32, position[2] as f32),
                    rotation: Quat::from_xyzw(
                        rotation[1] as f32,
                        rotation[2] as f32,
                        rotation[3] as f32,
                        rotation[0] as f32,
                    )
                    .normalize(),
                });
            }
            if let Some(first) = poses.first().copied()
                && poses.iter().any(|pose| !same_pose(*pose, first))
            {
                bodies[bi].keyframes = poses;
            }
        }
    }

    let settings = ba_rigid_gpu::Settings {
        frames: frame_count_u32,
        fps,
        gravity,
        substeps: preset.substeps,
        iterations: preset.iterations,
        ..Default::default()
    };
    ba_rigid_gpu::estimate_bytes(&bodies, settings).map_err(|error| {
        CommandError::new(
            ErrorCode::InvalidState,
            format!("GPU rigid solver rejected the scene before solving: {error}"),
        )
        .with_hint(shape_hint())
        .with_details(json!({
            "solver": "GPU",
            "supported_shapes": SUPPORTED_SHAPES,
            "bodies": bodies.len(),
            "frames": frame_count,
        }))
    })?;

    let slot = super::gpu::solver_slot(ctx.config)?;
    let gpu = ba_fluid_gpu::gpu_context::GpuContext::acquire().map_err(|error| {
        CommandError::new(
            ErrorCode::InvalidState,
            format!("GPU rigid solver unavailable: {error}"),
        )
        .with_hint("Ensure a wgpu adapter is available (Metal/Vulkan/DX12) or use solver: \"AUTO\"/\"BULLET\".")
    })?;

    let poses =
        ba_rigid_gpu::solve(&gpu.device, &gpu.queue, &bodies, settings).map_err(|error| {
            CommandError::new(
                ErrorCode::InvalidState,
                format!("GPU rigid solve failed: {error}"),
            )
            .with_hint(shape_hint())
            .with_details(json!({
                "solver": "GPU",
                "supported_shapes": SUPPORTED_SHAPES,
                "bodies": bodies.len(),
                "frames": frame_count,
            }))
        })?;
    drop(gpu);
    drop(slot);

    if poses.len() != simulation_frames {
        return Err(CommandError::new(
            ErrorCode::InternalError,
            format!(
                "GPU rigid solver returned {} frames for a {}-frame request",
                poses.len(),
                frame_count
            ),
        ));
    }
    for (fi, frame) in poses.iter().enumerate() {
        if frame.len() != bodies.len() {
            return Err(CommandError::new(
                ErrorCode::InternalError,
                format!(
                    "GPU rigid solver returned {} bodies at frame index {fi}, expected {}",
                    frame.len(),
                    bodies.len()
                ),
            ));
        }
    }

    // World matrices for every solved body, then reuse bake.rs's RNA keyframe writer.
    let mut target: BTreeMap<String, Vec<[[f64; 4]; 4]>> = BTreeMap::new();
    for (bi, body) in samples.iter().enumerate() {
        let mut rows = Vec::with_capacity(frame_count);
        for frame in poses.iter().step_by(request.frame_step as usize) {
            rows.push(matrix_from_pose(frame[bi], body.scale));
        }
        target.insert(body.name.clone(), rows);
    }
    let keys = bake::write_keyframes_from_samples(engine, request, keyed_objects, &target, true)
        .map_err(|error| error.with_details(json!({"mutated": true, "gpu_rigid": true})))?;

    let owners = names;
    let first = owners.first().cloned().unwrap_or_default();
    let elapsed_ms = (started.elapsed().as_secs_f64() * 1000.0 * 1000.0).round() / 1000.0;
    Ok(json!({
        "count": 1,
        "baked": [{
            "object": first,
            "objects": owners,
            "kind": "RIGIDBODY",
            "frame_start": request.frame_start,
            "frame_end": request.frame_end,
            "frame_count": frame_count,
            "elapsed_ms": elapsed_ms,
        }],
        "skipped": [],
        "errors": [],
        "frame_start": request.frame_start,
        "frame_end": request.frame_end,
        "frame_step": request.frame_step,
        "total_frames": frame_count,
        "rigid_preset":preset.name,
        "solver": "GPU",
        "keys_inserted": keys.get("keys_inserted").cloned().unwrap_or_else(|| json!(0)),
        "keyed": keys.get("keyed").cloned().unwrap_or_else(|| json!([])),
        "keyed_frames": keys.get("keyed_frames").cloned().unwrap_or_else(|| json!(frame_count)),
    }))
}

pub fn register(reg: &mut crate::HandlerRegistry) {
    reg.register("rigid.solve", handle_solve);
    reg.register("rigid.presets", handle_presets);
}
