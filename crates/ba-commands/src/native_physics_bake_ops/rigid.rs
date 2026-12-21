//! GPU rigid bodies: `rigid.solve`, `rigid.presets` and `bake.physics` with kind RIGIDBODY.
//!
//! The scene's rigid-body world is read from the document (bodies, collision shapes, material
//! values, animated PASSIVE and kinematic bodies), solved by `ba-rigid-gpu` and written back as
//! location and rotation keys on the ACTIVE bodies. A keyed body leaves the rigid-body world, so
//! its keys, not a later simulation, drive it. Shapes, constraints and body options the solver
//! does not implement fail closed before anything is changed.

use super::{
    NativeContext,
    bake::{self, PhysicsRequest},
    scene, sdna,
    xform::{self, M4},
};
use ba_core::dom::{Handle, Kind, NativeEngine};
use ba_protocol::{CommandError, ErrorCode};
use glam::{Quat, Vec3};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::time::Instant;

type Result<T> = std::result::Result<T, CommandError>;

/// Collision shapes the GPU solver understands, by Blender's collision_shape names.
const SUPPORTED_SHAPES: [&str; 5] = ["BOX", "SPHERE", "CAPSULE", "CONVEX_HULL", "MESH"];
const SUPPORTED_FEATURES: [&str; 4] = ["BOX", "SPHERE", "CAPSULE", "CONVEX_HULL/MESH"];
/// `RigidBodyOb.shape` values in SDNA order.
const SHAPE_NAMES: [&str; 8] = [
    "BOX",
    "SPHERE",
    "CAPSULE",
    "CYLINDER",
    "CONE",
    "CONVEX_HULL",
    "MESH",
    "COMPOUND",
];

const FLAG_KINEMATIC: i64 = 1 << 0;
const FLAG_START_DEACTIVATED: i64 = 1 << 4;
const FLAG_DISABLED: i64 = 1 << 5;
const CACHE_BAKED: i64 = 1 << 0;

/// Rigid-body quality presets: name, substeps, iterations.
const PRESET_TABLE: [(&str, u32, u32); 3] =
    [("preview", 3, 2), ("balanced", 6, 4), ("quality", 10, 8)];

#[derive(Debug)]
pub(crate) struct RigidPreset {
    pub(crate) name: &'static str,
    pub(crate) substeps: u32,
    pub(crate) iterations: u32,
}

/// The optional `rigid_preset` parameter; balanced (6 substeps, 4 iterations) by default.
pub(crate) fn parse_preset(params: &Value) -> Result<RigidPreset> {
    let accepted =
        json!({"fix": {"param": "rigid_preset", "accepted": ["preview", "balanced", "quality"]}});
    let raw = match params.get("rigid_preset") {
        None | Some(Value::Null) => "balanced".to_string(),
        Some(Value::String(raw)) => raw.trim().to_ascii_lowercase(),
        Some(other) => {
            return Err(super::invalid(
                format!("'rigid_preset' must be a string, got {other}"),
                "Use rigid_preset: \"preview\", \"balanced\" or \"quality\".",
            )
            .with_details(accepted));
        }
    };
    for (name, substeps, iterations) in PRESET_TABLE {
        if raw == name {
            return Ok(RigidPreset {
                name,
                substeps,
                iterations,
            });
        }
    }
    Err(super::invalid(
        format!("Unknown rigid preset '{raw}'"),
        "Use rigid_preset: \"preview\" (3,2), \"balanced\" (6,4) or \"quality\" (10,8).",
    )
    .with_details(json!({
        "fix": {"param": "rigid_preset", "accepted": ["preview", "balanced", "quality"]},
        "accepted": ["preview", "balanced", "quality"],
    })))
}

/// `rigid.presets`: the quality presets. Pure data, no GPU.
pub fn handle_presets(_ctx: &mut NativeContext<'_>, _params: &Value) -> Result<Value> {
    if !_params.is_null() && !_params.as_object().is_some_and(|map| map.is_empty()) {
        return Err(super::invalid(
            "rigid.presets takes no parameters",
            "Pass {}.",
        ));
    }
    Ok(json!({"presets": ["preview", "balanced", "quality"]}))
}

/// `rigid.solve`: `bake.physics` for the rigid-body world, with `to_keyframes` defaulting to
/// true and `solver` to AUTO.
pub fn handle_solve(ctx: &mut NativeContext<'_>, params: &Value) -> Result<Value> {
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
    if let Some(kind) = map.get("kind")
        && !matches!(kind.as_str(), Some("RIGIDBODY" | "RIGID_BODY"))
    {
        return Err(super::invalid(
            "rigid.solve only accepts rigid-body simulations",
            "Omit kind.",
        ));
    }
    map.insert("kind".into(), json!("RIGIDBODY"));
    if map.get("to_keyframes").is_none_or(Value::is_null) {
        map.insert("to_keyframes".into(), json!(true));
    }
    if map.get("solver").is_none_or(Value::is_null) {
        map.insert("solver".into(), json!("AUTO"));
    }
    bake::handle_physics(ctx, &Value::Object(map))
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

/// The rigid-body world of the active scene: its collection and settings.
struct World {
    collection: Option<Handle>,
    constraints: Option<Handle>,
    time_scale: f32,
    baked: bool,
}

fn world(engine: &NativeEngine) -> Result<Option<World>> {
    let scene_handle = engine
        .active_scene()
        .map_err(|error| scene::shim("reading the active scene", error))?;
    let value = engine
        .value(scene_handle)
        .map_err(|error| scene::shim("reading the active scene", error))?;
    let Some(world) = value.follow("rigidbody_world") else {
        return Ok(None);
    };
    let collection = |field: &str| {
        world
            .follow(field)
            .and_then(|group| engine.find(Kind::Collection, group.id_name()).ok())
    };
    let cache = world
        .follow("shared")
        .and_then(|shared| shared.follow("pointcache"))
        .or_else(|| world.follow("pointcache"));
    Ok(Some(World {
        collection: collection("group"),
        constraints: collection("constraints"),
        time_scale: world.float("time_scale"),
        baked: cache.is_some_and(|cache| cache.int("flag") & CACHE_BAKED != 0),
    }))
}

fn members(engine: &NativeEngine, collection: Option<Handle>) -> Result<Vec<Handle>> {
    let Some(collection) = collection else {
        return Ok(Vec::new());
    };
    engine
        .collection_items(collection, "objects")
        .map_err(|error| scene::shim("reading the rigid-body collection", error))
}

/// Members of the scene's rigid-body world that carry a rigid body, by name.
pub(crate) fn world_objects(engine: &NativeEngine) -> Vec<String> {
    let Ok(Some(world)) = world(engine) else {
        return Vec::new();
    };
    members(engine, world.collection)
        .unwrap_or_default()
        .into_iter()
        .filter(|&object| {
            engine
                .value(object)
                .is_ok_and(|value| value.follow("rigidbody_object").is_some())
        })
        .filter_map(|object| scene::name(engine, object).ok())
        .collect()
}

/// Rigid bodies the filter selects whose body is ACTIVE. A PASSIVE body follows its own
/// animation, so keying it would overwrite that animation.
pub(crate) fn active_bodies(engine: &NativeEngine, filter: &[String]) -> Vec<String> {
    world_objects(engine)
        .into_iter()
        .filter(|name| filter.is_empty() || filter.contains(name))
        .filter(|name| {
            engine
                .find(Kind::Object, name)
                .and_then(|object| engine.value(object))
                .ok()
                .and_then(|value| value.follow("rigidbody_object"))
                .is_some_and(|body| body.int("type") == 0)
        })
        .collect()
}

/// Whether the scene has a rigid-body world with at least one body.
pub(crate) fn present(engine: &NativeEngine) -> bool {
    !world_objects(engine).is_empty()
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

fn matrix_from_pose(pose: ba_rigid_gpu::Pose, scale: [f64; 3]) -> M4 {
    let r = xform::mat3_from_quat(pose_quat_wxyz(&pose.rotation));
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

fn pose_of(matrix: M4) -> (ba_rigid_gpu::Pose, [f64; 3]) {
    let (position, rotation, scale) = xform::decompose(matrix);
    (
        ba_rigid_gpu::Pose {
            position: Vec3::new(position[0] as f32, position[1] as f32, position[2] as f32),
            rotation: Quat::from_xyzw(
                rotation[1] as f32,
                rotation[2] as f32,
                rotation[3] as f32,
                rotation[0] as f32,
            )
            .normalize(),
        },
        scale,
    )
}

fn same_pose(a: ba_rigid_gpu::Pose, b: ba_rigid_gpu::Pose) -> bool {
    (a.position - b.position).length() <= 1e-6 && a.rotation.abs_diff_eq(b.rotation, 1e-6)
}

/// Triangles of the mesh's faces, concave polygons included; a triangle that repeats a
/// vertex is refused.
fn mesh_triangles(mesh: &ba_blend::mesh::Mesh, name: &str) -> Result<Vec<[u32; 3]>> {
    let malformed = |what: &str| {
        CommandError::new(
            ErrorCode::BlenderError,
            format!("Rigid-body GPU {name}: {what}"),
        )
    };
    let mut faces = Vec::new();
    let mut local = Vec::new();
    for range in mesh.face_offsets.windows(2) {
        let corners = usize::try_from(range[0])
            .ok()
            .zip(usize::try_from(range[1]).ok())
            .and_then(|(start, end)| mesh.corner_verts.get(start..end))
            .ok_or_else(|| malformed("mesh face is outside its corner table"))?;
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
            .map_err(|error| malformed(&format!("cannot triangulate mesh: {error}")))?;
        for triangle in &local {
            let [a, b, c] = triangle.map(|corner| u32::try_from(corners[corner]));
            let (Ok(a), Ok(b), Ok(c)) = (a, b, c) else {
                return Err(malformed("negative triangle index"));
            };
            if a == b || b == c || a == c {
                return Err(malformed("degenerate mesh triangle"));
            }
            faces.push([a, b, c]);
        }
    }
    if faces.is_empty() {
        return Err(unsupported(
            format!("{name}: GPU rigid hull/mesh shape has no faces"),
            "Use a mesh with at least one face, or a primitive collision shape.",
            json!({"object": name, "shape": "MESH"}),
        ));
    }
    Ok(faces)
}

fn signed_volume(vertices: &[Vec3], faces: &[[u32; 3]]) -> f64 {
    faces
        .iter()
        .filter_map(|face| {
            let [a, b, c] = face.map(|index| vertices.get(index as usize).map(|v| v.as_dvec3()));
            Some(a?.dot(b?.cross(c?)) / 6.0)
        })
        .sum()
}

/// The collision shape of one body, from its authored mesh scaled by the object's world scale.
fn shape_for_body(
    engine: &NativeEngine,
    object: Handle,
    name: &str,
    shape_name: &str,
    scale: [f64; 3],
    mass: f32,
) -> Result<ba_rigid_gpu::Shape> {
    let object_type = scene::object_type(engine, object)?;
    if object_type != "MESH" {
        return Err(unsupported(
            format!("{name}: GPU rigid bodies require MESH objects, got {object_type}"),
            "Use a mesh object for rigid-body collision shapes.",
            json!({"object": name, "type": object_type}),
        ));
    }
    let mesh = engine
        .mesh_read(object)
        .map_err(|error| scene::shim(&format!("reading the mesh of '{name}'"), error))?;
    if mesh.positions.is_empty() {
        return Err(unsupported(
            format!("{name}: GPU rigid body has an empty or malformed mesh"),
            "Give the object a non-empty mesh, or use a primitive collision shape.",
            json!({"object": name}),
        ));
    }
    let scale = Vec3::new(scale[0] as f32, scale[1] as f32, scale[2] as f32);
    let vertices: Vec<Vec3> = mesh
        .positions
        .iter()
        .map(|&p| Vec3::from(p) * scale)
        .collect();
    if vertices.iter().any(|v| !v.is_finite()) {
        return Err(unsupported(
            format!("{name}: mesh vertex is not finite"),
            "Remove NaN/Inf vertices before baking.",
            json!({"object": name}),
        ));
    }
    let min = vertices
        .iter()
        .copied()
        .fold(Vec3::splat(f32::INFINITY), Vec3::min);
    let max = vertices
        .iter()
        .copied()
        .fold(Vec3::splat(f32::NEG_INFINITY), Vec3::max);
    let half = (max - min) * 0.5;
    let degenerate = |what: &str, hint: &str| {
        unsupported(
            format!("{name}: {shape_name} collision shape has {what}"),
            hint,
            json!({"object": name, "shape": shape_name}),
        )
    };
    Ok(match shape_name {
        "BOX" => {
            if half.x <= 0.0 || half.y <= 0.0 || half.z <= 0.0 {
                return Err(degenerate(
                    "degenerate dimensions",
                    "Give the mesh positive extent in all three axes.",
                ));
            }
            ba_rigid_gpu::Shape::Box { half }
        }
        "SPHERE" => {
            let radius = half.x.max(half.y).max(half.z);
            if radius <= 0.0 {
                return Err(degenerate("zero radius", "Give the mesh positive extent."));
            }
            ba_rigid_gpu::Shape::Sphere { radius }
        }
        "CAPSULE" => {
            // The solver's capsules run along local Z.
            let radius = half.x.min(half.y);
            if radius <= 0.0 {
                return Err(degenerate(
                    "degenerate radius",
                    "Give the mesh positive X/Y extent.",
                ));
            }
            ba_rigid_gpu::Shape::Capsule {
                radius,
                half_segment: (half.z - radius).max(0.0),
            }
        }
        "CONVEX_HULL" => ba_rigid_gpu::Shape::convex_hull(&vertices).map_err(|error| {
            unsupported(
                format!("{name}: {error}"),
                "Use a simpler collision mesh or a primitive collision shape.",
                json!({"object": name}),
            )
        })?,
        "MESH" => {
            let mut faces = mesh_triangles(&mesh, name)?;
            if signed_volume(&vertices, &faces) < 0.0 {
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
    })
}

/// Finish the keyed bodies: make their keys linear, take each out of the rigid-body world's
/// collection and clear its rigid-body pointer, so nothing simulates over the keys. A body
/// whose only link into the scene was that collection stays in the scene.
fn release_bodies(ctx: &mut NativeContext<'_>, objects: &[String], frames: &[i64]) -> Result<()> {
    let hint =
        "Rigid bodies could not be removed, so the keys would be overridden by a later simulation.";
    let collection = world(ctx.engine)?.and_then(|world| world.collection);
    if let Some(collection) = collection {
        let collection_name = scene::name(ctx.engine, collection)?;
        for name in objects {
            let run = |engine: &mut NativeEngine| -> ba_core::dom::Result<()> {
                let collection = engine.find(Kind::Collection, &collection_name)?;
                let object = engine.find(Kind::Object, name)?;
                if !engine
                    .collection_items(collection, "objects")?
                    .contains(&object)
                {
                    return Ok(());
                }
                let in_scene = scene::scene_collections(engine)?;
                let mut elsewhere = false;
                for &other in in_scene.iter().filter(|&&other| other != collection) {
                    elsewhere |= engine.collection_items(other, "objects")?.contains(&object);
                }
                if !elsewhere && in_scene.contains(&collection) {
                    engine.link_object(in_scene[0], object)?;
                }
                let collection = engine.find(Kind::Collection, &collection_name)?;
                let object = engine.find(Kind::Object, name)?;
                engine.unlink_object(collection, object)
            };
            run(ctx.engine).map_err(|error| {
                scene::shim(&format!("removing the rigid body of '{name}'"), error).with_hint(hint)
            })?;
        }
    }
    let mut patches = sdna::Patches::new(ctx.engine);
    let scene = ctx.engine.value(ctx.engine.active_scene()?)?;
    if let Some(world) = scene.follow("rigidbody_world")
        && let Some(cache) = world
            .follow("shared")
            .and_then(|shared| shared.follow("pointcache"))
            .or_else(|| world.follow("pointcache"))
        && let Some(flag) = cache.field("flag")
    {
        // Removing even one member invalidates the world's shared simulation.
        patches.int(flag, (cache.int("flag") & !(CACHE_BAKED | 4)) | 2)?;
    }
    for name in objects {
        let handle = scene::object(ctx.engine, name)?;
        let rotation = scene::rotation_path(&scene::rotation_mode(ctx.engine, handle));
        scene::shape_keys(
            ctx.engine,
            &mut patches,
            name,
            &["location", rotation],
            scene::KeyShape::Linear(frames),
        )?;
        let value = ctx
            .engine
            .value(scene::object(ctx.engine, name)?)
            .map_err(|error| scene::shim("reading a rigid body", error))?;
        if let Some(pointer) = value.field("rigidbody_object") {
            patches.null_pointer(pointer)?;
        }
    }
    patches
        .apply(ctx.engine, ctx.hooks)
        .map_err(|error| error.with_hint(hint))
}

/// Solve the rigid-body world on the GPU and key `keyed_objects` from the result.
pub(crate) fn run(
    ctx: &mut NativeContext<'_>,
    request: &PhysicsRequest,
    keyed_objects: &[String],
    preset: &RigidPreset,
) -> Result<Value> {
    let started = Instant::now();
    let world = world(ctx.engine)?.ok_or_else(|| {
        super::state(
            "GPU rigid bake requires a rigid-body world",
            "Create a rigid-body world and add rigid bodies to it.",
        )
    })?;
    if !request.overwrite && world.baked {
        return Err(unsupported(
            "The rigid-body cache is already baked",
            "Set overwrite: true to replace it.",
            json!({"already_baked": true}),
        ));
    }
    let constraint_hint = "Remove rigid-body constraints before a GPU rigid bake.";
    let constraints = members(ctx.engine, world.constraints)?.len();
    if constraints > 0 {
        return Err(unsupported(
            "GPU rigid solver does not support rigid-body constraints",
            constraint_hint,
            json!({"constraints": constraints}),
        ));
    }
    for (name, object) in scene::scene_objects(ctx.engine)? {
        let constrained = ctx
            .engine
            .value(object)
            .is_ok_and(|value| value.ptr("rigidbody_constraint") != 0);
        if constrained {
            return Err(unsupported(
                format!("GPU rigid solver does not support rigid-body constraint '{name}'"),
                constraint_hint,
                json!({"object": name}),
            ));
        }
    }

    let names = world_objects(ctx.engine);
    if names.is_empty() {
        return Err(super::state(
            "GPU rigid bake found no rigid bodies in the scene's rigid-body world",
            "Add objects to the rigid-body world with an ACTIVE or PASSIVE rigid body.",
        ));
    }
    // The request's range is within the scene's frame limits, so this cannot overflow.
    let samples = (request.frame_end - request.frame_start) / request.frame_step + 1;
    let simulation_frames = (samples - 1) * request.frame_step + 1;
    if simulation_frames > 16384 {
        return Err(unsupported(
            "Rigid GPU frame range exceeds 16384",
            "Use a shorter range.",
            json!({"frames": simulation_frames}),
        ));
    }
    let simulation_frames = simulation_frames as usize;
    let frames = request.frames();
    let frame_count = frames.len();
    let initial = scene::world_matrices(ctx.engine, &names, &frames[..1])?
        .pop()
        .unwrap_or_default();
    let gravity = Vec3::from(scene::gravity(ctx.engine));
    let fps = (scene::fps(ctx.engine) / f64::from(world.time_scale.max(1e-6))) as f32;

    let mut bodies = Vec::with_capacity(names.len());
    let mut scales = Vec::with_capacity(names.len());
    let mut animated = Vec::new();
    let mut common_groups = u32::MAX;
    for (index, name) in names.iter().enumerate() {
        let object = scene::object(ctx.engine, name)?;
        let value = ctx
            .engine
            .value(object)
            .map_err(|error| scene::shim("reading a rigid body", error))?;
        let body = value
            .follow("rigidbody_object")
            .ok_or_else(|| scene::internal(format!("'{name}' lost its rigid body")))?;
        let flag = body.int("flag");
        if flag & FLAG_DISABLED != 0 {
            return Err(unsupported(
                format!("{name}: disabled rigid bodies are not supported by the GPU solver"),
                "Enable the rigid body or remove it from the rigid-body world.",
                json!({"object": name}),
            ));
        }
        let active_type = body.int("type") == 0;
        let kinematic = flag & FLAG_KINEMATIC != 0;
        let is_active = active_type && !kinematic;
        common_groups &= body.int("col_groups") as u32;
        let evaluated_source = body.int("mesh_source") != 0 && value.ptr("modifiers.first") != 0;
        if common_groups == 0
            || flag & FLAG_START_DEACTIVATED != 0
            || (kinematic && active_type)
            || evaluated_source
        {
            return Err(unsupported(
                format!(
                    "{name}: unsupported collision filtering, deactivation, animated ACTIVE body or evaluated geometry"
                ),
                "Give the bodies one shared collision collection, disable start-deactivated and animated ACTIVE bodies, and apply modifiers on collision meshes.",
                json!({"object": name}),
            ));
        }
        let mass = if is_active { body.float("mass") } else { 0.0 };
        let shape_name = usize::try_from(body.int("shape"))
            .ok()
            .and_then(|shape| SHAPE_NAMES.get(shape).copied())
            .unwrap_or("UNKNOWN");
        let matrix = initial.get(name).copied().ok_or_else(|| {
            scene::internal(format!(
                "No evaluated transform for rigid body '{name}' at frame {}",
                frames[0]
            ))
        })?;
        let (pose, scale) = pose_of(matrix);
        let shape = shape_for_body(ctx.engine, object, name, shape_name, scale, mass)?;
        let mut solver_body = ba_rigid_gpu::Body::new(shape, pose.position, mass);
        solver_body.rotation = pose.rotation;
        solver_body.friction = body.float("friction");
        solver_body.restitution = body.float("restitution");
        solver_body.linear_damping = body.float("lin_damping");
        solver_body.angular_damping = body.float("ang_damping");
        bodies.push(solver_body);
        scales.push(scale);
        if mass == 0.0
            && (kinematic
                || value.ptr("adt") != 0
                || value.ptr("parent") != 0
                || value.ptr("constraints.first") != 0)
        {
            animated.push(index);
        }
    }

    // Animated PASSIVE and kinematic bodies become solver keyframes; still ones stay static.
    if !animated.is_empty() {
        let moving: Vec<String> = animated.iter().map(|&index| names[index].clone()).collect();
        let timeline: Vec<i64> = (0..simulation_frames as i64)
            .map(|i| frames[0] + i)
            .collect();
        let sampled = scene::world_matrices(ctx.engine, &moving, &timeline)?;
        for index in animated {
            let name = &names[index];
            let poses = sampled
                .iter()
                .map(|frame| {
                    frame
                        .get(name)
                        .copied()
                        .map(|matrix| pose_of(matrix).0)
                        .ok_or_else(|| {
                            scene::internal(format!(
                                "No evaluated transform for rigid body '{name}'"
                            ))
                        })
                })
                .collect::<Result<Vec<_>>>()?;
            if let Some(&first) = poses.first()
                && poses.iter().any(|&pose| !same_pose(pose, first))
            {
                bodies[index].keyframes = poses;
            }
        }
    }

    let rejected = |what: &str, error: &dyn std::fmt::Display| {
        CommandError::new(ErrorCode::InvalidState, format!("{what}: {error}"))
            .with_hint(shape_hint())
            .with_details(json!({
                "solver": "GPU",
                "supported_shapes": SUPPORTED_SHAPES,
                "bodies": bodies.len(),
                "frames": frame_count,
            }))
    };
    let settings = ba_rigid_gpu::Settings {
        frames: simulation_frames as u32,
        fps,
        gravity,
        substeps: preset.substeps,
        iterations: preset.iterations,
        ..Default::default()
    };
    ba_rigid_gpu::estimate_bytes(&bodies, settings)
        .map_err(|error| rejected("GPU rigid solver rejected the scene before solving", &error))?;

    let slot = ctx.host.gpu_slot()?;
    let gpu = ba_fluid_gpu::gpu_context::GpuContext::acquire().map_err(|error| {
        super::state(
            format!("GPU rigid solver unavailable: {error}"),
            "Ensure a wgpu adapter is available (Metal, Vulkan or DX12).",
        )
    })?;
    let poses = ba_rigid_gpu::solve(&gpu.device, &gpu.queue, &bodies, settings)
        .map_err(|error| rejected("GPU rigid solve failed", &error))?;
    drop(gpu);
    drop(slot);
    if poses.len() != simulation_frames || poses.iter().any(|frame| frame.len() != bodies.len()) {
        return Err(scene::internal(format!(
            "GPU rigid solver returned {} frames for a {simulation_frames}-frame request",
            poses.len()
        )));
    }
    if ctx.host.cancelled() {
        return Err(CommandError::new(
            ErrorCode::JobCancelled,
            "The rigid bake was cancelled",
        ));
    }

    // Every solved body's world matrix: a keyed child needs its solved parent, not the rest pose.
    let mut solved: BTreeMap<String, Vec<M4>> = BTreeMap::new();
    for (index, name) in names.iter().enumerate() {
        let rows = poses
            .iter()
            .step_by(request.frame_step as usize)
            .map(|frame| matrix_from_pose(frame[index], scales[index]))
            .collect();
        solved.insert(name.clone(), rows);
    }
    let mutated =
        |error: CommandError| error.with_details(json!({"mutated": true, "gpu_rigid": true}));
    let keys = scene::write_transform_keys(ctx.engine, ctx.hooks, keyed_objects, &frames, &solved)
        .map_err(mutated)?;
    release_bodies(ctx, keyed_objects, &frames).map_err(mutated)?;

    Ok(json!({
        "count": 1,
        "baked": [{
            "object": names.first().cloned().unwrap_or_default(),
            "objects": names,
            "kind": "RIGIDBODY",
            "frame_start": request.frame_start,
            "frame_end": request.frame_end,
            "frame_count": frame_count,
            "elapsed_ms": super::round_ms(started.elapsed().as_secs_f64() * 1000.0),
        }],
        "skipped": [],
        "errors": [],
        "frame_start": request.frame_start,
        "frame_end": request.frame_end,
        "frame_step": request.frame_step,
        "total_frames": frame_count,
        "rigid_preset": preset.name,
        "solver": "GPU",
        "keys_inserted": keys["keys_inserted"],
        "keyed": keys["keyed"],
        "keyed_frames": keys["keyed_frames"],
    }))
}
#[cfg(test)]
mod tests {
    use super::super::testing::{self, Session};
    use super::*;

    fn height(engine: &mut NativeEngine, name: &str, frame: i64) -> f64 {
        scene::world_matrices(engine, &[name.to_string()], &[frame]).unwrap()[0][name][2][3]
    }

    #[test]
    fn presets_are_pure_data() {
        let mut session = Session::new(testing::factory());
        let result = session.run("rigid.presets", json!({})).unwrap();
        assert_eq!(
            result,
            json!({"presets": ["preview", "balanced", "quality"]})
        );
        testing::assert_contract("rigid.presets", &json!({}), &result);
        assert_eq!(parse_preset(&json!({})).unwrap().name, "balanced");
        let quality = parse_preset(&json!({"rigid_preset": " Quality "})).unwrap();
        assert_eq!((quality.substeps, quality.iterations), (10, 8));
        assert_eq!(
            parse_preset(&json!({"rigid_preset": "ultra"}))
                .unwrap_err()
                .code,
            ErrorCode::ValidationError
        );
    }

    #[test]
    fn the_world_is_read_from_the_document() {
        let engine = testing::fixture("rigid");
        assert_eq!(
            world_objects(&engine),
            ["Floor", "BoxA", "BoxB", "Ball", "Pusher"]
        );
        assert_eq!(active_bodies(&engine, &[]), ["BoxA", "BoxB", "Ball"]);
        assert_eq!(
            active_bodies(&engine, &["Ball".into(), "Floor".into()]),
            ["Ball"]
        );
        assert!(present(&engine));
        assert!(!present(&testing::factory()));
        assert!(world_objects(&testing::factory()).is_empty());
    }

    #[test]
    fn a_solve_keys_the_active_bodies_and_plays_back() {
        if !testing::gpu() {
            return;
        }
        let params = json!({"frame_start": 1, "frame_end": 12, "rigid_preset": "preview"});
        let mut session = Session::new(testing::fixture("rigid"));
        let start = height(&mut session.engine, "Ball", 1);
        let result = session.run("rigid.solve", params.clone()).unwrap();
        testing::assert_contract("rigid.solve", &params, &result);
        assert_eq!(result["solver"], "GPU");
        assert_eq!(result["rigid_preset"], "preview");
        assert_eq!(result["count"], 1);
        assert_eq!(result["baked"][0]["kind"], "RIGIDBODY");
        assert_eq!(
            result["baked"][0]["objects"],
            json!(["Floor", "BoxA", "BoxB", "Ball", "Pusher"])
        );
        assert_eq!(result["keyed_frames"], 12);
        let keyed: Vec<(&str, &str, u64)> = result["keyed"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| {
                (
                    row["object"].as_str().unwrap(),
                    row["rotation_mode"].as_str().unwrap(),
                    row["channels"].as_u64().unwrap(),
                )
            })
            .collect();
        assert_eq!(
            keyed,
            [
                ("BoxA", "XYZ", 6),
                ("BoxB", "XYZ", 6),
                ("Ball", "QUATERNION", 7)
            ]
        );
        assert_eq!(result["keys_inserted"], (6 + 6 + 7) * 12);

        // The keyed bodies left the world; the floor and the pusher are still bodies.
        assert_eq!(world_objects(&session.engine), ["Floor", "Pusher"]);
        assert!(active_bodies(&session.engine, &[]).is_empty());

        // Frame 1 is the authored pose; afterwards the ball is in free fall: after 11 frames
        // at 24 fps it has dropped g t² / 2 ≈ 1.03 m and has not reached the floor.
        assert!((height(&mut session.engine, "Ball", 1) - start).abs() < 1e-5);
        let fallen = start - height(&mut session.engine, "Ball", 12);
        assert!((fallen - 1.03).abs() < 0.12, "{fallen}");
        let mut previous = f64::MAX;
        for frame in 1..=12 {
            let z = height(&mut session.engine, "Ball", frame);
            assert!(
                z.is_finite() && z <= previous + 1e-6 && z > 0.45,
                "{frame}: {z}"
            );
            previous = z;
        }
        // The keys are in the document: a reopened copy plays the same motion.
        let mut reopened = NativeEngine::from_bytes(session.engine.exact_save()).unwrap();
        assert_eq!(
            height(&mut reopened, "Ball", 12),
            height(&mut session.engine, "Ball", 12)
        );
        assert_eq!(session.engine.frame(), 1);
    }

    #[test]
    fn the_same_scene_solves_to_the_same_document() {
        if !testing::gpu() {
            return;
        }
        let run = || {
            let mut session = Session::new(testing::fixture("rigid"));
            session
                .run(
                    "bake.physics",
                    json!({"kind": "RIGID_BODY", "to_keyframes": true, "frame_end": 6, "frame_step": 5, "solver": "GPU"}),
                )
                .unwrap();
            session.engine.exact_save().to_vec()
        };
        let first = run();
        assert_eq!(first, run());
        assert_ne!(first, testing::fixture("rigid").exact_save());
    }

    #[test]
    fn a_step_samples_fewer_keys_and_a_filter_keys_one_body() {
        if !testing::gpu() {
            return;
        }
        let mut session = Session::new(testing::fixture("rigid"));
        let params =
            json!({"objects": ["BoxA"], "frame_start": 2, "frame_end": 10, "frame_step": 4});
        let result = session.run("rigid.solve", params.clone()).unwrap();
        testing::assert_contract("rigid.solve", &params, &result);
        assert_eq!(result["keyed_frames"], 3);
        assert_eq!(result["total_frames"], 3);
        assert_eq!(result["keyed"].as_array().unwrap().len(), 1);
        assert_eq!(result["keys_inserted"], 18);
        assert_eq!(
            world_objects(&session.engine),
            ["Floor", "BoxB", "Ball", "Pusher"]
        );
        assert_eq!(result["requested_objects"], json!(["BoxA"]));
    }

    #[test]
    fn requests_the_solver_cannot_serve_fail_and_change_nothing() {
        let mut session = Session::new(testing::fixture("rigid"));
        let before = session.engine.exact_save().to_vec();
        for (params, code) in [
            (json!({"solver": "BULLET"}), ErrorCode::InvalidState),
            (json!({"to_keyframes": false}), ErrorCode::InvalidState),
            (json!({"objects": ["Floor"]}), ErrorCode::InvalidState),
            (json!({"rigid_preset": "ultra"}), ErrorCode::ValidationError),
            (json!({"solver": "CPU"}), ErrorCode::ValidationError),
            (
                json!({"frame_start": 9, "frame_end": 3}),
                ErrorCode::ValidationError,
            ),
            (
                json!({"frame_start": 1, "frame_end": 20000}),
                ErrorCode::InvalidState,
            ),
        ] {
            let error = session.run("rigid.solve", params.clone()).unwrap_err();
            assert_eq!(error.code, code, "{params}: {}", error.message);
            assert_eq!(session.engine.exact_save(), before, "{params}");
        }
        assert_eq!(
            session.run("rigid.solve", json!([1])).unwrap_err().code,
            ErrorCode::ValidationError
        );
        let mut empty = Session::new(testing::factory());
        let error = empty.run("rigid.solve", json!({})).unwrap_err();
        assert_eq!(error.code, ErrorCode::InvalidState);
        assert!(
            error.message.contains("no ACTIVE rigid body"),
            "{}",
            error.message
        );
    }

    #[test]
    fn concave_faces_are_cut_into_triangles_that_cover_them() {
        // An L-shaped hexagon whose first corner is the inner one: a fan from it would fold.
        let mesh = ba_blend::mesh::Mesh {
            positions: vec![
                [1., 1., 0.],
                [1., 2., 0.],
                [0., 2., 0.],
                [0., 0., 0.],
                [2., 0., 0.],
                [2., 1., 0.],
            ],
            corner_verts: vec![0, 1, 2, 3, 4, 5],
            face_offsets: vec![0, 6],
            ..Default::default()
        };
        let triangles = mesh_triangles(&mesh, "L").unwrap();
        assert_eq!(triangles.len(), 4);
        let mut area = 0.0;
        for triangle in &triangles {
            let [a, b, c] = triangle.map(|index| Vec3::from(mesh.positions[index as usize]));
            let normal = (b - a).cross(c - a);
            assert!(normal.z > 1e-6, "{triangle:?} is folded or empty");
            area += 0.5 * normal.z;
        }
        assert!((area - 3.0).abs() < 1e-6, "{area}");
        let empty = ba_blend::mesh::Mesh::default();
        assert_eq!(
            mesh_triangles(&empty, "Empty").unwrap_err().code,
            ErrorCode::InvalidState
        );
    }

    #[test]
    fn stepped_keys_are_linear_and_a_body_stays_in_its_scene() {
        if !testing::gpu() {
            return;
        }
        let mut session = Session::new(testing::fixture("rigid"));
        // Make the world's collection the only scene collection that holds BoxA.
        let scene_handle = session.engine.active_scene().unwrap();
        let master = session
            .engine
            .ptr(scene_handle, "master_collection")
            .unwrap()
            .unwrap();
        let world = session
            .engine
            .find(Kind::Collection, "RigidBodyWorld")
            .unwrap();
        session.engine.link_child(master, world).unwrap();
        for (name, collection) in scene::scene_collections(&session.engine)
            .unwrap()
            .into_iter()
            .map(|collection| {
                (
                    scene::name(&session.engine, collection).unwrap(),
                    collection,
                )
            })
            .collect::<Vec<_>>()
        {
            let box_a = scene::object(&session.engine, "BoxA").unwrap();
            let holds = session
                .engine
                .collection_items(collection, "objects")
                .unwrap()
                .contains(&box_a);
            if name != "RigidBodyWorld" && holds {
                let collection = session.engine.find(Kind::Collection, &name).unwrap();
                session.engine.unlink_object(collection, box_a).unwrap();
            }
        }
        assert!(
            scene::scene_objects(&session.engine)
                .unwrap()
                .iter()
                .any(|(name, _)| name == "BoxA")
        );
        let rest = height(&mut session.engine, "BoxA", 1);

        session
            .run(
                "rigid.solve",
                json!({"objects": ["BoxA"], "frame_start": 2, "frame_end": 10, "frame_step": 4}),
            )
            .unwrap();
        assert_eq!(
            world_objects(&session.engine),
            ["Floor", "BoxB", "Ball", "Pusher"]
        );
        assert!(
            scene::scene_objects(&session.engine)
                .unwrap()
                .iter()
                .any(|(name, _)| name == "BoxA"),
            "a keyed body does not leave the scene with its rigid body"
        );
        // Between two sampled frames the body moves on a straight line.
        let at: Vec<f64> = (2..=10)
            .map(|frame| height(&mut session.engine, "BoxA", frame))
            .collect();
        assert!(at[0] > at[4] && at[4] > at[8], "{at:?}");
        for (first, last) in [(0, 4), (4, 8)] {
            for step in 1..4 {
                let line = at[first] + (at[last] - at[first]) * step as f64 / 4.0;
                assert!((at[first + step] - line).abs() < 1e-4, "{at:?}");
            }
        }
        // The scene is on frame 1: the authored transform is the pose of that frame.
        let box_a = scene::object(&session.engine, "BoxA").unwrap();
        let authored = session.engine.get_json(box_a, "location").unwrap();
        assert!(
            (authored[2].as_f64().unwrap() - rest).abs() < 1e-4,
            "{authored}"
        );
        assert!((height(&mut session.engine, "BoxA", 1) - rest).abs() < 1e-4);
    }
    #[test]
    fn axis_angle_and_existing_keys_are_scoped_to_the_baked_range() {
        if !testing::gpu() {
            return;
        }
        let mut session = Session::new(testing::fixture("rigid"));
        let handle = scene::object(&session.engine, "BoxA").unwrap();
        session
            .engine
            .set_str(handle, "rotation_mode", "AXIS_ANGLE")
            .unwrap();
        for (frame, z) in [(1., 3.), (4., 4.)] {
            session
                .engine
                .set_vec(handle, "location", &[0., 0., z])
                .unwrap();
            session
                .engine
                .keyframe_insert(handle, "location", -1, Some(frame))
                .unwrap();
        }
        let result = session
            .run(
                "rigid.solve",
                json!({"frame_start":2,"frame_end":10,"frame_step":4,"objects":["BoxA"]}),
            )
            .unwrap();
        assert_eq!(result["keyed"][0]["channels"], 7);
        assert_eq!(result["keyed"][0]["rotation_mode"], "AXIS_ANGLE");
        let handle = scene::object(&session.engine, "BoxA").unwrap();
        let action = session
            .engine
            .value(handle)
            .unwrap()
            .follow("adt")
            .unwrap()
            .follow("action")
            .unwrap();
        let decoded = ba_blend::rig::action(action).unwrap();
        let axis: Vec<_> = decoded
            .all_fcurves()
            .filter(|c| c.path() == "rotation_axis_angle")
            .collect();
        assert_eq!(axis.len(), 4);
        assert!(
            axis.iter()
                .all(|c| c.keys().iter().all(|k| k.interpolation == 1))
        );
        assert_eq!(session.engine.get_json(handle, "location").unwrap()[2], 3.);
        assert!((height(&mut session.engine, "BoxA", 1) - 3.).abs() < 1e-5);
        let first = height(&mut session.engine, "BoxA", 2);
        let last = height(&mut session.engine, "BoxA", 6);
        assert!((height(&mut session.engine, "BoxA", 4) - (first + last) * 0.5).abs() < 1e-5);
    }
}
