//! Physics bakes and cache clearing: `bake.physics` and `bake.clear`.
//!
//! `bake.physics` validates the request and hands each simulation family to its GPU solver:
//! rigid bodies to keyframes, cloth and soft bodies to point caches, fluids to sequences. A
//! family the native engine has no solver for is reported, never silently skipped.
//! `bake.clear` frees point caches in the document: it clears the baked state, removes the
//! cache's frame files and undoes what a native bake switched off.

use super::{NativeContext, cloth, fluid, registry, rigid, scene, snow, softbody};
use ba_data_abi::blend::Value as Sdna;
use ba_core::dom::{Kind, NativeEngine};
use ba_core::engine_abi::{CommandError, ErrorCode};
use serde_json::{Value, json};
use std::path::PathBuf;
use std::time::Instant;

type Result<T> = std::result::Result<T, CommandError>;

/// What `bake.physics` asks one solver for, after validation.
#[derive(Clone, Debug)]
pub(crate) struct PhysicsRequest {
    /// Object filter from the request; empty means every object.
    pub objects: Vec<String>,
    pub frame_start: i64,
    /// Last frame, inclusive.
    pub frame_end: i64,
    pub frame_step: i64,
    pub overwrite: bool,
}

impl PhysicsRequest {
    /// Sampled frames: frame_start, then every frame_step up to frame_end.
    pub(crate) fn frames(&self) -> Vec<i64> {
        (self.frame_start..=self.frame_end)
            .step_by(self.frame_step.max(1) as usize)
            .collect()
    }
}

use super::invalid;
const CACHE_TYPES: [&str; 6] = [
    "point_cache",
    "cloth",
    "softbody",
    "rigidbody",
    "particle",
    "geometry_nodes",
];

/// Blender PTCACHE_TYPE_* ids. Never include the legacy smoke caches (3 and 4).
fn pt_types(types: &[&str]) -> Vec<i64> {
    if types.contains(&"point_cache") {
        return vec![0, 1, 2, 5, 6, 7];
    }
    let mut ids = Vec::new();
    for ty in types {
        ids.extend_from_slice(match *ty {
            "softbody" => &[0][..],
            "cloth" => &[2],
            "rigidbody" => &[6],
            "particle" => &[1, 7],
            _ => &[],
        });
    }
    ids
}

pub(crate) fn boolean(params: &Value, key: &str, default: bool) -> Result<bool> {
    match params.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(flag)) => Ok(*flag),
        _ => Err(invalid(
            format!("'{key}' must be a boolean"),
            "Use true or false.",
        )),
    }
}

/// Prevent misspelled filters or non-object requests from becoming a scene-wide bake or clear.
fn fields(params: &Value, allowed: &[&str]) -> Result<()> {
    if params.is_null() {
        return Ok(());
    }
    let map = params.as_object().ok_or_else(|| {
        invalid(
            "Expected an object of bake parameters",
            "Pass named parameters.",
        )
    })?;
    if let Some(key) = map.keys().find(|key| !allowed.contains(&key.as_str())) {
        return Err(invalid(
            format!("Unknown bake parameter '{key}'"),
            "Check the command's named parameters.",
        ));
    }
    Ok(())
}

fn string_list(params: &Value, key: &str) -> Result<Vec<String>> {
    let Some(value) = params.get(key) else {
        return Ok(Vec::new());
    };
    if value.is_null() {
        return Ok(Vec::new());
    }
    let Some(items) = value.as_array() else {
        return Err(invalid(
            format!("'{}' must be an array of object names", key),
            format!(
                "Pass '{}': [\"Cloth\", \"Flag\"] or omit it to target every object.",
                key
            ),
        ));
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let Some(name) = item.as_str() else {
            return Err(invalid(
                format!("'{}' must contain only strings", key),
                "Object names are exact Blender object names, e.g. \"Cube\".",
            ));
        };
        if name.trim().is_empty() {
            return Err(invalid(
                format!("'{}' contains an empty object name", key),
                "Use exact non-empty object names, or omit the filter.",
            ));
        }
        out.push(name.to_string());
    }
    Ok(out)
}

fn int_param(params: &Value, key: &str, default: i64) -> Result<i64> {
    match params.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(value) => value.as_i64().ok_or_else(|| {
            invalid(
                format!("'{}' must be an integer, got {}", key, value),
                "Frames and steps are whole numbers (e.g. frame_start: 1).",
            )
        }),
    }
}

fn canonical_bake_type(raw: &str) -> Option<&'static str> {
    let normalized = raw.trim().to_ascii_lowercase().replace('-', "_");
    match normalized.as_str() {
        "point_cache" | "pointcache" | "cache" | "caches" | "dynamic_paint" => Some("point_cache"),
        "particle" | "particles" => Some("particle"),
        "cloth" => Some("cloth"),
        "softbody" | "soft_body" => Some("softbody"),
        "rigidbody" | "rigid_body" | "rb" => Some("rigidbody"),
        "fluid" | "liquid" | "smoke" | "gas" => Some("fluid"),
        "snow" => Some("snow"),
        "geometry_nodes" | "geonodes" | "geometry_node" | "simulation" | "simulation_zone" => {
            Some("geometry_nodes")
        }
        "all" | "everything" | "auto" => Some("all"),
        _ => None,
    }
}

fn resolve_types(params: &Value) -> Result<Vec<&'static str>> {
    let hint = || {
        format!(
            "Use kind: \"AUTO\", \"FLUID\" or one of the cache families {:?}.",
            CACHE_TYPES
        )
    };
    let mut requested: Vec<String> = Vec::new();
    // `kind` is the documented parameter; `types`/`type` are older aliases.
    if params.get("all").and_then(Value::as_bool) == Some(true) {
        requested.push("all".to_string());
    } else if let Some(value) = params.get("kind")
        && !value.is_null()
    {
        let Some(name) = value.as_str() else {
            return Err(invalid("'kind' must be a string", hint()));
        };
        requested.push(name.to_string());
    }
    if let Some(value) = params.get("types")
        && requested.is_empty()
        && !value.is_null()
    {
        let Some(items) = value.as_array() else {
            return Err(invalid("'types' must be an array of bake types", hint()));
        };
        for item in items {
            let Some(name) = item.as_str() else {
                return Err(invalid("'types' must contain only strings", hint()));
            };
            requested.push(name.to_string());
        }
    }
    if requested.is_empty() {
        match params.get("type") {
            None | Some(Value::Null) => requested.push("all".to_string()),
            Some(value) => {
                let Some(name) = value.as_str() else {
                    return Err(invalid("'type' must be a string", hint()));
                };
                requested.push(name.to_string());
            }
        }
    }

    let mut out: Vec<&'static str> = Vec::new();
    for raw in &requested {
        let Some(canonical) = canonical_bake_type(raw) else {
            return Err(invalid(format!("Unknown bake type '{}'", raw), hint()));
        };
        if canonical == "all" {
            for ty in CACHE_TYPES {
                if !out.contains(&ty) {
                    out.push(ty);
                }
            }
        } else if !out.contains(&canonical) {
            out.push(canonical);
        }
    }
    if (out.contains(&"fluid") || out.contains(&"snow")) && out.len() != 1 {
        let name = if out.contains(&"fluid") {
            "FLUID"
        } else {
            "SNOW"
        };
        return Err(invalid(
            format!("{name} cannot be combined with other cache types"),
            "Request kind: \"FLUID\" or \"SNOW\" separately.",
        ));
    }
    Ok(out)
}

fn bake_solver(params: &Value) -> Result<String> {
    match params.get("solver") {
        None | Some(Value::Null) => Ok("AUTO".into()),
        Some(Value::String(raw)) => {
            let solver = raw.trim().to_ascii_uppercase();
            match solver.as_str() {
                "AUTO" | "BLENDER" | "GPU" => Ok(solver),
                "MANTAFLOW" => Err(CommandError::new(
                    ErrorCode::InvalidState,
                    "MANTAFLOW is no longer available",
                ).with_hint("Use kind: \"FLUID\" with solver: \"GPU\" and gpu_fluid settings.")),
                other => Err(invalid(
                    format!("Unknown bake solver '{other}'"),
                    "Use AUTO, BLENDER for cloth and soft body, or GPU for cloth, soft body, fluid and rigid bodies.",
                )
                .with_details(json!({"fix": {"param": "solver", "accepted": ["AUTO", "BLENDER", "GPU"]}}))),
            }
        }
        Some(other) => Err(invalid(
            format!("'solver' must be a string, got {other}"),
            "Use AUTO, BLENDER or GPU.",
        )),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RigidSolver {
    Auto,
    Bullet,
    Gpu,
}

fn parse_rigid_solver(params: &Value) -> Result<RigidSolver> {
    let raw = match params.get("solver") {
        None | Some(Value::Null) => return Ok(RigidSolver::Auto),
        Some(Value::String(raw)) => raw.trim().to_ascii_uppercase(),
        Some(other) => {
            return Err(invalid(
                format!("'solver' must be a string, got {other}"),
                "Use solver: \"AUTO\" (GPU when available, else Blender Bullet), \"BULLET\" or \"GPU\".",
            )
            .with_details(json!({
                "fix": {"param": "solver", "accepted": ["AUTO", "BULLET", "GPU"]}
            })));
        }
    };
    match raw.as_str() {
        "AUTO" => Ok(RigidSolver::Auto),
        "BULLET" => Ok(RigidSolver::Bullet),
        "GPU" => Ok(RigidSolver::Gpu),
        other => Err(invalid(
            format!("Unknown rigid-body solver '{other}'"),
            "Use solver: \"AUTO\" (GPU when available, else Blender Bullet), \"BULLET\" for Blender's Bullet cache, or \"GPU\" to require the GPU solver.",
        )
        .with_details(json!({
            "fix": {"param": "solver", "accepted": ["AUTO", "BULLET", "GPU"]}
        }))),
    }
}

fn frame_range(engine: &NativeEngine, params: &Value) -> Result<(i64, i64, i64)> {
    let (scene_start, scene_end) = scene::frame_range(engine);
    let frame_start = int_param(params, "frame_start", scene_start)?;
    let frame_end = int_param(params, "frame_end", scene_end)?;
    let frame_step = int_param(params, "frame_step", 1)?;
    for (key, frame) in [("frame_start", frame_start), ("frame_end", frame_end)] {
        if !(-SCENE_FRAME_LIMIT..=SCENE_FRAME_LIMIT).contains(&frame) {
            return Err(invalid(
                format!("{key} ({frame}) is outside the scene's frame limits"),
                format!("Use frames from -{SCENE_FRAME_LIMIT} to {SCENE_FRAME_LIMIT}."),
            ));
        }
    }
    if frame_end < frame_start {
        return Err(invalid(
            format!(
                "frame_end ({frame_end}) must be greater than or equal to frame_start ({frame_start})"
            ),
            "For a single-frame bake pass frame_start: 12, frame_end: 12.",
        ));
    }
    if frame_step > 1000 {
        return Err(invalid(
            "frame_step exceeds 1000",
            "Use frame_step: 1..1000.",
        ));
    }
    if frame_step < 1 {
        return Err(invalid(
            format!("frame_step must be >= 1, got {frame_step}"),
            "Use frame_step: 1 for every frame, or e.g. 2 to cache every second frame.",
        ));
    }
    Ok((frame_start, frame_end, frame_step))
}

/// The largest frame number a scene can be on.
const SCENE_FRAME_LIMIT: i64 = 1_048_574;

const PTCACHE_BAKED: i64 = 1 << 0;
const PTCACHE_OUTDATED: i64 = 1 << 1;
const PTCACHE_SIMULATION_VALID: i64 = 1 << 2;
const PTCACHE_DISK_CACHE: i64 = 1 << 6;
const PTCACHE_EXTERNAL: i64 = 1 << 9;

/// One point cache of the document with the objects it belongs to.
struct Cache<'a> {
    /// Blender's PTCACHE_TYPE_* id.
    pt_type: i64,
    objects: Vec<String>,
    value: Sdna<'a>,
}

impl Cache<'_> {
    fn baked(&self) -> bool {
        self.value.int("flag") & PTCACHE_BAKED != 0
    }
    fn selected(&self, filter: &[String]) -> bool {
        filter.is_empty() || self.objects.iter().any(|name| filter.contains(name))
    }
}

/// Every cloth, soft-body, particle, dynamic-paint and rigid-body point cache of the active
/// scene. The rigid-body world is one cache owned by all its bodies.
fn point_caches(engine: &NativeEngine) -> Result<Vec<Cache<'_>>> {
    let mut caches = Vec::new();
    for (name, object) in scene::scene_objects(engine)? {
        let value = engine
            .value(object)
            .map_err(|error| scene::shim("reading an object", error))?;
        if let Some(soft) = value.follow("soft") {
            let cache = soft
                .follow("shared")
                .and_then(|shared| {
                    shared
                        .follow("pointcache")
                        .or_else(|| shared.list("ptcaches").next())
                })
                .or_else(|| soft.follow("pointcache"))
                .or_else(|| soft.list("ptcaches").next());
            if let Some(cache) = cache {
                caches.push(Cache {
                    pt_type: 0,
                    objects: vec![name.clone()],
                    value: cache,
                });
            }
        }
        for system in value.list("particlesystem") {
            if let Some(cache) = system.follow("clmd").and_then(|m| {
                m.follow("point_cache")
                    .or_else(|| m.list("ptcaches").next())
            }) {
                caches.push(Cache {
                    pt_type: 7,
                    objects: vec![name.clone()],
                    value: cache,
                });
            }
            if let Some(cache) = system.follow("pointcache") {
                caches.push(Cache {
                    pt_type: 1,
                    objects: vec![name.clone()],
                    value: cache,
                });
            }
        }
        for modifier in value.list("modifiers") {
            match modifier.ty() {
                "ClothModifierData" => {
                    let cache = modifier
                        .follow("point_cache")
                        .or_else(|| modifier.list("ptcaches").next());
                    if let Some(cache) = cache {
                        caches.push(Cache {
                            pt_type: 2,
                            objects: vec![name.clone()],
                            value: cache,
                        });
                    }
                }
                "DynamicPaintModifierData" => {
                    for surface in modifier
                        .follow("canvas")
                        .into_iter()
                        .flat_map(|canvas| canvas.list("surfaces"))
                    {
                        if let Some(cache) = surface.follow("pointcache") {
                            caches.push(Cache {
                                pt_type: 5,
                                objects: vec![name.clone()],
                                value: cache,
                            });
                        }
                    }
                }
                _ => {}
            }
        }
    }
    let scene_value = engine
        .active_scene()
        .and_then(|scene| engine.value(scene))
        .map_err(|error| scene::shim("reading the active scene", error))?;
    if let Some(world) = scene_value.follow("rigidbody_world") {
        let cache = world
            .follow("shared")
            .and_then(|shared| shared.follow("pointcache"))
            .or_else(|| world.follow("pointcache"));
        let objects = rigid::world_objects(engine);
        if let Some(cache) = cache
            && !objects.is_empty()
        {
            caches.push(Cache {
                pt_type: 6,
                objects,
                value: cache,
            });
        }
    }
    Ok(caches)
}

/// Mesh objects the filter selects that carry a modifier of `kind`, in scene order.
fn objects_with_modifier(
    engine: &NativeEngine,
    filter: &[String],
    kind: &str,
) -> Result<Vec<String>> {
    let mut found = Vec::new();
    for (name, object) in scene::scene_objects(engine)? {
        if !filter.is_empty() && !filter.contains(&name) {
            continue;
        }
        if scene::modifiers(engine, object)?
            .iter()
            .any(|modifier| modifier.kind == kind)
        {
            found.push(name);
        }
    }
    if !filter.is_empty() {
        found.sort_by_key(|name| filter.iter().position(|wanted| wanted == name));
    }
    Ok(found)
}

/// Objects the filter selects that own a particle system.
fn particle_objects(engine: &NativeEngine, filter: &[String]) -> Result<Vec<String>> {
    Ok(scene::scene_objects(engine)?
        .into_iter()
        .filter(|(name, _)| filter.is_empty() || filter.contains(name))
        .filter(|(_, object)| {
            engine
                .value(*object)
                .is_ok_and(|value| value.ptr("particlesystem.first") != 0)
        })
        .map(|(name, _)| name)
        .collect())
}

fn has_simulation(root: Sdna<'_>) -> bool {
    let mut seen = std::collections::HashSet::new();
    let mut pending = vec![root];
    while let Some(tree) = pending.pop() {
        if tree.ty() != "bNodeTree" || !seen.insert(tree.old()) {
            continue;
        }
        for node in tree.list("nodes") {
            match node.string("idname") {
                "GeometryNodeSimulationOutput" | "GeometryNodeBake" => return true,
                "GeometryNodeGroup" => pending.extend(node.follow("id")),
                _ => {}
            }
        }
    }
    false
}

/// Objects the filter selects whose geometry-nodes modifier has a simulation zone.
fn simulation_zone_objects(engine: &NativeEngine, filter: &[String]) -> Result<Vec<String>> {
    Ok(scene::scene_objects(engine)?
        .into_iter()
        .filter(|(name, _)| filter.is_empty() || filter.contains(name))
        .filter(|(_, object)| {
            engine.value(*object).is_ok_and(|value| {
                value
                    .list("modifiers")
                    .filter(|modifier| modifier.ty() == "NodesModifierData")
                    .any(|modifier| {
                        modifier.int("bakes_num") > 0
                            || modifier.follow("node_group").is_some_and(has_simulation)
                    })
            })
        })
        .map(|(name, _)| name)
        .collect())
}

/// Add the fields every `bake.physics` result carries, without replacing a solver's own.
fn finish(mut result: Value, types: &[&str], objects: &[String], started: Instant) -> Value {
    if let Some(map) = result.as_object_mut() {
        map.insert("types".into(), json!(types));
        map.insert("requested_objects".into(), json!(objects));
        if types == ["cloth"] || types == ["softbody"] {
            map.entry("solver_used").or_insert(json!("GPU"));
        }
        map.insert(
            "elapsed_ms".into(),
            json!(super::round_ms(started.elapsed().as_secs_f64() * 1000.0)),
        );
    }
    result
}

fn gpu_ready(ctx: &NativeContext<'_>) -> bool {
    ctx.host.gpu_enabled() && ba_fluid_gpu::gpu_context::gpu_available()
}

fn no_cpu_solver(family: &str) -> CommandError {
    super::state(
        format!("solver BLENDER is not available: this build has no CPU {family} solver"),
        "Use solver: \"GPU\" or \"AUTO\".",
    )
}

/// Bake one cloth or soft-body family on the GPU, or say why the GPU solver cannot.
fn bake_deformable(
    ctx: &mut NativeContext<'_>,
    request: &PhysicsRequest,
    params: &Value,
    cloth_family: bool,
) -> Result<Value> {
    let (label, family, options_key) = if cloth_family {
        ("GPU cloth", "cloth", "gpu_cloth")
    } else {
        ("GPU soft body", "soft-body", "gpu_softbody")
    };
    if bake_solver(params)? == "BLENDER" {
        return Err(no_cpu_solver(family));
    }
    let reason = if request.frame_step != 1 {
        Some(format!("{label} requires frame_step: 1"))
    } else if !gpu_ready(ctx) {
        Some(format!("{label} needs a GPU, and this session has none"))
    } else if cloth_family {
        cloth::unsupported(ctx, &request.objects)?
    } else {
        softbody::unsupported(ctx, &request.objects)?
    };
    if let Some(reason) = reason {
        return Err(CommandError::new(ErrorCode::InvalidState, reason).with_hint(format!(
            "The native engine bakes {family} on the GPU only; change the scene or the request so the GPU solver supports it."
        )));
    }
    let options = params.get(options_key).cloned().unwrap_or(Value::Null);
    if cloth_family {
        cloth::bake(ctx, request, &options)
    } else {
        softbody::bake(ctx, request, &options)
    }
}

fn bake_rigid(
    ctx: &mut NativeContext<'_>,
    request: &PhysicsRequest,
    params: &Value,
    to_keyframes: bool,
) -> Result<Value> {
    let preset = rigid::parse_preset(params)?;
    let solver = parse_rigid_solver(params)?;
    if solver == RigidSolver::Bullet {
        return Err(super::state(
            "solver BULLET is not available: this build has no Bullet rigid-body engine",
            "Use solver: \"GPU\" or \"AUTO\" with to_keyframes: true.",
        )
        .with_details(json!({"fix": {"param": "solver", "accepted": ["AUTO", "GPU"]}})));
    }
    if !to_keyframes {
        return Err(super::state(
            "Rigid-body bakes write keyframes and require to_keyframes: true",
            "Pass to_keyframes: true, or use rigid.solve.",
        )
        .with_details(json!({"fix": {"param": "to_keyframes", "value": true}})));
    }
    let keyed_objects = rigid::active_bodies(ctx.engine, &request.objects);
    if keyed_objects.is_empty() {
        return Err(super::state(
            "to_keyframes found no ACTIVE rigid body to key",
            "Add the objects to the scene's rigid-body world with an ACTIVE body (a PASSIVE body keeps its own animation), or omit objects to key every ACTIVE body.",
        )
        .with_details(json!({
            "requested_objects": request.objects,
            "rigidbody_world_objects": rigid::world_objects(ctx.engine),
        })));
    }
    if !gpu_ready(ctx) {
        return Err(super::state(
            "This session has no usable GPU for the rigid-body solver",
            "Enable the GPU for this session and make sure a wgpu adapter is available.",
        )
        .with_details(json!({"solver": "GPU", "engine_gpu": ctx.host.gpu_enabled()})));
    }
    rigid::run(ctx, request, &keyed_objects, &preset)
}

/// Bake every family a mixed request (AUTO, POINT_CACHE, PARTICLE, GEONODES) selects that the
/// scene actually contains. Families without a native solver are listed in `errors`.
fn bake_families(
    ctx: &mut NativeContext<'_>,
    request: &PhysicsRequest,
    types: &[&str],
) -> Result<Value> {
    let mut batch = Vec::new();
    let result = bake_selected(ctx, request, types, &mut batch).and_then(|value| {
        if ctx.host.cancelled() {
            return Err(CommandError::new(
                ErrorCode::JobCancelled,
                "The bake was cancelled",
            ));
        }
        Ok(value)
    });
    for swap in batch.into_iter().rev() {
        swap.settle(ctx.host, result.is_ok());
    }
    result
}

// A successful family retains its previous frame files until the whole request commits.
fn bake_selected(
    ctx: &mut NativeContext<'_>,
    request: &PhysicsRequest,
    types: &[&str],
    batch: &mut Vec<cloth::point_cache::Swap>,
) -> Result<Value> {
    let wants = |family: &str| types.contains(&family) || types.contains(&"point_cache");
    let mut baked = Vec::new();
    let mut skipped = Vec::new();
    let mut errors: Vec<String> = Vec::new();
    let mut diagnostics = serde_json::Map::new();
    for (family, kind, modifier, key) in [
        ("cloth", "CLOTH", "CLOTH", "gpu_cloth"),
        ("softbody", "SOFT_BODY", "SOFT_BODY", "gpu_softbody"),
    ] {
        if !wants(family) {
            continue;
        }
        let objects = objects_with_modifier(ctx.engine, &request.objects, modifier)?;
        if objects.is_empty() {
            continue;
        }
        let scoped = PhysicsRequest {
            objects: objects.clone(),
            ..request.clone()
        };
        if ctx.host.cancelled() {
            return Err(CommandError::new(
                ErrorCode::JobCancelled,
                "The bake was cancelled",
            ));
        }
        let checkpoint = ctx.engine.checkpoint();
        let outcome = if request.frame_step != 1 {
            Err(format!("GPU {kind} bakes require frame_step: 1"))
        } else if !gpu_ready(ctx) {
            Err("this session has no usable GPU".to_string())
        } else {
            let reason = if family == "cloth" {
                cloth::unsupported(ctx, &objects)?
            } else {
                softbody::unsupported(ctx, &objects)?
            };
            match reason {
                Some(reason) => Err(reason),
                None => {
                    let solved = if family == "cloth" {
                        cloth::bake_staged(ctx, &scoped, &Value::Null, batch)
                    } else {
                        softbody::bake_staged(ctx, &scoped, &Value::Null, batch)
                    };
                    match solved {
                        Ok(result) => Ok(result),
                        // A cancelled job ends here; it is not one family's failure.
                        Err(error) if error.code == ErrorCode::JobCancelled => return Err(error),
                        Err(error) => Err(error.message),
                    }
                }
            }
        };
        match outcome {
            Ok(mut result) => {
                for (rows, key) in [(&mut baked, "baked"), (&mut skipped, "skipped")] {
                    if let Some(Value::Array(items)) = result.get_mut(key).map(Value::take) {
                        rows.extend(items);
                    }
                }
                if let Some(Value::Array(items)) = result.get_mut("errors").map(Value::take) {
                    errors.extend(items.iter().filter_map(Value::as_str).map(str::to_owned));
                }
                if let Some(value) = result.get_mut(key).map(Value::take) {
                    diagnostics.insert(key.into(), value);
                }
            }
            Err(reason) => {
                // One family's failure must not leave its half-written state behind.
                ctx.engine.restore(&checkpoint).map_err(|error| {
                    scene::shim("restoring the scene after a failed bake", error)
                })?;
                errors.push(format!(
                    "{}: {kind} cache did not bake: {reason}",
                    objects.join(", ")
                ));
            }
        }
    }
    if wants("rigidbody") && rigid::present(ctx.engine) {
        let owners = rigid::world_objects(ctx.engine);
        if request.objects.is_empty() || owners.iter().any(|name| request.objects.contains(name)) {
            errors.push(
                "RIGIDBODY: the rigid-body world bakes to keyframes; request kind: \"RIGIDBODY\" with to_keyframes: true"
                    .into(),
            );
        }
    }
    if wants("particle") {
        for name in particle_objects(ctx.engine, &request.objects)? {
            errors.push(format!(
                "{name}: PARTICLE caches have no native solver and did not bake"
            ));
        }
    }
    if types.contains(&"geometry_nodes") {
        for name in simulation_zone_objects(ctx.engine, &request.objects)? {
            errors.push(format!(
                "{name}: GEONODES simulation zones have no native solver and did not bake"
            ));
        }
    }
    if baked.is_empty() && skipped.is_empty() && !errors.is_empty() {
        return Err(CommandError::new(
            ErrorCode::BlenderError,
            format!("Nothing baked: {}", errors.join("; ")),
        )
        .with_hint("Every matching simulation failed to bake; bake cloth and soft bodies with kind CLOTH or SOFT_BODY, rigid bodies with kind RIGIDBODY and to_keyframes: true, fluids with kind FLUID.")
        .with_details(json!({"errors": errors, "frame_start": request.frame_start, "frame_end": request.frame_end})));
    }
    let total_frames: i64 = baked
        .iter()
        .filter_map(|row| row.get("frame_count").and_then(Value::as_i64))
        .sum();
    let mut result = json!({
        "count": baked.len(),
        "baked": baked,
        "skipped": skipped,
        "errors": errors,
        "frame_start": request.frame_start,
        "frame_end": request.frame_end,
        "frame_step": request.frame_step,
        "total_frames": total_frames,
    });
    if let Some(map) = result.as_object_mut() {
        map.extend(diagnostics);
    }
    Ok(result)
}

/// `bake.physics`: bake simulations over a frame range.
pub fn handle_physics(ctx: &mut NativeContext<'_>, params: &Value) -> Result<Value> {
    fields(
        params,
        &[
            "kind",
            "objects",
            "frame_start",
            "frame_end",
            "frame_step",
            "overwrite",
            "to_keyframes",
            "solver",
            "gpu_cloth",
            "gpu_softbody",
            "gpu_fluid",
            "gpu_snow",
            "rigid_preset",
        ],
    )?;
    let started = Instant::now();
    let types = resolve_types(params)?;
    let objects = string_list(params, "objects")?;
    let (frame_start, frame_end, frame_step) = frame_range(ctx.engine, params)?;
    let to_keyframes = boolean(params, "to_keyframes", false)?;
    let request = PhysicsRequest {
        objects: objects.clone(),
        frame_start,
        frame_end,
        frame_step,
        overwrite: boolean(params, "overwrite", true)?,
    };
    if to_keyframes && types != ["rigidbody"] {
        return Err(invalid(
            "to_keyframes bakes rigid bodies only",
            "Pass kind: \"RIGIDBODY\" with to_keyframes, or drop to_keyframes to bake caches.",
        )
        .with_details(json!({"fix": {"param": "kind", "accepted": ["RIGIDBODY"]}})));
    }
    let rigid_only = types == ["rigidbody"];
    let cloth_only = types == ["cloth"];
    let softbody_only = types == ["softbody"];
    rigid::parse_preset(params)?;
    if params.get("gpu_fluid").is_some() && types != ["fluid"] {
        return Err(invalid(
            "gpu_fluid requires kind: \"FLUID\"",
            "Request the GPU fluid bake separately.",
        ));
    }
    if params.get("gpu_snow").is_some() && types != ["snow"] {
        return Err(invalid(
            "gpu_snow requires kind: \"SNOW\"",
            "Request the GPU snow bake separately.",
        ));
    }
    if params.get("gpu_cloth").is_some() && !cloth_only {
        return Err(invalid(
            "gpu_cloth needs GPU cloth",
            "Use kind: \"CLOTH\", solver: \"AUTO\" or \"GPU\".",
        ));
    }
    if params.get("gpu_softbody").is_some() && !softbody_only {
        return Err(invalid(
            "gpu_softbody needs GPU soft body",
            "Use kind: \"SOFT_BODY\", solver: \"AUTO\" or \"GPU\".",
        ));
    }
    let result = if rigid_only {
        bake_rigid(ctx, &request, params, to_keyframes)?
    } else {
        let solver = bake_solver(params)?;
        if solver == "BLENDER" && !cloth_only && !softbody_only {
            return Err(invalid(
                "BLENDER selects native cloth or soft body",
                "Use kind: \"CLOTH\" or \"SOFT_BODY\".",
            ));
        }
        if cloth_only || softbody_only {
            bake_deformable(ctx, &request, params, cloth_only)?
        } else if types == ["fluid"] {
            let gpu_fluid = params
                .get("gpu_fluid")
                .cloned()
                .unwrap_or_else(|| json!({}));
            fluid::bake(ctx, &request, &gpu_fluid)?
        } else if types == ["snow"] {
            let gpu_snow = params.get("gpu_snow").cloned().unwrap_or_else(|| json!({}));
            snow::bake(ctx, &request, &gpu_snow)?
        } else if solver == "GPU" {
            return Err(invalid(
                format!(
                    "solver=GPU requires a single supported simulation family: this request selects {}",
                    types.join(", ")
                ),
                "Pass kind: \"FLUID\", \"CLOTH\", \"SOFT_BODY\" or \"RIGIDBODY\" with solver: \"GPU\", or omit solver for every cache.",
            )
            .with_details(json!({
                "fix": {"param": "kind", "accepted": ["FLUID", "CLOTH", "SOFT_BODY", "RIGIDBODY"]},
                "selected": types,
            })));
        } else {
            bake_families(ctx, &request, &types)?
        }
    };
    Ok(finish(result, &types, &objects, started))
}

/// The frame a cache file name belongs to: `<stem>_<frame>.bphys` or
/// `<stem>_<frame>_<index>.bphys`, with the index the cache has (or none, or 00, when it has
/// none yet).
fn cache_frame(stem: &str, index: i64, file: &str) -> Option<i64> {
    let rest = file
        .strip_prefix(stem)?
        .strip_prefix('_')?
        .strip_suffix(".bphys")?;
    let (frame, suffix) = match rest.split_once('_') {
        Some((frame, suffix)) => (frame, Some(suffix)),
        None => (rest, None),
    };
    let matches = match suffix {
        None => index < 0,
        Some(suffix) if index < 0 => suffix == "00",
        Some(suffix) => suffix == format!("{index:02}"),
    };
    let number = frame.parse::<i64>().ok()?;
    (matches && format!("{number:06}") == frame).then_some(number)
}

/// The stem of a cache's frame files: its name, or its first owner's name in hexadecimal.
fn cache_stem(cache: &Cache<'_>) -> Option<String> {
    let name = cache.value.string("name");
    let stem = if name.is_empty() {
        cache
            .objects
            .first()
            .map(|owner| owner.bytes().map(|byte| format!("{byte:02X}")).collect())
            .unwrap_or_default()
    } else {
        name.to_owned()
    };
    plain_name(&stem).then_some(stem)
}

/// The frame files of a disk cache that exist, found by listing its folders once.
fn cache_files(ctx: &NativeContext<'_>, cache: &Cache<'_>) -> Result<Vec<PathBuf>> {
    let Some(stem) = cache_stem(cache) else {
        return Ok(Vec::new());
    };
    let index = cache.value.int("index");
    let frames = cache.value.int("startframe")..=cache.value.int("endframe");
    let mut files = Vec::new();
    for folder in cache_folders(ctx.engine, cache) {
        let folder = ctx.host.resolve(&folder, true)?;
        let Ok(entries) = std::fs::read_dir(&folder) else {
            continue;
        };
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(frame) = name
                .to_str()
                .and_then(|name| cache_frame(&stem, index, name))
            else {
                continue;
            };
            // A link is not a frame file: deleting through it could reach another folder.
            let regular = entry.file_type().is_ok_and(|kind| kind.is_file());
            if regular && frames.contains(&frame) {
                files.push(entry.path());
            }
        }
    }
    files.sort();
    Ok(files)
}

/// One path component that names a file or folder: no separator, no `.` or `..`.
fn plain_name(name: &str) -> bool {
    let mut parts = std::path::Path::new(name).components();
    matches!(
        (parts.next(), parts.next()),
        (Some(std::path::Component::Normal(part)), None) if part == name
    ) && !name.contains(['/', '\\'])
}

/// The folders that can hold the frame files of a disk cache, by Blender's naming: the
/// cache's own path when it is external, `blendcache_<document>` otherwise. Every folder
/// is inside the document's folder, links followed; a path that leads elsewhere is not a
/// cache of this document and is left alone.
fn cache_folders(engine: &NativeEngine, cache: &Cache<'_>) -> Vec<PathBuf> {
    let flag = cache.value.int("flag");
    if flag & (PTCACHE_DISK_CACHE | PTCACHE_EXTERNAL) == 0 {
        return Vec::new();
    }
    let document = PathBuf::from(engine.file_path());
    if document.as_os_str().is_empty() {
        return Vec::new();
    }
    let directory = match document.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.to_owned(),
        _ => PathBuf::from("."),
    };
    let mut relative: Vec<PathBuf> = Vec::new();
    if flag & PTCACHE_EXTERNAL != 0 {
        let path = cache.value.string("path");
        let path = std::path::Path::new(path.strip_prefix("//").unwrap_or(path));
        let plain = path.components().all(|part| {
            matches!(
                part,
                std::path::Component::Normal(_) | std::path::Component::CurDir
            )
        });
        if plain && path.components().next().is_some() {
            relative.push(path.to_owned());
        }
    } else {
        // Save As must never free the original document's cache.
        if let Some(stem) = document.file_stem().and_then(|s| s.to_str()) {
            let folder = format!("blendcache_{stem}");
            if plain_name(&folder) {
                relative.push(folder.into());
            }
        }
    }
    let Ok(home) = super::physical(&directory) else {
        return Vec::new();
    };
    relative
        .into_iter()
        .map(|folder| directory.join(folder))
        .filter(|folder| super::physical(folder).is_ok_and(|real| real.starts_with(&home)))
        .collect()
}

/// Every name a frame file of a disk cache can have, in each of its folders.
#[cfg(any(test, feature = "test-hooks"))]
fn cache_file_names(engine: &NativeEngine, cache: &Cache<'_>) -> Vec<PathBuf> {
    let Some(stem) = cache_stem(cache) else {
        return Vec::new();
    };
    let index = cache.value.int("index");
    let (start, end) = (cache.value.int("startframe"), cache.value.int("endframe"));
    let mut files = Vec::new();
    for folder in cache_folders(engine, cache) {
        for frame in start..=end.min(start.saturating_add(SCENE_FRAME_LIMIT)) {
            if index >= 0 {
                files.push(folder.join(format!("{stem}_{frame:06}_{index:02}.bphys")));
            } else {
                files.push(folder.join(format!("{stem}_{frame:06}.bphys")));
                files.push(folder.join(format!("{stem}_{frame:06}_00.bphys")));
            }
        }
    }
    files
}

/// Frame files set aside for deletion. Dropping the value puts back every file that was not
/// committed, so a command that fails later leaves the cache as it found it.
#[derive(Default)]
struct Removal {
    /// The file's own path and where it waits.
    parked: Vec<(PathBuf, PathBuf)>,
}

impl Removal {
    fn park(&mut self, path: &std::path::Path) -> std::io::Result<()> {
        let folder = path.parent().unwrap_or(std::path::Path::new("."));
        let waiting = tempfile::Builder::new()
            .prefix(".ba-clear-")
            .tempfile_in(folder)?
            .into_temp_path()
            .keep()
            .map_err(|error| error.error)?;
        match std::fs::rename(path, &waiting) {
            Ok(()) => {
                self.parked.push((path.to_owned(), waiting));
                Ok(())
            }
            Err(error) => {
                let _ = std::fs::remove_file(&waiting);
                Err(error)
            }
        }
    }

    /// Delete the parked files, and each cache folder they leave empty.
    fn commit(mut self) {
        let mut folders = Vec::new();
        for (path, waiting) in self.parked.drain(..) {
            let _ = std::fs::remove_file(waiting);
            if let Some(folder) = path.parent()
                && !folders.contains(&folder.to_owned())
            {
                folders.push(folder.to_owned());
            }
        }
        for folder in folders {
            let named_for_caches = folder
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with("blendcache_"));
            if named_for_caches {
                // Fails, as intended, when the folder still holds something.
                let _ = std::fs::remove_dir(folder);
            }
        }
    }
}

impl Drop for Removal {
    fn drop(&mut self) {
        for (path, waiting) in self.parked.drain(..).rev() {
            let _ = std::fs::rename(waiting, path);
        }
    }
}

/// `bake.clear`: free baked simulation caches.
pub fn handle_clear(ctx: &mut NativeContext<'_>, params: &Value) -> Result<Value> {
    fields(params, &["kind", "objects", "all"])?;
    boolean(params, "all", false)?;
    let started = Instant::now();
    let types = resolve_types(params)?;
    if types.contains(&"fluid") {
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            "bake.clear cannot clear GPU fluid sequences",
        )
        .with_hint("Rebake kind: \"FLUID\" with overwrite: true to replace a sequence."));
    }
    let objects = if params.get("all").and_then(Value::as_bool) == Some(true) {
        Vec::new()
    } else {
        string_list(params, "objects")?
    };
    for name in &objects {
        scene::object(ctx.engine, name)?;
    }
    let wanted = pt_types(&types);
    // A record's kind is document data: one that names no cache family is not a record.
    let family = |record: &registry::BakeRecord| match record.kind.as_str() {
        "SOFT_BODY" => Some(0),
        "CLOTH" => Some(2),
        _ => None,
    };
    // What to free, decided on the document as it is now. A cache is identified by its
    // owner and its address: one object can own several caches of one family.
    let mut rows = Vec::new();
    let mut files: Vec<PathBuf> = Vec::new();
    let mut freed: Vec<(String, i64, u64)> = Vec::new();
    for cache in point_caches(ctx.engine)? {
        if !wanted.contains(&cache.pt_type) || !cache.selected(&objects) {
            continue;
        }
        let owner = cache.objects.first().cloned().unwrap_or_default();
        let has_frames = cache.value.ptr("mem_cache.first") != 0;
        let on_disk = cache_files(ctx, &cache)?;
        let cleared = cache.baked() || has_frames || !on_disk.is_empty();
        rows.push(json!({
            "object": owner,
            "objects": cache.objects,
            "type": cache.pt_type,
            "cleared": cleared,
        }));
        if cleared {
            files.extend(on_disk);
            freed.push((owner, cache.pt_type, cache.value.old()));
        }
    }
    files.sort();
    files.dedup();
    // Every file is cleared with the host before any is touched.
    let files = files
        .iter()
        .map(|file| ctx.host.resolve(file, true))
        .collect::<Result<Vec<_>>>()?;

    let mut errors: Vec<String> = Vec::new();
    let (undone, kept): (Vec<_>, Vec<_>) =
        registry::records(ctx.engine)
            .into_iter()
            .partition(|record| {
                freed.iter().any(|(owner, pt_type, _)| {
                    owner == &record.object && family(record) == Some(*pt_type)
                })
            });
    for record in &undone {
        for disabled in record
            .disabled
            .iter()
            .filter(|slot| slot.object == record.object)
        {
            let restore = |engine: &mut NativeEngine| -> ba_core::dom::Result<()> {
                let object = engine.find(Kind::Object, &disabled.object)?;
                let modifier = engine.find_modifier(object, &disabled.modifier)?;
                engine.set_bool(modifier, "show_viewport", disabled.show_viewport)?;
                let object = engine.find(Kind::Object, &disabled.object)?;
                let modifier = engine.find_modifier(object, &disabled.modifier)?;
                engine.set_bool(modifier, "show_render", disabled.show_render)
            };
            if let Err(error) = restore(ctx.engine) {
                errors.push(format!(
                    "{}: modifier '{}' was not restored: {error}",
                    disabled.object, disabled.modifier
                ));
            }
        }
    }
    if types.contains(&"geometry_nodes") {
        for name in simulation_zone_objects(ctx.engine, &objects)? {
            errors.push(format!(
                "{name}: Geometry Nodes simulation caches have no native support and were not freed"
            ));
        }
    }
    let stored = if undone.is_empty() {
        Ok(())
    } else {
        registry::store(ctx.engine, &kept)
    };

    // The cache state itself has no engine property: patch the flags and drop embedded frames.
    let patched = stored.and_then(|()| {
        let mut patches = ctx.engine.field_edits();
        for cache in point_caches(ctx.engine)? {
            let owner = cache.objects.first().cloned().unwrap_or_default();
            if !freed.contains(&(owner, cache.pt_type, cache.value.old())) {
                continue;
            }
            let value = cache.value;
            let native = undone.iter().any(|record| {
                family(record) == Some(cache.pt_type) && cache.objects.contains(&record.object)
            });
            let mut flag = value.int("flag") & !(PTCACHE_BAKED | PTCACHE_SIMULATION_VALID);
            flag |= PTCACHE_OUTDATED;
            let field = |name: &str| {
                value
                    .field(name)
                    .ok_or_else(|| scene::internal(format!("PointCache has no field '{name}'")))
            };
            // A native bake points the cache at its own folder; hand it back as an ordinary
            // cache.
            if native {
                flag &= !(PTCACHE_EXTERNAL | PTCACHE_DISK_CACHE);
                patches.text(field("name")?, "")?;
                patches.text(field("path")?, "")?;
            }
            patches.int(field("flag")?, flag)?;
            let rewind = value.int("startframe").min(0);
            patches.int(field("last_exact")?, rewind)?;
            patches.int(field("last_valid")?, rewind)?;
            patches.int(field("simframe")?, 0)?;
            patches.detach(field("mem_cache")?)?;
        }
        ctx.engine.apply_fields(patches).map_err(CommandError::from)
    });

    // Files last: the document edits above are only published when this command succeeds,
    // and a file that cannot be set aside puts the earlier ones back.
    let removed = patched.and_then(|()| {
        let mut removal = Removal::default();
        for (i, file) in files.iter().enumerate() {
            if let Err(error) = ctx.host.before_write(file) {
                for prior in &files[..i] {
                    ctx.host.after_write(prior);
                }
                return Err(error);
            }
        }
        let result = (|| {
            for file in files.iter().filter(|file| file.is_file()) {
                removal.park(file).map_err(|error| {
                    CommandError::new(
                        ErrorCode::BlenderError,
                        format!("Could not delete cache file '{}': {error}", file.display()),
                    )
                    .with_hint("Check that the cache directory is writable.")
                })?;
            }
            Ok::<_, CommandError>(removal)
        })();
        for file in &files {
            ctx.host.after_write(file);
        }
        result
    });
    let removal = removed?;
    let remaining = point_caches(ctx.engine)?
        .iter()
        .filter(|cache| cache.baked())
        .count();
    removal.commit();
    Ok(json!({
        "caches": rows,
        "cleared_count": freed.len(),
        "remaining_baked_point_caches": remaining,
        "error_count": errors.len(),
        "errors": errors,
        "types": types,
        "requested_objects": objects,
        "elapsed_ms": super::round_ms(started.elapsed().as_secs_f64() * 1000.0),
    }))
}
/// Point-cache states a property test needs but no command produces on its own.
#[cfg(any(test, feature = "test-hooks"))]
pub mod test_support {
    use super::*;

    /// Mark the point cache of `object` as a baked disk cache over `start..=end`, as a bake in
    /// Blender leaves it.
    pub fn mark_baked(engine: &mut NativeEngine, object: &str, start: i64, end: i64) -> Result<()> {
        let mut patches = engine.field_edits();
        for cache in point_caches(engine)? {
            if cache.objects.iter().any(|name| name == object) {
                let field = |name: &str| {
                    cache
                        .value
                        .field(name)
                        .ok_or_else(|| scene::internal("PointCache layout"))
                };
                let flag = (cache.value.int("flag") | PTCACHE_BAKED | PTCACHE_DISK_CACHE)
                    & !PTCACHE_OUTDATED;
                patches.int(field("flag")?, flag)?;
                patches.int(field("startframe")?, start)?;
                patches.int(field("endframe")?, end)?;
            }
        }
        engine.apply_fields(patches).map_err(CommandError::from)
    }

    /// Whether each point cache owned by `object` is baked, with Blender's cache type id.
    pub fn baked_caches(engine: &NativeEngine, object: &str) -> Result<Vec<(i64, bool)>> {
        Ok(point_caches(engine)?
            .into_iter()
            .filter(|cache| cache.objects.iter().any(|name| name == object))
            .map(|cache| (cache.pt_type, cache.baked()))
            .collect())
    }

    /// Every frame-file name `bake.clear` looks for to free the caches of `object`.
    pub fn cache_file_names(engine: &NativeEngine, object: &str) -> Result<Vec<PathBuf>> {
        Ok(point_caches(engine)?
            .iter()
            .filter(|cache| cache.objects.iter().any(|name| name == object))
            .flat_map(|cache| super::cache_file_names(engine, cache))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing::{self, Session};
    use super::*;

    #[test]
    fn kinds_and_solvers_resolve_as_the_spec_says() {
        assert_eq!(resolve_types(&json!({})).unwrap(), CACHE_TYPES);
        assert_eq!(
            resolve_types(&json!({"kind": "RIGID_BODY"})).unwrap(),
            ["rigidbody"]
        );
        assert_eq!(
            resolve_types(&json!({"kind": "soft_body"})).unwrap(),
            ["softbody"]
        );
        assert_eq!(resolve_types(&json!({"kind": "FLUID"})).unwrap(), ["fluid"]);
        assert_eq!(
            resolve_types(&json!({"kind": "CLOTH", "all": true})).unwrap(),
            CACHE_TYPES
        );
        assert!(resolve_types(&json!({"kind": "WIND"})).is_err());
        assert!(resolve_types(&json!({"types": ["fluid", "cloth"]})).is_err());
        assert_eq!(pt_types(&["point_cache"]), [0, 1, 2, 5, 6, 7]);
        assert_eq!(pt_types(&["cloth", "rigidbody"]), [2, 6]);
        assert_eq!(bake_solver(&json!({})).unwrap(), "AUTO");
        assert_eq!(
            bake_solver(&json!({"solver": "MANTAFLOW"}))
                .unwrap_err()
                .code,
            ErrorCode::InvalidState
        );
        assert_eq!(
            string_list(&json!({"objects": ["A", " "]}), "objects")
                .unwrap_err()
                .code,
            ErrorCode::ValidationError
        );
        let request = PhysicsRequest {
            objects: vec![],
            frame_start: 3,
            frame_end: 10,
            frame_step: 3,
            overwrite: true,
        };
        assert_eq!(request.frames(), [3, 6, 9]);
    }

    #[test]
    fn a_request_is_validated_before_anything_runs() {
        let mut session = Session::new(testing::fixture("rigid"));
        let before = session.engine.exact_save().to_vec();
        for (params, code, text) in [
            (
                json!({"kind": "CLOTH", "to_keyframes": true}),
                ErrorCode::ValidationError,
                "to_keyframes",
            ),
            (
                json!({"kind": "CLOTH", "gpu_fluid": {}}),
                ErrorCode::ValidationError,
                "gpu_fluid",
            ),
            (
                json!({"kind": "FLUID", "gpu_cloth": {}}),
                ErrorCode::ValidationError,
                "gpu_cloth",
            ),
            (
                json!({"kind": "CLOTH", "gpu_softbody": {}}),
                ErrorCode::ValidationError,
                "gpu_softbody",
            ),
            (
                json!({"kind": "PARTICLE", "solver": "BLENDER"}),
                ErrorCode::ValidationError,
                "BLENDER",
            ),
            (
                json!({"kind": "PARTICLE", "solver": "GPU"}),
                ErrorCode::ValidationError,
                "single supported",
            ),
            (
                json!({"kind": "CLOTH", "solver": "BLENDER"}),
                ErrorCode::InvalidState,
                "no CPU cloth",
            ),
            (
                json!({"kind": "SOFT_BODY", "solver": "BLENDER"}),
                ErrorCode::InvalidState,
                "no CPU soft-body",
            ),
            (
                json!({"solver": "MANTAFLOW"}),
                ErrorCode::InvalidState,
                "MANTAFLOW",
            ),
            (
                json!({"frame_step": 0}),
                ErrorCode::ValidationError,
                "frame_step",
            ),
            (
                json!({"kind": "RIGIDBODY", "rigid_preset": 3}),
                ErrorCode::ValidationError,
                "rigid_preset",
            ),
            (
                json!({"objects": "Cube"}),
                ErrorCode::ValidationError,
                "objects",
            ),
        ] {
            let error = session.run("bake.physics", params.clone()).unwrap_err();
            assert_eq!(error.code, code, "{params}: {}", error.message);
            assert!(error.message.contains(text), "{params}: {}", error.message);
            assert_eq!(session.engine.exact_save(), before, "{params}");
        }
    }

    #[test]
    fn a_mixed_request_reports_what_it_could_not_bake() {
        let mut empty = Session::new(testing::factory());
        let params = json!({"frame_start": 1, "frame_end": 4});
        let result = empty.run("bake.physics", params.clone()).unwrap();
        testing::assert_contract("bake.physics", &params, &result);
        assert_eq!(result["count"], 0);
        assert_eq!(result["errors"], json!([]));
        assert_eq!(result["types"], json!(CACHE_TYPES));
        assert_eq!(result["total_frames"], 0);

        // A rigid-body world only bakes to keyframes, so AUTO matches it and bakes nothing.
        let mut rigid = Session::new(testing::fixture("rigid"));
        let error = rigid.run("bake.physics", json!({})).unwrap_err();
        assert_eq!(error.code, ErrorCode::BlenderError);
        assert!(
            error.message.starts_with("Nothing baked: RIGIDBODY"),
            "{}",
            error.message
        );
        let filtered = rigid
            .run("bake.physics", json!({"kind": "PARTICLE"}))
            .unwrap();
        assert_eq!(filtered["count"], 0);
    }

    fn cache_flag(engine: &NativeEngine, object: &str) -> i64 {
        point_caches(engine)
            .unwrap()
            .into_iter()
            .find(|cache| cache.objects.iter().any(|name| name == object))
            .unwrap()
            .value
            .int("flag")
    }

    fn mark_baked(session: &mut Session, object: &str) {
        test_support::mark_baked(&mut session.engine, object, 1, 3).unwrap();
    }

    #[test]
    fn clear_frees_a_baked_cache_its_files_and_what_a_bake_switched_off() {
        let dir = tempfile::tempdir().unwrap();
        let mut session = Session::rooted(testing::saved_fixture("cloth", dir.path()), dir.path());
        mark_baked(&mut session, "Sheet");
        assert_ne!(cache_flag(&session.engine, "Sheet") & PTCACHE_BAKED, 0);
        let folder = dir.path().join("blendcache_cloth");
        std::fs::create_dir_all(&folder).unwrap();
        let frames = test_support::cache_file_names(&session.engine, "Sheet").unwrap();
        // The owner's name in hexadecimal and the frame; a cache that was never written has
        // no stack index yet, so both the bare and the indexed name are looked for.
        assert_eq!(
            frames[..2],
            [
                folder.join("5368656574_000001.bphys"),
                folder.join("5368656574_000001_00.bphys")
            ]
        );
        assert_eq!(frames.len(), 6);
        for file in &frames {
            std::fs::write(file, b"BPHYSICS").unwrap();
        }
        let unrelated = folder.join("notes.txt");
        std::fs::write(&unrelated, b"keep").unwrap();
        let sheet = scene::object(&session.engine, "Sheet").unwrap();
        let cloth = session.engine.find_modifier(sheet, "Cloth").unwrap();
        session
            .engine
            .set_bool(cloth, "show_render", false)
            .unwrap();
        registry::record(
            &mut session.engine,
            registry::BakeRecord {
                kind: "CLOTH".into(),
                object: "Sheet".into(),
                frame_start: 1,
                frame_end: 3,
                disabled: vec![registry::Disabled {
                    object: "Sheet".into(),
                    modifier: "Cloth".into(),
                    show_viewport: true,
                    show_render: true,
                }],
                ..Default::default()
            },
        )
        .unwrap();

        let params = json!({"objects": ["Sheet"], "kind": "CLOTH"});
        let result = session.run("bake.clear", params.clone()).unwrap();
        testing::assert_contract("bake.clear", &params, &result);
        assert_eq!(result["cleared_count"], 1);
        assert_eq!(result["remaining_baked_point_caches"], 0);
        assert_eq!(result["error_count"], 0);
        assert_eq!(
            result["caches"],
            json!([{"object": "Sheet", "objects": ["Sheet"], "type": 2, "cleared": true}])
        );
        assert_eq!(result["types"], json!(["cloth"]));
        let flag = cache_flag(&session.engine, "Sheet");
        assert_eq!(flag & PTCACHE_BAKED, 0);
        assert_ne!(flag & PTCACHE_OUTDATED, 0);
        assert!(frames.iter().all(|file| !file.exists()));
        assert!(unrelated.exists());
        assert!(registry::records(&session.engine).is_empty());
        let sheet = scene::object(&session.engine, "Sheet").unwrap();
        let stack = scene::modifiers(&session.engine, sheet).unwrap();
        assert!(stack[0].show_render && stack[0].show_viewport);

        // Clearing again finds nothing to free and is not an error.
        let again = session.run("bake.clear", params).unwrap();
        assert_eq!(again["cleared_count"], 0);
        assert_eq!(again["caches"][0]["cleared"], false);
    }

    #[test]
    fn clear_selects_by_kind_and_object_and_counts_what_stays_baked() {
        let mut session = Session::new(testing::fixture("soft"));
        mark_baked(&mut session, "Blob");
        let before = session.engine.exact_save().to_vec();
        let other = session.run("bake.clear", json!({"kind": "CLOTH"})).unwrap();
        assert_eq!(other["cleared_count"], 0);
        assert_eq!(other["caches"], json!([]));
        assert_eq!(other["remaining_baked_point_caches"], 1);
        assert_eq!(session.engine.exact_save(), before);
        let ground = session
            .run("bake.clear", json!({"objects": ["Ground"]}))
            .unwrap();
        assert_eq!(ground["cleared_count"], 0);
        assert_eq!(ground["remaining_baked_point_caches"], 1);

        let all = session.run("bake.clear", json!({"all": true})).unwrap();
        testing::assert_contract("bake.clear", &json!({"all": true}), &all);
        assert_eq!(all["cleared_count"], 1);
        assert_eq!(all["caches"][0]["type"], 0);
        assert_eq!(all["remaining_baked_point_caches"], 0);
        assert_eq!(all["requested_objects"], json!([]));

        assert_eq!(
            session
                .run("bake.clear", json!({"kind": "FLUID"}))
                .unwrap_err()
                .code,
            ErrorCode::InvalidState
        );
        assert_eq!(
            session
                .run("bake.clear", json!({"objects": ["Missing"]}))
                .unwrap_err()
                .code,
            ErrorCode::NotFound
        );
        let rigid = Session::new(testing::fixture("rigid"))
            .run("bake.clear", json!({"kind": "RIGIDBODY"}))
            .unwrap();
        assert_eq!(rigid["caches"][0]["type"], 6);
        assert_eq!(rigid["caches"][0]["objects"].as_array().unwrap().len(), 5);
        assert_eq!(rigid["caches"][0]["cleared"], false);
    }

    #[test]
    fn a_native_bake_is_undone_by_clear_and_auto_bakes_what_the_scene_holds() {
        if !testing::gpu() {
            return;
        }
        for (fixture, owner, kind, pt_type, diagnostics) in [
            ("cloth", "Sheet", "CLOTH", 2, "gpu_cloth"),
            ("soft", "Blob", "SOFT_BODY", 0, "gpu_softbody"),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let mut session =
                Session::rooted(testing::saved_fixture(fixture, dir.path()), dir.path());
            let rest = scene::evaluated_mesh(&session.engine, owner)
                .unwrap()
                .positions;
            let generation = session.engine.file_generation();
            let live = scene::object(&session.engine, owner).unwrap();
            let modifier = session.engine.modifiers(live).unwrap()[0];
            // AUTO finds the one simulation the scene holds and bakes it on the GPU.
            let params = json!({"frame_start": 1, "frame_end": 4});
            let result = session.run("bake.physics", params.clone()).unwrap();
            testing::assert_contract("bake.physics", &params, &result);
            assert_eq!(session.engine.file_generation(), generation);
            assert_eq!(session.engine.modifier_kind(modifier).unwrap(), kind);
            assert_eq!(result["count"], 1, "{result}");
            assert_eq!(result["baked"][0]["object"], owner);
            assert_eq!(result["baked"][0]["kind"], kind);
            assert_eq!(result["baked"][0]["frame_count"], 4);
            assert_eq!(result["errors"], json!([]));
            assert!(result[diagnostics].is_object(), "{result}");
            assert_eq!(
                test_support::baked_caches(&session.engine, owner).unwrap(),
                [(pt_type, true)]
            );
            let files: Vec<PathBuf> = test_support::cache_file_names(&session.engine, owner)
                .unwrap()
                .into_iter()
                .filter(|file| file.is_file())
                .collect();
            assert_eq!(files.len(), 4, "{files:?}");
            let folder = files[0].parent().unwrap().to_owned();
            session.engine.frame_set(4).unwrap();
            let played = scene::evaluated_mesh(&session.engine, owner)
                .unwrap()
                .positions;
            assert_ne!(played, rest, "the baked frame is the simulated one");
            session.engine.frame_set(1).unwrap();

            // Baked already: a second request keeps the cache.
            let kept = session
                .run(
                    "bake.physics",
                    json!({"kind": kind, "frame_end": 4, "overwrite": false}),
                )
                .unwrap();
            assert_eq!(kept["count"], 0);
            assert_eq!(kept["skipped"][0]["reason"], "already_baked");

            let cleared = session.run("bake.clear", json!({"all": true})).unwrap();
            testing::assert_contract("bake.clear", &json!({"all": true}), &cleared);
            assert_eq!(cleared["cleared_count"], 1);
            assert_eq!(cleared["error_count"], 0, "{cleared}");
            assert_eq!(cleared["remaining_baked_point_caches"], 0);
            assert_eq!(
                test_support::baked_caches(&session.engine, owner).unwrap(),
                [(pt_type, false)]
            );
            assert!(files.iter().all(|file| !file.exists()));
            assert!(!folder.exists(), "the emptied cache folder is removed");
            assert_eq!(session.engine.file_generation(), generation);
            assert_eq!(session.engine.modifiers(live).unwrap(), [modifier]);
            assert!(registry::records(&session.engine).is_empty());
            let cache = point_caches(&session.engine).unwrap().remove(0).value;
            assert_eq!(
                cache.int("flag") & (PTCACHE_EXTERNAL | PTCACHE_DISK_CACHE),
                0
            );
            assert_eq!((cache.string("name"), cache.string("path")), ("", ""));
            session.engine.frame_set(4).unwrap();
            assert_eq!(
                scene::evaluated_mesh(&session.engine, owner)
                    .unwrap()
                    .positions,
                rest,
                "without a cache the object evaluates to its rest shape"
            );
        }
    }

    /// A baked external cloth cache for "Sheet" whose folder the document names as `path`.
    fn external_cache(session: &mut Session, path: &str) {
        mark_baked(session, "Sheet");
        let mut patches = session.engine.field_edits();
        let cache = point_caches(&session.engine).unwrap().remove(0).value;
        patches
            .int(
                cache.field("flag").unwrap(),
                cache.int("flag") | PTCACHE_EXTERNAL,
            )
            .unwrap();
        patches.text(cache.field("path").unwrap(), path).unwrap();
        patches.text(cache.field("name").unwrap(), "sheet").unwrap();
        patches.int(cache.field("index").unwrap(), 0).unwrap();
        session.engine.apply_fields(patches).unwrap();
    }

    #[test]
    fn clear_deletes_only_frame_files_in_the_documents_own_cache_folders() {
        let root = tempfile::tempdir().unwrap();
        let home = root.path().join("shot");
        let outside = root.path().join("outside");
        std::fs::create_dir_all(&home).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        let victim = outside.join("sheet_000001_00.bphys");
        let keep = home.join("keep.blend");
        let stray = home.join("caches/stray_000009_00.bphys");
        for traversal in [
            "//../outside",
            "/../outside",
            "../outside",
            "//caches/../../outside",
        ] {
            let mut session = Session::rooted(testing::saved_fixture("cloth", &home), root.path());
            external_cache(&mut session, traversal);
            for file in [&victim, &keep] {
                std::fs::write(file, b"mine").unwrap();
            }
            let result = session.run("bake.clear", json!({"all": true})).unwrap();
            assert_eq!(result["cleared_count"], 1, "{traversal}");
            assert!(victim.is_file() && keep.is_file(), "{traversal}");
            assert_eq!(cache_flag(&session.engine, "Sheet") & PTCACHE_BAKED, 0);
        }

        // Even inside the cache folder, a record is not authority to delete files.
        let mut session = Session::rooted(testing::saved_fixture("cloth", &home), root.path());
        external_cache(&mut session, "//caches");
        std::fs::create_dir_all(home.join("caches")).unwrap();
        let frame = home.join("caches/sheet_000002_00.bphys");
        let foreign = home.join("caches/other_000002_00.bphys");
        for file in [&victim, &keep, &stray, &frame, &foreign] {
            std::fs::write(file, b"mine").unwrap();
        }
        let listed = |kind: &str, files: &[&str]| registry::BakeRecord {
            kind: kind.into(),
            object: "Sheet".into(),
            frame_start: 1,
            frame_end: 3,
            files: files.iter().map(|file| file.to_string()).collect(),
            ..Default::default()
        };
        registry::store(
            &mut session.engine,
            &[
                listed(
                    "CLOTH",
                    &[
                        victim.to_str().unwrap(),
                        keep.to_str().unwrap(),
                        "../keep.blend",
                        "../../outside/sheet_000001_00.bphys",
                        "keep.blend",
                        "stray_000009_00.bphys",
                    ],
                ),
                listed("ANYTHING", &["other_000002_00.bphys"]),
            ],
        )
        .unwrap();
        let result = session.run("bake.clear", json!({})).unwrap();
        assert_eq!(result["error_count"], 0, "{result}");
        assert!(!frame.exists(), "a frame of the cache's range is deleted");
        assert!(
            stray.exists(),
            "a record cannot authorize deleting another cache"
        );
        assert!(victim.is_file() && keep.is_file() && foreign.is_file());
        // A record of an unknown kind is nobody's to undo and stays.
        assert_eq!(registry::records(&session.engine).len(), 1);
    }

    #[cfg(unix)]
    #[test]
    fn clear_does_not_follow_a_cache_folder_or_frame_that_is_a_link() {
        let root = tempfile::tempdir().unwrap();
        let home = root.path().join("shot");
        let outside = root.path().join("outside");
        std::fs::create_dir_all(home.join("caches")).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        let victim = outside.join("sheet_000001_00.bphys");
        std::fs::write(&victim, b"mine").unwrap();
        std::os::unix::fs::symlink(&outside, home.join("linked")).unwrap();
        std::os::unix::fs::symlink(&victim, home.join("caches/sheet_000001_00.bphys")).unwrap();
        for folder in ["//linked", "//caches"] {
            let mut session = Session::rooted(testing::saved_fixture("cloth", &home), root.path());
            external_cache(&mut session, folder);
            let result = session.run("bake.clear", json!({"all": true})).unwrap();
            assert_eq!(result["cleared_count"], 1);
            assert!(victim.is_file(), "{folder}");
        }
        assert!(home.join("caches/sheet_000001_00.bphys").is_symlink());
    }

    #[test]
    fn files_set_aside_come_back_unless_the_removal_is_committed() {
        let root = tempfile::tempdir().unwrap();
        let folder = root.path().join("blendcache_shot");
        std::fs::create_dir(&folder).unwrap();
        let files = [folder.join("a.bphys"), folder.join("b.bphys")];
        for (file, body) in files.iter().zip([b"one", b"two"]) {
            std::fs::write(file, body).unwrap();
        }
        let mut removal = Removal::default();
        removal.park(&files[0]).unwrap();
        removal.park(&files[1]).unwrap();
        assert!(removal.park(&folder.join("missing.bphys")).is_err());
        assert!(files.iter().all(|file| !file.exists()));
        drop(removal);
        assert_eq!(std::fs::read(&files[0]).unwrap(), b"one");
        assert_eq!(std::fs::read(&files[1]).unwrap(), b"two");
        assert_eq!(std::fs::read_dir(&folder).unwrap().count(), 2);

        let mut removal = Removal::default();
        for file in &files {
            removal.park(file).unwrap();
        }
        removal.commit();
        assert!(
            !folder.exists(),
            "an emptied cache folder goes with its files"
        );
    }

    #[test]
    fn frame_file_names_are_matched_exactly() {
        assert_eq!(cache_frame("sheet", 0, "sheet_-00001_00.bphys"), Some(-1));
        assert_eq!(cache_frame("sheet", 0, "sheet_000012_00.bphys"), Some(12));
        assert_eq!(cache_frame("sheet", 3, "sheet_000012_03.bphys"), Some(12));
        assert_eq!(cache_frame("sheet", -1, "sheet_000012.bphys"), Some(12));
        assert_eq!(cache_frame("sheet", -1, "sheet_000012_00.bphys"), Some(12));
        assert_eq!(
            cache_frame("a_b", 0, "a_b_1048574_00.bphys"),
            Some(1_048_574)
        );
        for other in [
            "sheet_000012_01.bphys",
            "sheet_000012.bphys",
            "sheets_000012_00.bphys",
            "sheet_12_00.bphys",
            "sheet_00001x_00.bphys",
            "sheet_000012_00.bphys.bak",
            "sheet_000012_00_00.bphys",
        ] {
            assert_eq!(cache_frame("sheet", 0, other), None, "{other}");
        }
        assert!(plain_name("blendcache_shot") && plain_name("a.bphys"));
        for name in ["", ".", "..", "a/b", "a\\b", "/a", "../a"] {
            assert!(!plain_name(name), "{name}");
        }
    }

    struct Cancelled(super::super::DirectHost);

    impl super::super::Host for Cancelled {
        fn resolve(&self, path: &std::path::Path, write: bool) -> Result<PathBuf> {
            self.0.resolve(path, write)
        }
        fn cancelled(&self) -> bool {
            true
        }
    }

    #[test]
    fn a_cancelled_job_is_reported_as_cancelled_and_frames_are_bounded() {
        let dir = tempfile::tempdir().unwrap();
        let mut session = Session::rooted(testing::saved_fixture("cloth", dir.path()), dir.path());
        let before = session.engine.exact_save().to_vec();
        let mut host = Cancelled(session.host.clone());
        let mut ctx = NativeContext {
            engine: &mut session.engine,
            host: &mut host,
            hooks: &mut session.hooks,
        };
        let error =
            super::super::dispatch(&mut ctx, "bake.physics", &json!({"frame_end": 3})).unwrap_err();
        assert_eq!(error.code, ErrorCode::JobCancelled);
        assert_eq!(session.engine.exact_save(), before);

        for params in [
            json!({"frame_start": 1, "frame_end": 1_000_000_000_000i64}),
            json!({"frame_start": i64::MIN, "frame_end": 4}),
            json!({"kind": "RIGIDBODY", "to_keyframes": true, "frame_start": -1_048_575, "frame_end": 1}),
        ] {
            let error = session.run("bake.physics", params.clone()).unwrap_err();
            assert_eq!(error.code, ErrorCode::ValidationError, "{params}");
            assert!(error.message.contains("frame limits"), "{}", error.message);
        }
    }

    #[test]
    fn a_fluid_bake_reports_its_maps_under_gpu_fluid_only() {
        if !testing::gpu() {
            return;
        }
        let root = tempfile::tempdir().unwrap();
        let mut session = Session::rooted(testing::factory(), root.path());
        let params = json!({
            "kind": "FLUID", "solver": "GPU", "frame_start": 1, "frame_end": 2,
            "gpu_fluid": {
                "resolution": [16, 16, 16], "allow_coarse": true, "playback": "none",
                "domain_min": [-0.5, -0.5, 0.0], "domain_max": [0.5, 0.5, 1.0],
                "shallow_water": {"resolution": [16, 16], "textures": {"out_dir": "maps"}},
            },
        });
        let result = session.run("bake.physics", params.clone()).unwrap();
        testing::assert_contract("bake.physics", &params, &result);
        assert!(result.get("textures").is_none() && result.get("bake_uv").is_none());
        assert!(result["gpu_fluid"]["textures"].is_object(), "{result}");
    }
    #[test]
    fn malformed_filters_are_never_a_clear_or_an_overwrite() {
        let mut session = Session::new(testing::fixture("cloth"));
        mark_baked(&mut session, "Sheet");
        let before = session.engine.exact_save().to_vec();
        for (command, params) in [
            ("bake.clear", json!(["Sheet"])),
            ("bake.clear", json!({"all":"false"})),
            ("bake.clear", json!({"object":"Sheet"})),
            ("bake.physics", json!({"overwrite":"false"})),
            ("rigid.solve", json!({"kind":"CLOTH"})),
            ("rigid.solve", json!({"frame_step":1001})),
            ("cloth.solve", json!({"overwrite":0})),
            ("softbody.solve", json!({"overwrite":"false"})),
        ] {
            let err = session.run(command, params).unwrap_err();
            assert_eq!(err.code, ErrorCode::ValidationError, "{command}: {err:?}");
            assert!(session.engine.exact_save() == before);
        }
        let order = vec!["Outer".to_owned(), "Inner".to_owned()];
        assert_eq!(
            objects_with_modifier(&cloth::sim::check::layers(), &order, "CLOTH").unwrap(),
            order
        );
    }

    #[test]
    fn cancellation_after_install_restores_the_previous_family_on_disk() {
        if !testing::gpu() {
            return;
        }
        struct CancelOnWrite(super::super::DirectHost, bool);
        impl super::super::Host for CancelOnWrite {
            fn resolve(&self, path: &std::path::Path, write: bool) -> Result<PathBuf> {
                self.0.resolve(path, write)
            }
            fn before_write(&mut self, _: &std::path::Path) -> Result<()> {
                self.1 = true;
                Ok(())
            }
            fn cancelled(&self) -> bool {
                self.1
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let mut session = Session::rooted(testing::saved_fixture("cloth", dir.path()), dir.path());
        session.run("cloth.solve", json!({"frames":6})).unwrap();
        let files = cloth::sim::check::cache_files(dir.path());
        let bytes = session.engine.exact_save().to_vec();
        let mut host = CancelOnWrite(session.host.clone(), false);
        let err = cloth::sim::check::run_with_host(
            &mut session,
            &mut host,
            "bake.physics",
            json!({"frame_end":3}),
        )
        .unwrap_err();
        assert!(host.1);
        assert_eq!(err.code, ErrorCode::JobCancelled);
        assert!(session.engine.exact_save() == bytes);
        assert!(files == cloth::sim::check::cache_files(dir.path()));
        assert_eq!(cloth::sim::check::folder_entries(dir.path()).len(), 6);
    }

    #[test]
    fn resident_displacement_only_runs_after_simulation() {
        if !testing::gpu() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let mut session = Session::rooted(testing::saved_fixture("cloth", dir.path()), dir.path());
        let stack = super::super::gpu_hook::fixed(vec![ba_eval_gpu::Modifier::Displace {
            axis: Some([0., 0., 1.]),
            distance: 0.125,
        }]);
        session
            .hooks
            .install(
                &mut session.engine,
                "Sheet",
                stack,
                ba_eval_gpu::DEFAULT_BUDGET,
            )
            .unwrap();
        let before = session.engine.evaluated_mesh_named("Sheet").unwrap();
        session.run("cloth.solve", json!({"frames":2})).unwrap();
        let after = session.engine.evaluated_mesh_named("Sheet").unwrap();
        assert!(cloth::sim::check::distance(&before.positions, &after.positions) < 1e-5);
    }
}
