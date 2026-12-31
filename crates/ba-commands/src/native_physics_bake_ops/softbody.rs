//! GPU soft bodies: `softbody.solve`, `softbody.presets` and `bake.physics` with kind SOFT_BODY.
//!
//! A soft body is a mesh object with a SOFT_BODY modifier. The solver fits a tetrahedral cage
//! to the object's evaluated rest geometry, moves the cage and reads the surface back from it;
//! goal weights pull vertices towards the evaluated, animated input. Layers, colliders and the
//! baked point cache work as they do for cloth.

use super::cloth::{
    colliders::Colliders,
    sim::{self, Layer, Mesh, Outcome, SOFT_BODY, Selection, Subject, failed},
};
use super::{NativeContext, bake::PhysicsRequest, invalid, scene, state};
use ba_cloth_gpu::{
    Point, Settings,
    softbody::{Cage, Material, PRESETS, SoftSolver},
};
use ba_core::dom::NativeEngine;
use ba_core::engine_abi::{CommandError, ErrorCode};
use serde_json::{Value, json};

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Options {
    preset: Option<String>,
    density: Option<f32>,
    youngs_modulus: Option<f32>,
    poisson_ratio: Option<f32>,
    damping: Option<f32>,
    friction: Option<f32>,
    goal_stiffness: Option<f32>,
    resolution: Option<u32>,
    thickness: Option<f32>,
    substeps: Option<u32>,
    iterations: Option<u32>,
    budget_mb: Option<u32>,
}

/// `Object.softflag` bits: goal springs, and the two features only Blender's solver has.
const USE_GOAL: i64 = 1 << 1;
const BLENDER_ONLY: [(&str, i64); 2] =
    [("use_self_collision", 1 << 9), ("use_stiff_quads", 1 << 3)];

pub fn handle_presets(
    _ctx: &mut NativeContext<'_>,
    _params: &Value,
) -> Result<Value, CommandError> {
    Ok(serde_json::json!(ba_cloth_gpu::softbody::PRESETS))
}

/// The request's backend: AUTO when absent.
fn solver(params: &Value) -> Result<String, CommandError> {
    match params.get("solver") {
        None | Some(Value::Null) => Ok("AUTO".into()),
        Some(Value::String(raw)) => {
            let solver = raw.trim().to_ascii_uppercase();
            match solver.as_str() {
                "AUTO" | "BLENDER" | "GPU" => Ok(solver),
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

/// `softbody.solve`: a soft-body bake whose options sit beside the range and the object filter.
/// The native engine has the GPU solver only, so BLENDER, and AUTO for a scene the GPU solver
/// does not support, are refused with the reason.
pub fn handle_solve(ctx: &mut NativeContext<'_>, params: &Value) -> Result<Value, CommandError> {
    let solver = solver(params)?;
    let (request, options) = sim::solve_request(
        ctx.engine,
        params,
        &[
            "objects",
            "frames",
            "frame_start",
            "frame_end",
            "overwrite",
            "solver",
        ],
    )?;
    sim::check_range(SOFT_BODY, &request)?;
    parse_options(&options)?;
    if solver == "BLENDER" {
        return Err(state(
            "Blender's soft body solver is not available on the native scene engine",
            "Use solver: \"AUTO\" or \"GPU\".",
        ));
    }
    if let Some(reason) = unsupported(ctx, &request.objects)? {
        return Err(failed(reason).with_hint(if solver == "GPU" {
            "Use solver: BLENDER for native soft body."
        } else {
            "The GPU solver is the only soft body solver of the native scene engine; change the scene as the message says."
        }));
    }
    bake(ctx, &request, &options)
}

/// Why the GPU solver cannot bake these objects, or `None` when it can.
pub(crate) fn unsupported(
    ctx: &NativeContext<'_>,
    objects: &[String],
) -> Result<Option<String>, CommandError> {
    if !ctx.host.gpu_enabled() {
        return Ok(Some("GPU disabled for this daemon".into()));
    }
    let engine: &NativeEngine = ctx.engine;
    for (name, handle) in scene::scene_objects(engine)? {
        let modifiers = scene::modifiers(engine, handle)?;
        let is_softbody = modifiers.iter().any(|m| m.kind == "SOFT_BODY");
        if !is_softbody
            && super::cloth::colliders::active(engine, &name)?
            && let Err(err) = super::cloth::colliders::validate(engine, &name)
        {
            return Ok(Some(err.message));
        }
        if !objects.is_empty() && !objects.contains(&name) {
            continue;
        }
        let mut found = false;
        for (index, modifier) in modifiers.iter().enumerate() {
            if modifier.kind != "SOFT_BODY" {
                continue;
            }
            if found || scene::object_type(engine, handle)? != "MESH" {
                return Ok(Some(format!(
                    "{name}: expected one mesh SOFT_BODY modifier"
                )));
            }
            // The cache addresses the mesh's own vertices, so only deformations may run
            // before the simulation. A modifier runs when it renders.
            for (position, upstream) in modifiers[..index]
                .iter()
                .filter(|m| m.show_render)
                .enumerate()
            {
                if !sim::input_supported(engine, upstream, position)? {
                    return Ok(Some(format!(
                        "{name}: {} before SOFT_BODY requires Blender",
                        upstream.kind
                    )));
                }
            }
            let cage = engine
                .ptr(handle, "data")
                .ok()
                .flatten()
                .and_then(|data| engine.mesh_read(data).ok());
            let Some(cage) = cage else {
                return Ok(Some(format!(
                    "{name}: GPU soft body requires a surface mesh"
                )));
            };
            let count = cage.positions.len();
            if !(4..=1_000_000).contains(&count) || cage.face_offsets.len() < 2 {
                return Ok(Some(format!(
                    "{name}: GPU soft body requires a surface mesh"
                )));
            }
            let mut used = vec![false; count];
            for &vertex in &cage.corner_verts {
                if let Some(slot) = usize::try_from(vertex).ok().and_then(|i| used.get_mut(i)) {
                    *slot = true;
                }
            }
            if used.contains(&false) {
                return Ok(Some(format!("{name}: loose vertices require Blender")));
            }
            found = true;
            let object = sim::value(engine, handle, "reading an object")?;
            if object.follow("soft").is_none() {
                return Ok(Some(format!(
                    "{name}: the SOFT_BODY modifier has no soft body settings"
                )));
            }
            let flags = object.int("softflag");
            for (property, bit) in BLENDER_ONLY {
                if flags & bit != 0 {
                    return Ok(Some(format!(
                        "{name}: {property} requires Blender soft body"
                    )));
                }
            }
        }
    }
    Ok((!ba_fluid_gpu::gpu_context::gpu_available())
        .then(|| "No compatible compute adapter".to_string()))
}

/// Bake soft bodies for `request`; `options` is the request's `gpu_softbody` object or null.
pub(crate) fn bake(
    ctx: &mut NativeContext<'_>,
    request: &PhysicsRequest,
    options: &Value,
) -> Result<Value, CommandError> {
    let mut batch = Vec::new();
    let result = bake_staged(ctx, request, options, &mut batch).and_then(|value| {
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

fn parse_options(options: &Value) -> Result<Options, CommandError> {
    let options: Options = serde_json::from_value(if options.is_null() {
        json!({})
    } else {
        options.clone()
    })
    .map_err(|error| CommandError::new(ErrorCode::ValidationError, error.to_string()))?;
    validate(&options)?;
    Ok(options)
}

pub(crate) fn bake_staged(
    ctx: &mut NativeContext<'_>,
    request: &PhysicsRequest,
    options: &Value,
    batch: &mut Vec<super::cloth::point_cache::Swap>,
) -> Result<Value, CommandError> {
    let options = parse_options(options)?;
    sim::check_range(SOFT_BODY, request)?;
    if !ctx.host.gpu_enabled() {
        return Err(state(
            "GPU disabled for this daemon",
            "GPU soft body needs a session with the GPU enabled.",
        ));
    }
    let (start, end) = (request.frame_start as i32, request.frame_end as i32);
    sim::bake(
        ctx,
        SOFT_BODY,
        request,
        batch,
        |ctx, selection| solve(ctx, selection, &options, start, end),
        |layer| {
            let mut row = layer.metrics();
            let solid = &layer.solver;
            row.insert("cage_nodes".into(), json!(solid.cage_nodes));
            row.insert("cage_tets".into(), json!(solid.cage_tets));
            row.insert("cage_volume_m3".into(), json!(solid.cage_volume));
            row.insert("material".into(), json!(solid.material.name));
            Value::Object(row)
        },
    )
}

fn validate(options: &Options) -> Result<(), CommandError> {
    let invalid = |message: &str| CommandError::new(ErrorCode::ValidationError, message);
    if let Some(x) = options.goal_stiffness
        && !(0.0..=1.0).contains(&x)
    {
        return Err(invalid(
            "Invalid GPU soft body goal_stiffness (expected 0 to 1)",
        ));
    }
    if let Some(x) = options.resolution
        && !(1..=40).contains(&x)
    {
        return Err(invalid(
            "Invalid GPU soft body resolution (expected 1 to 40)",
        ));
    }
    if let Some(x) = options.substeps
        && !(8..=20).contains(&x)
    {
        return Err(invalid("Invalid GPU soft body substeps (expected 8 to 20)"));
    }
    if let Some(x) = options.iterations
        && !(1..=8).contains(&x)
    {
        return Err(invalid(
            "Invalid GPU soft body iterations (expected 1 to 8)",
        ));
    }
    Ok(())
}

/// A soft body's solver with the cage and material it was built from.
struct Solid {
    solver: SoftSolver,
    cage_nodes: usize,
    cage_tets: usize,
    cage_volume: f32,
    material: Material,
}

impl sim::Stepper for Solid {
    fn enqueue(&mut self, targets: &[Point], body: &[Point]) -> ba_cloth_gpu::Result<()> {
        self.solver.enqueue(targets, body)
    }
    fn drain(&mut self) -> ba_cloth_gpu::Result<Vec<Vec<Point>>> {
        self.solver.drain()
    }
    fn capacity(&self) -> usize {
        self.solver.capacity()
    }
}

fn settings_of<'a>(
    engine: &'a NativeEngine,
    subject: &Subject,
) -> sim::Result<(ba_data_abi::blend::Value<'a>, ba_data_abi::blend::Value<'a>)> {
    let object = scene::object(engine, &subject.name)?;
    let object = sim::value(engine, object, "reading an object")?;
    let soft = object.follow("soft").ok_or_else(|| {
        failed(format!(
            "{}: the SOFT_BODY modifier has no soft body settings",
            subject.name
        ))
    })?;
    Ok((object, soft))
}

/// Goal weight per vertex: zero without goal springs, the default goal without a goal group,
/// otherwise the group's weights mapped into the goal range.
fn pins(engine: &NativeEngine, subject: &Subject, count: usize) -> sim::Result<Vec<f32>> {
    let (object, soft) = settings_of(engine, subject)?;
    if object.int("softflag") & USE_GOAL == 0 {
        return Ok(vec![0.; count]);
    }
    let handle = scene::object(engine, &subject.name)?;
    let group = sim::vertex_group(engine, handle, soft.int("vertgroup"))?;
    if group.is_empty() {
        let goal = soft.float("defgoal").clamp(0., 1.);
        return Ok(vec![goal; count]);
    }
    let mut weights = engine
        .vertex_group_weights(handle, &group, count)
        .map_err(|error| scene::shim(&format!("reading vertex group '{group}'"), error))?;
    let lo = soft.float("mingoal");
    let hi = soft.float("maxgoal");
    for weight in &mut weights {
        *weight = (lo + (hi - lo) * weight.clamp(0., 1.))
            .clamp(0., 1.)
            .powi(4);
    }
    Ok(weights)
}

/// The material and solver settings of one soft body: the request's preset and overrides,
/// otherwise the object's soft body settings. `outer` is the colliders' outer thickness.
fn material_and_settings(
    engine: &NativeEngine,
    subject: &Subject,
    options: &Options,
    outer: f32,
) -> sim::Result<(Material, Settings)> {
    let (_, soft) = settings_of(engine, subject)?;
    let mut material = if let Some(name) = &options.preset {
        *PRESETS
            .iter()
            .find(|material| material.name == name)
            .ok_or_else(|| failed(format!("Unknown softbody preset {name}")))?
    } else {
        let mut m = PRESETS[0];
        let mass = soft.float("nodemass");
        let stiffness =
            (soft.float("inspring") + soft.float("inpush") + soft.float("secondspring")).max(0.001);
        m.name = "blender";
        // The point mass is a relative weight here: a density from the vertex count would
        // change the material with the mesh resolution.
        m.density *= mass.clamp(0.001, 1000.);
        m.youngs_modulus *= stiffness;
        // The settings' friction is drag through the medium, not friction at a contact, so
        // the material keeps its surface coefficient.
        m.damping = soft.float("infrict") + soft.float("mediafrict");
        m
    };
    if let Some(x) = options.density {
        material.density = x;
    }
    if let Some(x) = options.youngs_modulus {
        material.youngs_modulus = x;
    }
    if let Some(x) = options.poisson_ratio {
        material.poisson_ratio = x;
    }
    if let Some(x) = options.damping {
        material.damping = x;
    }
    if let Some(x) = options.friction {
        material.friction = x;
    }
    let goal = (match options.goal_stiffness {
        Some(x) => x,
        None => soft.float("goalspring"),
    })
    .clamp(0., 1.);
    let mut settings = Settings {
        gravity: scene::gravity(engine),
        fps: scene::fps(engine) as f32,
        damping: material.damping,
        iterations: 4,
        substeps: 16,
        pin_compliance: 0.0001 / goal.max(0.001),
        thickness: if outer > 0. {
            outer
        } else {
            Settings::default().thickness
        },
        ..Default::default()
    };
    if let Some(x) = options.thickness {
        settings.thickness = x;
    }
    if let Some(x) = options.substeps {
        settings.substeps = x;
    }
    if let Some(x) = options.iterations {
        settings.iterations = x;
    }
    if let Some(x) = options.budget_mb {
        settings.budget_mb = x;
    }
    Ok((material, settings))
}

/// Build one solver per soft body at the first frame and step them to the last.
fn solve(
    ctx: &mut NativeContext<'_>,
    selection: &Selection,
    options: &Options,
    start: i32,
    end: i32,
) -> sim::Result<Outcome<Solid>> {
    sim::expose_inputs(ctx.engine, SOFT_BODY, &selection.subjects)?;
    sim::seek(ctx.engine, start)?;
    let engine: &NativeEngine = ctx.engine;
    let mut positions = Vec::new();
    let mut faces = Vec::new();
    let mut bodies = Colliders::read(
        engine,
        &selection.colliders,
        &mut positions,
        &mut faces,
        options.budget_mb,
        false,
    )?;
    let resolution = options.resolution.unwrap_or(6);
    let mut layers = Vec::with_capacity(selection.subjects.len());
    let mut replays = Vec::new();
    let mut bytes = bodies.bytes;
    for (position, subject) in selection.subjects.iter().enumerate() {
        selection.replay_before(engine, position, &mut positions, &mut faces, &mut replays)?;
        let mesh = Mesh::simulated(engine, &subject.name, SOFT_BODY)?;
        let mut rest = Vec::with_capacity(mesh.n);
        let world = mesh.sample(engine, &mut rest)?;
        let cage = Cage::generate(&rest, &mesh.triangles, resolution).map_err(failed)?;
        let cage_volume = cage.volume();
        let cage_nodes = cage.nodes.len();
        let cage_tets = cage.tets.len();
        let (material, mut settings) =
            material_and_settings(engine, subject, options, bodies.margin)?;
        let pins = pins(engine, subject, rest.len())?;
        settings.budget_mb = settings
            .budget_mb
            .saturating_sub(bytes.div_ceil(1 << 20) as u32);
        let mut solver =
            SoftSolver::new(cage, &rest, &pins, material, settings, &positions, &faces)
                .map_err(failed)?;
        if !bodies.sources.is_empty() {
            solver.bind_evaluated(&bodies.sources).map_err(failed)?;
        }
        bytes += solver.bytes;
        mesh.append(&mut faces, positions.len(), world.determinant() < 0.);
        positions.extend_from_slice(&rest);
        let solid = Solid {
            solver,
            cage_nodes,
            cage_tets,
            cage_volume,
            material,
        };
        layers.push(Layer::new(
            SOFT_BODY, subject, mesh, solid, true, rest, pins,
        ));
    }
    let adapter = layers[0].solver.solver.adapter();
    let timings = sim::advance(
        ctx,
        SOFT_BODY,
        &mut layers,
        &replays,
        &mut bodies,
        start,
        end,
    )?;
    Ok(Outcome {
        layers,
        bodies,
        timings,
        bytes,
        adapter,
    })
}
#[cfg(test)]
mod tests {
    use super::super::cloth::{point_cache, sim::check};
    use super::super::{registry, testing};
    use super::*;
    use ba_data_abi::blend::mesh::cache::{PointCacheKind, parse_bphys};

    const BLOB: &str = "Blob";

    fn session(dir: &std::path::Path) -> testing::Session {
        testing::Session::rooted(testing::saved_fixture("soft", dir), dir)
    }

    fn request(frame_end: i64, overwrite: bool) -> PhysicsRequest {
        PhysicsRequest {
            objects: vec![BLOB.into()],
            frame_start: 1,
            frame_end,
            frame_step: 1,
            overwrite,
        }
    }

    /// Put a modifier of `kind` before the blob's soft body. The soft body settings live on
    /// the object, so the modifier can be taken off and added again behind the new one.
    fn insert_upstream(engine: &mut NativeEngine, kind: &str, name: &str) {
        let soft = sim::modifier(engine, BLOB, "Softbody").unwrap();
        let blob = scene::object(engine, BLOB).unwrap();
        engine.remove_modifier(blob, soft).unwrap();
        let blob = scene::object(engine, BLOB).unwrap();
        engine.create_modifier(blob, kind, name).unwrap();
        let blob = scene::object(engine, BLOB).unwrap();
        engine
            .create_modifier(blob, "SOFT_BODY", "Softbody")
            .unwrap();
    }

    fn set_soft_flags(engine: &mut NativeEngine, bits: i64) {
        let blob = scene::object(engine, BLOB).unwrap();
        let object = engine.value(blob).unwrap();
        let mut patches = engine.field_edits();
        patches
            .int(
                object.field("softflag").unwrap(),
                object.int("softflag") | bits,
            )
            .unwrap();
        engine.apply_fields(patches).unwrap();
    }

    #[test]
    fn presets_are_the_solver_tables() {
        let mut session = testing::Session::new(testing::factory());
        let presets = session.run("softbody.presets", json!({})).unwrap();
        assert_eq!(presets, json!(PRESETS));
        let names: Vec<&str> = presets
            .as_array()
            .unwrap()
            .iter()
            .map(|preset| preset["name"].as_str().unwrap())
            .collect();
        assert_eq!(
            names,
            [
                "flesh",
                "muscle",
                "cushion_foam",
                "silicone_rubber",
                "jelly",
                "firm_rubber"
            ]
        );
        assert_eq!(presets[1]["youngs_modulus"], json!(60000f32));
        assert!(presets.as_array().unwrap().iter().all(Value::is_object));
    }

    #[test]
    fn the_blob_comes_to_rest_on_the_floor_and_plays_back() {
        if !testing::gpu() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let mut session = session(dir.path());
        let before = check::played(&session.engine, BLOB);
        let params = json!({
            "objects": [BLOB], "frames": 40,
            "preset": "firm_rubber", "damping": 10.0, "resolution": 4,
        });
        let result = session.run("softbody.solve", params.clone()).unwrap();
        testing::assert_contract("softbody.solve", &params, &result);
        assert_eq!(result["count"], 1);
        assert_eq!(result["baked"][0]["kind"], "SOFT_BODY");
        assert_eq!(result["baked"][0]["frame_count"], 40);
        assert_eq!(
            (&result["frame_start"], &result["frame_end"]),
            (&json!(1), &json!(40))
        );
        assert_eq!(result["solver_used"], "GPU");
        assert_eq!(result["types"], json!(["softbody"]));
        let diagnostics = &result["gpu_softbody"];
        assert_eq!(diagnostics["playback"], "point_cache");
        assert_eq!(diagnostics["colliders"][0]["object"], "Ground");
        assert_eq!(diagnostics["layers"][0]["material"], "firm_rubber");
        assert_eq!(diagnostics["layers"][0]["vertices"], 42);
        assert!(diagnostics["layers"][0]["cage_tets"].as_u64().unwrap() > 0);

        let frames = check::recorded_frames(&session.engine, SOFT_BODY, BLOB);
        assert_eq!(frames.len(), 40);
        assert!(frames.iter().flatten().flatten().all(|x| x.is_finite()));
        assert_eq!(check::distance(&frames[0], &before), 0.);
        let lowest = |frame: &[Point]| frame.iter().map(|point| point[2]).fold(f32::MAX, f32::min);
        let floor = check::played(&session.engine, "Ground")
            .iter()
            .map(|point| point[2])
            .fold(f32::MIN, f32::max);
        assert!(floor.abs() < 1e-6, "{floor}");
        assert!(lowest(&frames[0]) > floor + 0.5);
        for (index, frame) in frames.iter().enumerate() {
            assert!(lowest(frame) > floor - 1e-3, "frame {}", index + 1);
        }
        // It lies on the floor, a contact gap above it, and has stopped moving.
        assert!(
            lowest(&frames[39]) < floor + 0.05,
            "{}",
            lowest(&frames[39])
        );
        assert!(check::distance(&frames[39], &frames[38]) < 1e-3);
        assert!(check::distance(&frames[39], &frames[34]) < 5e-3);

        let blob = scene::object(&session.engine, BLOB).unwrap();
        let stack = scene::modifiers(&session.engine, blob).unwrap();
        assert_eq!(stack.len(), 1);
        let cache = point_cache::find(&session.engine, SOFT_BODY, blob, stack[0].handle)
            .unwrap()
            .unwrap();
        assert_eq!(cache.int("flag") & 0b10_0100_0011, 0b10_0100_0001);
        assert_eq!((cache.int("startframe"), cache.int("endframe")), (1, 40));
        assert_eq!(cache.int("totpoint"), 42);
        assert_eq!(cache.string("name"), "426C6F62_softbody");
        assert_eq!(cache.string("path"), "//blendcache_soft");
        let written = check::cache_files(dir.path());
        assert_eq!(written.len(), 40);
        assert_eq!(written[0].0, "426C6F62_softbody_000001_00.bphys");
        for (name, bytes) in &written {
            assert_eq!(bytes.len(), 20 + 42 * 24, "{name}");
            assert!(parse_bphys(bytes, PointCacheKind::SoftBody).is_some());
        }

        assert_eq!(session.engine.frame(), 1);
        for frame in [1, 2, 9, 40, 51] {
            session.engine.frame_set(frame).unwrap();
            let solved = &frames[(frame as usize).min(40) - 1];
            let played = check::played(&session.engine, BLOB);
            assert!(check::distance(&played, solved) < 1e-4, "frame {frame}");
        }
        let path = dir.path().join("soft.blend");
        session.engine.save(&path).unwrap();
        let mut reopened = NativeEngine::open(&path).unwrap();
        for frame in [5, 12, 40] {
            reopened.frame_set(frame).unwrap();
            let played = check::played(&reopened, BLOB);
            assert!(
                check::distance(&played, &frames[frame as usize - 1]) < 1e-4,
                "frame {frame} after reopening"
            );
        }
    }

    #[test]
    fn two_bakes_write_identical_files() {
        if !testing::gpu() {
            return;
        }
        let bake = || {
            let dir = tempfile::tempdir().unwrap();
            let mut session = session(dir.path());
            session
                .run("softbody.solve", json!({"frames": 14, "solver": "gpu"}))
                .unwrap();
            check::cache_files(dir.path())
        };
        let first = bake();
        assert_eq!(first.len(), 14);
        assert!(first == bake(), "a second bake wrote different cache bytes");
    }

    #[test]
    fn modifiers_before_the_soft_body_are_sampled_then_switched_off() {
        if !testing::gpu() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let mut session = session(dir.path());
        let cage = check::played(&session.engine, BLOB);
        insert_upstream(&mut session.engine, "DISPLACE", "Push");
        let push = sim::modifier(&session.engine, BLOB, "Push").unwrap();
        let mut patches = session.engine.field_edits();
        let strength = session
            .engine
            .value(push)
            .unwrap()
            .field("strength")
            .unwrap();
        patches.float(strength, 0.3).unwrap();
        session.engine.apply_fields(patches).unwrap();

        let options = json!({"resolution": 3, "substeps": 8, "iterations": 2});
        let params = json!({
            "kind": "SOFT_BODY", "solver": "GPU", "objects": [BLOB],
            "frame_start": 1, "frame_end": 6, "gpu_softbody": options,
        });
        let baked = check::with_session(&mut session, |ctx| {
            assert_eq!(unsupported(ctx, &[BLOB.into()]).unwrap(), None);
            bake(ctx, &request(6, true), &options)
        })
        .unwrap();
        testing::assert_contract("bake.physics", &params, &baked);
        assert_eq!(baked["count"], 1);

        // The first frame is the displaced input, and it plays back with the displacement off.
        let frames = check::recorded_frames(&session.engine, SOFT_BODY, BLOB);
        assert_eq!(frames.len(), 6);
        assert!((check::distance(&frames[0], &cage) - 0.3).abs() < 1e-5);
        let blob = scene::object(&session.engine, BLOB).unwrap();
        let stack = scene::modifiers(&session.engine, blob).unwrap();
        assert_eq!(stack[0].name, "Push");
        assert!(!stack[0].show_viewport && !stack[0].show_render);
        assert!(stack[1].show_viewport && stack[1].show_render);
        let disabled = registry::Disabled {
            object: BLOB.into(),
            modifier: "Push".into(),
            show_viewport: true,
            show_render: true,
        };
        assert_eq!(
            registry::records(&session.engine)[0].disabled,
            std::slice::from_ref(&disabled)
        );
        for frame in [1, 4, 6] {
            session.engine.frame_set(frame).unwrap();
            let played = check::played(&session.engine, BLOB);
            assert!(check::distance(&played, &frames[frame as usize - 1]) < 1e-4);
        }

        let kept = check::with_session(&mut session, |ctx| bake(ctx, &request(9, false), &options))
            .unwrap();
        testing::assert_contract("bake.physics", &params, &kept);
        assert_eq!(
            kept["skipped"],
            json!([{"object": BLOB, "kind": "SOFT_BODY", "reason": "already_baked"}])
        );
        assert_eq!(
            (&kept["count"], &kept["total_frames"]),
            (&json!(0), &json!(0))
        );
        assert_eq!(check::cache_files(dir.path()).len(), 6);

        // A rebake samples the displacement again and keeps the visibility recorded first.
        let replaced =
            check::with_session(&mut session, |ctx| bake(ctx, &request(3, true), &options))
                .unwrap();
        assert_eq!(replaced["count"], 1);
        let again = check::recorded_frames(&session.engine, SOFT_BODY, BLOB);
        assert_eq!(again.len(), 3);
        assert_eq!(check::cache_files(dir.path()).len(), 3);
        assert_eq!(check::distance(&again[0], &frames[0]), 0.);
        assert!(check::distance(&again[2], &frames[2]) < 1e-4);
        let records = registry::records(&session.engine);
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].disabled, [disabled]);
        assert_eq!(records[0].frame_end, 3);
    }

    #[test]
    fn unsaved_documents_and_failed_bakes_leave_nothing_behind() {
        if !testing::gpu() {
            return;
        }
        let mut unsaved = testing::Session::new(testing::fixture("soft"));
        let bytes = unsaved.engine.exact_save().to_vec();
        let error = unsaved
            .run("softbody.solve", json!({"frames": 2}))
            .unwrap_err();
        assert_eq!(error.code, ErrorCode::InvalidState);
        assert_eq!(
            error.fix_hint.as_deref(),
            Some("Save the document first; point caches are written next to the .blend.")
        );
        assert_eq!(unsaved.engine.exact_save(), bytes);

        let dir = tempfile::tempdir().unwrap();
        let mut session = session(dir.path());
        let bytes = session.engine.exact_save().to_vec();
        for (params, message) in [
            (
                json!({"frames": 3, "poisson_ratio": 0.9}),
                "invalid soft-body material",
            ),
            (
                json!({"frames": 3, "preset": "nope"}),
                "Unknown softbody preset nope",
            ),
            (
                json!({"frames": 3, "thickness": 100.0}),
                "invalid XPBD settings",
            ),
            (
                json!({"objects": ["Ground"]}),
                "Select distinct mesh objects with SOFT_BODY modifiers",
            ),
        ] {
            let error = session.run("softbody.solve", params.clone()).unwrap_err();
            assert_eq!(error.code, ErrorCode::InvalidState, "{params}");
            assert!(
                error.message.contains(message),
                "{params}: {}",
                error.message
            );
            assert_eq!(session.engine.exact_save(), bytes, "{params}");
            assert_eq!(session.engine.frame(), 1);
            assert!(check::cache_files(dir.path()).is_empty());
            assert!(!dir.path().join("blendcache_soft").exists());
        }

        // Called without the support check, a stack that changes the vertex count is refused.
        insert_upstream(&mut session.engine, "SUBSURF", "Smooth");
        let error = check::with_session(&mut session, |ctx| {
            bake(ctx, &request(3, true), &Value::Null)
        })
        .unwrap_err();
        assert_eq!(error.code, ErrorCode::InvalidState);
        assert_eq!(
            error.message,
            format!("{BLOB}: SUBSURF before SOFT_BODY requires Blender")
        );
        assert!(check::cache_files(dir.path()).is_empty());
    }

    #[test]
    fn unsupported_scenes_name_their_reason() {
        let dir = tempfile::tempdir().unwrap();
        let reason = |session: &mut testing::Session| {
            check::with_session(session, |ctx| unsupported(ctx, &[])).unwrap()
        };

        let mut session = self::session(dir.path());
        let mut off = check::NoGpu(session.host.clone());
        let disabled = check::with_host(&mut session, &mut off, |ctx| {
            assert_eq!(
                bake(ctx, &request(2, true), &Value::Null).unwrap_err().code,
                ErrorCode::InvalidState
            );
            unsupported(ctx, &[]).unwrap()
        });
        assert_eq!(disabled.as_deref(), Some("GPU disabled for this daemon"));

        for (property, bit) in BLENDER_ONLY {
            let mut session = self::session(dir.path());
            set_soft_flags(&mut session.engine, bit);
            let found = reason(&mut session);
            assert_eq!(
                found,
                Some(format!("{BLOB}: {property} requires Blender soft body"))
            );
            for (solver, hint) in [
                ("GPU", "Use solver: BLENDER"),
                ("AUTO", "only soft body solver"),
            ] {
                let error = session
                    .run("softbody.solve", json!({"frames": 2, "solver": solver}))
                    .unwrap_err();
                assert_eq!(error.code, ErrorCode::InvalidState);
                assert_eq!(Some(&error.message), found.as_ref());
                assert!(error.fix_hint.unwrap().contains(hint));
            }
        }

        let mut session = self::session(dir.path());
        insert_upstream(&mut session.engine, "SUBSURF", "Smooth");
        assert_eq!(
            reason(&mut session),
            Some(format!("{BLOB}: SUBSURF before SOFT_BODY requires Blender"))
        );
        let smooth = sim::modifier(&session.engine, BLOB, "Smooth").unwrap();
        session
            .engine
            .set_bool(smooth, "show_render", false)
            .unwrap();
        assert!(
            reason(&mut session).is_none_or(|reason| reason == "No compatible compute adapter")
        );

        let mut session = self::session(dir.path());
        let blob = scene::object(&session.engine, BLOB).unwrap();
        session
            .engine
            .create_modifier(blob, "SOFT_BODY", "Second")
            .unwrap();
        assert_eq!(
            reason(&mut session),
            Some(format!("{BLOB}: expected one mesh SOFT_BODY modifier"))
        );

        // A soft body needs a surface with every vertex on it, and its settings.
        type Case<'a> = (&'a str, &'a [[f32; 3]], &'a [[u32; 3]], &'a str);
        let cases: [Case<'_>; 3] = [
            (
                "Flat",
                &[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
                &[[0, 1, 2]],
                "GPU soft body requires a surface mesh",
            ),
            (
                "Loose",
                &[
                    [0., 0., 0.],
                    [1., 0., 0.],
                    [0., 1., 0.],
                    [0., 0., 1.],
                    [5., 5., 5.],
                ],
                &[[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]],
                "loose vertices require Blender",
            ),
            (
                "Bare",
                &[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
                &[[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]],
                "the SOFT_BODY modifier has no soft body settings",
            ),
        ];
        for (name, positions, triangles, expected) in cases {
            let mut session = self::session(dir.path());
            let object =
                scene::upload_triangles(&mut session.engine, name, positions, triangles, false)
                    .unwrap();
            session
                .engine
                .create_modifier(object, "SOFT_BODY", "Softbody")
                .unwrap();
            let found = check::with_session(&mut session, |ctx| unsupported(ctx, &[name.into()]));
            assert_eq!(found.unwrap(), Some(format!("{name}: {expected}")));
        }

        if testing::gpu() {
            assert_eq!(reason(&mut self::session(dir.path())), None);
        }
    }

    #[test]
    fn requests_are_validated_before_anything_runs() {
        let dir = tempfile::tempdir().unwrap();
        let mut session = session(dir.path());
        let bytes = session.engine.exact_save().to_vec();
        for (options, message) in [
            (
                json!({"goal_stiffness": 1.5}),
                "Invalid GPU soft body goal_stiffness (expected 0 to 1)",
            ),
            (
                json!({"resolution": 0}),
                "Invalid GPU soft body resolution (expected 1 to 40)",
            ),
            (
                json!({"resolution": 41}),
                "Invalid GPU soft body resolution (expected 1 to 40)",
            ),
            (
                json!({"substeps": 7}),
                "Invalid GPU soft body substeps (expected 8 to 20)",
            ),
            (
                json!({"iterations": 9}),
                "Invalid GPU soft body iterations (expected 1 to 8)",
            ),
        ] {
            let error =
                check::with_session(&mut session, |ctx| bake(ctx, &request(4, true), &options))
                    .unwrap_err();
            assert_eq!(error.code, ErrorCode::ValidationError, "{options}");
            assert_eq!(error.message, message);
            let mut params = options.clone();
            params["frames"] = json!(4);
            let error = session.run("softbody.solve", params).unwrap_err();
            assert_eq!(error.code, ErrorCode::ValidationError, "{options}");
        }
        let error = check::with_session(&mut session, |ctx| {
            bake(ctx, &request(4, true), &json!({"wind": [0, 0, 1]}))
        })
        .unwrap_err();
        assert_eq!(error.code, ErrorCode::ValidationError);
        assert!(
            error.message.contains("unknown field `wind`"),
            "{}",
            error.message
        );
        let error = check::with_session(&mut session, |ctx| {
            bake(ctx, &request(10001, true), &Value::Null)
        })
        .unwrap_err();
        assert_eq!(error.code, ErrorCode::ValidationError);
        assert_eq!(
            error.message,
            "Invalid GPU soft body range (maximum 10,000 frames)"
        );
        let mut stepped = request(8, true);
        stepped.frame_step = 2;
        let error =
            check::with_session(&mut session, |ctx| bake(ctx, &stepped, &Value::Null)).unwrap_err();
        assert_eq!(error.code, ErrorCode::InvalidState);
        assert_eq!(error.message, "GPU soft body requires frame_step: 1");

        let error = session
            .run("softbody.solve", json!({"frames": 4, "frame_end": 9}))
            .unwrap_err();
        assert_eq!(error.code, ErrorCode::ValidationError);
        assert_eq!(error.message, "Use frames: 1..10000 or frame_end, not both");
        let error = session
            .run("softbody.solve", json!({"solver": "bullet"}))
            .unwrap_err();
        assert_eq!(error.code, ErrorCode::ValidationError);
        assert_eq!(error.message, "Unknown bake solver 'BULLET'");
        assert_eq!(
            error.details.unwrap()["fix"]["accepted"],
            json!(["AUTO", "BLENDER", "GPU"])
        );
        let error = session
            .run("softbody.solve", json!({"solver": 3}))
            .unwrap_err();
        assert_eq!(error.code, ErrorCode::ValidationError);
        assert_eq!(error.message, "'solver' must be a string, got 3");
        let error = session
            .run("softbody.solve", json!({"solver": "BLENDER", "frames": 2}))
            .unwrap_err();
        assert_eq!(error.code, ErrorCode::InvalidState);
        assert_eq!(session.engine.exact_save(), bytes);
        assert!(check::cache_files(dir.path()).is_empty());
    }
}
