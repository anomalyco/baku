//! GPU cloth: `cloth.solve`, `cloth.presets` and `bake.physics` with kind CLOTH.
//!
//! Garments are mesh objects with a CLOTH modifier, solved in the order the request names
//! them: each solved garment is a collider of the next. The solver's targets are the garment's
//! evaluated geometry before the modifier, frame by frame; collision objects are sampled from
//! the evaluated scene. The result is a baked point cache on the modifier (see
//! [`point_cache`]), so the document keeps its modifier and its mesh.

pub(crate) mod colliders;
mod garment;
pub(crate) mod point_cache;
pub(crate) mod sim;

use super::{NativeContext, bake::PhysicsRequest, scene, state};
use ba_cloth_gpu::{Fabric, PRESETS, Point, Settings, Solver, Topology};
use ba_core::dom::NativeEngine;
use ba_core::engine_abi::{CommandError, ErrorCode};
use colliders::Colliders;
use glam::Vec3;
use serde_json::{Value, json};
use sim::{CLOTH, Layer, Mesh, Outcome, Selection, Subject, failed};

/// How the garments of a request are solved.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "UPPERCASE")]
enum Method {
    /// One solver per garment, each a collider of the next.
    #[default]
    Layers,
    /// The garment engine: one solve with contacts both ways.
    Garment,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Options {
    #[serde(default)]
    method: Method,
    preset: Option<String>,
    substeps: Option<u32>,
    iterations: Option<u32>,
    wind: Option<Point>,
    thickness: Option<f32>,
    self_distance: Option<f32>,
    budget_mb: Option<u32>,
    relax_pins: Option<bool>,
}

/// `ClothSimSettings.flags` bits of features only Blender's solver has, by property name.
const BLENDER_ONLY: [(&str, i64); 4] = [
    ("use_pressure", 1 << 5),
    ("use_sewing_springs", 1 << 14),
    ("use_internal_springs", 1 << 7),
    ("use_dynamic_mesh", 1 << 15),
];
/// `ClothCollSettings.flags`: collide with collision objects, collide with itself.
const COLLISION_ENABLED: i64 = 1 << 1;
const COLLISION_SELF: i64 = 1 << 2;

pub fn handle_presets(
    _ctx: &mut NativeContext<'_>,
    _params: &Value,
) -> Result<Value, CommandError> {
    Ok(serde_json::json!(ba_cloth_gpu::PRESETS))
}

/// `cloth.solve`: a GPU cloth bake whose options sit beside the range and the object filter.
pub fn handle_solve(ctx: &mut NativeContext<'_>, params: &Value) -> Result<Value, CommandError> {
    let (request, options) = sim::solve_request(
        ctx.engine,
        params,
        &["objects", "frames", "frame_start", "frame_end", "overwrite"],
    )?;
    sim::check_range(CLOTH, &request)?;
    parse_options(&options)?;
    if let Some(reason) = unsupported(ctx, &request.objects)? {
        return Err(failed(reason).with_hint("Use solver: BLENDER for native cloth."));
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
    for (name, handle) in scene::scene_objects(ctx.engine)? {
        let modifiers = scene::modifiers(ctx.engine, handle)?;
        let is_cloth = modifiers.iter().any(|m| m.kind == "CLOTH");
        if !is_cloth
            && super::cloth::colliders::active(ctx.engine, &name)?
            && let Err(err) = super::cloth::colliders::validate(ctx.engine, &name)
        {
            return Ok(Some(err.message));
        }
        if !objects.is_empty() && !objects.contains(&name) {
            continue;
        }
        let mut found = false;
        for (index, modifier) in modifiers.iter().enumerate() {
            if modifier.kind != "CLOTH" {
                continue;
            }
            if found || scene::object_type(ctx.engine, handle)? != "MESH" {
                return Ok(Some(format!("{name}: expected one mesh CLOTH modifier")));
            }
            for (position, m) in modifiers[..index]
                .iter()
                .filter(|m| m.show_render)
                .enumerate()
            {
                if !sim::input_supported(ctx.engine, m, position)? {
                    return Ok(Some(format!(
                        "{name}: {} before CLOTH requires Blender",
                        m.kind
                    )));
                }
            }
            found = true;
            let record = sim::value(ctx.engine, modifier.handle, "reading a cloth modifier")?;
            let Some(settings) = record.follow("sim_parms") else {
                return Ok(Some(format!(
                    "{name}: the CLOTH modifier has no cloth settings"
                )));
            };
            let flags = settings.int("flags");
            for (property, bit) in BLENDER_ONLY {
                if flags & bit != 0 {
                    return Ok(Some(format!("{name}: {property} requires Blender cloth")));
                }
            }
        }
    }
    Ok((!ba_fluid_gpu::gpu_context::gpu_available())
        .then(|| "No compatible compute adapter".to_string()))
}

/// Bake cloth for `request`; `options` is the request's `gpu_cloth` object or null.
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
    Ok(options)
}

pub(crate) fn bake_staged(
    ctx: &mut NativeContext<'_>,
    request: &PhysicsRequest,
    options: &Value,
    batch: &mut Vec<super::cloth::point_cache::Swap>,
) -> Result<Value, CommandError> {
    let options = parse_options(options)?;
    sim::check_range(CLOTH, request)?;
    if !ctx.host.gpu_enabled() {
        return Err(state(
            "GPU disabled for this daemon",
            "GPU cloth needs a session with the GPU enabled.",
        ));
    }
    let (start, end) = (request.frame_start as i32, request.frame_end as i32);
    if options.method == Method::Garment {
        return sim::bake(
            ctx,
            CLOTH,
            request,
            batch,
            |ctx, selection| garment::solve(ctx, selection, &options, start, end),
            garment::metrics,
        );
    }
    sim::bake(
        ctx,
        CLOTH,
        request,
        batch,
        |ctx, selection| solve(ctx, selection, &options, start, end),
        |layer| {
            let mut row = layer.metrics();
            let solver = &layer.solver.solver;
            row.insert("upload_ms".into(), json!(solver.upload_ms));
            row.insert("readback_ms".into(), json!(solver.readback_ms));
            row.insert("readbacks".into(), json!(solver.transfers));
            Value::Object(row)
        },
    )
}

/// A garment's solver. Until the request decides `relax_pins`, the solver starts with rigid
/// pins and lets them yield once the animation stretches a fully pinned edge past 105%.
struct Garment {
    solver: Solver,
    auto_fit: bool,
}

impl sim::Stepper for Garment {
    fn fit(&mut self, mesh: &Mesh, rest: &[Point], pins: &[f32], targets: &[Point]) {
        if self.auto_fit
            && mesh.sides.iter().any(|&[a, b]| {
                let (a, b) = (a as usize, b as usize);
                pins[a] == 1.
                    && pins[b] == 1.
                    && Vec3::from(targets[a]).distance_squared(targets[b].into())
                        > 1.05 * 1.05 * Vec3::from(rest[a]).distance_squared(rest[b].into())
            })
        {
            self.solver.relax_pins();
            self.auto_fit = false;
        }
    }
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

/// The fabric, solver settings and pin group of one garment: the request's preset and
/// overrides, otherwise the modifier's own values. `outer` is the colliders' outer thickness.
fn material(
    engine: &NativeEngine,
    subject: &Subject,
    outer: f32,
    options: &Options,
) -> sim::Result<(Fabric, Settings, String)> {
    let object = scene::object(engine, &subject.name)?;
    let modifier = sim::modifier(engine, &subject.name, subject.modifier())?;
    let record = sim::value(engine, modifier, "reading a cloth modifier")?;
    let missing = || {
        failed(format!(
            "{}: the CLOTH modifier has no cloth settings",
            subject.name
        ))
    };
    let settings = record.follow("sim_parms").ok_or_else(missing)?;
    let collision = record.follow("coll_parms").ok_or_else(missing)?;
    let mut fabric = PRESETS[0];
    if let Some(name) = &options.preset {
        fabric = *PRESETS
            .iter()
            .find(|fabric| fabric.name == name)
            .ok_or_else(|| failed(format!("Unknown cloth preset {name}")))?;
    } else {
        // The modifier's mass is per vertex. The caller converts it to an area density with
        // the rest area, which keeps the total mass.
        fabric.kg_m2 = settings.float("mass");
        fabric.stretch *= 15. / settings.float("tension").max(0.001);
        fabric.shear *= 5. / settings.float("shear").max(0.001);
        fabric.bend *= 0.5 / settings.float("bending").max(0.00001);
        fabric.friction = collision.float("friction") / 10.;
    }
    let mut s = Settings {
        gravity: scene::gravity(engine),
        fps: scene::fps(engine) as f32,
        damping: 0.5 * settings.float("Cvi"),
        pin_compliance: 0.0001 / settings.float("goalspring").max(0.001),
        self_distance: if collision.int("flags") & COLLISION_SELF != 0 {
            collision.float("selfepsilon")
        } else {
            0.
        },
        thickness: outer + collision.float("epsilon"),
        ..Default::default()
    };
    s.relax_pins = options.relax_pins.unwrap_or(false);
    if let Some(x) = options.thickness {
        s.thickness = x
    }
    if let Some(x) = options.self_distance {
        s.self_distance = x
    }
    if let Some(x) = options.wind {
        s.wind = x
    }
    if let Some(x) = options.iterations {
        s.iterations = x
    }
    if let Some(x) = options.substeps {
        s.substeps = x
    }
    if let Some(x) = options.budget_mb {
        s.budget_mb = x
    }
    let group = sim::vertex_group(engine, object, settings.int("vgroup_mass"))?;
    Ok((fabric, s, group))
}

/// Weights of the pin group, by default the one named `Pin`; none pins nothing.
fn pin_weights(
    engine: &NativeEngine,
    object: ba_core::dom::Handle,
    mut group: String,
    count: usize,
) -> sim::Result<Vec<f32>> {
    if group.is_empty() {
        let groups = engine
            .mesh_vertex_group_names(object)
            .map_err(|error| scene::shim("reading vertex group names", error))?;
        if !groups.iter().any(|name| name == "Pin") {
            return Ok(vec![0.; count]);
        }
        group = "Pin".into();
    }
    engine
        .vertex_group_weights(object, &group, count)
        .map_err(|error| scene::shim(&format!("reading vertex group '{group}'"), error))
}

/// Whether a garment collides with collision objects and earlier garments.
fn collides(engine: &NativeEngine, subject: &Subject) -> sim::Result<bool> {
    let modifier = sim::modifier(engine, &subject.name, subject.modifier())?;
    let record = sim::value(engine, modifier, "reading a cloth modifier")?;
    Ok(record
        .follow("coll_parms")
        .is_some_and(|collision| collision.int("flags") & COLLISION_ENABLED != 0))
}

/// Build one solver per garment at the first frame and step them to the last.
fn solve(
    ctx: &mut NativeContext<'_>,
    selection: &Selection,
    options: &Options,
    start: i32,
    end: i32,
) -> sim::Result<Outcome<Garment>> {
    sim::expose_inputs(ctx.engine, CLOTH, &selection.subjects)?;
    sim::seek(ctx.engine, start)?;
    let engine: &NativeEngine = ctx.engine;
    let contacts = selection
        .subjects
        .iter()
        .map(|subject| collides(engine, subject))
        .collect::<sim::Result<Vec<_>>>()?;
    let objects: &[String] = if contacts.contains(&true) {
        &selection.colliders
    } else {
        &[]
    };
    let mut positions = Vec::new();
    let mut faces = Vec::new();
    let mut bodies = Colliders::read(
        engine,
        objects,
        &mut positions,
        &mut faces,
        options.budget_mb,
        true,
    )?;
    let mut layers = Vec::with_capacity(selection.subjects.len());
    let mut replays = Vec::new();
    let mut bytes = bodies.bytes;
    for (position, (subject, &contact)) in selection.subjects.iter().zip(&contacts).enumerate() {
        selection.replay_before(engine, position, &mut positions, &mut faces, &mut replays)?;
        let mesh = Mesh::simulated(engine, &subject.name, CLOTH)?;
        let mut rest = Vec::with_capacity(mesh.n);
        let world = mesh.sample(engine, &mut rest)?;
        let (mut fabric, s, group) = material(engine, subject, bodies.margin, options)?;
        if options.preset.is_none() {
            let area = mesh
                .triangles
                .iter()
                .map(|face| {
                    let [a, b, c] = face.map(|index| Vec3::from(rest[index as usize]));
                    (b - a).cross(c - a).length() * 0.5
                })
                .sum::<f32>();
            fabric.kg_m2 *= mesh.n as f32 / area;
        }
        let object = scene::object(engine, &subject.name)?;
        let pins = pin_weights(engine, object, group, mesh.n)?;
        let topology =
            Topology::new(&rest, &mesh.triangles, &mesh.sides, &pins, fabric).map_err(failed)?;
        let mut settings = s;
        settings.budget_mb = settings
            .budget_mb
            .min(2048)
            .saturating_sub(bytes.div_ceil(1 << 20) as u32);
        let mut solver = if contact {
            Solver::new(topology, settings, &positions, &faces)
        } else {
            Solver::new(topology, settings, &[], &[])
        }
        .map_err(failed)?;
        if contact && !bodies.sources.is_empty() {
            solver.bind_evaluated(&bodies.sources).map_err(failed)?;
        }
        bytes += solver.bytes;
        mesh.append(&mut faces, positions.len(), world.determinant() < 0.);
        positions.extend_from_slice(&rest);
        let garment = Garment {
            solver,
            auto_fit: options.relax_pins.is_none(),
        };
        layers.push(Layer::new(
            CLOTH, subject, mesh, garment, contact, rest, pins,
        ));
    }
    let adapter = layers[0].solver.solver.adapter();
    let timings = sim::advance(ctx, CLOTH, &mut layers, &replays, &mut bodies, start, end)?;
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
    use super::super::{registry, testing};
    use super::sim::check;
    use super::*;
    use ba_blend::mesh::cache::parse_bphys;

    const SHEET: &str = "Sheet";

    fn session(dir: &std::path::Path) -> testing::Session {
        testing::Session::rooted(testing::saved_fixture("cloth", dir), dir)
    }

    /// Set bits of the sheet's `ClothSimSettings.flags`.
    fn set_cloth_flags(engine: &mut NativeEngine, bits: i64) {
        let modifier = sim::modifier(engine, SHEET, "Cloth").unwrap();
        let settings = engine.value(modifier).unwrap().follow("sim_parms").unwrap();
        let mut patches = engine.field_edits();
        patches
            .int(
                settings.field("flags").unwrap(),
                settings.int("flags") | bits,
            )
            .unwrap();
        engine.apply_fields(patches).unwrap();
    }

    #[test]
    fn presets_are_the_solver_tables() {
        let mut session = testing::Session::new(testing::factory());
        let presets = session.run("cloth.presets", json!({})).unwrap();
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
                "cotton_twill",
                "denim",
                "wool_coat",
                "silk",
                "leather",
                "jersey",
                "linen"
            ]
        );
        assert_eq!(presets[3]["kg_m2"], json!(0.07f32));
        assert!(presets.as_array().unwrap().iter().all(Value::is_object));
    }

    #[test]
    fn the_sheet_drapes_over_the_sphere_and_plays_back() {
        if !testing::gpu() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let mut session = session(dir.path());
        let before = check::played(&session.engine, SHEET);
        let params = json!({"objects": [SHEET], "frames": 30});
        let result = session.run("cloth.solve", params.clone()).unwrap();
        testing::assert_contract("cloth.solve", &params, &result);
        assert_eq!(result["count"], 1);
        assert_eq!(result["baked"][0]["kind"], "CLOTH");
        assert_eq!(result["baked"][0]["objects"], json!([SHEET]));
        assert_eq!(result["baked"][0]["frame_count"], 30);
        assert_eq!(
            (&result["frame_start"], &result["frame_end"]),
            (&json!(1), &json!(30))
        );
        assert_eq!(result["total_frames"], 30);
        assert_eq!(result["solver_used"], "GPU");
        assert_eq!(result["types"], json!(["cloth"]));
        let diagnostics = &result["gpu_cloth"];
        assert_eq!(diagnostics["playback"], "point_cache");
        assert_eq!(diagnostics["cache_dir"], "//blendcache_cloth");
        assert_eq!(diagnostics["colliders"][0]["object"], "Body");
        assert_eq!(diagnostics["layers"][0]["vertices"], 121);
        assert_eq!(diagnostics["layers"][0]["triangles"], 200);

        let frames = check::recorded_frames(&session.engine, CLOTH, SHEET);
        assert_eq!(frames.len(), 30);
        assert!(frames.iter().flatten().flatten().all(|x| x.is_finite()));
        assert_eq!(check::distance(&frames[0], &before), 0.);

        let sheet = scene::object(&session.engine, SHEET).unwrap();
        let pins = session
            .engine
            .vertex_group_weights(sheet, "Pin", 121)
            .unwrap();
        assert_eq!(pins.iter().filter(|&&weight| weight == 1.).count(), 11);
        let mean_free_z = |frame: &[Point]| {
            let free: Vec<f32> = frame
                .iter()
                .zip(&pins)
                .filter(|(_, weight)| **weight < 1.)
                .map(|(point, _)| point[2])
                .collect();
            free.iter().sum::<f32>() / free.len() as f32
        };
        // The sphere is the collider's vertices around its origin; the contact gap is its
        // outer thickness plus the cloth's collision distance.
        let sphere = check::played(&session.engine, "Body");
        let body = scene::object(&session.engine, "Body").unwrap();
        let world = scene::world_matrix(&session.engine, body).unwrap();
        let centre = Vec3::new(world[0][3] as f32, world[1][3] as f32, world[2][3] as f32);
        let radius = sphere
            .iter()
            .map(|point| Vec3::from(*point).distance(centre))
            .fold(0f32, f32::max);
        let gap = 0.02 + 0.015;
        let mut closest = f32::MAX;
        for frame in &frames {
            for (index, point) in frame.iter().enumerate() {
                if pins[index] == 1. {
                    assert!(Vec3::from(*point).distance(before[index].into()) < 1e-4);
                }
            }
            let nearest = frame
                .iter()
                .map(|point| Vec3::from(*point).distance(centre))
                .fold(f32::MAX, f32::min);
            assert!(
                nearest > radius - gap,
                "{nearest} inside a sphere of {radius}"
            );
            closest = closest.min(nearest);
        }
        assert!(
            closest < radius + 2. * gap,
            "the sheet never reached the sphere: {closest}"
        );
        assert!(mean_free_z(&frames[29]) < mean_free_z(&frames[0]) - 0.3);
        assert_eq!(diagnostics["layers"][0]["max_pin_displacement_m"], 0.0);

        // The document keeps its modifier, now with a baked external disk cache.
        assert_eq!(session.engine.frame(), 1);
        let stack = scene::modifiers(&session.engine, sheet).unwrap();
        assert_eq!(stack.len(), 1);
        assert!(stack[0].show_viewport && stack[0].show_render);
        let cache = point_cache::find(&session.engine, CLOTH, sheet, stack[0].handle)
            .unwrap()
            .unwrap();
        assert_eq!(cache.int("flag") & 0b10_0100_0011, 0b10_0100_0001);
        assert_eq!((cache.int("startframe"), cache.int("endframe")), (1, 30));
        assert_eq!((cache.int("step"), cache.int("totpoint")), (1, 121));
        assert_eq!((cache.int("simframe"), cache.int("last_exact")), (30, 30));
        assert_eq!(cache.int("index"), 0);
        assert_eq!(cache.string("name"), "5368656574_cloth");
        assert_eq!(cache.string("path"), "//blendcache_cloth");
        let record = &registry::records(&session.engine)[0];
        assert_eq!(
            (record.kind.as_str(), record.object.as_str()),
            ("CLOTH", SHEET)
        );
        assert_eq!((record.frame_start, record.frame_end), (1, 30));
        assert!(record.disabled.is_empty());
        assert_eq!(
            std::path::Path::new(&record.files[4]),
            std::path::Path::new("5368656574_cloth_000005_00.bphys")
        );
        let written = check::cache_files(dir.path());
        assert_eq!(written.len(), 30);
        for (name, bytes) in &written {
            assert_eq!(bytes.len(), 20 + 121 * 36, "{name}");
            assert!(parse_bphys(bytes, ba_blend::mesh::cache::PointCacheKind::Cloth).is_some());
        }

        // The engine plays the cache back, also past its end and after a save and reopen.
        for frame in [1, 2, 15, 30, 44] {
            session.engine.frame_set(frame).unwrap();
            let solved = &frames[(frame as usize).min(30) - 1];
            let played = check::played(&session.engine, SHEET);
            assert!(check::distance(&played, solved) < 1e-4, "frame {frame}");
        }
        let path = dir.path().join("cloth.blend");
        session.engine.save(&path).unwrap();
        let mut reopened = NativeEngine::open(&path).unwrap();
        for frame in [3, 16, 30] {
            reopened.frame_set(frame).unwrap();
            let played = check::played(&reopened, SHEET);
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
                .run(
                    "cloth.solve",
                    json!({"frames": 14, "preset": "silk", "wind": [0.5, 0.0, 0.0]}),
                )
                .unwrap();
            check::cache_files(dir.path())
        };
        let first = bake();
        assert_eq!(first.len(), 14);
        assert!(first == bake(), "a second bake wrote different cache bytes");
    }

    #[test]
    fn overwrite_false_keeps_a_baked_cache_and_a_rebake_replaces_it() {
        if !testing::gpu() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let mut session = session(dir.path());
        let request = |frame_end: i64, overwrite: bool| PhysicsRequest {
            objects: vec![SHEET.into()],
            frame_start: 1,
            frame_end,
            frame_step: 1,
            overwrite,
        };
        let options =
            json!({"preset": "denim", "relax_pins": false, "substeps": 10, "iterations": 2});
        let params = json!({
            "kind": "CLOTH", "solver": "GPU", "objects": [SHEET],
            "frame_start": 1, "frame_end": 8, "gpu_cloth": options,
        });
        let baked = check::with_session(&mut session, |ctx| {
            assert_eq!(unsupported(ctx, &[SHEET.into()]).unwrap(), None);
            bake(ctx, &request(8, true), &options)
        })
        .unwrap();
        testing::assert_contract("bake.physics", &params, &baked);
        assert_eq!(baked["count"], 1);
        let files = check::cache_files(dir.path());
        assert_eq!(files.len(), 8);

        let kept =
            check::with_session(&mut session, |ctx| bake(ctx, &request(12, false), &options))
                .unwrap();
        testing::assert_contract("bake.physics", &params, &kept);
        assert_eq!(kept["count"], 0);
        assert_eq!(kept["baked"], json!([]));
        assert_eq!(kept["total_frames"], 0);
        assert_eq!(
            kept["skipped"],
            json!([{"object": SHEET, "kind": "CLOTH", "reason": "already_baked"}])
        );
        assert!(kept.get("gpu_cloth").is_none());
        assert!(files == check::cache_files(dir.path()));
        let solved = session
            .run(
                "cloth.solve",
                json!({"objects": [SHEET], "frames": 3, "overwrite": false}),
            )
            .unwrap();
        assert_eq!(solved["skipped"][0]["reason"], "already_baked");

        // A shorter rebake drops the frames it no longer covers.
        let replaced = check::with_session(&mut session, |ctx| {
            bake(ctx, &request(5, true), &Value::Null)
        })
        .unwrap();
        assert_eq!(replaced["count"], 1);
        assert_eq!(check::cache_files(dir.path()).len(), 5);
        let records = registry::records(&session.engine);
        assert_eq!(records.len(), 1);
        assert_eq!((records[0].frame_end, records[0].files.len()), (5, 5));
        session.engine.frame_set(5).unwrap();
        let frames = check::recorded_frames(&session.engine, CLOTH, SHEET);
        assert!(check::distance(&check::played(&session.engine, SHEET), &frames[4]) < 1e-4);
    }

    #[test]
    fn a_hidden_collider_is_left_out() {
        if !testing::gpu() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let mut session = session(dir.path());
        let body = scene::object(&session.engine, "Body").unwrap();
        session
            .engine
            .set_bool(body, "hide_viewport", true)
            .unwrap();
        let result = session.run("cloth.solve", json!({"frames": 4})).unwrap();
        assert_eq!(result["gpu_cloth"]["colliders"], json!([]));
        assert_eq!(result["gpu_cloth"]["collider_eval"]["cpu_fallback"], 0);
        assert_eq!(result["requested_objects"], json!([]));
        assert_eq!(result["baked"][0]["object"], SHEET);
    }

    #[test]
    fn unsaved_documents_and_failed_bakes_leave_nothing_behind() {
        if !testing::gpu() {
            return;
        }
        let mut unsaved = testing::Session::new(testing::fixture("cloth"));
        let bytes = unsaved.engine.exact_save().to_vec();
        let error = unsaved
            .run("cloth.solve", json!({"frames": 2}))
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
                json!({"frames": 4, "thickness": 100.0}),
                "invalid XPBD settings",
            ),
            (json!({"frames": 4, "substeps": 3}), "invalid XPBD settings"),
            (
                json!({"frames": 4, "preset": "nope"}),
                "Unknown cloth preset nope",
            ),
            (
                json!({"objects": ["Body"]}),
                "Select distinct mesh objects with CLOTH modifiers",
            ),
            (
                json!({"objects": [SHEET, SHEET]}),
                "Select distinct mesh objects with CLOTH modifiers",
            ),
        ] {
            let error = session.run("cloth.solve", params.clone()).unwrap_err();
            assert_eq!(error.code, ErrorCode::InvalidState, "{params}");
            assert!(
                error.message.contains(message),
                "{params}: {}",
                error.message
            );
            assert_eq!(session.engine.exact_save(), bytes, "{params}");
            assert_eq!(session.engine.frame(), 1);
            assert!(check::cache_files(dir.path()).is_empty());
            assert!(!dir.path().join("blendcache_cloth").exists());
        }
    }

    #[test]
    fn unsupported_scenes_name_their_reason() {
        let dir = tempfile::tempdir().unwrap();
        let mut session = session(dir.path());
        let mut off = check::NoGpu(session.host.clone());
        let reason = check::with_host(&mut session, &mut off, |ctx| {
            let reason = unsupported(ctx, &[]).unwrap();
            let request = PhysicsRequest {
                objects: Vec::new(),
                frame_start: 1,
                frame_end: 2,
                frame_step: 1,
                overwrite: true,
            };
            assert_eq!(
                bake(ctx, &request, &Value::Null).unwrap_err().code,
                ErrorCode::InvalidState
            );
            reason
        });
        assert_eq!(reason.as_deref(), Some("GPU disabled for this daemon"));

        for (property, bit) in [
            ("use_pressure", 0x20),
            ("use_internal_springs", 0x80),
            ("use_sewing_springs", 0x4000),
            ("use_dynamic_mesh", 0x8000),
        ] {
            let mut session = self::session(dir.path());
            set_cloth_flags(&mut session.engine, bit);
            let reason = check::with_session(&mut session, |ctx| unsupported(ctx, &[])).unwrap();
            assert_eq!(
                reason,
                Some(format!("{SHEET}: {property} requires Blender cloth"))
            );
            let error = session
                .run("cloth.solve", json!({"frames": 2}))
                .unwrap_err();
            assert_eq!(error.code, ErrorCode::InvalidState);
            assert_eq!(error.message, reason.unwrap());
            assert_eq!(
                error.fix_hint.as_deref(),
                Some("Use solver: BLENDER for native cloth.")
            );
            // An object the request leaves out is not looked at.
            let other = check::with_session(&mut session, |ctx| unsupported(ctx, &["Body".into()]))
                .unwrap();
            assert!(other.is_none_or(|reason| reason == "No compatible compute adapter"));
        }

        let mut session = self::session(dir.path());
        let sheet = scene::object(&session.engine, SHEET).unwrap();
        session
            .engine
            .create_modifier(sheet, "CLOTH", "Second")
            .unwrap();
        let reason = check::with_session(&mut session, |ctx| unsupported(ctx, &[])).unwrap();
        assert_eq!(
            reason,
            Some(format!("{SHEET}: expected one mesh CLOTH modifier"))
        );
        let selected = sim::select(&session.engine, &[], CLOTH, false, 2).unwrap_err();
        assert_eq!(
            selected.message,
            format!("{SHEET}: multiple CLOTH modifiers are unsupported")
        );

        if testing::gpu() {
            let mut session = self::session(dir.path());
            let reason = check::with_session(&mut session, |ctx| unsupported(ctx, &[])).unwrap();
            assert_eq!(reason, None);
        }
    }

    #[test]
    fn requests_are_validated_before_anything_runs() {
        let dir = tempfile::tempdir().unwrap();
        let mut session = session(dir.path());
        let bytes = session.engine.exact_save().to_vec();
        let request = |frame_end: i64, frame_step: i64| PhysicsRequest {
            objects: Vec::new(),
            frame_start: 1,
            frame_end,
            frame_step,
            overwrite: true,
        };
        let direct = |session: &mut testing::Session, request: PhysicsRequest, options: Value| {
            check::with_session(session, |ctx| bake(ctx, &request, &options)).unwrap_err()
        };
        let error = direct(&mut session, request(4, 1), json!({"stiffness": 3}));
        assert_eq!(error.code, ErrorCode::ValidationError);
        assert!(
            error.message.contains("unknown field `stiffness`"),
            "{}",
            error.message
        );
        let error = direct(&mut session, request(4, 1), json!({"wind": [1.0, 2.0]}));
        assert_eq!(error.code, ErrorCode::ValidationError);
        let error = direct(&mut session, request(10001, 1), Value::Null);
        assert_eq!(error.code, ErrorCode::ValidationError);
        assert_eq!(
            error.message,
            "Invalid GPU cloth range (maximum 10,000 frames)"
        );
        let error = direct(&mut session, request(4, 2), Value::Null);
        assert_eq!(error.code, ErrorCode::InvalidState);
        assert_eq!(error.message, "GPU cloth requires frame_step: 1");

        for params in [
            json!({"frames": 4, "frame_end": 9}),
            json!({"frames": 0}),
            json!({"frames": 10001}),
            json!({"frames": 2.5}),
        ] {
            let error = session.run("cloth.solve", params.clone()).unwrap_err();
            assert_eq!(error.code, ErrorCode::ValidationError, "{params}");
            assert_eq!(error.message, "Use frames: 1..10000 or frame_end, not both");
        }
        for (params, message) in [
            (
                json!({"objects": "Sheet"}),
                "'objects' must be an array of object names",
            ),
            (
                json!({"objects": [""]}),
                "'objects' contains an empty object name",
            ),
            (
                json!({"frame_start": "one"}),
                "'frame_start' must be an integer, got \"one\"",
            ),
            (
                json!({"frame_start": 9, "frame_end": 3}),
                "frame_end (3) must be greater than or equal to frame_start (9)",
            ),
        ] {
            let error = session.run("cloth.solve", params.clone()).unwrap_err();
            assert_eq!(error.code, ErrorCode::ValidationError, "{params}");
            assert_eq!(error.message, message);
        }
        assert_eq!(session.engine.exact_save(), bytes);
        assert!(check::cache_files(dir.path()).is_empty());
    }
    #[test]
    fn a_failed_shorter_bake_restores_replaced_and_stale_frames() {
        if !testing::gpu() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let mut session = session(dir.path());
        sim::set_visibility(&mut session.engine, SHEET, "Cloth", true, false).unwrap();
        session.run("cloth.solve", json!({"frames": 5})).unwrap();
        let before = session.engine.exact_save().to_vec();
        let previous = check::cache_files(dir.path());
        let names = check::folder_entries(dir.path());
        let handle = scene::object(&session.engine, SHEET).unwrap();
        assert!(scene::modifiers(&session.engine, handle).unwrap()[0].show_render);
        let mut journal = check::Journal::new(&session.host);
        journal.refuse = Some("_000005_00.bphys");
        let error = check::run_with_host(
            &mut session,
            &mut journal,
            "cloth.solve",
            json!({"frames": 3, "wind": [0., 2., 1.]}),
        )
        .unwrap_err();
        assert!(error.message.contains("locked"), "{error:?}");
        let (before_writes, after_writes) = journal.names();
        assert_eq!(before_writes.len(), 4);
        assert_eq!(before_writes, after_writes);
        assert_eq!(names, check::folder_entries(dir.path()));
        assert!(previous == check::cache_files(dir.path()));
        assert!(session.engine.exact_save() == before);
        session.run("bake.clear", json!({"kind":"CLOTH"})).unwrap();
        let handle = scene::object(&session.engine, SHEET).unwrap();
        assert!(!scene::modifiers(&session.engine, handle).unwrap()[0].show_render);
    }

    #[test]
    fn solving_an_outer_sheet_keeps_the_inner_cache() {
        if !testing::gpu() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let mut session = check::saved_layers(dir.path());
        session
            .run("cloth.solve", json!({"objects":["Inner"], "frames":6}))
            .unwrap();
        let inner = check::recorded_frames(&session.engine, CLOTH, "Inner");
        let result = session
            .run(
                "cloth.solve",
                json!({"objects":["Inner","Outer"],"overwrite":false,"frames":6}),
            )
            .unwrap();
        assert_eq!(result["skipped"][0]["object"], "Inner");
        assert_eq!(result["baked"][0]["object"], "Outer");
        assert_eq!(
            check::recorded_frames(&session.engine, CLOTH, "Inner"),
            inner
        );
        let outer = check::recorded_frames(&session.engine, CLOTH, "Outer");
        assert_ne!(outer[0], outer[5]);
        session.engine.frame_set(6).unwrap();
        assert!(check::distance(&check::played(&session.engine, "Outer"), &outer[5]) < 1e-4);
    }
}
