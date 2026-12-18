//! GPU cloth bakes use evaluated pre-cloth geometry as moving targets. Only
//! original handles and owned sample arrays survive a dependency graph update.
use super::{
    asset::{
        Handles,
        rna::{Arg, R},
    },
    gpu, jobs,
};
use crate::CommandContext;
use ba_cloth_gpu::{Face, PRESETS, Point, Settings, Solver, Topology};
use ba_protocol::{CommandError, ErrorCode};
use blender_sys::BlenderEngine;
use glam::{Mat4, Vec3};
use serde_json::{Value, json};
use std::time::Instant;

mod colliders;
pub(super) mod softbody;

type Result<T> = std::result::Result<T, String>;
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Options {
    #[serde(skip)]
    preserve_bakes: bool,
    preset: Option<String>,
    substeps: Option<u32>,
    iterations: Option<u32>,
    wind: Option<Point>,
    thickness: Option<f32>,
    self_distance: Option<f32>,
    budget_mb: Option<u32>,
    relax_pins: Option<bool>,
}

// Called before any frame change, modifier mute or GPU admission. Do not
// retry native after a failed GPU publication: that can mix two bakes.
pub(super) fn unsupported(ctx: &CommandContext<'_>, names: &[String]) -> Result<Option<String>> {
    if matches!(ctx.config.gpu, ba_protocol::GpuMode::Off)
        || !gpu::state(ctx.engine.gpu_enabled(), true)["enabled"]
            .as_bool()
            .unwrap_or(false)
    {
        return Ok(Some("GPU disabled for this daemon".into()));
    }
    let _handles = Handles::acquire()?;
    for ob in R::context()?.ptr("scene")?.ptr("objects")?.items()? {
        let name = ob.string("name")?;
        if !names.is_empty() && !names.contains(&name) {
            continue;
        }
        let mut found = false;
        for m in ob.ptr("modifiers")?.items()? {
            if m.string("type")? != "CLOTH" {
                continue;
            }
            if found || ob.string("type")? != "MESH" {
                return Ok(Some(format!("{name}: expected one mesh CLOTH modifier")));
            }
            found = true;
            let settings = m.ptr("settings")?;
            for property in [
                "use_pressure",
                "use_sewing_springs",
                "use_internal_springs",
                "use_dynamic_mesh",
            ] {
                if settings.boolean(property)? {
                    return Ok(Some(format!("{name}: {property} requires Blender cloth")));
                }
            }
        }
    }
    Ok((!ba_fluid_gpu::gpu_context::gpu_available())
        .then(|| "No compatible compute adapter".to_string()))
}

pub(super) fn bake(
    ctx: &mut CommandContext<'_>,
    names: &[String],
    start: i64,
    end: i64,
    params: &Value,
) -> std::result::Result<Value, CommandError> {
    let mut options: Options =
        serde_json::from_value(params.get("gpu_cloth").cloned().unwrap_or(json!({})))
            .map_err(|e| CommandError::new(ErrorCode::ValidationError, e.to_string()))?;
    options.preserve_bakes = params.get("overwrite").and_then(Value::as_bool) == Some(false);
    if start < -1048574 || end > 1048574 || end - start >= 10000 {
        return Err(CommandError::new(
            ErrorCode::ValidationError,
            "Invalid GPU cloth range (maximum 10,000 frames)",
        ));
    }
    let _slot = gpu::solver_slot(ctx.config)?;
    let result = run(ctx.engine, names, start as i32, end as i32, &options).map_err(|e| {
        CommandError::new(
            if jobs::is_cancelled() {
                ErrorCode::JobCancelled
            } else {
                ErrorCode::InvalidState
            },
            e,
        )
    })?;
    ctx.state.dirty = true;
    Ok(result)
}

struct Restore {
    scene: R,
    frame: i32,
    subframe: f32,
    flags: Vec<(R, bool, bool, bool)>,
    created: Vec<R>,
    originals: Vec<(R, R, Option<bool>)>,
    hidden: Vec<R>,
    done: bool,
}
impl Restore {
    fn finish(&mut self, commit: bool) -> Result<()> {
        let mut errors = vec![];
        if !commit {
            for &object in &self.created {
                if let Err(e) = object.invoke("shape_key_clear") {
                    errors.push(e)
                }
            }
        }
        for &(ob, data, keep) in &self.originals {
            if !commit && let Err(e) = ob.set_ptr("data", Some(data)) {
                errors.push(e)
            }
            if let Some(keep) = keep
                && let Err(e) = data.set_bool("use_fake_user", commit || keep)
            {
                errors.push(e)
            }
        }
        for ob in &self.hidden {
            if let Err(e) = ob.set_bool("hide_viewport", false) {
                errors.push(e)
            }
        }
        for &(m, viewport, render, baked) in &self.flags {
            let enabled = !(commit && baked);
            if let Err(e) = m.set_bool("show_viewport", enabled && viewport) {
                errors.push(e)
            }
            if let Err(e) = m.set_bool("show_render", enabled && render) {
                errors.push(e)
            }
        }
        if let Err(e) = self.scene.frame_set(self.frame, self.subframe) {
            errors.push(e)
        }
        if errors.is_empty() {
            self.done = true;
            Ok(())
        } else {
            Err(errors.join("; "))
        }
    }
}
impl Drop for Restore {
    fn drop(&mut self) {
        if !self.done
            && let Err(e) = self.finish(false)
        {
            eprintln!("cloth restore: {e}")
        }
    }
}

struct Mesh {
    object: R,
    n: usize,
    triangles: Vec<Face>,
    sides: Vec<[u32; 2]>,
}
impl Mesh {
    fn read(object: R, graph: R) -> Result<Self> {
        let mesh = object.call("evaluated_get", &[graph])?.ptr("data")?;
        mesh.invoke("calc_loop_triangles")?;
        let triangles = mesh
            .ptr("loop_triangles")?
            .ints("vertices", 3)?
            .as_chunks::<3>()
            .0
            .iter()
            .map(|v| v.map(|i| i as u32))
            .collect();
        let sides = mesh
            .ptr("edges")?
            .ints("vertices", 2)?
            .as_chunks::<2>()
            .0
            .iter()
            .map(|v| v.map(|i| i as u32))
            .collect();
        Ok(Self {
            object,
            n: mesh.ptr("vertices")?.len()?,
            triangles,
            sides,
        })
    }
    fn sample(&self, graph: R, points: &mut Vec<Point>) -> Result<Mat4> {
        let eval = self.object.call("evaluated_get", &[graph])?;
        let world = eval.matrix("matrix_world")?;
        let vertices = eval.ptr("data")?.ptr("vertices")?;
        if vertices.len()? != self.n || !world.inverse().is_finite() {
            return Err("Changing topology or singular transform".into());
        }
        points.extend(
            vertices
                .floats("co", 3)?
                .as_chunks::<3>()
                .0
                .iter()
                .map(|p| world.transform_point3(Vec3::from(*p)).to_array()),
        );
        Ok(world.inverse())
    }
    fn append(&self, faces: &mut Vec<Face>, offset: usize, mirrored: bool) {
        faces.extend(self.triangles.iter().map(|&mut_face| {
            let mut face = mut_face;
            if mirrored {
                face.swap(1, 2);
            }
            face.map(|i| i + offset as u32)
        }));
    }
    fn publish(
        &mut self,
        samples: &mut [Vec<Point>],
        start: i32,
        guard: &mut Restore,
        label: &str,
    ) -> Result<()> {
        let ob = self.object;
        let source = ob.ptr("data")?;
        // Playback keys belong to the shot. An override object can still
        // point directly at the library's single-user, read-only mesh.
        let shared = source.opt("library")?.is_some() || source.opt("override_library")?.is_some();
        if shared || source.opt("shape_keys")?.is_some() || source.int("users")? > 1 {
            let copy = source.call("copy", &[])?;
            // ID.copy of an override retains its reference. Give only the
            // playback mesh local ownership; the original rig drives the shot.
            let copy = if copy.opt("override_library")?.is_some() {
                copy.call("make_local", &[])?
            } else {
                copy
            };
            guard.originals.push((
                ob,
                source,
                if !shared {
                    Some(source.boolean("use_fake_user")?)
                } else {
                    None
                },
            ));
            ob.set_ptr("data", Some(copy))?;
            if copy.opt("shape_keys")?.is_some() {
                ob.invoke("shape_key_clear")?;
            }
        }
        ob.make("shape_key_add", &[Arg::Str("Basis"), Arg::Bool(false)])?;
        guard.created.push(ob);
        let data = ob.ptr("data")?;
        let keys = data.ptr("shape_keys")?;
        keys.set_bool("use_relative", false)?;
        for (i, frame) in samples.iter_mut().enumerate() {
            if jobs::is_cancelled() {
                return Err(format!("{label} bake cancelled"));
            }
            let f = start + i as i32;
            let key = ob.make(
                "shape_key_add",
                &[Arg::Str(&format!("Baku {label} {f}")), Arg::Bool(false)],
            )?;
            key.set_str("interpolation", "KEY_LINEAR")?;
            key.ptr("data")?.put("co", frame.as_flattened_mut())?;
            keys.write("eval_time", Arg::Num(key.num("frame")? as f64))?;
            blender_sys::rna::keyframe_insert(keys.0, "eval_time", -1, Some(f as f64))
                .map_err(|e| e.message)?;
        }
        data.invoke("update")
    }
}
struct Layer {
    modifier: R,
    contact: bool,
    mesh: Mesh,
    name: String,
    solver: Solver,
    samples: Vec<Vec<Point>>,
    rest: Vec<Point>,
    pins: Vec<f32>,
    max_pin_delta: f32,
    auto_fit: bool,
    previous_sample: Vec<Point>,
    stretch: f32,
    ms: f64,
}
impl Layer {
    fn store(&mut self, local: Mat4, p: Vec<Point>, targets: &[Point]) {
        for (i, &pin) in self.pins.iter().enumerate() {
            if pin == 1. {
                self.max_pin_delta = self
                    .max_pin_delta
                    .max(Vec3::from(p[i]).distance(targets[i].into()));
            }
        }
        for &[a, b] in &self.mesh.sides {
            let length = |v: &[Point]| Vec3::from(v[a as usize]).distance(v[b as usize].into());
            self.stretch = self.stretch.max(length(&p) / length(&self.rest) - 1.);
        }
        self.samples.push(
            p.iter()
                .map(|p| local.transform_point3((*p).into()).to_array())
                .collect(),
        );
        self.previous_sample = p;
    }
}

fn material(
    scene: R,
    modifier: R,
    outer: f32,
    options: &Options,
) -> Result<(ba_cloth_gpu::Fabric, Settings, String)> {
    let settings = modifier.ptr("settings")?;
    let collision = modifier.ptr("collision_settings")?;
    let mut fabric = PRESETS[0];
    if let Some(name) = &options.preset {
        fabric = *PRESETS
            .iter()
            .find(|f| f.name == name)
            .ok_or_else(|| format!("Unknown cloth preset {name}"))?;
    } else {
        // Blender mass is per vertex. Preserve total mass after triangulation
        // by applying the rest area conversion when constructing the layer.
        fabric.kg_m2 = settings.num("mass")?;
        fabric.stretch *= 15. / settings.num("tension_stiffness")?.max(0.001);
        fabric.shear *= 5. / settings.num("shear_stiffness")?.max(0.001);
        fabric.bend *= 0.5 / settings.num("bending_stiffness")?.max(0.00001);
        fabric.friction = collision.num("friction")? / 10.;
    }
    let render = scene.ptr("render")?;
    let mut s = Settings {
        gravity: if scene.boolean("use_gravity")? {
            scene
                .array("gravity")?
                .try_into()
                .map_err(|_| "Invalid gravity")?
        } else {
            [0.; 3]
        },
        fps: render.int("fps")? as f32 / render.num("fps_base")?,
        damping: 0.5 * settings.num("air_damping")?,
        pin_compliance: 0.0001 / settings.num("pin_stiffness")?.max(0.001),
        self_distance: if collision.boolean("use_self_collision")? {
            collision.num("self_distance_min")?
        } else {
            0.
        },
        thickness: outer + collision.num("distance_min")?,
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
    Ok((fabric, s, settings.string("vertex_group_mass")?))
}

fn run(
    engine: &BlenderEngine,
    names: &[String],
    start: i32,
    end: i32,
    options: &Options,
) -> Result<Value> {
    let begin = Instant::now();
    let _handles = Handles::acquire()?;
    let context = R::context()?;
    let scene = context.ptr("scene")?;
    let frames = (end - start + 1) as usize;
    let mut guard = Restore {
        scene,
        frame: scene.int("frame_current")?,
        subframe: scene.num("frame_subframe")?,
        flags: vec![],
        created: vec![],
        originals: vec![],
        hidden: vec![],
        done: false,
    };
    let mut garments = vec![];
    let mut colliders = vec![];
    let mut total = 0usize;
    let mut presentation = vec![];
    for ob in scene.ptr("objects")?.items()? {
        if ob.string("type")? == "CURVES" {
            presentation.push(ob);
        }
        if ob.string("type")? != "MESH" {
            continue;
        }
        let name = ob.string("name")?;
        let mods = ob.ptr("modifiers")?.items()?;
        let mut cloth = None;
        let mut body = false;
        for (i, m) in mods.iter().enumerate() {
            match m.string("type")?.as_str() {
                "CLOTH" if names.is_empty() || names.contains(&name) => {
                    if cloth.replace(i).is_some() {
                        return Err(format!("{name}: multiple CLOTH modifiers are unsupported"));
                    }
                }
                "COLLISION"
                    if m.boolean("show_viewport")? || ob.opt("animation_data")?.is_some() =>
                {
                    body = true
                }
                _ => {}
            }
        }
        if let Some(index) = cloth {
            if ob.opt("library")?.is_some() || mods[index].boolean("is_override_data")? {
                return Err(format!(
                    "{name}: add a shot CLOTH modifier on an editable object override"
                ));
            }
            if options.preserve_bakes && mods[index].ptr("point_cache")?.boolean("is_baked")? {
                return Err(format!(
                    "{name}: overwrite=false protects the native point cache; select an unbaked input"
                ));
            }
            let data = ob.ptr("data")?;
            total += data.ptr("vertices")?.len()?;
            if total.saturating_mul(frames) > 40_000_000 {
                return Err("Cloth playback exceeds 40M vertex samples".into());
            }
            for (i, &m) in mods.iter().enumerate() {
                guard.flags.push((
                    m,
                    m.boolean("show_viewport")?,
                    m.boolean("show_render")?,
                    i <= index,
                ));
                if i >= index {
                    m.set_bool("show_viewport", false)?;
                }
            }
            garments.push((name, ob, mods[index]));
        } else if body {
            colliders.push(ob);
        } else {
            presentation.push(ob);
        }
    }
    if garments.is_empty()
        || (!names.is_empty() && names.len() != garments.len())
        || names.iter().any(|n| !garments.iter().any(|g| &g.0 == n))
    {
        return Err("Select distinct mesh objects with CLOTH modifiers".into());
    }
    // Hidden dependents (e.g. a subdivision and surface-deform finishing
    // stack) need not run during input sampling. Blender still evaluates
    // hidden objects required by a visible dependency.
    if !garments
        .iter()
        .map(|(_, _, m)| m.ptr("collision_settings")?.boolean("use_collision"))
        .collect::<Result<Vec<_>>>()?
        .contains(&true)
    {
        colliders.clear();
    }
    garments.sort_by_key(|g| names.iter().position(|n| n == &g.0));
    scene.frame_set(start, 0.)?;
    let graph = context.call("evaluated_depsgraph_get", &[])?;
    let mut positions = vec![];
    let mut faces = vec![];
    let mut bodies = colliders::Colliders::read(
        colliders,
        graph,
        end,
        &mut positions,
        &mut faces,
        options.budget_mb,
        true,
    )?;
    let live = bodies.live_targets(garments.iter().map(|g| g.1))?;
    for ob in presentation {
        if ob.opt("library")?.is_none()
            && ob.opt("override_library")?.is_none()
            && !live.needs(ob)?
            && !ob.boolean("hide_viewport")?
        {
            ob.set_bool("hide_viewport", true)?;
            guard.hidden.push(ob);
        }
    }
    let preflight = bodies.needs_admission();
    if preflight {
        bodies.mute(&mut guard, &live)?;
        bodies.prepare(end, options.budget_mb)?;
    }
    let graph = context.call("evaluated_depsgraph_get", &[])?;
    let mut layers = vec![];
    let mut bytes = bodies.bytes;
    for (name, ob, modifier) in garments {
        let mesh = Mesh::read(ob, graph)?;
        let mut rest = vec![];
        let local = mesh.sample(graph, &mut rest)?;
        if mesh.n != ob.ptr("data")?.ptr("vertices")?.len()? {
            return Err(format!(
                "{name}: modifiers before CLOTH change vertex count"
            ));
        }
        let (mut fabric, s, mut group) = material(scene, modifier, bodies.margin, options)?;
        if options.preset.is_none() {
            let area = mesh
                .triangles
                .iter()
                .map(|f| {
                    let [a, b, c] = f.map(|i| Vec3::from(rest[i as usize]));
                    (b - a).cross(c - a).length() * 0.5
                })
                .sum::<f32>();
            fabric.kg_m2 *= mesh.n as f32 / area;
        }
        if group.is_empty() && ob.ptr("vertex_groups")?.named("Pin")?.is_some() {
            group = "Pin".into()
        }
        let pins = if group.is_empty() {
            vec![0.; mesh.n]
        } else {
            engine
                .vertex_group_weights(&name, &group, mesh.n)
                .map_err(|e| e.message)?
        };
        let topology = Topology::new(&rest, &mesh.triangles, &mesh.sides, &pins, fabric)?;
        let contact = modifier
            .ptr("collision_settings")?
            .boolean("use_collision")?;
        let mut settings = s;
        settings.budget_mb = settings
            .budget_mb
            .min(2048)
            .saturating_sub(bytes.div_ceil(1 << 20) as u32);
        let mut solver = if contact {
            Solver::new(topology, settings, &positions, &faces)?
        } else {
            Solver::new(topology, settings, &[], &[])?
        };
        if contact && !bodies.sources.is_empty() {
            solver.bind_evaluated(&bodies.sources)?;
        }
        bytes += solver.bytes;
        mesh.append(&mut faces, positions.len(), local.determinant() < 0.);
        positions.extend_from_slice(&rest);
        let mut layer = Layer {
            modifier,
            contact,
            mesh,
            name,
            solver,
            rest: rest.clone(),
            pins,
            max_pin_delta: 0.,
            auto_fit: options.relax_pins.is_none(),
            previous_sample: rest.clone(),
            samples: vec![],
            stretch: 0.,
            ms: 0.,
        };
        layer.store(local, rest.clone(), &rest);
        layers.push(layer);
    }
    if !preflight {
        bodies.mute(&mut guard, &live)?;
    }
    let mut evaluate_ms = 0.;
    let mut inputs_ms = 0.;
    let mut output_ms = 0.;
    let mut locals = vec![];
    let last = layers.len() - 1;
    for frame in start + 1..=end {
        if jobs::is_cancelled() {
            return Err("Cloth bake cancelled".into());
        }
        let before = Instant::now();
        scene.frame_set(frame, 0.)?;
        let graph = context.call("evaluated_depsgraph_get", &[])?;
        evaluate_ms += before.elapsed().as_secs_f64() * 1000.;
        let mut input_start = Instant::now();
        positions.clear();
        let graph = bodies.sample(graph)?;
        for (index, layer) in layers.iter_mut().enumerate() {
            let mut targets = vec![];
            let local = layer.mesh.sample(graph, &mut targets)?;
            inputs_ms += input_start.elapsed().as_secs_f64() * 1000.;
            if layer.auto_fit
                && layer.mesh.sides.iter().any(|&[a, b]| {
                    let (a, b) = (a as usize, b as usize);
                    layer.pins[a] == 1.
                        && layer.pins[b] == 1.
                        && Vec3::from(targets[a]).distance_squared(targets[b].into())
                            > 1.05
                                * 1.05
                                * Vec3::from(layer.rest[a]).distance_squared(layer.rest[b].into())
                })
            {
                layer.solver.relax_pins();
                layer.auto_fit = false;
            }
            let now = Instant::now();
            if layer.contact {
                layer.solver.enqueue(&targets, &positions)?;
            } else {
                layer.solver.enqueue(&targets, &[])?;
            }
            // An inner layer must feed the next collider immediately.
            // Only the outermost layer is independent of host feedback.
            if index < last {
                let p = layer.solver.drain()?.remove(0);
                layer.store(local, p, &targets);
                positions.extend_from_slice(&layer.previous_sample);
            } else {
                locals.push((local, targets));
                if locals.len() == layer.solver.capacity() || frame == end {
                    for ((matrix, goals), p) in locals.drain(..).zip(layer.solver.drain()?) {
                        layer.store(matrix, p, &goals);
                    }
                }
            }
            layer.ms += now.elapsed().as_secs_f64() * 1000.;
            input_start = Instant::now();
        }
    }
    let mut baked = vec![];
    let mut metrics = vec![];
    for layer in &mut layers {
        let write = Instant::now();
        layer
            .mesh
            .publish(&mut layer.samples, start, &mut guard, "Cloth")?;
        output_ms += write.elapsed().as_secs_f64() * 1000.;
        baked.push(json!({
            "object":layer.name, "objects":[layer.name], "kind":"CLOTH",
            "frame_start":start, "frame_end":end, "frame_count":frames,
            "elapsed_ms":layer.ms
        }));
        metrics.push(json!({
            "object":layer.name, "vertices":layer.mesh.n, "triangles":layer.mesh.triangles.len(),
            "damped_samples":0,"max_pin_displacement_m":layer.max_pin_delta,"max_extension_percent":100.*layer.stretch, "solver_ms":layer.ms,
            "upload_ms":layer.solver.upload_ms,"readback_ms":layer.solver.readback_ms,"readbacks":layer.solver.transfers
        }));
    }
    guard.finish(true)?;
    // Even a muted CLOTH modifier owns an unbaked point cache, which
    // prevents the render worker from accepting the otherwise portable file.
    // Remove it only after every key and stack edit has succeeded.
    for layer in &layers {
        layer
            .mesh
            .object
            .ptr("modifiers")?
            .exec("remove", &[Arg::Ptr(layer.modifier)])?;
    }
    Ok(json!({
        "baked":baked, "skipped":[], "errors":[], "count":layers.len(),
        "frame_start":start, "frame_end":end, "frame_step":1, "total_frames":frames*layers.len(),
        "types":["cloth"], "requested_objects":names, "solver":"GPU", "solver_used":"GPU",
        "elapsed_ms":begin.elapsed().as_secs_f64()*1000.,
        "gpu_cloth":{
            "colliders":bodies.receipt,"collider_eval":bodies.statistics(),"evaluate_ms":evaluate_ms, "bulk_read_ms":inputs_ms, "writeback_ms":output_ms,
            "layers":metrics, "adapter":layers[0].solver.adapter(),
            "allocated_bytes":bytes, "playback":"shape_keys"
        }
    }))
}
