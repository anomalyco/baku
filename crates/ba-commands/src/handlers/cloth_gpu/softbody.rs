//! GPU soft-body bakes use tetrahedral cages fitted to evaluated rest
//! geometry and sample animated deformations as moving targets.
use super::{Mesh, Restore, Result};
use crate::{
    CommandContext,
    handlers::{
        asset::{
            Handles,
            rna::{Arg, R},
        },
        gpu, jobs,
    },
};
use ba_cloth_gpu::{
    Point, Settings,
    softbody::{Cage, Material, PRESETS, SoftSolver},
};
use ba_protocol::{CommandError, ErrorCode};
use blender_sys::BlenderEngine;
use glam::{Mat4, Vec3};
use serde_json::{Value, json};
use std::time::Instant;

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Options {
    #[serde(skip)]
    preserve_bakes: bool,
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

// Called before any frame change, modifier mute or GPU admission. Do not
// retry native after a failed GPU publication: that can mix two bakes.
pub(in crate::handlers) fn unsupported(
    ctx: &CommandContext<'_>,
    names: &[String],
) -> Result<Option<String>> {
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
        let modifiers = ob.ptr("modifiers")?.items()?;
        for (index, m) in modifiers.iter().enumerate() {
            if m.string("type")? != "SOFT_BODY" {
                continue;
            }
            if found || ob.string("type")? != "MESH" {
                return Ok(Some(format!(
                    "{name}: expected one mesh SOFT_BODY modifier"
                )));
            }
            // The baked keys address the original vertices. Only admit
            // deformation-only upstream stacks before mutating the scene.
            for upstream in &modifiers[..index] {
                let kind = upstream.string("type")?;
                if upstream.boolean("show_viewport")?
                    && !matches!(
                        kind.as_str(),
                        "ARMATURE"
                            | "LATTICE"
                            | "MESH_DEFORM"
                            | "SURFACE_DEFORM"
                            | "SIMPLE_DEFORM"
                            | "CORRECTIVE_SMOOTH"
                            | "SMOOTH"
                            | "HOOK"
                            | "SHRINKWRAP"
                            | "DISPLACE"
                            | "CAST"
                            | "WARP"
                            | "WAVE"
                            | "WEIGHTED_NORMAL"
                    )
                {
                    return Ok(Some(format!(
                        "{name}: {kind} before SOFT_BODY requires Blender"
                    )));
                }
            }
            let data = ob.ptr("data")?;
            let count = data.ptr("vertices")?.len()?;
            if !(4..=1_000_000).contains(&count) || data.ptr("polygons")?.len()? == 0 {
                return Ok(Some(format!(
                    "{name}: GPU soft body requires a surface mesh"
                )));
            }
            let mut used = vec![false; count];
            for i in data.ptr("loops")?.ints("vertex_index", 1)? {
                if let Some(val) = used.get_mut(i as usize) {
                    *val = true;
                }
            }
            if used.contains(&false) {
                return Ok(Some(format!("{name}: loose vertices require Blender")));
            }
            found = true;
            let settings = m.ptr("settings")?;
            for property in ["use_self_collision", "use_stiff_quads"] {
                if settings.boolean(property)? {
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

pub(in crate::handlers) fn bake(
    ctx: &mut CommandContext<'_>,
    names: &[String],
    start: i64,
    end: i64,
    params: &Value,
) -> std::result::Result<Value, CommandError> {
    let mut options: Options =
        serde_json::from_value(params.get("gpu_softbody").cloned().unwrap_or(json!({})))
            .map_err(|e| CommandError::new(ErrorCode::ValidationError, e.to_string()))?;
    options.preserve_bakes = params.get("overwrite").and_then(Value::as_bool) == Some(false);
    if start < -1048574 || end > 1048574 || end - start >= 10000 {
        return Err(CommandError::new(
            ErrorCode::ValidationError,
            "Invalid GPU soft body range (maximum 10,000 frames)",
        ));
    }
    validate(&options)?;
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

fn validate(options: &Options) -> std::result::Result<(), CommandError> {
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

struct Layer {
    modifier: R,
    mesh: Mesh,
    name: String,
    solver: SoftSolver,
    rest: Vec<Point>,
    pins: Vec<f32>,
    max_pin_delta: f32,
    previous_sample: Vec<Point>,
    samples: Vec<Vec<Point>>,
    stretch: f32,
    ms: f64,
    cage_nodes: usize,
    cage_tets: usize,
    cage_volume: f32,
    material: Material,
}
impl Layer {
    fn store(&mut self, local: Mat4, p: Vec<Point>, targets: &[Point]) {
        for (i, &pin) in self.pins.iter().enumerate() {
            if pin >= 1. {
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

fn pins(engine: &BlenderEngine, modifier: R, name: &str, count: usize) -> Result<Vec<f32>> {
    let settings = modifier.ptr("settings")?;
    if !settings.boolean("use_goal")? {
        return Ok(vec![0.; count]);
    }
    let group = settings.string("vertex_group_goal")?;
    if group.is_empty() {
        let goal = settings.num("goal_default")?.clamp(0., 1.);
        return Ok(vec![goal; count]);
    }
    let mut weights = engine
        .vertex_group_weights(name, &group, count)
        .map_err(|e| e.message)?;
    let lo = settings.num("goal_min")?;
    let hi = settings.num("goal_max")?;
    for weight in &mut weights {
        *weight = (lo + (hi - lo) * weight.clamp(0., 1.))
            .clamp(0., 1.)
            .powi(4);
    }
    Ok(weights)
}

fn material_and_settings(
    scene: R,
    modifier: R,
    options: &Options,
    outer: f32,
) -> Result<(Material, Settings)> {
    let blender = modifier.ptr("settings")?;
    let mut material = if let Some(name) = &options.preset {
        *PRESETS
            .iter()
            .find(|m| m.name == name)
            .ok_or_else(|| format!("Unknown softbody preset {name}"))?
    } else {
        let mut m = PRESETS[0];
        let mass = blender.num("mass")?;
        let stiffness =
            (blender.num("pull")? + blender.num("push")? + blender.num("bend")?).max(0.001);
        m.name = "blender";
        // Blender's point mass is a relative weight here. Using the
        // render vertex count would change the material on subdivision.
        m.density *= mass.clamp(0.001, 1000.);
        m.youngs_modulus *= stiffness;
        // Blender friction is drag through the medium, not Coulomb
        // friction at a contact. Keep the material's surface coefficient.
        m.damping = blender.num("damping")? + blender.num("friction")?;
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
        None => blender.num("goal_spring")?,
    })
    .clamp(0., 1.);
    let render = scene.ptr("render")?;
    let mut settings = Settings {
        gravity: if scene.boolean("use_gravity")? {
            scene
                .array("gravity")?
                .try_into()
                .map_err(|_| "Invalid gravity")?
        } else {
            [0.; 3]
        },
        fps: render.int("fps")? as f32 / render.num("fps_base")?,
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
    let mut solids = vec![];
    let mut collider_objects = vec![];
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
        let mut soft = None;
        let mut body = false;
        for (i, m) in mods.iter().enumerate() {
            match m.string("type")?.as_str() {
                "SOFT_BODY" if names.is_empty() || names.contains(&name) => {
                    if soft.replace(i).is_some() {
                        return Err(format!(
                            "{name}: multiple SOFT_BODY modifiers are unsupported"
                        ));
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
        if let Some(index) = soft {
            if ob.opt("library")?.is_some() || mods[index].boolean("is_override_data")? {
                return Err(format!(
                    "{name}: add a shot SOFT_BODY modifier on an editable object override"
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
                return Err("Soft body playback exceeds 40M vertex samples".into());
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
            solids.push((name, ob, mods[index]));
        } else if body {
            collider_objects.push(ob);
        } else {
            presentation.push(ob);
        }
    }
    if solids.is_empty()
        || (!names.is_empty() && names.len() != solids.len())
        || names.iter().any(|n| !solids.iter().any(|g| &g.0 == n))
    {
        return Err("Select distinct mesh objects with SOFT_BODY modifiers".into());
    }
    // Hidden dependents (e.g. a subdivision and surface-deform finishing
    // stack) need not run during input sampling. Blender still evaluates
    // hidden objects required by a visible dependency.
    solids.sort_by_key(|g| names.iter().position(|n| n == &g.0));
    scene.frame_set(start, 0.)?;
    let graph = context.call("evaluated_depsgraph_get", &[])?;
    let mut positions = vec![];
    let mut faces = vec![];
    let mut colliders = super::colliders::Colliders::read(
        collider_objects,
        graph,
        end,
        &mut positions,
        &mut faces,
        options.budget_mb,
        false,
    )?;
    let live = colliders.live_targets(solids.iter().map(|g| g.1))?;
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
    let preflight = colliders.needs_admission();
    if preflight {
        colliders.mute(&mut guard, &live)?;
        colliders.prepare(end, options.budget_mb)?;
    }
    let graph = context.call("evaluated_depsgraph_get", &[])?;
    let resolution = options.resolution.unwrap_or(6);
    let mut layers = vec![];
    let mut bytes = colliders.bytes;
    for (name, ob, modifier) in solids {
        let mesh = Mesh::read(ob, graph)?;
        let mut rest = vec![];
        let local = mesh.sample(graph, &mut rest)?;
        if mesh.n != ob.ptr("data")?.ptr("vertices")?.len()? {
            return Err(format!(
                "{name}: modifiers before SOFT_BODY change vertex count"
            ));
        }
        let cage = Cage::generate(&rest, &mesh.triangles, resolution)?;
        let cage_volume = cage.volume();
        let cage_nodes = cage.nodes.len();
        let cage_tets = cage.tets.len();
        let (material, mut settings) =
            material_and_settings(scene, modifier, options, colliders.margin)?;
        let pins = pins(engine, modifier, &name, rest.len())?;
        settings.budget_mb = settings
            .budget_mb
            .min(2048)
            .saturating_sub(bytes.div_ceil(1 << 20) as u32);
        let mut solver =
            SoftSolver::new(cage, &rest, &pins, material, settings, &positions, &faces)?;
        if !colliders.sources.is_empty() {
            solver.bind_evaluated(&colliders.sources)?;
        }
        bytes += solver.bytes;
        mesh.append(&mut faces, positions.len(), local.determinant() < 0.);
        positions.extend_from_slice(&rest);
        let mut layer = Layer {
            modifier,
            mesh,
            name,
            solver,
            rest: rest.clone(),
            pins,
            max_pin_delta: 0.,
            previous_sample: rest.clone(),
            samples: vec![],
            stretch: 0.,
            ms: 0.,
            cage_nodes,
            cage_tets,
            cage_volume,
            material,
        };
        layer.store(local, rest.clone(), &rest);
        layers.push(layer);
    }
    if !preflight {
        colliders.mute(&mut guard, &live)?;
    }
    let mut evaluate_ms = 0.;
    let mut inputs_ms = 0.;
    let mut output_ms = 0.;
    let mut locals = vec![];
    let last = layers.len() - 1;
    for frame in start + 1..=end {
        if jobs::is_cancelled() {
            return Err("Soft body bake cancelled".into());
        }
        let before = Instant::now();
        scene.frame_set(frame, 0.)?;
        let graph = context.call("evaluated_depsgraph_get", &[])?;
        evaluate_ms += before.elapsed().as_secs_f64() * 1000.;
        let mut input_start = Instant::now();
        positions.clear();
        let graph = colliders.sample(graph)?;
        for (index, layer) in layers.iter_mut().enumerate() {
            let mut targets = vec![];
            let local = layer.mesh.sample(graph, &mut targets)?;
            inputs_ms += input_start.elapsed().as_secs_f64() * 1000.;
            let now = Instant::now();
            layer.solver.enqueue(&targets, &positions)?;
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
            .publish(&mut layer.samples, start, &mut guard, "Soft Body")?;
        output_ms += write.elapsed().as_secs_f64() * 1000.;
        baked.push(json!({
            "object":layer.name, "objects":[layer.name], "kind":"SOFT_BODY",
            "frame_start":start, "frame_end":end, "frame_count":frames,
            "elapsed_ms":layer.ms
        }));
        metrics.push(json!({
            "object":layer.name, "vertices":layer.mesh.n, "triangles":layer.mesh.triangles.len(),
            "cage_nodes":layer.cage_nodes, "cage_tets":layer.cage_tets,
            "cage_volume_m3":layer.cage_volume, "material":layer.material.name,
            "damped_samples":0, "max_pin_displacement_m":layer.max_pin_delta,
            "max_extension_percent":100.*layer.stretch, "solver_ms":layer.ms
        }));
    }
    guard.finish(true)?;
    // Remove the soft-body modifier only after every key and stack edit has
    // succeeded, so a failed bake leaves the scene untouched.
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
        "types":["softbody"], "requested_objects":names, "solver":"GPU", "solver_used":"GPU",
        "elapsed_ms":begin.elapsed().as_secs_f64()*1000.,
        "gpu_softbody":{
            "colliders":colliders.receipt,"collider_eval":colliders.statistics(), "evaluate_ms":evaluate_ms,
            "bulk_read_ms":inputs_ms, "writeback_ms":output_ms,
            "layers":metrics, "adapter":layers[0].solver.adapter(),
            "allocated_bytes":bytes, "playback":"shape_keys"
        }
    }))
}
