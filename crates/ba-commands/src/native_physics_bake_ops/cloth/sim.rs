//! What the cloth and soft-body bakes share: which objects take part, their evaluated geometry
//! frame by frame, the layer loop that hands one solver's result to the next as a collider, the
//! bake around a solve and the `*.solve` request mapping.

use super::super::{
    NativeContext, bake::PhysicsRequest, invalid, registry, round_ms, scene, xform,
};
use super::{colliders::Colliders, point_cache};
use ba_data_abi::blend::mesh::cache::PointCacheKind;
use ba_cloth_gpu::{Face, Point};
use ba_core::dom::{Handle, NativeEngine};
use ba_core::engine_abi::{CommandError, ErrorCode};
use glam::{Mat4, Vec3};
use serde_json::{Map, Value, json};
use std::time::Instant;

pub(crate) type Result<T> = std::result::Result<T, CommandError>;

/// One simulation family and the names it goes by.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Family {
    /// The modifier type and the `bake.physics` kind.
    pub kind: &'static str,
    /// The family at the start of a message.
    pub label: &'static str,
    /// The family inside a message.
    pub noun: &'static str,
    /// The lowercase name `bake.physics` reports in `types`.
    pub ty: &'static str,
    /// The result key that holds the solver diagnostics.
    pub diagnostics: &'static str,
    /// The `.bphys` type of the family's point cache.
    pub cache: PointCacheKind,
}

pub(crate) const CLOTH: Family = Family {
    kind: "CLOTH",
    label: "Cloth",
    noun: "cloth",
    ty: "cloth",
    diagnostics: "gpu_cloth",
    cache: PointCacheKind::Cloth,
};

pub(crate) const SOFT_BODY: Family = Family {
    kind: "SOFT_BODY",
    label: "Soft body",
    noun: "soft body",
    ty: "softbody",
    diagnostics: "gpu_softbody",
    cache: PointCacheKind::SoftBody,
};

/// A scene or solver state the bake cannot work with.
pub(crate) fn failed(message: impl Into<String>) -> CommandError {
    CommandError::new(ErrorCode::InvalidState, message)
}

pub(crate) fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.
}

/// The value behind a handle, with what the caller was reading in the error.
pub(crate) fn value<'a>(
    engine: &'a NativeEngine,
    handle: Handle,
    what: &str,
) -> Result<ba_data_abi::blend::Value<'a>> {
    engine
        .value(handle)
        .map_err(|error| scene::shim(what, error))
}

/// The modifier `modifier` of the object `object`, looked up by name.
pub(crate) fn modifier(engine: &NativeEngine, object: &str, modifier: &str) -> Result<Handle> {
    let handle = scene::object(engine, object)?;
    engine.find_modifier(handle, modifier).map_err(|error| {
        scene::shim(
            &format!("finding modifier '{modifier}' of '{object}'"),
            error,
        )
    })
}

/// The name of the vertex group a 1-based SDNA group index points at; empty when unset.
pub(crate) fn vertex_group(engine: &NativeEngine, object: Handle, index: i64) -> Result<String> {
    if index < 1 {
        return Ok(String::new());
    }
    let names = engine
        .mesh_vertex_group_names(object)
        .map_err(|error| scene::shim("reading vertex group names", error))?;
    Ok(names.get(index as usize - 1).cloned().unwrap_or_default())
}

/// Number of vertices of an object's mesh data, before any modifier.
pub(crate) fn cage_vertices(engine: &NativeEngine, object: Handle) -> Result<usize> {
    let data = value(engine, object, "reading an object")?.follow("data");
    Ok(data.map_or(0, |mesh| {
        mesh.int("verts_num").max(mesh.int("totvert")).max(0) as usize
    }))
}

/// One modifier of a simulated object as the bake found it.
#[derive(Clone, Debug)]
pub(crate) struct Slot {
    pub name: String,
    pub show_viewport: bool,
    pub show_render: bool,
}

/// One simulated object.
#[derive(Clone, Debug)]
pub(crate) struct Subject {
    pub name: String,
    /// The object's modifier stack before the bake changed anything.
    pub stack: Vec<Slot>,
    /// Position of the simulation modifier in `stack`.
    pub index: usize,
}

impl Subject {
    /// The simulation modifier's name.
    pub(crate) fn modifier(&self) -> &str {
        &self.stack[self.index].name
    }

    /// The modifiers that run before the simulation.
    pub(crate) fn upstream(&self) -> &[Slot] {
        &self.stack[..self.index]
    }
}

/// A selected object whose baked cache is kept: it plays back while the others are solved
/// and collides with the layers after it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Kept {
    pub name: String,
    /// How many of the solved layers come before it.
    pub at: usize,
}

/// The objects one bake works on.
#[derive(Debug, Default)]
pub(crate) struct Selection {
    /// Simulated objects, in the order the request names them.
    pub subjects: Vec<Subject>,
    /// Mesh objects with a collision modifier that are not simulated here.
    pub colliders: Vec<String>,
    /// Selected objects left alone because their cache is baked and `overwrite` is off.
    pub skipped: Vec<String>,
    /// The skipped objects that act as inner layers of a solved one.
    pub kept: Vec<Kept>,
}

/// A kept layer while the others are solved.
pub(crate) struct Replay {
    mesh: Mesh,
    at: usize,
}

impl Selection {
    /// Add the kept layers that come right before the solved layer `position` to the body
    /// the next solvers are built with: their triangles and their world positions at the
    /// current frame.
    pub(crate) fn replay_before(
        &self,
        engine: &NativeEngine,
        position: usize,
        positions: &mut Vec<Point>,
        faces: &mut Vec<Face>,
        replays: &mut Vec<Replay>,
    ) -> Result<()> {
        for kept in self.kept.iter().filter(|kept| kept.at == position) {
            let mesh = Mesh::read(engine, &kept.name)?;
            let first = positions.len();
            let world = mesh.sample(engine, positions)?;
            mesh.append(faces, first, world.determinant() < 0.);
            replays.push(Replay { mesh, at: kept.at });
        }
        Ok(())
    }
}

/// Find the family's simulated objects among `names` (every object when empty) and the
/// scene's colliders. `frames` is the length of the bake, for the playback size limit.
pub(crate) fn select(
    engine: &NativeEngine,
    names: &[String],
    family: Family,
    keep_baked: bool,
    frames: usize,
) -> Result<Selection> {
    let mut selection = Selection::default();
    let mut found = Vec::new();
    let mut total = 0usize;
    // Layer order: the request's, or the scene's when the request names no object.
    let mut ranks: Vec<(String, usize)> = Vec::new();
    for (position, (name, handle)) in scene::scene_objects(engine)?.into_iter().enumerate() {
        if scene::object_type(engine, handle)? != "MESH" {
            continue;
        }
        let stack = scene::modifiers(engine, handle)?;
        let object = value(engine, handle, "reading an object")?;
        let animated = object.ptr("adt") != 0;
        let mut simulated = None;
        let mut body = false;
        for (index, modifier) in stack.iter().enumerate() {
            if modifier.kind == family.kind {
                if (names.is_empty() || names.contains(&name)) && simulated.replace(index).is_some()
                {
                    return Err(failed(format!(
                        "{name}: multiple {} modifiers are unsupported",
                        family.kind
                    )));
                }
            } else if modifier.kind == "COLLISION" && (modifier.show_viewport || animated) {
                body = true;
            }
        }
        let rank = names
            .iter()
            .position(|other| other == &name)
            .unwrap_or(position);
        ranks.push((name.clone(), rank));
        let Some(index) = simulated else {
            if body {
                selection.colliders.push(name);
            }
            continue;
        };
        let record = value(engine, stack[index].handle, "reading a modifier")?;
        // A modifier inherited from a library override cannot take a baked cache.
        let inherited =
            object.ptr("id.override_library") != 0 && record.int("modifier.flag") & 1 == 0;
        if object.ptr("id.lib") != 0 || inherited {
            return Err(failed(format!(
                "{name}: add a shot {} modifier on an editable object override",
                family.kind
            )));
        }
        found.push(name.clone());
        if keep_baked
            && point_cache::find(engine, family, handle, stack[index].handle)?
                .is_some_and(point_cache::is_baked)
        {
            // What the kept cache plays back still collides: as a collision object when it
            // is one, otherwise as an inner layer of the layers after it.
            if body {
                selection.colliders.push(name.clone());
            } else {
                selection.kept.push(Kept {
                    name: name.clone(),
                    at: 0,
                });
            }
            selection.skipped.push(name);
            continue;
        }
        total = total
            .checked_add(cage_vertices(engine, handle)?)
            .ok_or_else(|| failed(format!("{} playback vertex samples overflow", family.label)))?;
        total
            .checked_mul(frames)
            .ok_or_else(|| failed(format!("{} playback vertex samples overflow", family.label)))?;
        selection.subjects.push(Subject {
            name,
            stack: stack
                .iter()
                .map(|modifier| Slot {
                    name: modifier.name.clone(),
                    show_viewport: modifier.show_viewport,
                    show_render: modifier.show_render,
                })
                .collect(),
            index,
        });
    }
    if found.is_empty()
        || (!names.is_empty() && names.len() != found.len())
        || names.iter().any(|name| !found.contains(name))
    {
        return Err(failed(format!(
            "Select distinct mesh objects with {} modifiers",
            family.kind
        )));
    }
    let order = |name: &str| {
        ranks
            .iter()
            .find(|(other, _)| other == name)
            .map(|(_, rank)| *rank)
    };
    selection
        .subjects
        .sort_by_key(|subject| order(&subject.name));
    selection.skipped.sort_by_key(|name| order(name));
    selection.kept.sort_by_key(|kept| order(&kept.name));
    for kept in &mut selection.kept {
        kept.at = selection
            .subjects
            .iter()
            .filter(|subject| order(&subject.name) < order(&kept.name))
            .count();
    }
    let layers = selection.subjects.len();
    selection.kept.retain(|kept| kept.at < layers);
    Ok(selection)
}

/// Set a modifier's viewport and render visibility. Each change re-evaluates the document, so
/// a flag that already has its value is left alone.
pub(crate) fn set_visibility(
    engine: &mut NativeEngine,
    object: &str,
    name: &str,
    show_viewport: bool,
    show_render: bool,
) -> Result<()> {
    for (path, bit, on) in [
        ("show_viewport", 1, show_viewport),
        ("show_render", 2, show_render),
    ] {
        let handle = modifier(engine, object, name)?;
        let mode = value(engine, handle, "reading a modifier")?.int("modifier.mode");
        if (mode & bit != 0) != on {
            engine.set_bool(handle, path, on).map_err(|error| {
                scene::shim(&format!("setting {path} of '{name}' on '{object}'"), error)
            })?;
        }
    }
    Ok(())
}

/// Admit only input stacks that the native bridge evaluates without falling back to
/// the authored cage. Unsupported options must not be baked into a silent no-op.
pub(crate) fn input_supported(
    engine: &NativeEngine,
    m: &scene::ModifierRef,
    index: usize,
) -> Result<bool> {
    let value = engine.value(m.handle)?;
    Ok(match m.kind {
        "COLLISION" => true,
        "DISPLACE" => {
            value.int("texmapping") == 0
                && value.int("space") == 0
                && value.string("defgrp_name").is_empty()
                && value.ptr("texture") == 0
                && (0..=3).contains(&value.int("direction"))
        }
        "ARMATURE" => index == 0 && value.int("deformflag") & 3 == 1 && value.ptr("object") != 0,
        "SIMPLE_DEFORM" => {
            value.ptr("origin") == 0
                && value.string("vgroup_name").is_empty()
                && value.int("flag") == 0
                && (1..=4).contains(&value.int("mode"))
                && (0..=7).contains(&value.int("axis"))
        }
        "CORRECTIVE_SMOOTH" => {
            value.int("flag") == 2
                && value.string("defgrp_name").is_empty()
                && matches!(value.int("smooth_type"), 0 | 1)
                && (0..=1000).contains(&value.int("repeat"))
        }
        _ => false,
    })
}

/// Make each subject evaluate to the simulation's input: its simulation modifier and all later
/// ones are switched off, and the earlier ones a previous bake switched off get the visibility
/// they had before it. The engine evaluates a modifier when it renders, so that is the stack
/// the simulation follows.
pub(crate) fn expose_inputs(
    engine: &mut NativeEngine,
    family: Family,
    subjects: &[Subject],
) -> Result<()> {
    let records = registry::records(engine);
    for subject in subjects {
        // A resident stack follows the simulation. Sample only the input; the outer
        // checkpoint restores the hook before publication.
        let object = scene::object(engine, &subject.name)?;
        engine.set_gpu_stack(object, None)?;
        for slot in &subject.stack[subject.index..] {
            set_visibility(engine, &subject.name, &slot.name, false, false)?;
        }
        let earlier = records
            .iter()
            .find(|record| record.kind == family.kind && record.object == subject.name);
        for disabled in earlier.iter().flat_map(|record| &record.disabled) {
            // A modifier that is on again keeps the visibility it has now.
            if disabled.object == subject.name
                && subject.upstream().iter().any(|slot| {
                    slot.name == disabled.modifier && !slot.show_viewport && !slot.show_render
                })
            {
                set_visibility(
                    engine,
                    &subject.name,
                    &disabled.modifier,
                    disabled.show_viewport,
                    disabled.show_render,
                )?;
            }
        }
    }
    for subject in subjects {
        let object = scene::object(engine, &subject.name)?;
        let stack = scene::modifiers(engine, object)?;
        for (i, m) in stack
            .iter()
            .take(subject.index)
            .filter(|m| m.show_render)
            .enumerate()
        {
            if !input_supported(engine, m, i)? {
                return Err(failed(format!(
                    "{}: {} before {} requires Blender",
                    subject.name, m.kind, family.kind
                )));
            }
        }
    }
    Ok(())
}

pub(crate) fn seek(engine: &mut NativeEngine, frame: i32) -> Result<()> {
    engine
        .frame_set(frame)
        .map_err(|error| scene::shim("seeking the scene", error))
}

/// The fixed topology of one evaluated mesh object.
pub(crate) struct Mesh {
    pub name: String,
    /// Vertex count.
    pub n: usize,
    pub triangles: Vec<Face>,
    /// Polygon edges of the mesh data; empty for a collider.
    pub sides: Vec<[u32; 2]>,
}

impl Mesh {
    /// The evaluated topology of `name` at the current frame.
    pub(crate) fn read(engine: &NativeEngine, name: &str) -> Result<Self> {
        let mesh = scene::evaluated_mesh(engine, name)?;
        Ok(Self {
            name: name.to_owned(),
            n: mesh.positions.len(),
            triangles: mesh.triangles,
            sides: Vec::new(),
        })
    }

    /// The evaluated topology of a simulated object. Its vertices must be those of the mesh
    /// data, because the point cache stores one position per mesh vertex.
    pub(crate) fn simulated(engine: &NativeEngine, name: &str, family: Family) -> Result<Self> {
        let mut mesh = Self::read(engine, name)?;
        let object = scene::object(engine, name)?;
        let data = engine
            .ptr(object, "data")
            .map_err(|error| scene::shim("reading an object's mesh", error))?
            .ok_or_else(|| failed(format!("{name}: the object has no mesh data")))?;
        let cage = engine
            .mesh_read(data)
            .map_err(|error| scene::shim(&format!("reading mesh of '{name}'"), error))?;
        if mesh.n != cage.positions.len() {
            return Err(failed(format!(
                "{name}: modifiers before {} change vertex count",
                family.kind
            )));
        }
        mesh.sides = cage
            .edges
            .iter()
            .filter_map(|&[a, b]| Some([u32::try_from(a).ok()?, u32::try_from(b).ok()?]))
            .filter(|side| side.iter().all(|&vertex| (vertex as usize) < mesh.n))
            .collect();
        Ok(mesh)
    }

    /// Object-space positions and the world matrix at the current frame.
    pub(crate) fn sample_local(&self, engine: &NativeEngine) -> Result<(Vec<Point>, Mat4)> {
        let mesh = scene::evaluated_mesh(engine, &self.name)?;
        let object = scene::object(engine, &self.name)?;
        let world = xform::to_glam(scene::world_matrix(engine, object)?).as_mat4();
        if mesh.positions.len() != self.n
            || !world.inverse().is_finite()
            || (mesh.visibility == 0 && mesh.flags & ba_data_abi::scene_graph::Entity::AUTHORED_HIDDEN == 0)
        {
            return Err(failed("Changing topology or singular transform"));
        }
        Ok((mesh.positions, world))
    }

    /// Append the world positions at the current frame; returns the world matrix.
    pub(crate) fn sample(&self, engine: &NativeEngine, points: &mut Vec<Point>) -> Result<Mat4> {
        let (local, world) = self.sample_local(engine)?;
        points.extend(
            local
                .iter()
                .map(|point| world.transform_point3(Vec3::from(*point)).to_array()),
        );
        Ok(world)
    }

    /// Append the triangles, offset into a shared vertex array and wound for the world.
    pub(crate) fn append(&self, faces: &mut Vec<Face>, offset: usize, mirrored: bool) {
        faces.extend(self.triangles.iter().map(|&triangle| {
            let mut face = triangle;
            if mirrored {
                face.swap(1, 2);
            }
            face.map(|index| index + offset as u32)
        }));
    }
}

/// A solver that takes one frame of targets at a time and returns frames in order.
pub(crate) trait Stepper {
    /// See a frame's targets before they are queued.
    fn fit(&mut self, _mesh: &Mesh, _rest: &[Point], _pins: &[f32], _targets: &[Point]) {}
    fn enqueue(&mut self, targets: &[Point], body: &[Point]) -> ba_cloth_gpu::Result<()>;
    fn drain(&mut self) -> ba_cloth_gpu::Result<Vec<Vec<Point>>>;
    /// How many frames can be queued before a drain.
    fn capacity(&self) -> usize;
}

/// One simulated object with its solver and everything the bake keeps of its frames.
pub(crate) struct Layer<S> {
    pub subject: Subject,
    pub mesh: Mesh,
    pub solver: S,
    /// Whether colliders and earlier layers act on this layer.
    pub contact: bool,
    pub rest: Vec<Point>,
    pub pins: Vec<f32>,
    pub max_pin_delta: f32,
    pub stretch: f32,
    previous: Vec<Point>,
    /// Solved world positions, one entry per frame from the first.
    pub samples: Vec<Vec<Point>>,
    /// The evaluated input positions of each frame, in world space. Kept only for a family
    /// whose cache stores them.
    pub goals: Vec<Vec<Point>>,
    keep_goals: bool,
    pub ms: f64,
}

impl<S> Layer<S> {
    pub(crate) fn new(
        family: Family,
        subject: &Subject,
        mesh: Mesh,
        solver: S,
        contact: bool,
        rest: Vec<Point>,
        pins: Vec<f32>,
    ) -> Self {
        let mut layer = Self {
            subject: subject.clone(),
            mesh,
            solver,
            contact,
            pins,
            max_pin_delta: 0.,
            stretch: 0.,
            previous: Vec::new(),
            samples: Vec::new(),
            goals: Vec::new(),
            keep_goals: matches!(family.cache, PointCacheKind::Cloth),
            ms: 0.,
            rest: rest.clone(),
        };
        layer.store(rest.clone(), rest);
        layer
    }

    pub(crate) fn store(&mut self, points: Vec<Point>, targets: Vec<Point>) {
        for (index, &pin) in self.pins.iter().enumerate() {
            if pin >= 1. {
                self.max_pin_delta = self
                    .max_pin_delta
                    .max(Vec3::from(points[index]).distance(targets[index].into()));
            }
        }
        for &[a, b] in &self.mesh.sides {
            let length = |v: &[Point]| Vec3::from(v[a as usize]).distance(v[b as usize].into());
            self.stretch = self.stretch.max(length(&points) / length(&self.rest) - 1.);
        }
        self.previous.clone_from(&points);
        self.samples.push(points);
        if self.keep_goals {
            self.goals.push(targets);
        }
    }

    /// The same layer with what its solver leaves behind.
    pub(crate) fn with_solver<T>(self, solver: T) -> Layer<T> {
        let Self {
            subject,
            mesh,
            solver: _,
            contact,
            rest,
            pins,
            max_pin_delta,
            stretch,
            previous,
            samples,
            goals,
            keep_goals,
            ms,
        } = self;
        Layer {
            subject,
            mesh,
            solver,
            contact,
            rest,
            pins,
            max_pin_delta,
            stretch,
            previous,
            samples,
            goals,
            keep_goals,
            ms,
        }
    }

    /// The diagnostics every family reports for a layer.
    pub(crate) fn metrics(&self) -> Map<String, Value> {
        let row = json!({
            "object": self.subject.name,
            "vertices": self.mesh.n,
            "triangles": self.mesh.triangles.len(),
            "damped_samples": 0,
            "max_pin_displacement_m": self.max_pin_delta,
            "max_extension_percent": 100. * self.stretch,
            "solver_ms": self.ms,
        });
        row.as_object().cloned().unwrap_or_default()
    }
}

/// Time spent outside the solvers while stepping.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Timings {
    pub evaluate_ms: f64,
    pub inputs_ms: f64,
}

/// Step every layer from the frame after `start` to `end`. Each frame the scene is evaluated
/// once, the colliders are sampled, and the layers are solved in order: a solved or replayed
/// layer is a collider of the layers after it, so only the last layer may queue frames.
pub(crate) fn advance<S: Stepper>(
    ctx: &mut NativeContext<'_>,
    family: Family,
    layers: &mut [Layer<S>],
    replays: &[Replay],
    bodies: &mut Colliders,
    start: i32,
    end: i32,
) -> Result<Timings> {
    let mut timings = Timings::default();
    let mut positions: Vec<Point> = Vec::new();
    let mut queued = Vec::new();
    let last = layers.len().saturating_sub(1);
    for frame in start + 1..=end {
        if ctx.host.cancelled() {
            return Err(CommandError::new(
                ErrorCode::JobCancelled,
                format!("{} bake cancelled", family.label),
            ));
        }
        let before = Instant::now();
        seek(ctx.engine, frame)?;
        timings.evaluate_ms += ms(before);
        let mut input_start = Instant::now();
        positions.clear();
        bodies.sample(ctx.engine)?;
        for (index, layer) in layers.iter_mut().enumerate() {
            for replay in replays.iter().filter(|replay| replay.at == index) {
                replay.mesh.sample(ctx.engine, &mut positions)?;
            }
            let mut targets = Vec::with_capacity(layer.mesh.n);
            layer.mesh.sample(ctx.engine, &mut targets)?;
            timings.inputs_ms += ms(input_start);
            layer
                .solver
                .fit(&layer.mesh, &layer.rest, &layer.pins, &targets);
            let now = Instant::now();
            let body: &[Point] = if layer.contact { &positions } else { &[] };
            layer.solver.enqueue(&targets, body).map_err(failed)?;
            if index < last {
                let mut solved = layer.solver.drain().map_err(failed)?;
                if solved.len() != 1 {
                    return Err(scene::internal("A solver returned no frame for its target"));
                }
                layer.store(solved.remove(0), targets);
                positions.extend_from_slice(&layer.previous);
            } else {
                queued.push(targets);
                if queued.len() == layer.solver.capacity() || frame == end {
                    let solved = layer.solver.drain().map_err(failed)?;
                    if solved.len() != queued.len() {
                        return Err(scene::internal("A solver lost queued frames"));
                    }
                    for (goals, points) in queued.drain(..).zip(solved) {
                        layer.store(points, goals);
                    }
                }
            }
            layer.ms += ms(now);
            input_start = Instant::now();
        }
    }
    Ok(timings)
}

/// What a family's solve hands back to [`bake`].
pub(crate) struct Outcome<S> {
    pub layers: Vec<Layer<S>>,
    pub bodies: Colliders,
    pub timings: Timings,
    /// GPU memory the colliders and solvers allocated.
    pub bytes: u64,
    pub adapter: String,
}

/// Bake `request` for one family. `solve` runs with the document free to change: whatever it
/// does to the scene is undone before the caches are published. `metrics` is a layer's
/// diagnostics row.
pub(crate) fn bake<S>(
    ctx: &mut NativeContext<'_>,
    family: Family,
    request: &PhysicsRequest,
    batch: &mut Vec<point_cache::Swap>,
    solve: impl FnOnce(&mut NativeContext<'_>, &Selection) -> Result<Outcome<S>>,
    metrics: impl Fn(&Layer<S>) -> Value,
) -> Result<Value> {
    let begin = Instant::now();
    let (start, end) = (request.frame_start as i32, request.frame_end as i32);
    let frames = (end - start + 1) as usize;
    let selection = select(
        ctx.engine,
        &request.objects,
        family,
        !request.overwrite,
        frames,
    )?;
    let skipped: Vec<Value> = selection
        .skipped
        .iter()
        .map(|name| json!({"object": name, "kind": family.kind, "reason": "already_baked"}))
        .collect();
    let mut result = json!({
        "baked": [], "skipped": skipped, "errors": [], "count": 0,
        "frame_start": start, "frame_end": end, "frame_step": 1, "total_frames": 0,
        "types": [family.ty], "requested_objects": request.objects,
        "solver": "GPU", "solver_used": "GPU",
    });
    if !selection.subjects.is_empty() {
        let folder = point_cache::Folder::beside(ctx.engine)?;
        point_cache::check(
            ctx.engine,
            family,
            &folder,
            &selection.subjects,
            start,
            frames,
        )?;
        let _slot = ctx.host.gpu_slot()?;
        let checkpoint = ctx.engine.checkpoint();
        let outcome = solve(ctx, &selection);
        ctx.engine
            .restore(&checkpoint)
            .map_err(|error| scene::shim("restoring the scene after sampling", error))?;
        let outcome = outcome?;
        let write = Instant::now();
        let takes: Vec<point_cache::Take<'_>> = outcome
            .layers
            .iter()
            .map(|layer| point_cache::Take {
                subject: &layer.subject,
                positions: &layer.samples,
                goals: &layer.goals,
            })
            .collect();
        point_cache::publish(ctx, family, &folder, &takes, start, batch)?;
        let baked: Vec<Value> = outcome
            .layers
            .iter()
            .map(|layer| {
                json!({
                    "object": layer.subject.name, "objects": [layer.subject.name],
                    "kind": family.kind, "frame_start": start, "frame_end": end,
                    "frame_count": frames, "elapsed_ms": layer.ms,
                })
            })
            .collect();
        result["count"] = json!(baked.len());
        result["total_frames"] = json!(frames * baked.len());
        result["baked"] = json!(baked);
        result[family.diagnostics] = json!({
            "colliders": outcome.bodies.receipt,
            "collider_eval": outcome.bodies.statistics(),
            "evaluate_ms": outcome.timings.evaluate_ms,
            "bulk_read_ms": outcome.timings.inputs_ms,
            "writeback_ms": ms(write),
            "layers": outcome.layers.iter().map(metrics).collect::<Vec<_>>(),
            "adapter": outcome.adapter,
            "allocated_bytes": outcome.bytes,
            "playback": "point_cache",
            "cache_dir": folder.relative(),
        });
    }
    result["elapsed_ms"] = json!(round_ms(ms(begin)));
    Ok(result)
}

/// The frame range every GPU bake of these families accepts.
pub(crate) fn check_range(family: Family, request: &PhysicsRequest) -> Result<()> {
    let (start, end) = (request.frame_start, request.frame_end);
    if start < -1048574 || end > 1048574 || end < start || end - start >= 10000 {
        return Err(CommandError::new(
            ErrorCode::ValidationError,
            format!("Invalid GPU {} range (maximum 10,000 frames)", family.noun),
        ));
    }
    if request.frame_step != 1 {
        return Err(
            failed(format!("GPU {} requires frame_step: 1", family.noun))
                .with_hint("Bake every frame: pass frame_step: 1 or leave it out."),
        );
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
            format!("'{key}' must be an array of object names"),
            format!("Pass '{key}': [\"Cloth\", \"Flag\"] or omit it to target every object."),
        ));
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let Some(name) = item.as_str() else {
            return Err(invalid(
                format!("'{key}' must contain only strings"),
                "Object names are exact Blender object names, e.g. \"Cube\".",
            ));
        };
        if name.trim().is_empty() {
            return Err(invalid(
                format!("'{key}' contains an empty object name"),
                "Use exact non-empty object names, or omit the filter.",
            ));
        }
        out.push(name.to_string());
    }
    Ok(out)
}

fn int_param(params: &Value, key: &str) -> Result<Option<i64>> {
    match params.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value.as_i64().map(Some).ok_or_else(|| {
            invalid(
                format!("'{key}' must be an integer, got {value}"),
                "Frames and steps are whole numbers (e.g. frame_start: 1).",
            )
        }),
    }
}

/// The `bake.physics` request a `cloth.solve` or `softbody.solve` call stands for, and its
/// solver options: `frames` counts from `frame_start` (or the scene's first frame), and every
/// key that is not in `reserved` is an option of the solver.
pub(crate) fn solve_request(
    engine: &NativeEngine,
    params: &Value,
    reserved: &[&str],
) -> Result<(PhysicsRequest, Value)> {
    let empty = Map::new();
    let fields = match params {
        Value::Null => &empty,
        Value::Object(fields) => fields,
        other => {
            return Err(invalid(
                format!("The request must be an object, got {other}"),
                "Pass named parameters, e.g. {\"objects\": [\"Coat\"], \"frames\": 48}.",
            ));
        }
    };
    let objects = string_list(params, "objects")?;
    let (scene_start, scene_end) = scene::frame_range(engine);
    let frame_start = int_param(params, "frame_start")?;
    let mut frame_end = int_param(params, "frame_end")?;
    if let Some(frames) = params.get("frames").filter(|value| !value.is_null()) {
        let count = frames.as_i64().filter(|count| (1..=10000).contains(count));
        let (Some(count), None) = (count, frame_end) else {
            return Err(invalid(
                "Use frames: 1..10000 or frame_end, not both",
                "Pass frames to bake that many frames from frame_start, or frame_end for an explicit last frame.",
            ));
        };
        // A start no scene can be on is refused with the range; it must not overflow here.
        frame_end = Some(frame_start.unwrap_or(scene_start).saturating_add(count - 1));
    }
    let frame_start = frame_start.unwrap_or(scene_start);
    let frame_end = frame_end.unwrap_or(scene_end);
    if frame_end < frame_start {
        return Err(invalid(
            format!(
                "frame_end ({frame_end}) must be greater than or equal to frame_start ({frame_start})"
            ),
            "For a single-frame bake pass frame_start: 12, frame_end: 12.",
        ));
    }
    let options: Map<String, Value> = fields
        .iter()
        .filter(|(key, _)| !reserved.contains(&key.as_str()))
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    let request = PhysicsRequest {
        objects,
        frame_start,
        frame_end,
        frame_step: 1,
        overwrite: super::super::bake::boolean(params, "overwrite", true)?,
    };
    Ok((request, Value::Object(options)))
}

/// Helpers the cloth and soft-body tests share.
#[cfg(test)]
pub(crate) mod check {
    use super::super::super::{DirectHost, Host, testing};
    use super::*;
    use std::path::{Path, PathBuf};

    /// World positions of `name` as the engine evaluates it at the current frame.
    pub(crate) fn played(engine: &NativeEngine, name: &str) -> Vec<Point> {
        let mesh = Mesh::read(engine, name).unwrap();
        let mut points = Vec::new();
        mesh.sample(engine, &mut points).unwrap();
        points
    }

    /// Every `.bphys` file under `dir`, by file name, with its bytes.
    pub(crate) fn cache_files(dir: &Path) -> Vec<(String, Vec<u8>)> {
        let mut files = Vec::new();
        for folder in std::fs::read_dir(dir).unwrap().flatten() {
            if !folder.path().is_dir() {
                continue;
            }
            for file in std::fs::read_dir(folder.path()).unwrap().flatten() {
                let name = file.file_name().to_string_lossy().into_owned();
                if name.ends_with(".bphys") {
                    files.push((name, std::fs::read(file.path()).unwrap()));
                }
            }
        }
        files.sort();
        files
    }

    /// The largest distance between two point sets of the same size.
    pub(crate) fn distance(a: &[Point], b: &[Point]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(p, q)| Vec3::from(*p).distance(Vec3::from(*q)))
            .fold(0., f32::max)
    }

    /// The cache frames a record lists, decoded, in frame order.
    pub(crate) fn recorded_frames(
        engine: &NativeEngine,
        family: Family,
        object: &str,
    ) -> Vec<Vec<Point>> {
        let record = registry::records(engine)
            .into_iter()
            .find(|record| record.kind == family.kind && record.object == object)
            .expect("the bake recorded itself");
        let folder = point_cache::Folder::beside(engine).unwrap().path();
        record
            .files
            .iter()
            .map(|file| {
                assert!(point_cache::frame_file(file), "{file}");
                let bytes = std::fs::read(folder.join(file)).unwrap();
                ba_data_abi::blend::mesh::cache::parse_bphys(&bytes, family.cache)
                    .expect("a readable cache frame")
            })
            .collect()
    }

    /// A host whose session has the GPU switched off.
    pub(crate) struct NoGpu(pub DirectHost);

    impl Host for NoGpu {
        fn resolve(&self, path: &Path, write: bool) -> Result<PathBuf> {
            self.0.resolve(path, write)
        }
        fn gpu_enabled(&self) -> bool {
            false
        }
    }

    /// A document authored in Blender with two garments over a collision table: `Inner`, a
    /// sheet pinned along two edges, and the smaller, free `Outer` above it.
    pub(crate) fn layers() -> NativeEngine {
        NativeEngine::from_bytes(include_bytes!("fixtures/layers.blend")).unwrap()
    }

    /// [`layers`] saved as `<dir>/layers.blend`, in a session rooted at `dir`.
    pub(crate) fn saved_layers(dir: &Path) -> testing::Session {
        let mut engine = layers();
        engine.save(dir.join("layers.blend")).unwrap();
        testing::Session::rooted(engine, dir)
    }

    /// Set bits in the flag word of the point cache of `object`'s simulation modifier.
    pub(crate) fn set_cache_flags(
        engine: &mut NativeEngine,
        family: Family,
        object: &str,
        bits: i64,
    ) {
        let handle = scene::object(engine, object).unwrap();
        let stack = scene::modifiers(engine, handle).unwrap();
        let modifier = stack.iter().find(|m| m.kind == family.kind).unwrap().handle;
        let cache = point_cache::find(engine, family, handle, modifier)
            .unwrap()
            .unwrap();
        let mut patches = engine.field_edits();
        patches
            .int(cache.field("flag").unwrap(), cache.int("flag") | bits)
            .unwrap();
        engine.apply_fields(patches).unwrap();
    }

    /// The name of every entry of the cache folders under `dir`, hidden ones included.
    pub(crate) fn folder_entries(dir: &Path) -> Vec<String> {
        let mut names = Vec::new();
        for folder in std::fs::read_dir(dir).unwrap().flatten() {
            if !folder.path().is_dir() {
                continue;
            }
            for file in std::fs::read_dir(folder.path()).unwrap().flatten() {
                names.push(file.file_name().to_string_lossy().into_owned());
            }
        }
        names.sort();
        names
    }

    /// A host that notes what it is told about files and can refuse a file by name or
    /// report the job cancelled.
    pub(crate) struct Journal {
        pub host: DirectHost,
        /// The end of the name of the file `before_write` refuses.
        pub refuse: Option<&'static str>,
        pub cancelled: bool,
        pub before: Vec<PathBuf>,
        pub after: Vec<PathBuf>,
    }

    impl Journal {
        pub(crate) fn new(host: &DirectHost) -> Self {
            Self {
                host: host.clone(),
                refuse: None,
                cancelled: false,
                before: Vec::new(),
                after: Vec::new(),
            }
        }

        /// The file names the host heard the start, and the end, of.
        pub(crate) fn names(&self) -> (Vec<String>, Vec<String>) {
            let names = |paths: &[PathBuf]| {
                let mut names: Vec<String> = paths
                    .iter()
                    .map(|path| path.file_name().unwrap().to_string_lossy().into_owned())
                    .collect();
                names.sort();
                names
            };
            (names(&self.before), names(&self.after))
        }
    }

    impl Host for Journal {
        fn resolve(&self, path: &Path, write: bool) -> Result<PathBuf> {
            self.host.resolve(path, write)
        }
        fn before_write(&mut self, path: &Path) -> Result<()> {
            let name = path.file_name().unwrap_or_default().to_string_lossy();
            if self.refuse.is_some_and(|end| name.ends_with(end)) {
                return Err(failed(format!("{name} is locked")));
            }
            self.before.push(path.to_owned());
            Ok(())
        }
        fn after_write(&mut self, path: &Path) {
            self.after.push(path.to_owned());
        }
        fn cancelled(&self) -> bool {
            self.cancelled
        }
    }

    /// Run a command on a session's engine with the host `host`, as the session would.
    pub(crate) fn run_with_host(
        session: &mut testing::Session,
        host: &mut dyn Host,
        name: &str,
        params: Value,
    ) -> Result<Value> {
        with_host(session, host, |ctx| {
            super::super::super::dispatch(ctx, name, &params)
        })
    }
    /// Run `call` on a session's engine with the host `host`.
    pub(crate) fn with_host<T>(
        session: &mut testing::Session,
        host: &mut dyn Host,
        call: impl FnOnce(&mut NativeContext<'_>) -> T,
    ) -> T {
        let mut ctx = NativeContext {
            engine: &mut session.engine,
            host,
            hooks: &mut session.hooks,
        };
        call(&mut ctx)
    }

    /// Run `call` on a session with its own host.
    pub(crate) fn with_session<T>(
        session: &mut testing::Session,
        call: impl FnOnce(&mut NativeContext<'_>) -> T,
    ) -> T {
        let mut ctx = NativeContext {
            engine: &mut session.engine,
            host: &mut session.host,
            hooks: &mut session.hooks,
        };
        call(&mut ctx)
    }
}
#[cfg(test)]
mod tests {
    use super::super::super::testing;
    use super::*;

    const RESERVED: [&str; 5] = ["objects", "frames", "frame_start", "frame_end", "overwrite"];

    #[test]
    fn solve_requests_count_frames_from_the_start_and_keep_the_options() {
        let engine = testing::fixture("cloth");
        let range = |params: Value| {
            let (request, _) = solve_request(&engine, &params, &RESERVED).unwrap();
            assert_eq!(request.frame_step, 1);
            (request.frame_start, request.frame_end)
        };
        assert_eq!(range(json!({})), (1, 12));
        assert_eq!(range(Value::Null), (1, 12));
        assert_eq!(range(json!({"frames": 6})), (1, 6));
        assert_eq!(range(json!({"frame_start": 3, "frames": 4})), (3, 6));
        assert_eq!(range(json!({"frame_start": -5, "frames": 1})), (-5, -5));
        assert_eq!(range(json!({"frame_start": 4, "frame_end": 9})), (4, 9));
        assert_eq!(range(json!({"frames": null, "frame_end": 7})), (1, 7));
        assert_eq!(range(json!({"frames": 10000})), (1, 10000));

        let params = json!({
            "objects": ["Sheet"], "frames": 2, "overwrite": false,
            "preset": "silk", "wind": [1, 0, 0],
        });
        let (request, options) = solve_request(&engine, &params, &RESERVED).unwrap();
        assert_eq!(request.objects, ["Sheet"]);
        assert!(!request.overwrite);
        assert_eq!(options, json!({"preset": "silk", "wind": [1, 0, 0]}));
        let (request, options) = solve_request(&engine, &json!({}), &RESERVED).unwrap();
        assert!(request.objects.is_empty() && request.overwrite);
        assert_eq!(options, json!({}));
        assert_eq!(
            solve_request(&engine, &json!([1]), &RESERVED)
                .unwrap_err()
                .code,
            ErrorCode::ValidationError
        );
    }

    #[test]
    fn selection_finds_simulations_colliders_and_the_playback_limit() {
        let engine = testing::fixture("cloth");
        let selection = select(&engine, &[], CLOTH, true, 12).unwrap();
        assert_eq!(selection.subjects.len(), 1);
        let sheet = &selection.subjects[0];
        assert_eq!((sheet.name.as_str(), sheet.modifier()), ("Sheet", "Cloth"));
        assert!(sheet.upstream().is_empty());
        assert_eq!(selection.colliders, ["Body"]);
        assert!(selection.skipped.is_empty());

        // Large playback ranges are not capped; the selection still finds the cloth.
        let large = select(&engine, &[], CLOTH, false, 400_000).unwrap();
        assert_eq!(large.subjects.len(), 1);
        assert_eq!(large.subjects[0].name, "Sheet");
        let error = select(&engine, &[], SOFT_BODY, false, 12).unwrap_err();
        assert_eq!(
            error.message,
            "Select distinct mesh objects with SOFT_BODY modifiers"
        );

        let soft = testing::fixture("soft");
        let selection = select(&soft, &["Blob".into()], SOFT_BODY, false, 12).unwrap();
        assert_eq!(selection.subjects[0].name, "Blob");
        assert_eq!(selection.colliders, ["Ground"]);
        let error = select(
            &soft,
            &["Blob".into(), "Ground".into()],
            SOFT_BODY,
            false,
            12,
        );
        assert_eq!(
            error.unwrap_err().message,
            "Select distinct mesh objects with SOFT_BODY modifiers"
        );
    }

    #[test]
    fn extreme_ranges_are_refused_without_overflow() {
        let engine = testing::fixture("cloth");
        let (request, _) = solve_request(
            &engine,
            &json!({"frame_start": i64::MAX, "frames": 2}),
            &RESERVED,
        )
        .unwrap();
        assert_eq!(request.frame_start, i64::MAX);
        let error = check_range(CLOTH, &request).unwrap_err();
        assert_eq!(error.code, ErrorCode::ValidationError);
        assert_eq!(
            error.message,
            "Invalid GPU cloth range (maximum 10,000 frames)"
        );
        for (frame_start, frame_end) in [
            (5, i64::MIN),
            (i64::MIN, i64::MAX),
            (i64::MAX, i64::MAX),
            (-1_048_575, 0),
            (0, 1_048_575),
            (1, 10_001),
        ] {
            let request = PhysicsRequest {
                objects: Vec::new(),
                frame_start,
                frame_end,
                frame_step: 1,
                overwrite: true,
            };
            let error = check_range(SOFT_BODY, &request).unwrap_err();
            assert_eq!(error.code, ErrorCode::ValidationError);
            assert_eq!(
                error.message,
                "Invalid GPU soft body range (maximum 10,000 frames)"
            );
        }
        let mut session = testing::Session::new(testing::fixture("cloth"));
        for command in ["cloth.solve", "softbody.solve"] {
            let error = session
                .run(command, json!({"frame_start": i64::MAX, "frames": 2}))
                .unwrap_err();
            assert_eq!(error.code, ErrorCode::ValidationError, "{command}");
            assert!(error.message.contains("maximum 10,000 frames"));
        }
    }

    #[test]
    fn a_kept_bake_collides_with_the_layers_after_it() {
        const BAKED: i64 = 1;
        let names =
            |names: &[&str]| -> Vec<String> { names.iter().map(|n| n.to_string()).collect() };
        let both = names(&["Inner", "Outer"]);
        let engine = check::layers();
        let fresh = select(&engine, &both, CLOTH, true, 12).unwrap();
        let solved: Vec<&str> = fresh.subjects.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(solved, ["Inner", "Outer"]);
        assert_eq!(fresh.colliders, ["Table"]);
        assert!(fresh.kept.is_empty() && fresh.skipped.is_empty());
        let reversed = select(&engine, &names(&["Outer", "Inner"]), CLOTH, true, 12).unwrap();
        assert_eq!(reversed.subjects[0].name, "Outer");

        // A kept inner layer is replayed before the layer that is solved.
        let mut inner = check::layers();
        check::set_cache_flags(&mut inner, CLOTH, "Inner", BAKED);
        for filter in [&both[..], &[]] {
            let selection = select(&inner, filter, CLOTH, true, 12).unwrap();
            assert_eq!(selection.subjects.len(), 1);
            assert_eq!(selection.subjects[0].name, "Outer");
            assert_eq!(selection.skipped, ["Inner"]);
            assert_eq!(
                selection.kept,
                [Kept {
                    name: "Inner".into(),
                    at: 0
                }]
            );
            assert_eq!(selection.colliders, ["Table"]);
        }
        // Named after the layer that is solved, it is an outer layer and does not act on it.
        let selection = select(&inner, &names(&["Outer", "Inner"]), CLOTH, true, 12).unwrap();
        assert_eq!(selection.skipped, ["Inner"]);
        assert!(selection.kept.is_empty());
        // With overwrite on nothing is kept.
        let selection = select(&inner, &both, CLOTH, false, 12).unwrap();
        assert_eq!(selection.subjects.len(), 2);
        assert!(selection.kept.is_empty() && selection.skipped.is_empty());

        let mut outer = check::layers();
        check::set_cache_flags(&mut outer, CLOTH, "Outer", BAKED);
        let selection = select(&outer, &both, CLOTH, true, 12).unwrap();
        assert_eq!(selection.subjects[0].name, "Inner");
        assert_eq!(selection.skipped, ["Outer"]);
        assert!(selection.kept.is_empty());

        // A kept bake that is also a collision object collides as one.
        let handle = scene::object(&inner, "Inner").unwrap();
        inner
            .create_modifier(handle, "COLLISION", "Collision")
            .unwrap();
        let selection = select(&inner, &both, CLOTH, true, 12).unwrap();
        assert_eq!(selection.colliders, ["Inner", "Table"]);
        assert!(selection.kept.is_empty());
    }
}
