//! spatial.clearance: exact gaps between evaluated mesh surfaces, for one pair at one frame
//! or for many pairs over many frames.

mod instances;
mod solid;

use crate::native_core_ops::geom::math::transform_point;
use crate::native_core_ops::geom::select::FRAME_LIMIT;
use crate::native_core_ops::geom::{Surface, V3, author, capture};
use crate::native_core_ops::support::{invalid_state, str_param, validation};
use crate::native_core_ops::{NativeCommandContext, NativeRegistry};
use ba_core::dom::{Kind, NativeEngine, ShimError};
use ba_protocol::{CommandError, ErrorCode};
use glam::DVec3;
use instances::{Instances, Linking, Named};
use rayon::prelude::*;
use serde_json::{Value, json};
use solid::{Measurement, Solid};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// An evaluated world-space triangle mesh whose vertices are identified by position: the
/// evaluated surface splits a vertex along UV and normal seams, and gaps, sections and
/// closedness are about the sheet those copies form together.
pub(super) struct Welded {
    pub points: Vec<DVec3>,
    /// The triangles with three different vertices.
    pub faces: Vec<[usize; 3]>,
    /// The triangles with corners in one place: the segment between the two vertices left,
    /// or a point when both are one. They have no area and join nothing, but they are where
    /// the mesh is: a mesh scaled to nothing is made of them.
    pub slivers: Vec<[usize; 2]>,
}

/// Joins triangle corners at one position into one vertex.
#[derive(Default)]
struct Welder {
    ids: HashMap<[u64; 3], usize>,
    points: Vec<DVec3>,
    faces: Vec<[usize; 3]>,
    slivers: Vec<[usize; 2]>,
    /// The slivers so far, each kept once.
    listed: HashSet<[usize; 2]>,
}

impl Welder {
    /// Adds triangles over `positions`. A triangle with two corners at one position is kept
    /// as the segment or the point it is. False when a triangle names a vertex that is not
    /// there.
    fn add(&mut self, positions: &[V3], triangles: &[[u32; 3]]) -> bool {
        self.faces.reserve(triangles.len());
        for triangle in triangles {
            let mut face = [0; 3];
            for (corner, &vertex) in face.iter_mut().zip(triangle) {
                let Some(p) = positions.get(vertex as usize) else {
                    return false;
                };
                // Adding zero folds -0.0 into 0.0, which are one position.
                let p = p.map(|x| x + 0.0);
                *corner = *self.ids.entry(p.map(f64::to_bits)).or_insert_with(|| {
                    self.points.push(DVec3::from_array(p));
                    self.points.len() - 1
                });
            }
            let [a, b, c] = face;
            if a != b && b != c && c != a {
                self.faces.push(face);
                continue;
            }
            // Two corners are one vertex: what is left is the other one, if any.
            let other = if a == b { c } else { b };
            let sliver = [a.min(other), a.max(other)];
            if self.listed.insert(sliver) {
                self.slivers.push(sliver);
            }
        }
        true
    }

    /// The mesh, when it has triangles and every vertex is finite.
    fn finish(self) -> Option<Welded> {
        let any = !self.faces.is_empty() || !self.slivers.is_empty();
        (any && self.points.iter().all(|p| p.is_finite())).then_some(Welded {
            points: self.points,
            faces: self.faces,
            slivers: self.slivers,
        })
    }
}

/// How a request may name a scene object.
#[derive(Clone, Copy, PartialEq)]
enum Target {
    Mesh,
    /// An empty set to instance a collection.
    Instancer,
    Other,
    /// More than one object of the scene has the name.
    Shared,
}

/// The scene's objects by name, as far as a request needs them before any is read.
pub(super) struct Scene {
    /// What each name is, and which object of the file has it.
    targets: HashMap<String, (Target, u64)>,
}

impl Scene {
    pub(super) fn read(engine: &NativeEngine) -> Result<Self, CommandError> {
        let mut targets = HashMap::new();
        // Objects outside the scene are not the request's to name, whatever they are called.
        for (object, info) in instances::described(engine)? {
            if !info.in_scene {
                continue;
            }
            let target = if info.kind == "MESH" {
                Target::Mesh
            } else if instances::instances_collection(&object) {
                Target::Instancer
            } else {
                Target::Other
            };
            targets
                .entry(info.name)
                .and_modify(|held: &mut (Target, u64)| held.0 = Target::Shared)
                .or_insert((target, object.old));
        }
        Ok(Self { targets })
    }

    /// The instancer of that name.
    fn instancer(&self, name: &str) -> Option<u64> {
        self.targets
            .get(name)
            .filter(|(target, _)| *target == Target::Instancer)
            .map(|&(_, old)| old)
    }
}

/// Reads the evaluated meshes of scene objects at the frame the engine is at.
pub(super) struct Reader<'a> {
    engine: &'a NativeEngine,
    scene: &'a Scene,
    /// Read when one of the request's objects is an instancer.
    instances: Option<Instances<'a>>,
}

impl<'a> Reader<'a> {
    /// A reader for the objects a request names.
    pub(super) fn new(
        engine: &'a NativeEngine,
        scene: &'a Scene,
        names: &[String],
    ) -> Result<Self, CommandError> {
        let instances = if names.iter().any(|name| scene.instancer(name).is_some()) {
            Some(Instances::read(engine)?)
        } else {
            None
        };
        Ok(Self {
            engine,
            scene,
            instances,
        })
    }

    /// The evaluated mesh of a scene object as the spatial commands measure it, or why the
    /// object cannot be measured.
    pub(super) fn object(&self, name: &str) -> Result<Welded, CommandError> {
        let shared = || {
            validation(format!(
                "{name}: more than one object of the scene has this name"
            ))
            .with_hint("Rename one of them: evaluated geometry is read by name.")
        };
        let mut welder = Welder::default();
        match self.scene.targets.get(name) {
            None => return Err(validation(format!("Unknown object: {name}"))),
            Some((Target::Other, _)) => {
                return Err(validation(format!(
                    "{name}: Expected a mesh or collection instance"
                )));
            }
            Some((Target::Shared, _)) => return Err(shared()),
            // Members linked in for the read can bring a second object of the name.
            Some(_) if self.instances.as_ref().is_some_and(|i| i.shared(name)) => {
                return Err(shared());
            }
            Some((Target::Mesh, _)) => {
                if let Ok(surface) = capture::surface(self.engine, name)
                    && !welder.add(&surface.positions, &surface.triangles)
                {
                    return Err(empty_mesh(name));
                }
            }
            Some(&(Target::Instancer, root)) => self.instanced(name, root, &mut welder)?,
        }
        welder.finish().ok_or_else(|| empty_mesh(name))
    }

    /// Adds the evaluated mesh of every object the instancer places, where it places it.
    fn instanced(&self, name: &str, root: u64, welder: &mut Welder) -> Result<(), CommandError> {
        let fail = |reason: String| {
            let error = validation(format!("{name}: {reason}"));
            if reason.starts_with(instances::SHARED_NAME) {
                error.with_hint("Rename one of them: evaluated geometry is read by name.")
            } else {
                error
            }
        };
        let unevaluated = |member: &str| {
            invalid_state(format!(
                "{name}: '{member}' of the instanced collection is not evaluated in the scene"
            ))
            .with_hint("Link the object into the scene, or name it instead of its instancer.")
        };
        let placed = match &self.instances {
            Some(instances) => instances.members(root).map_err(fail)?,
            None => instances::Placed::default(),
        };
        // Nothing evaluates an object outside the scene: its transform is a stored one.
        if let Some(outside) = placed.outside.first() {
            return Err(unevaluated(&outside.name));
        }
        let mut surfaces: HashMap<&str, Option<Surface>> = HashMap::new();
        for member in &placed.members {
            let surface = surfaces
                .entry(member.name.as_str())
                .or_insert_with(|| capture::surface(self.engine, &member.name).ok());
            let Some(surface) = surface else {
                // A mesh without faces adds nothing; one with faces should have a surface.
                let faces = author::read_mesh(self.engine, &member.name)
                    .map_or(1, |mesh| mesh.face_offsets.len().saturating_sub(1));
                if faces == 0 {
                    continue;
                }
                return Err(unevaluated(&member.name));
            };
            let placed: Vec<V3> = surface
                .local_positions
                .iter()
                .map(|&p| transform_point(&member.world, p))
                .collect();
            if !welder.add(&placed, &surface.triangles) {
                return Err(empty_mesh(name));
            }
        }
        Ok(())
    }
}

fn empty_mesh(name: &str) -> CommandError {
    validation(format!("{name}: expected a nonempty finite triangle mesh"))
}

fn no_copy() -> CommandError {
    CommandError::new(
        ErrorCode::InternalError,
        "the session could not be copied for a read",
    )
}

/// Whether one of the named objects is hidden from both viewports and renders. The engine
/// keeps such an object as its base mesh, without its modifiers.
fn any_disabled(engine: &NativeEngine, names: &[String]) -> bool {
    let file = engine.document();
    names.iter().any(|name| {
        author::object_handle(engine, name)
            .ok()
            .and_then(|object| file.object(object.old()))
            .is_some_and(|object| object.hide_viewport && object.hide_render)
    })
}

/// Runs `read` at each of `frames`, or on the scene as it stands when there are none, with
/// those of `show` that are hidden from both viewports and renders shown for the read, so
/// that their modifiers are evaluated. The scene itself stays as it is.
pub(in crate::native_core_ops) fn at_frames_shown(
    engine: &mut NativeEngine,
    frames: Option<&[i32]>,
    show: &[String],
    mut read: impl FnMut(&NativeEngine, i32) -> Result<(), CommandError>,
) -> Result<(), CommandError> {
    match frames {
        Some(frames) => capture::at_frames_showing(engine, frames, show, read),
        None if any_disabled(engine, show) => {
            capture::at_frames_showing(engine, &[engine.frame()], show, read)
        }
        None => read(engine, engine.frame()),
    }
}

/// Makes the scene hold what instancers read from outside it, so that the engine
/// evaluates it. A collection is linked below the scene's own in one edit, whatever it
/// holds; objects no collection holds, or whose collection cannot be linked, join one by
/// one.
fn link_into_scene(engine: &mut NativeEngine, linking: &Linking) -> Result<(), CommandError> {
    let unlinked = |name: &str, reason: String| {
        invalid_state(format!(
            "'{name}' of an instanced collection cannot be evaluated: {reason}"
        ))
        .with_hint("Link the object into the scene, or name it instead of its instancer.")
    };
    let scene = engine
        .active_scene()
        .and_then(|scene| engine.ptr(scene, "master_collection"))
        .ok()
        .flatten();
    let mut singly: Vec<&Named> = Vec::new();
    for (collection, needs) in &linking.collections {
        let linked = scene.is_some_and(|scene| {
            engine
                .find(Kind::Collection, &collection.name)
                .ok()
                .filter(|found| found.old() == collection.old)
                .is_some_and(|found| engine.link_child(scene, found).is_ok())
        });
        if !linked {
            singly.extend(needs);
        }
    }
    singly.extend(&linking.objects);
    for named in singly {
        let scene =
            scene.ok_or_else(|| unlinked(&named.name, "the scene has no collection".into()))?;
        let object = author::object_handle(engine, &named.name)
            .ok()
            .filter(|found| found.old() == named.old)
            .ok_or_else(|| unlinked(&named.name, "another object has its name".into()))?;
        engine
            .link_object(scene, object)
            .map_err(|error| unlinked(&named.name, error.to_string()))?;
    }
    Ok(())
}

/// As [`at_frames_shown`] for the objects a spatial request names, with what instanced
/// collections place evaluated too. The engine evaluates only the objects its scene holds,
/// so nested instancers and members outside it, with the objects those follow, join a
/// private copy of the scene for the read.
/// Objects in `names` that have an active Geometry Nodes modifier whose tree
/// emits instances without a trailing `GeometryNodeRealizeInstances`.
fn gn_needs_realize(engine: &NativeEngine, names: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    for name in names {
        let Ok(object) = author::object_handle(engine, name) else {
            continue;
        };
        let Ok(mods) = engine.modifiers(object) else {
            continue;
        };
        let mut has_gn_instances = false;
        let mut last_is_realize = false;
        for m in mods {
            let Ok(v) = engine.value(m) else { continue };
            if v.int("modifier.mode") & 2 == 0 {
                continue;
            }
            if engine.modifier_kind(m).ok() != Some("NODES") {
                continue;
            }
            let Some(tree) = v.follow("node_group") else {
                continue;
            };
            let mut emits = false;
            let mut has_realize = false;
            for node in tree.list("nodes") {
                let idname = node.string("idname");
                if matches!(
                    idname,
                    "GeometryNodeInstanceOnPoints"
                        | "GeometryNodeCollectionInfo"
                        | "GeometryNodeObjectInfo"
                        | "GeometryNodeGeometryToInstance"
                ) {
                    emits = true;
                }
                if idname == "GeometryNodeRealizeInstances" {
                    has_realize = true;
                }
            }
            if emits {
                has_gn_instances = true;
                last_is_realize = has_realize;
            } else if has_realize {
                last_is_realize = true;
            }
        }
        if has_gn_instances && !last_is_realize {
            out.push(name.clone());
        }
    }
    out
}

/// Append a temporary `GeometryNodeRealizeInstances` modifier on `scratch` for
/// every object in `targets` so unrealized GN instances contribute to clearance.
fn attach_realize_modifiers(engine: &mut NativeEngine, targets: &[String]) -> Result<(), CommandError> {
    if targets.is_empty() {
        return Ok(());
    }
    let tree = engine
        .create_node_group("ClearanceRealize", "GeometryNodeTree")
        .map_err(|e| invalid_state(e.to_string()))?;
    engine
        .tree_interface_new_socket(tree, "Geometry", "INPUT", "NodeSocketGeometry", "")
        .map_err(|e| invalid_state(e.to_string()))?;
    engine
        .tree_interface_new_socket(tree, "Geometry", "OUTPUT", "NodeSocketGeometry", "")
        .map_err(|e| invalid_state(e.to_string()))?;
    let input = engine
        .create_node(tree, "NodeGroupInput", "Group Input")
        .map_err(|e| invalid_state(e.to_string()))?;
    let in_geo = engine
        .create_output_socket(input, "NodeSocketGeometry", "Geometry", "Geometry")
        .map_err(|e| invalid_state(e.to_string()))?;
    let realize = engine
        .create_node(tree, "GeometryNodeRealizeInstances", "Realize Instances")
        .map_err(|e| invalid_state(e.to_string()))?;
    let r_geo_in = engine
        .create_input_socket(realize, "NodeSocketGeometry", "Geometry", "Geometry")
        .map_err(|e| invalid_state(e.to_string()))?;
    let r_sel = engine
        .create_input_socket(realize, "NodeSocketBool", "Selection", "Selection")
        .map_err(|e| invalid_state(e.to_string()))?;
    engine
        .set_socket_bool(r_sel, true)
        .map_err(|e| invalid_state(e.to_string()))?;
    let r_all = engine
        .create_input_socket(realize, "NodeSocketBool", "Realize All", "Realize All")
        .map_err(|e| invalid_state(e.to_string()))?;
    engine
        .set_socket_bool(r_all, true)
        .map_err(|e| invalid_state(e.to_string()))?;
    let r_depth = engine
        .create_input_socket(realize, "NodeSocketInt", "Depth", "Depth")
        .map_err(|e| invalid_state(e.to_string()))?;
    engine
        .set_socket_int(r_depth, 0)
        .map_err(|e| invalid_state(e.to_string()))?;
    let r_norm = engine
        .create_input_socket(
            realize,
            "NodeSocketBool",
            "Preserve Normals",
            "Preserve Normals",
        )
        .map_err(|e| invalid_state(e.to_string()))?;
    engine
        .set_socket_bool(r_norm, false)
        .map_err(|e| invalid_state(e.to_string()))?;
    let r_geo_out = engine
        .create_output_socket(realize, "NodeSocketGeometry", "Geometry", "Geometry")
        .map_err(|e| invalid_state(e.to_string()))?;
    let output = engine
        .create_node(tree, "NodeGroupOutput", "Group Output")
        .map_err(|e| invalid_state(e.to_string()))?;
    let out_geo = engine
        .create_input_socket(output, "NodeSocketGeometry", "Geometry", "Geometry")
        .map_err(|e| invalid_state(e.to_string()))?;
    engine
        .create_link(tree, input, in_geo, realize, r_geo_in)
        .map_err(|e| invalid_state(e.to_string()))?;
    engine
        .create_link(tree, realize, r_geo_out, output, out_geo)
        .map_err(|e| invalid_state(e.to_string()))?;
    for name in targets {
        if let Ok(object) = author::object_handle(engine, name)
            && let Ok(m) = engine.create_modifier(object, "NODES", "ClearanceRealize")
        {
            let _ = engine.set_ptr(m, "node_group", Some(tree));
        }
    }
    Ok(())
}

/// As [`at_frames_shown`] for the objects a spatial request names, with what instanced
/// collections place evaluated too. The engine evaluates only the objects its scene holds,
/// so nested instancers and members outside it, with the objects those follow, join a
/// private copy of the scene for the read.
pub(super) fn at_frames_measured(
    engine: &mut NativeEngine,
    scene: &Scene,
    frames: Option<&[i32]>,
    names: &[String],
    mut read: impl FnMut(&NativeEngine, i32) -> Result<(), CommandError>,
) -> Result<(), CommandError> {
    let instancers: Vec<u64> = names
        .iter()
        .filter_map(|name| scene.instancer(name))
        .collect();
    let linking = if instancers.is_empty() {
        Linking::default()
    } else {
        instances::linking(engine, &instancers)?
    };
    let realize = gn_needs_realize(engine, names);
    if linking.is_empty() && realize.is_empty() {
        return at_frames_shown(engine, frames, names, read);
    }
    let mut out = None;
    // An error is how a transaction discards its candidate.
    let _ = engine.transaction(|scratch| -> Result<(), ShimError> {
        out = Some(
            link_into_scene(scratch, &linking)
                .and_then(|()| attach_realize_modifiers(scratch, &realize))
                .and_then(|()| at_frames_shown(scratch, frames, names, &mut read)),
        );
        Err(ShimError::invalid("read-only"))
    });
    out.unwrap_or_else(|| Err(no_copy()))
}
/// Millimetres per scene unit for a unit system (0: none) and its scale_length.
fn unit_mm(system: i64, scale_length: f64) -> f64 {
    let cm = if system != 0 && scale_length.is_finite() && scale_length > 0.0 {
        100.0 * scale_length
    } else {
        100.0
    };
    cm * 10.
}

fn mm_per_unit(engine: &NativeEngine) -> f64 {
    engine
        .active_scene()
        .ok()
        .and_then(|scene| engine.value(scene).ok())
        .map_or(1000.0, |scene| {
            unit_mm(
                scene.int("unit.system"),
                f64::from(scene.float("unit.scale_length")),
            )
        })
}

fn classify(signed: f64, hit: bool, contact: f64, near: f64) -> Result<&'static str, CommandError> {
    if !signed.is_finite() {
        return Err(validation("Non-finite surface distance"));
    }
    Ok(if hit {
        "INTERSECTING"
    } else if signed <= contact {
        "CONTACT"
    } else if signed <= near {
        "NEAR_GAP"
    } else {
        "DISJOINT"
    })
}

/// The gap of a signed distance: zero for a penetration, never a negative zero.
fn gap_of(signed: f64) -> f64 {
    signed.max(0.) + 0.
}

fn cancelled() -> CommandError {
    CommandError::new(ErrorCode::JobCancelled, "Clearance cancelled")
}

/// An integer as the spec validator admits one: a JSON integer, or a float without a
/// fraction.
fn integer(value: &Value) -> Option<i64> {
    // Every integral float up to 2^53 converts exactly.
    const EXACT: f64 = 9_007_199_254_740_992.0;
    value.as_i64().or_else(|| {
        value
            .as_f64()
            .filter(|n| n.fract() == 0.0 && n.abs() <= EXACT)
            .map(|n| n as i64)
    })
}

/// A frame on the timeline.
fn frame_of(value: &Value) -> Result<i32, CommandError> {
    integer(value)
        .filter(|f| (-FRAME_LIMIT..=FRAME_LIMIT).contains(f))
        .map(|f| f as i32)
        .ok_or_else(|| validation("Expected a valid integer frame"))
}

struct Request {
    names: Vec<String>,
    pairs: Vec<[usize; 2]>,
    frames: Option<Vec<i32>>,
}

impl Request {
    fn parse(p: &Value) -> Result<Self, CommandError> {
        let mut names: Vec<String> = Vec::new();
        let mut index: HashMap<String, usize> = HashMap::new();
        let mut pairs = Vec::new();
        let mut add = |pair: &Value| {
            let a = pair["a"].as_str().or_else(|| pair[0].as_str());
            let b = pair["b"].as_str().or_else(|| pair[1].as_str());
            let (Some(a), Some(b)) = (a, b) else {
                return Err(validation("Expected a and b for each pair"));
            };
            if a == b {
                return Err(validation("Expected distinct objects"));
            }
            pairs.push([a, b].map(|name| {
                *index.entry(name.to_owned()).or_insert_with(|| {
                    names.push(name.to_owned());
                    names.len() - 1
                })
            }));
            Ok(())
        };
        if let Some(value) = p.get("pairs") {
            let list = value
                .as_array()
                .ok_or_else(|| validation("Expected an array of pairs"))?;
            if p.get("a").is_some() || p.get("b").is_some() || !(1..=64).contains(&list.len()) {
                return Err(validation("Pass a,b or 1–64 pairs, not both"));
            }
            for pair in list {
                if !matches!(pair, Value::Array(v) if v.len() == 2)
                    && !matches!(pair, Value::Object(v) if v.len() == 2)
                {
                    return Err(validation("Expected {a,b} or [a,b] for each pair"));
                }
                add(pair)?;
            }
        } else {
            add(p)?;
        }

        let range = ["frame_start", "frame_end", "frame_step"]
            .iter()
            .any(|k| p.get(k).is_some());
        if (range && p.get("frames").is_some())
            || ((range || p.get("frames").is_some()) && p.get("frame").is_some())
        {
            return Err(validation("Choose frame, frames or a frame range"));
        }
        let frames = if range {
            let start = i64::from(frame_of(&p["frame_start"])?);
            let end = i64::from(frame_of(&p["frame_end"])?);
            let step = p
                .get("frame_step")
                .map_or(Some(1), integer)
                .filter(|&s| s > 0)
                .ok_or_else(|| validation("Expected positive frame_step"))?;
            // Both ends are on the timeline, so neither the span nor a frame can overflow.
            let span = end - start;
            if span < 0 || span / step >= 256 {
                return Err(validation("Expected an ascending range of 1–256 frames"));
            }
            Some(
                (0..=span / step)
                    .map(|i| (start + i * step) as i32)
                    .collect(),
            )
        } else if let Some(value) = p.get("frames") {
            let list = value
                .as_array()
                .ok_or_else(|| validation("Expected an array of frames"))?;
            if !(1..=256).contains(&list.len()) {
                return Err(validation("Expected 1–256 frames"));
            }
            Some(list.iter().map(frame_of).collect::<Result<_, _>>()?)
        } else {
            p.get("frame")
                .map(|v| frame_of(v).map(|f| vec![f]))
                .transpose()?
        };
        Ok(Self {
            names,
            pairs,
            frames,
        })
    }
}

/// A pair's measurement and the solids it was taken between.
struct Measured {
    a: Arc<Solid>,
    b: Arc<Solid>,
    result: Measurement,
}

/// One frame of a batch: the named objects' solids and each pair's measurement. A mesh that
/// did not change since the frame before keeps its solid, and a pair of two such meshes its
/// measurement.
struct Sweep<'a> {
    req: &'a Request,
    scene: &'a Scene,
    solids: Vec<Option<Arc<Solid>>>,
    measured: Vec<Option<Measured>>,
}

impl Sweep<'_> {
    fn capture(&mut self, engine: &NativeEngine) -> Result<Vec<Arc<Solid>>, CommandError> {
        let reader = Reader::new(engine, self.scene, &self.req.names)?;
        let mut out = Vec::with_capacity(self.req.names.len());
        for (name, held) in self.req.names.iter().zip(&mut self.solids) {
            let mesh = reader.object(name)?;
            let solid = match held.take().filter(|solid| solid.is(&mesh)) {
                Some(solid) => solid,
                None => Arc::new(Solid::new(mesh).ok_or_else(|| empty_mesh(name))?),
            };
            *held = Some(Arc::clone(&solid));
            out.push(solid);
        }
        Ok(out)
    }

    /// The pairs' measurements in request order; each pair is measured with the object
    /// whose name sorts first as the first surface, whichever way round it was asked.
    fn measure(
        &mut self,
        solids: &[Arc<Solid>],
        stop: &(impl Fn() -> bool + Sync),
    ) -> Result<Vec<Measurement>, CommandError> {
        let req = self.req;
        let sides: Vec<(Arc<Solid>, Arc<Solid>)> = req
            .pairs
            .iter()
            .map(|&[mut a, mut b]| {
                if req.names[a] > req.names[b] {
                    std::mem::swap(&mut a, &mut b);
                }
                (Arc::clone(&solids[a]), Arc::clone(&solids[b]))
            })
            .collect();
        let results = sides
            .par_iter()
            .zip(&self.measured)
            .map(|((x, y), held)| {
                if stop() {
                    return Err(cancelled());
                }
                Ok(match held {
                    Some(held) if Arc::ptr_eq(&held.a, x) && Arc::ptr_eq(&held.b, y) => held.result,
                    _ => solid::measure(x, y),
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        self.measured = sides
            .into_iter()
            .zip(&results)
            .map(|((a, b), &result)| Some(Measured { a, b, result }))
            .collect();
        Ok(results)
    }
}

fn batch(
    ctx: &mut NativeCommandContext<'_>,
    params: &Value,
    contact: f64,
    near: f64,
) -> Result<Value, CommandError> {
    let req = Request::parse(params)?;
    let engine = &mut *ctx.engine;
    let mm = mm_per_unit(engine);
    let scene = Scene::read(engine)?;
    let stop = crate::handlers::jobs::cancel_check();
    let mut sweep = Sweep {
        req: &req,
        scene: &scene,
        solids: req.names.iter().map(|_| None).collect(),
        measured: req.pairs.iter().map(|_| None).collect(),
    };
    let mut rows = Vec::new();
    let mut worst: Option<(f64, bool, i32, usize, &str)> = None;
    let mut failing: Vec<i32> = Vec::new();
    let at = |engine: &NativeEngine, frame: i32| -> Result<(), CommandError> {
        if stop() {
            return Err(cancelled());
        }
        let solids = sweep.capture(engine)?;
        crate::phases::start();
        let results = sweep.measure(&solids, &stop);
        crate::phases::stop();
        for (pair, (distance, _, _, hit)) in results?.into_iter().enumerate() {
            let signed = distance * mm;
            let state = classify(signed, hit, contact, near)?;
            if hit && !failing.contains(&frame) {
                failing.push(frame);
            }
            if worst.is_none_or(|(d, h, ..)| if hit == h { signed < d } else { hit }) {
                worst = Some((signed, hit, frame, pair, state));
            }
            rows.push(json!({
                "frame": frame,
                "pair": pair,
                "state": state,
                "signed_distance_mm": signed,
                "gap_mm": gap_of(signed),
            }));
        }
        Ok(())
    };
    at_frames_measured(engine, &scene, req.frames.as_deref(), &req.names, at)?;
    let (signed, _, frame, pair, state) =
        worst.ok_or_else(|| validation("Empty clearance batch"))?;
    let pairs: Vec<[&String; 2]> = req
        .pairs
        .iter()
        .map(|&[a, b]| [&req.names[a], &req.names[b]])
        .collect();
    Ok(json!({
        "pairs": pairs,
        "gpu": [],
        "worst_frame": frame,
        "worst_pair": pair,
        "worst_state": state,
        "min_distance_mm": gap_of(signed),
        "failing_frames": failing,
        "results": rows,
    }))
}

fn handle_clearance(
    ctx: &mut NativeCommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    let contact = params["contact_mm"].as_f64().unwrap_or(0.5);
    let near = params["near_gap_mm"].as_f64().unwrap_or(5.);
    if near < contact {
        return Err(validation("near_gap_mm must be at least contact_mm"));
    }
    if ["pairs", "frames", "frame_start", "frame_end", "frame_step"]
        .iter()
        .any(|k| params.get(k).is_some())
    {
        return batch(ctx, params, contact, near);
    }
    let a = str_param(params, "a").unwrap_or_default();
    let b = str_param(params, "b").unwrap_or_default();
    if a == b {
        return Err(validation("Expected distinct objects"));
    }
    let frame = params.get("frame").map(frame_of).transpose()?;
    // The surfaces are always measured in name order, so the witnesses of a minimum reached
    // at several places do not depend on which object the request names first.
    let names = [a.min(b).to_string(), a.max(b).to_string()];
    let scene = Scene::read(ctx.engine)?;
    let mut read = None;
    at_frames_measured(
        ctx.engine,
        &scene,
        frame.as_ref().map(std::slice::from_ref),
        &names,
        |engine, _| {
            let reader = Reader::new(engine, &scene, &names)?;
            let solid =
                |name: &str| Solid::new(reader.object(name)?).ok_or_else(|| empty_mesh(name));
            read = Some((solid(&names[0])?, solid(&names[1])?, mm_per_unit(engine)));
            Ok(())
        },
    )?;
    let (x, y, mm) = read.ok_or_else(no_copy)?;
    crate::phases::start();
    let (distance, p, q, hit) = solid::measure(&x, &y);
    crate::phases::stop();
    let (p, q) = if a < b { (p, q) } else { (q, p) };
    let signed = distance * mm;
    let state = classify(signed, hit, contact, near)?;
    if !(p.is_finite() && q.is_finite()) {
        return Err(validation("Non-finite surface distance"));
    }
    Ok(json!({
        "a": a,
        "b": b,
        "gap_mm": gap_of(signed),
        "signed_distance_mm": signed,
        "state": state,
        "closest_a": p.to_array(),
        "closest_b": q.to_array(),
    }))
}

pub fn register(reg: &mut NativeRegistry) {
    reg.register("spatial.clearance", handle_clearance);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_core_ops::testkit::Harness;
    use std::f64::consts::{FRAC_PI_4, PI, SQRT_2};

    fn place(h: &mut Harness, name: &str, geometry: &author::MeshGeometry, at: V3) {
        let made = author::create_mesh_object(&mut h.engine, name, geometry, Some(at)).unwrap();
        assert_eq!(made, name);
    }

    fn cubes(spots: &[(&str, V3)]) -> Harness {
        let mut h = Harness::empty();
        for &(name, at) in spots {
            place(&mut h, name, &author::cube(0.5), at);
        }
        h
    }

    /// A square sheet of side 2 in the plane spanned by two axes.
    fn sheet(u: usize, v: usize) -> author::MeshGeometry {
        let corner = |a: f32, b: f32| {
            let mut p = [0.0; 3];
            p[u] = a;
            p[v] = b;
            p
        };
        author::from_polygons(
            &[
                corner(-1.0, -1.0),
                corner(1.0, -1.0),
                corner(1.0, 1.0),
                corner(-1.0, 1.0),
            ],
            &[vec![0, 1, 2, 3]],
        )
    }

    fn point(value: &Value) -> V3 {
        let numbers: Vec<f64> = value
            .as_array()
            .unwrap()
            .iter()
            .map(|n| n.as_f64().unwrap())
            .collect();
        numbers.try_into().unwrap()
    }

    fn mm(value: &Value) -> f64 {
        value.as_f64().unwrap()
    }

    fn pair(h: &mut Harness) -> Value {
        h.ok("spatial.clearance", json!({"a": "A", "b": "B"}))
    }

    #[test]
    fn facing_cubes_report_the_exact_gap() {
        for (g, state) in [(0.5, "DISJOINT"), (0.01, "DISJOINT"), (1e-4, "CONTACT")] {
            let mut h = cubes(&[("A", [0.0; 3]), ("B", [1.0 + g, 0.0, 0.0])]);
            let out = pair(&mut h);
            // The location is stored in single precision.
            let near_face = f64::from((1.0 + g) as f32) - 0.5;
            assert!((mm(&out["gap_mm"]) - (near_face - 0.5) * 1000.0).abs() < 1e-6);
            assert!((mm(&out["gap_mm"]) - 1000.0 * g).abs() < 1e-4, "{out}");
            assert_eq!(out["signed_distance_mm"], out["gap_mm"]);
            assert_eq!(out["state"], state);
            assert_eq!((&out["a"], &out["b"]), (&json!("A"), &json!("B")));
            let (on_a, on_b) = (point(&out["closest_a"]), point(&out["closest_b"]));
            assert!((on_a[0] - 0.5).abs() < 1e-12 && (on_b[0] - near_face).abs() < 1e-12);
            for k in 1..3 {
                assert!(on_a[k].abs() <= 0.5 && (on_a[k] - on_b[k]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn a_rotated_cube_is_measured_from_its_edge() {
        let mut h = cubes(&[("A", [0.0; 3]), ("B", [2.0, 0.0, 0.0])]);
        author::set_transform(&mut h.engine, "B", None, Some([0.0, 0.0, FRAC_PI_4]), None).unwrap();
        let edge = 2.0 - 0.5 * SQRT_2;
        let out = pair(&mut h);
        assert!(
            (mm(&out["gap_mm"]) - (edge - 0.5) * 1000.0).abs() < 1e-3,
            "{out}"
        );
        let (on_a, on_b) = (point(&out["closest_a"]), point(&out["closest_b"]));
        assert!((on_a[0] - 0.5).abs() < 1e-9 && (on_b[0] - edge).abs() < 1e-6);
        assert!(on_a[1].abs() < 1e-6 && on_b[1].abs() < 1e-6);
        assert!((on_a[2] - on_b[2]).abs() < 1e-9);

        // Asked the other way round, each witness stays on its own object.
        let swapped = h.ok("spatial.clearance", json!({"a": "B", "b": "A"}));
        assert_eq!(swapped["gap_mm"], out["gap_mm"]);
        assert_eq!(swapped["closest_a"], out["closest_b"]);
        assert_eq!(swapped["closest_b"], out["closest_a"]);
    }

    #[test]
    fn spheres_are_apart_by_their_tessellated_surfaces() {
        let mut h = Harness::empty();
        let sphere = author::uv_sphere(1.0, 32, 16);
        place(&mut h, "A", &sphere, [0.0; 3]);
        place(&mut h, "B", &sphere, [3.0, 0.0, 0.0]);
        let out = pair(&mut h);
        // Facets lie inside the sphere by at most the sagitta of half a step each way.
        let sagitta = 1.0 - (PI / 32.0).cos().powi(2);
        let gap = mm(&out["gap_mm"]);
        assert!(
            gap > 1000.0 - 1e-3 && gap < 1000.0 * (1.0 + 2.0 * sagitta),
            "{gap}"
        );
        assert_eq!(out["state"], "DISJOINT");
    }

    #[test]
    fn convex_solids_that_overlap_report_their_penetration() {
        let mut h = cubes(&[("A", [0.0; 3]), ("B", [0.75, 0.0, 0.0])]);
        let out = pair(&mut h);
        assert_eq!(out["state"], "INTERSECTING");
        assert_eq!(mm(&out["gap_mm"]), 0.0);
        assert!(
            (mm(&out["signed_distance_mm"]) + 250.0).abs() < 1e-6,
            "{out}"
        );

        // Faces that only touch are contact.
        let mut h = cubes(&[("A", [0.0; 3]), ("B", [1.0, 0.0, 0.0])]);
        let out = pair(&mut h);
        assert_eq!(out["state"], "CONTACT");
        assert_eq!(
            (mm(&out["gap_mm"]), mm(&out["signed_distance_mm"])),
            (0.0, 0.0)
        );

        // A cube inside a cube: the depth is the shortest way out.
        let mut h = Harness::empty();
        place(&mut h, "A", &author::cube(1.0), [0.0; 3]);
        place(&mut h, "B", &author::cube(0.25), [0.0; 3]);
        let out = pair(&mut h);
        assert_eq!(out["state"], "INTERSECTING");
        assert!(
            (mm(&out["signed_distance_mm"]) + 1250.0).abs() < 1e-6,
            "{out}"
        );
    }

    #[test]
    fn dense_solids_cross_or_contain() {
        let mut h = Harness::empty();
        place(&mut h, "A", &author::uv_sphere(1.0, 24, 12), [0.0; 3]);
        place(&mut h, "B", &author::cube(0.5), [1.2, 0.0, 0.0]);
        let out = pair(&mut h);
        assert_eq!(out["state"], "INTERSECTING");
        assert_eq!(mm(&out["gap_mm"]), 0.0);
        let depth = -mm(&out["signed_distance_mm"]);
        assert!(depth > 0.0 && depth < 300.0, "{out}");
        assert_eq!(out["closest_a"], out["closest_b"]);

        // Apart, yet one inside the other: the depth of the inner one's corner.
        author::set_location(&mut h.engine, "B", [0.0; 3]).unwrap();
        author::set_transform(&mut h.engine, "B", None, None, Some([0.4; 3])).unwrap();
        let out = pair(&mut h);
        assert_eq!(out["state"], "INTERSECTING");
        let corner = 1.0 - 0.2 * 3f64.sqrt();
        let depth = -mm(&out["signed_distance_mm"]) / 1000.0;
        assert!(depth > corner - 0.02 && depth < corner + 1e-6, "{out}");

        // The factory cube's corners are split along its UV seams; it still encloses.
        let mut h = Harness::factory();
        place(&mut h, "Ball", &author::uv_sphere(0.3, 12, 6), [0.0; 3]);
        let out = h.ok("spatial.clearance", json!({"a": "Ball", "b": "Cube"}));
        assert_eq!(out["state"], "INTERSECTING");
        assert!(mm(&out["signed_distance_mm"]) < -600.0, "{out}");
    }

    #[test]
    fn open_sheets_cross_without_a_depth() {
        let mut h = Harness::empty();
        place(&mut h, "A", &sheet(0, 1), [0.0; 3]);
        place(&mut h, "B", &sheet(0, 2), [0.1, 0.2, 0.3]);
        let out = pair(&mut h);
        assert_eq!(out["state"], "INTERSECTING");
        assert_eq!(
            (mm(&out["gap_mm"]), mm(&out["signed_distance_mm"])),
            (0.0, 0.0)
        );
        let on = point(&out["closest_a"]);
        assert_eq!(out["closest_a"], out["closest_b"]);
        assert!((on[1] - f64::from(0.2f32)).abs() < 1e-9 && on[2].abs() < 1e-9);

        // Parallel sheets are simply apart.
        let mut h = Harness::empty();
        place(&mut h, "A", &sheet(0, 1), [0.0; 3]);
        place(&mut h, "B", &sheet(0, 1), [0.5, 0.0, 0.3]);
        let out = pair(&mut h);
        assert_eq!(out["state"], "DISJOINT");
        assert!((mm(&out["gap_mm"]) - 300.0).abs() < 1e-4);
    }

    #[test]
    fn a_fold_through_a_sheet_along_its_own_edge_intersects() {
        // Two strips joined along the X axis, which lies in the upright sheet's plane: no
        // triangle of the strips straddles that plane, the fold as a whole does.
        let strips = author::from_polygons(
            &[
                [-1.0, -1.0, 0.0],
                [1.0, -1.0, 0.0],
                [1.0, 0.0, 0.0],
                [-1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [-1.0, 1.0, 0.0],
            ],
            &[vec![0, 1, 2, 3], vec![3, 2, 4, 5]],
        );
        let mut h = Harness::empty();
        place(&mut h, "A", &strips, [0.0; 3]);
        place(&mut h, "B", &sheet(0, 2), [0.0; 3]);
        let out = pair(&mut h);
        assert_eq!(out["state"], "INTERSECTING", "{out}");
        assert_eq!(mm(&out["signed_distance_mm"]), 0.0);
        let on = point(&out["closest_a"]);
        assert!(on[1].abs() < 1e-12 && on[2].abs() < 1e-12 && on[0].abs() <= 1.0);
    }

    #[test]
    fn a_solid_on_a_floor_is_contact_and_sunk_into_it_intersects() {
        let mut h = Harness::empty();
        let floor = author::from_polygons(
            &[
                [-5.0, -5.0, 0.0],
                [5.0, -5.0, 0.0],
                [5.0, 5.0, 0.0],
                [-5.0, 5.0, 0.0],
            ],
            &[vec![0, 1, 2, 3]],
        );
        place(&mut h, "A", &floor, [0.0; 3]);
        place(&mut h, "B", &author::cube(0.5), [0.25, 0.75, 0.5]);
        let out = pair(&mut h);
        assert_eq!(out["state"], "CONTACT", "{out}");
        assert_eq!(mm(&out["signed_distance_mm"]), 0.0);

        author::set_location(&mut h.engine, "B", [0.25, 0.75, 0.25]).unwrap();
        let out = pair(&mut h);
        assert_eq!(out["state"], "INTERSECTING", "{out}");
        let depth = -mm(&out["signed_distance_mm"]);
        assert!(depth > 0.0 && depth <= 250.0 + 1e-6, "{out}");
    }

    #[test]
    fn hidden_objects_are_measured() {
        let mut h = cubes(&[("A", [0.0; 3]), ("B", [1.5, 0.0, 0.0])]);
        let b = author::object_handle(&h.engine, "B").unwrap();
        for flag in ["hide_viewport", "hide_render"] {
            h.engine.set_json(b, flag, json!(true)).unwrap();
        }
        let out = pair(&mut h);
        assert!((mm(&out["gap_mm"]) - 500.0).abs() < 1e-6, "{out}");
        let out = h.ok("spatial.section", json!({"object": "B"}));
        assert!((out["area"].as_f64().unwrap() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn thresholds_name_the_state() {
        let mut h = cubes(&[("A", [0.0; 3]), ("B", [1.01, 0.0, 0.0])]);
        let state = |h: &mut Harness, extra: Value| {
            let mut params = json!({"a": "A", "b": "B"});
            params.as_object_mut().unwrap().extend(
                extra
                    .as_object()
                    .unwrap()
                    .iter()
                    .map(|(k, v)| (k.clone(), v.clone())),
            );
            h.ok("spatial.clearance", params)["state"].clone()
        };
        assert_eq!(state(&mut h, json!({})), "DISJOINT");
        assert_eq!(state(&mut h, json!({"near_gap_mm": 20})), "NEAR_GAP");
        assert_eq!(
            state(&mut h, json!({"contact_mm": 10, "near_gap_mm": 20})),
            "CONTACT"
        );
        let err = h.err(
            "spatial.clearance",
            json!({"a": "A", "b": "B", "contact_mm": 2, "near_gap_mm": 1}),
        );
        assert_eq!(err.code, ErrorCode::ValidationError);
        assert_eq!(err.message, "near_gap_mm must be at least contact_mm");
    }

    #[test]
    fn every_pair_is_measured_in_request_order() {
        let mut h = cubes(&[
            ("A", [0.0; 3]),
            ("B", [2.0, 0.0, 0.0]),
            ("C", [0.0, 3.0, 0.0]),
        ]);
        let frame = h.engine.frame();
        let out = h.ok(
            "spatial.clearance",
            json!({"pairs": [["A", "B"], {"a": "A", "b": "C"}, ["C", "B"]]}),
        );
        assert_eq!(out["pairs"], json!([["A", "B"], ["A", "C"], ["C", "B"]]));
        let rows = out["results"].as_array().unwrap();
        assert_eq!(rows.len(), 3);
        for (index, (row, gap)) in rows
            .iter()
            .zip([1000.0, 2000.0, 1000.0 * 5f64.sqrt()])
            .enumerate()
        {
            assert_eq!(
                (&row["frame"], &row["pair"]),
                (&json!(frame), &json!(index))
            );
            assert!((mm(&row["gap_mm"]) - gap).abs() < 1e-6, "{row}");
            assert_eq!(row["signed_distance_mm"], row["gap_mm"]);
            assert_eq!(row["state"], "DISJOINT");
        }
        assert_eq!(out["worst_frame"], json!(frame));
        assert_eq!(out["worst_pair"], 0);
        assert_eq!(out["worst_state"], "DISJOINT");
        assert_eq!(mm(&out["min_distance_mm"]), 1000.0);
        assert_eq!(out["failing_frames"], json!([]));
        assert_eq!(out["gpu"], json!([]));
    }

    /// A at the origin, C beside it, and B moving from x = 3 at frame 1 into A at frame 11.
    fn approach() -> Harness {
        let mut h = cubes(&[
            ("A", [0.0; 3]),
            ("B", [3.0, 0.0, 0.0]),
            ("C", [0.0, 3.0, 0.0]),
        ]);
        let b = author::object_handle(&h.engine, "B").unwrap();
        h.engine
            .keyframe_insert(b, "location", -1, Some(1.0))
            .unwrap();
        author::set_location(&mut h.engine, "B", [0.75, 0.0, 0.0]).unwrap();
        h.engine
            .keyframe_insert(b, "location", -1, Some(11.0))
            .unwrap();
        h.engine.frame_set(1).unwrap();
        h
    }

    #[test]
    fn frames_give_rows_and_the_worst_of_them() {
        let mut h = approach();
        let before = h.engine.exact_save().to_vec();
        let out = h.ok(
            "spatial.clearance",
            json!({"pairs": [["A", "B"], ["C", "A"]], "frames": [1, 6, 11]}),
        );
        let rows = out["results"].as_array().unwrap();
        let keys: Vec<(i64, i64)> = rows
            .iter()
            .map(|row| {
                (
                    row["frame"].as_i64().unwrap(),
                    row["pair"].as_i64().unwrap(),
                )
            })
            .collect();
        assert_eq!(keys, [(1, 0), (1, 1), (6, 0), (6, 1), (11, 0), (11, 1)]);
        assert!((mm(&rows[0]["gap_mm"]) - 2000.0).abs() < 1e-6);
        let middle = mm(&rows[2]["gap_mm"]);
        assert!(middle > 0.0 && middle < 2000.0, "{middle}");
        assert_eq!(rows[4]["state"], "INTERSECTING");
        assert!((mm(&rows[4]["signed_distance_mm"]) + 250.0).abs() < 1e-3);
        assert_eq!(mm(&rows[4]["gap_mm"]), 0.0);
        for static_pair in [&rows[1], &rows[3], &rows[5]] {
            assert!((mm(&static_pair["gap_mm"]) - 2000.0).abs() < 1e-6);
        }
        assert_eq!(out["failing_frames"], json!([11]));
        assert_eq!(
            (&out["worst_frame"], &out["worst_pair"]),
            (&json!(11), &json!(0))
        );
        assert_eq!(out["worst_state"], "INTERSECTING");
        assert_eq!(mm(&out["min_distance_mm"]), 0.0);

        // The same frames as a range, and the last of them alone.
        let range = h.ok(
            "spatial.clearance",
            json!({"pairs": [["A", "B"], ["C", "A"]], "frame_start": 1, "frame_end": 11, "frame_step": 5}),
        );
        assert_eq!(range["results"], out["results"]);
        let last = h.ok(
            "spatial.clearance",
            json!({"a": "A", "b": "B", "frame": 11}),
        );
        assert_eq!(last["state"], "INTERSECTING");
        assert_eq!(last["signed_distance_mm"], rows[4]["signed_distance_mm"]);
        let now = pair(&mut h);
        assert!((mm(&now["gap_mm"]) - 2000.0).abs() < 1e-6);

        assert_eq!(h.engine.frame(), 1);
        assert_eq!(h.engine.exact_save(), before.as_slice());
    }

    #[test]
    fn requests_that_cannot_be_measured_are_refused() {
        let mut h = approach();
        place(
            &mut h,
            "Bare",
            &author::from_polygons(&[[0.0; 3]], &[]),
            [9.0, 0.0, 0.0],
        );
        let before = h.engine.exact_save().to_vec();
        for (params, message) in [
            (json!({"a": "A", "b": "Nope"}), "Unknown object: Nope"),
            (
                json!({"a": "A", "b": "Nope", "frame": 6}),
                "Unknown object: Nope",
            ),
            (json!({"a": "A", "b": "A"}), "Expected distinct objects"),
            (
                json!({"pairs": [["A", "B"], ["B", "B"]]}),
                "Expected distinct objects",
            ),
            (
                json!({"pairs": [["A", "Nope"]], "frames": [1, 6]}),
                "Unknown object: Nope",
            ),
            (
                json!({"a": "A", "b": "B", "frame": 1, "frames": [1]}),
                "Choose frame, frames or a frame range",
            ),
            (
                json!({"a": "A", "b": "B", "frame_start": 1}),
                "Expected a valid integer frame",
            ),
            (
                json!({"a": "A", "b": "B", "frame_start": 5, "frame_end": 1}),
                "Expected an ascending range of 1–256 frames",
            ),
            (
                json!({"a": "A", "b": "Bare"}),
                "Bare: expected a nonempty finite triangle mesh",
            ),
        ] {
            let err = h.err("spatial.clearance", params.clone());
            assert_eq!(err.code, ErrorCode::ValidationError, "{params}");
            assert_eq!(err.message, message, "{params}");
        }
        assert_eq!(h.engine.frame(), 1);
        assert_eq!(h.engine.exact_save(), before.as_slice());

        // Objects stand for themselves: the request has no hierarchy options.
        let err = h.err(
            "spatial.clearance",
            json!({"a": "A", "b": "B", "include_children": true}),
        );
        assert_eq!(err.code, ErrorCode::ValidationError);

        let mut h = Harness::factory();
        let err = h.err("spatial.clearance", json!({"a": "Cube", "b": "Camera"}));
        assert_eq!(err.code, ErrorCode::ValidationError);
        assert_eq!(
            err.message,
            "Camera: Expected a mesh or collection instance"
        );
    }

    #[test]
    fn scene_units_scale_millimetres() {
        assert_eq!(unit_mm(0, 0.001), 1000.0);
        assert_eq!(unit_mm(1, 1.0), 1000.0);
        assert!((unit_mm(1, 0.001) - 1.0).abs() < 1e-12);
        assert!((unit_mm(2, 0.3048) - 304.8).abs() < 1e-9);
        assert_eq!(unit_mm(1, 0.0), 1000.0);
        assert_eq!(unit_mm(1, f64::NAN), 1000.0);
        assert_eq!(mm_per_unit(&Harness::factory().engine), 1000.0);
    }

    /// A subdivided factory cube, hidden from viewports and renders, and a small cube that
    /// reaches into a corner of its cage but not into the rounded surface.
    fn disabled_subdivided_cube() -> Harness {
        let mut h = Harness::factory();
        let cube = author::object_handle(&h.engine, "Cube").unwrap();
        h.engine
            .create_modifier(cube, "SUBSURF", "Subdivision")
            .unwrap();
        for flag in ["hide_viewport", "hide_render"] {
            h.engine.set_json(cube, flag, json!(true)).unwrap();
        }
        place(&mut h, "Probe", &author::cube(0.25), [0.9, 0.9, 0.9]);
        h
    }

    #[test]
    fn a_disabled_object_is_measured_with_its_modifiers() {
        let mut h = disabled_subdivided_cube();
        let before = h.engine.exact_save().to_vec();
        let out = h.ok("spatial.clearance", json!({"a": "Cube", "b": "Probe"}));
        assert_eq!(out["state"], "DISJOINT", "{out}");
        assert!(mm(&out["gap_mm"]) > 50.0, "{out}");
        let at = h.ok(
            "spatial.clearance",
            json!({"a": "Probe", "b": "Cube", "frame": 7}),
        );
        assert_eq!(at["gap_mm"], out["gap_mm"]);
        let batch = h.ok(
            "spatial.clearance",
            json!({"pairs": [["Cube", "Probe"]], "frames": [1, 2]}),
        );
        for row in batch["results"].as_array().unwrap() {
            assert_eq!(row["gap_mm"], out["gap_mm"], "{row}");
        }
        let now = h.ok("spatial.clearance", json!({"pairs": [["Cube", "Probe"]]}));
        assert_eq!(now["results"][0]["gap_mm"], out["gap_mm"]);

        for params in [
            json!({"object": "Cube"}),
            json!({"object": "Cube", "frame": 7}),
        ] {
            let cut = h.ok("spatial.section", params);
            let area = cut["area"].as_f64().unwrap();
            assert!(area > 2.0 && area < 3.9, "{cut}");
        }
        assert_eq!(h.engine.exact_save(), before.as_slice());
    }

    /// Sets the flag that makes an empty instance its collection. The engine has no property
    /// for it, so it is written into the saved file.
    fn instancing(h: &mut Harness, names: &[&str]) {
        let all = h.engine.document().as_bytes();
        let mut bytes = all.to_vec();
        for name in names {
            let object = author::object_handle(&h.engine, name).unwrap();
            let field = h.engine.value(object).unwrap().field("transflag").unwrap();
            let at = field.bytes().as_ptr() as usize - all.as_ptr() as usize;
            bytes[at..at + 2].copy_from_slice(&256i16.to_le_bytes());
        }
        h.engine = NativeEngine::from_bytes(&bytes).unwrap();
    }

    /// A collection holding `members`, which leave the scene.
    fn group(h: &mut Harness, name: &str, members: &[&str]) {
        let scene = h.engine.active_scene().unwrap();
        let master = h.engine.ptr(scene, "master_collection").unwrap().unwrap();
        let group = h.engine.create(Kind::Collection, name).unwrap();
        for member in members {
            let object = author::object_handle(&h.engine, member).unwrap();
            h.engine.link_object(group, object).unwrap();
            h.engine.unlink_object(master, object).unwrap();
        }
    }

    /// An empty in the scene that points at a collection.
    fn empty(h: &mut Harness, name: &str, collection: &str, at: V3) {
        let collection = h.engine.find(Kind::Collection, collection).unwrap();
        let object = h.engine.create_object(name, None).unwrap();
        h.engine
            .set_ptr(object, "instance_collection", Some(collection))
            .unwrap();
        h.engine.set_json(object, "location", json!(at)).unwrap();
    }

    #[test]
    fn a_collection_instance_is_measured_where_it_stands() {
        let mut h = cubes(&[("Member", [5.0, 0.0, 0.0]), ("Wall", [7.0, 0.0, 3.0])]);
        group(&mut h, "Group", &["Member"]);
        empty(&mut h, "Inst", "Group", [0.0, 0.0, 3.0]);
        instancing(&mut h, &["Inst"]);
        let before = h.engine.exact_save().to_vec();
        let out = h.ok("spatial.clearance", json!({"a": "Inst", "b": "Wall"}));
        assert!((mm(&out["gap_mm"]) - 1000.0).abs() < 1e-6, "{out}");
        assert!((point(&out["closest_a"])[0] - 5.5).abs() < 1e-9);
        let cut = h.ok("spatial.section", json!({"object": "Inst", "value": 3}));
        assert!((cut["area"].as_f64().unwrap() - 1.0).abs() < 1e-9, "{cut}");
        assert_eq!(cut["bounds_2d"], json!([4.5, -0.5, 5.5, 0.5]));
        assert_eq!(h.engine.exact_save(), before.as_slice());
    }
    fn key_location(h: &mut Harness, name: &str, frame: f64, at: V3) {
        let object = author::object_handle(&h.engine, name).unwrap();
        author::set_location(&mut h.engine, name, at).unwrap();
        h.engine
            .keyframe_insert(object, "location", -1, Some(frame))
            .unwrap();
    }

    #[test]
    fn instances_follow_offsets_nesting_and_frames() {
        let mut h = cubes(&[("Member", [5.0, 0.0, 0.0]), ("Wall", [9.0, 2.0, 3.0])]);
        group(&mut h, "Group", &["Member"]);
        let inner = h.engine.find(Kind::Collection, "Group").unwrap();
        h.engine
            .set_json(inner, "instance_offset", json!([1.0, 0.0, 0.0]))
            .unwrap();
        empty(&mut h, "Inner", "Group", [0.0, 2.0, 0.0]);
        group(&mut h, "Outer", &["Inner"]);
        empty(&mut h, "Top", "Outer", [0.0, 0.0, 3.0]);
        key_location(&mut h, "Top", 11.0, [2.0, 0.0, 3.0]);
        key_location(&mut h, "Top", 1.0, [0.0, 0.0, 3.0]);
        h.engine.frame_set(1).unwrap();
        instancing(&mut h, &["Inner", "Top"]);
        let before = h.engine.exact_save().to_vec();

        // Top, then Inner, then the collection's offset, then the member's own place.
        let out = h.ok("spatial.clearance", json!({"a": "Wall", "b": "Top"}));
        assert!((mm(&out["gap_mm"]) - 4000.0).abs() < 1e-6, "{out}");
        assert!((point(&out["closest_b"])[0] - 4.5).abs() < 1e-9);
        let later = h.ok(
            "spatial.clearance",
            json!({"a": "Wall", "b": "Top", "frame": 11}),
        );
        assert!((mm(&later["gap_mm"]) - 2000.0).abs() < 1e-6, "{later}");
        let batch = h.ok(
            "spatial.clearance",
            json!({"pairs": [["Top", "Wall"]], "frames": [1, 11]}),
        );
        let gaps: Vec<f64> = batch["results"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| mm(&row["gap_mm"]))
            .collect();
        assert!((gaps[0] - 4000.0).abs() < 1e-6 && (gaps[1] - 2000.0).abs() < 1e-6);
        let cut = h.ok(
            "spatial.section",
            json!({"object": "Top", "value": 3, "frame": 11}),
        );
        assert_eq!(cut["bounds_2d"], json!([5.5, 1.5, 6.5, 2.5]));

        // A nested instancer is not a scene object, and a member is not one either.
        for name in ["Inner", "Member"] {
            let err = h.err("spatial.clearance", json!({"a": name, "b": "Wall"}));
            assert_eq!(err.message, format!("Unknown object: {name}"));
        }
        assert_eq!(h.engine.frame(), 1);
        assert_eq!(h.engine.exact_save(), before.as_slice());
    }

    #[test]
    fn instanced_members_are_evaluated_with_their_modifiers() {
        let mut h = cubes(&[("Member", [0.0; 3]), ("Block", [0.0, 5.0, 0.0])]);
        for name in ["Member", "Block"] {
            let object = author::object_handle(&h.engine, name).unwrap();
            h.engine
                .create_modifier(object, "SUBSURF", "Subdivision")
                .unwrap();
        }
        // Member leaves the scene; Block stays in it and is instanced as well.
        group(&mut h, "Group", &["Member"]);
        let shared = h.engine.create(Kind::Collection, "Shared").unwrap();
        let block = author::object_handle(&h.engine, "Block").unwrap();
        h.engine.link_object(shared, block).unwrap();
        empty(&mut h, "Inst", "Group", [3.0, 0.0, 0.0]);
        empty(&mut h, "Copy", "Shared", [3.0, 0.0, 0.0]);
        instancing(&mut h, &["Inst", "Copy"]);
        let before = h.engine.exact_save().to_vec();
        let direct = h.ok("spatial.section", json!({"object": "Block"}));
        let rounded = direct["area"].as_f64().unwrap();
        assert!(rounded > 0.5 && rounded < 0.98, "{direct}");
        for (name, centre) in [("Inst", [3.0, 0.0]), ("Copy", [3.0, 5.0])] {
            for params in [json!({"object": name}), json!({"object": name, "frame": 3})] {
                let cut = h.ok("spatial.section", params);
                assert!(
                    (cut["area"].as_f64().unwrap() - rounded).abs() < 1e-9,
                    "{cut}"
                );
                let bounds = cut["bounds_2d"].as_array().unwrap();
                let middle = |lo: usize| {
                    (bounds[lo].as_f64().unwrap() + bounds[lo + 2].as_f64().unwrap()) / 2.0
                };
                assert!(
                    (middle(0) - centre[0]).abs() < 1e-6 && (middle(1) - centre[1]).abs() < 1e-6
                );
            }
        }
        let out = h.ok("spatial.clearance", json!({"a": "Copy", "b": "Inst"}));
        assert!(
            mm(&out["gap_mm"]) > 4000.0 && mm(&out["gap_mm"]) < 4400.0,
            "{out}"
        );
        assert_eq!(h.engine.exact_save(), before.as_slice());

        // A member hidden from renders is not instanced.
        let member = author::object_handle(&h.engine, "Member").unwrap();
        h.engine
            .set_json(member, "hide_render", json!(true))
            .unwrap();
        let err = h.err("spatial.section", json!({"object": "Inst"}));
        assert_eq!(err.code, ErrorCode::ValidationError);
        assert_eq!(
            err.message,
            "Inst: expected a nonempty finite triangle mesh"
        );
    }

    #[test]
    fn instancers_that_cannot_be_expanded_are_refused() {
        let mut h = cubes(&[("Member", [5.0, 0.0, 0.0]), ("Wall", [9.0, 0.0, 0.0])]);
        group(&mut h, "Group", &["Member"]);
        // Points at a collection without being set to instance it.
        empty(&mut h, "Unset", "Group", [0.0; 3]);
        // Two that instance the collection they are both in: each places itself and the
        // other, and so on without end.
        for name in ["Loop", "Twin"] {
            empty(&mut h, name, "Group", [0.0, 0.0, 1.0]);
            let (inside, looped) = (
                h.engine.find(Kind::Collection, "Group").unwrap(),
                author::object_handle(&h.engine, name).unwrap(),
            );
            h.engine.link_object(inside, looped).unwrap();
        }
        // Set to instance, with nothing to instance.
        h.engine.create_object("Bare", None).unwrap();
        instancing(&mut h, &["Loop", "Twin", "Bare"]);
        let before = h.engine.exact_save().to_vec();
        for (name, message) in [
            ("Unset", "Unset: Expected a mesh or collection instance"),
            ("Loop", "Loop: Recursive collection instance"),
            ("Twin", "Twin: Recursive collection instance"),
            ("Bare", "Bare: collection instance 'Bare' has no collection"),
        ] {
            for params in [
                json!({"a": name, "b": "Wall"}),
                json!({"pairs": [["Wall", name]], "frames": [1, 2]}),
            ] {
                let err = h.err("spatial.clearance", params);
                assert_eq!(err.code, ErrorCode::ValidationError, "{name}");
                assert_eq!(err.message, message);
            }
            let err = h.err("spatial.section", json!({"object": name, "frame": 2}));
            assert_eq!(err.message, message);
        }
        assert_eq!(h.engine.exact_save(), before.as_slice());
    }

    #[test]
    fn nested_instancers_multiply_what_they_place() {
        // Each level instances the next twice, side by side: 2^4 copies of one cube in a row.
        let mut h = cubes(&[("Member", [0.0; 3])]);
        group(&mut h, "Level 4", &["Member"]);
        let mut empties = vec!["Top".to_string()];
        for level in (0..4).rev() {
            let below = format!("Level {}", level + 1);
            let pair = [format!("Left {level}"), format!("Right {level}")];
            let step = 2.0 * f64::from(1 << (3 - level));
            empty(&mut h, &pair[0], &below, [0.0; 3]);
            empty(&mut h, &pair[1], &below, [0.0, step, 0.0]);
            group(&mut h, &format!("Level {level}"), &[&pair[0], &pair[1]]);
            empties.extend(pair);
        }
        empty(&mut h, "Top", "Level 0", [0.0; 3]);
        let names: Vec<&str> = empties.iter().map(String::as_str).collect();
        instancing(&mut h, &names);
        let cut = h.ok("spatial.section", json!({"object": "Top"}));
        assert_eq!(cut["loops"].as_array().unwrap().len(), 16);
        assert!((cut["area"].as_f64().unwrap() - 16.0).abs() < 1e-9, "{cut}");
        assert_eq!(cut["bounds_2d"], json!([-0.5, -0.5, 0.5, 30.5]));

        // Every one of the sixteen is placed.
        let scene = Instances::read(&h.engine).unwrap();
        let top = author::object_handle(&h.engine, "Top").unwrap().old();
        assert_eq!(scene.members(top).unwrap().members.len(), 16);
    }

    #[test]
    fn corners_at_one_position_weld_to_one_vertex() {
        let positions = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-0.0, 0.0, -0.0],
            [0.0, 0.0, 1.0],
        ];
        let mut welder = Welder::default();
        // The second triangle starts at the first one's corner, signed zeros apart; the
        // third has two corners there and is the segment to its third, the fourth is that
        // segment again and the fifth a point.
        assert!(welder.add(
            &positions,
            &[[0, 1, 2], [3, 4, 1], [0, 3, 4], [4, 0, 4], [3, 0, 3]]
        ));
        assert!(!welder.add(&positions, &[[0, 1, 9]]));
        let mesh = welder.finish().unwrap();
        assert_eq!(mesh.points.len(), 4);
        assert_eq!(mesh.faces, [[0, 1, 2], [0, 3, 1]]);
        assert_eq!(mesh.slivers, [[0, 3], [0, 0]]);
        assert!(
            mesh.points[0]
                .to_array()
                .iter()
                .all(|x| x.is_sign_positive())
        );

        // Nothing but a segment is still a mesh; nothing at all, or a corner that is not
        // a number, is not.
        let mut welder = Welder::default();
        assert!(welder.add(&positions, &[[0, 3, 1]]));
        let mesh = welder.finish().unwrap();
        assert_eq!((mesh.points.len(), mesh.faces.len()), (2, 0));
        assert_eq!(mesh.slivers, [[0, 1]]);
        assert!(Welder::default().finish().is_none());
        let mut welder = Welder::default();
        assert!(welder.add(
            &[[0.0; 3], [1.0, 0.0, 0.0], [0.0, f64::NAN, 0.0]],
            &[[0, 1, 2]]
        ));
        assert!(welder.finish().is_none());
    }

    #[test]
    fn a_solid_with_doubled_vertices_and_a_collapsed_face_still_encloses() {
        // A tetrahedron whose corner at the origin is stored twice, signed zeros apart, with
        // a face of no area between the two copies.
        let tetrahedron = author::from_polygons(
            &[
                [0.0, 0.0, 0.0],
                [4.0, 0.0, 0.0],
                [0.0, 4.0, 0.0],
                [0.0, 0.0, 4.0],
                [-0.0, 0.0, 0.0],
            ],
            &[
                vec![0, 2, 1],
                vec![0, 1, 3],
                vec![4, 3, 2],
                vec![1, 2, 3],
                vec![0, 4, 1],
            ],
        );
        let mut h = Harness::empty();
        place(&mut h, "A", &tetrahedron, [0.0; 3]);
        place(&mut h, "B", &author::cube(0.25), [0.75, 0.75, 0.75]);
        let out = pair(&mut h);
        assert_eq!(out["state"], "INTERSECTING", "{out}");
        assert!(
            (mm(&out["signed_distance_mm"]) + 1000.0).abs() < 1e-3,
            "{out}"
        );
        let cut = h.ok("spatial.section", json!({"object": "A", "value": 1}));
        assert_eq!(cut["open_chains"], 0, "{cut}");
        assert!((cut["area"].as_f64().unwrap() - 4.5).abs() < 1e-9);
    }

    #[test]
    fn whole_floats_are_frames() {
        let mut h = approach();
        let run = |h: &mut Harness, params: Value| {
            h.reg
                .run(
                    "spatial.clearance",
                    &params,
                    &mut h.engine,
                    &mut h.state,
                    &mut h.config,
                    &h.specs,
                )
                .unwrap()
        };
        let last = run(&mut h, json!({"a": "A", "b": "B", "frame": 11.0}));
        assert_eq!(last["state"], "INTERSECTING");
        let range = run(
            &mut h,
            json!({"pairs": [["A", "B"]], "frame_start": 1.0, "frame_end": 11.0, "frame_step": 5.0}),
        );
        let listed = run(
            &mut h,
            json!({"pairs": [["A", "B"]], "frames": [1.0, 6, 11.0]}),
        );
        assert_eq!(range["results"].as_array().unwrap().len(), 3);
        assert_eq!(range["results"], listed["results"]);
        assert_eq!(range["worst_frame"], 11);
        for params in [
            json!({"a": "A", "b": "B", "frame": 1.5}),
            json!({"a": "A", "b": "B", "frame": 1e300}),
            json!({"pairs": [["A", "B"]], "frames": [2_000_000]}),
            json!({"pairs": [["A", "B"]], "frame_start": -1048575, "frame_end": 1}),
        ] {
            let err = h
                .reg
                .run(
                    "spatial.clearance",
                    &params,
                    &mut h.engine,
                    &mut h.state,
                    &mut h.config,
                    &h.specs,
                )
                .unwrap_err();
            assert_eq!(err.message, "Expected a valid integer frame", "{params}");
        }
    }
    fn triangle(corners: [[f32; 3]; 3]) -> author::MeshGeometry {
        author::from_polygons(&corners, &[vec![0, 1, 2]])
    }

    /// A triangle in the plane y = 0 and one that scaling collapses.
    fn sheet_and_collapsing(at: V3, scale: V3) -> Harness {
        let mut h = Harness::empty();
        let sheet = triangle([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]);
        place(&mut h, "A", &sheet, [0.0; 3]);
        let other = triangle([[0.0, -1.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.0, 2.0]]);
        place(&mut h, "B", &other, at);
        author::set_transform(&mut h.engine, "B", None, None, Some(scale)).unwrap();
        h
    }

    #[test]
    fn a_mesh_collapsed_to_a_point_or_a_line_is_measured() {
        // To a point, a metre in front of the sheet.
        let mut h = sheet_and_collapsing([0.0, 1.0, -0.5], [0.0; 3]);
        let out = pair(&mut h);
        assert!((mm(&out["gap_mm"]) - 1000.0).abs() < 1e-9, "{out}");
        assert_eq!(out["state"], "DISJOINT");
        assert_eq!(point(&out["closest_a"]), [0.0, 0.0, -0.5]);
        assert_eq!(point(&out["closest_b"]), [0.0, 1.0, -0.5]);
        let batch = h.ok(
            "spatial.clearance",
            json!({"pairs": [["B", "A"]], "frames": [1, 2]}),
        );
        for row in batch["results"].as_array().unwrap() {
            assert!((mm(&row["gap_mm"]) - 1000.0).abs() < 1e-9, "{row}");
        }
        let cut = h.ok(
            "spatial.section",
            json!({"object": "B", "axis": "y", "value": 1}),
        );
        assert_eq!(cut["loops"], json!([]));
        assert_eq!(cut["bounds_2d"], Value::Null);
        assert_eq!(cut["area"].as_f64(), Some(0.0));

        // To a line along y, from one to three metres in front of the sheet.
        let mut h = sheet_and_collapsing([0.0, 2.0, -0.5], [0.0, 1.0, 0.0]);
        let out = pair(&mut h);
        assert!((mm(&out["gap_mm"]) - 1000.0).abs() < 1e-9, "{out}");
        assert_eq!(point(&out["closest_b"]), [0.0, 1.0, -0.5]);

        // The line through the sheet touches it where it passes; a sheet encloses nothing.
        author::set_location(&mut h.engine, "B", [0.0, 0.0, -0.5]).unwrap();
        let out = pair(&mut h);
        assert_eq!(out["state"], "CONTACT", "{out}");
        assert_eq!(mm(&out["signed_distance_mm"]), 0.0);
        assert_eq!(point(&out["closest_a"]), [0.0, 0.0, -0.5]);
        assert_eq!(out["closest_a"], out["closest_b"]);

        // Two lines: the collapsed sheet lies along x.
        author::set_transform(&mut h.engine, "A", None, None, Some([1.0, 0.0, 0.0])).unwrap();
        author::set_location(&mut h.engine, "B", [0.25, 0.0, 2.0]).unwrap();
        let out = pair(&mut h);
        assert!((mm(&out["gap_mm"]) - 2000.0).abs() < 1e-9, "{out}");
        assert_eq!(point(&out["closest_a"]), [0.25, 0.0, 0.0]);
        assert_eq!(point(&out["closest_b"]), [0.25, 0.0, 2.0]);

        // A point inside a closed solid is in it.
        let mut h = sheet_and_collapsing([0.25, 0.0, 0.0], [0.0; 3]);
        place(&mut h, "Shell", &author::cube(1.0), [0.0; 3]);
        let out = h.ok("spatial.clearance", json!({"a": "Shell", "b": "B"}));
        assert_eq!(out["state"], "INTERSECTING", "{out}");
        assert!(
            (mm(&out["signed_distance_mm"]) + 750.0).abs() < 1e-9,
            "{out}"
        );
        assert_eq!(point(&out["closest_b"]), [0.25, 0.0, 0.0]);
        assert_eq!(point(&out["closest_a"]), [1.0, 0.0, 0.0]);
    }

    #[test]
    fn faces_without_area_are_measured_where_they_lie() {
        // A cube with one more face, all three corners in one place ten metres off.
        let cube = author::cube(0.5);
        let mut positions = cube.positions.clone();
        let mut faces = author::polygons(&cube);
        positions.extend([[10.0, 0.0, 0.0]; 3]);
        faces.push(vec![8, 9, 10]);
        let mut h = Harness::empty();
        place(
            &mut h,
            "A",
            &author::from_polygons(&positions, &faces),
            [0.0; 3],
        );
        place(&mut h, "B", &author::cube(1.0), [11.5, 0.0, 0.0]);
        let out = pair(&mut h);
        assert!((mm(&out["gap_mm"]) - 500.0).abs() < 1e-9, "{out}");
        assert_eq!(point(&out["closest_a"]), [10.0, 0.0, 0.0]);

        // Around that place the other cube holds it, and says so of the point it holds.
        author::set_location(&mut h.engine, "B", [10.0, 0.0, 0.0]).unwrap();
        let out = pair(&mut h);
        assert_eq!(out["state"], "INTERSECTING", "{out}");
        assert!(
            (mm(&out["signed_distance_mm"]) + 1000.0).abs() < 1e-9,
            "{out}"
        );
        assert_eq!(point(&out["closest_a"]), [10.0, 0.0, 0.0]);
        let (on_a, on_b) = (point(&out["closest_a"]), point(&out["closest_b"]));
        let apart: f64 = (0..3).map(|k| (on_a[k] - on_b[k]).powi(2)).sum();
        assert!((apart.sqrt() - 1.0).abs() < 1e-9, "{out}");

        // Away from it the cubes are simply apart.
        author::set_location(&mut h.engine, "B", [4.0, 0.0, 0.0]).unwrap();
        let out = pair(&mut h);
        assert!((mm(&out["gap_mm"]) - 2500.0).abs() < 1e-9, "{out}");
        assert_eq!(out["state"], "DISJOINT");
    }

    #[test]
    fn nested_instancers_outside_the_scene_follow_the_frame() {
        let mut h = cubes(&[("Member", [5.0, 0.0, 0.0]), ("Wall", [9.0, 2.0, 3.0])]);
        group(&mut h, "Group", &["Member"]);
        let inner = h.engine.find(Kind::Collection, "Group").unwrap();
        h.engine
            .set_json(inner, "instance_offset", json!([1.0, 0.0, 0.0]))
            .unwrap();
        empty(&mut h, "Inner", "Group", [0.0, 2.0, 0.0]);
        key_location(&mut h, "Inner", 11.0, [2.0, 2.0, 0.0]);
        key_location(&mut h, "Inner", 1.0, [0.0, 2.0, 0.0]);
        group(&mut h, "Outer", &["Inner"]);
        empty(&mut h, "Top", "Outer", [0.0, 0.0, 3.0]);
        h.engine.frame_set(1).unwrap();
        instancing(&mut h, &["Inner", "Top"]);
        let before = h.engine.exact_save().to_vec();

        let now = h.ok("spatial.clearance", json!({"a": "Wall", "b": "Top"}));
        assert!((mm(&now["gap_mm"]) - 4000.0).abs() < 1e-6, "{now}");
        let later = h.ok(
            "spatial.clearance",
            json!({"a": "Wall", "b": "Top", "frame": 11}),
        );
        assert!((mm(&later["gap_mm"]) - 2000.0).abs() < 1e-6, "{later}");
        let batch = h.ok(
            "spatial.clearance",
            json!({"pairs": [["Top", "Wall"]], "frames": [1, 11]}),
        );
        let gaps: Vec<f64> = batch["results"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| mm(&row["gap_mm"]))
            .collect();
        assert!(
            (gaps[0] - 4000.0).abs() < 1e-6 && (gaps[1] - 2000.0).abs() < 1e-6,
            "{gaps:?}"
        );
        let cut = h.ok(
            "spatial.section",
            json!({"object": "Top", "value": 3, "frame": 11}),
        );
        assert_eq!(cut["bounds_2d"], json!([5.5, 1.5, 6.5, 2.5]));
        assert_eq!(h.engine.exact_save(), before.as_slice());

        // The scene itself at the later frame.
        h.engine.frame_set(11).unwrap();
        let out = h.ok("spatial.clearance", json!({"a": "Wall", "b": "Top"}));
        assert!((mm(&out["gap_mm"]) - 2000.0).abs() < 1e-6, "{out}");
    }

    #[test]
    fn what_an_instanced_member_follows_is_evaluated_too() {
        // Member copies the location of Guide, which moves and is in no scene.
        let mut h = cubes(&[("Member", [5.0, 0.0, 0.0]), ("Wall", [9.0, 0.0, 0.0])]);
        let guide = h.engine.create_object("Guide", None).unwrap();
        let member = author::object_handle(&h.engine, "Member").unwrap();
        let copy = h
            .engine
            .create_constraint(member, "COPY_LOCATION", "Copy Location")
            .unwrap();
        h.engine.set_ptr(copy, "target", Some(guide)).unwrap();
        key_location(&mut h, "Guide", 11.0, [7.0, 0.0, 0.0]);
        key_location(&mut h, "Guide", 1.0, [5.0, 0.0, 0.0]);
        group(&mut h, "Group", &["Member"]);
        group(&mut h, "Rig", &["Guide"]);
        empty(&mut h, "Inst", "Group", [0.0; 3]);
        h.engine.frame_set(1).unwrap();
        instancing(&mut h, &["Inst"]);
        let now = h.ok("spatial.clearance", json!({"a": "Inst", "b": "Wall"}));
        assert!((mm(&now["gap_mm"]) - 3000.0).abs() < 1e-6, "{now}");
        let later = h.ok(
            "spatial.clearance",
            json!({"a": "Inst", "b": "Wall", "frame": 11}),
        );
        assert!((mm(&later["gap_mm"]) - 1000.0).abs() < 1e-6, "{later}");
    }

    /// Gives an object the name of another by its last letter, in the saved file.
    fn rename_last(h: &mut Harness, name: &str, letter: u8) {
        let all = h.engine.document().as_bytes();
        let object = author::object_handle(&h.engine, name).unwrap();
        let field = h.engine.value(object).unwrap().field("id.name").unwrap();
        let at = field.bytes().as_ptr() as usize - all.as_ptr() as usize;
        let mut bytes = all.to_vec();
        // The name follows the two letters of the datablock's kind.
        bytes[at + 2 + name.len() - 1] = letter;
        h.engine = NativeEngine::from_bytes(&bytes).unwrap();
    }

    #[test]
    fn a_name_two_objects_share_is_the_one_in_the_scene() {
        // A plain empty outside the scene, then an instancer in it, by one name.
        let mut h = cubes(&[("Member", [5.0, 0.0, 0.0]), ("Wall", [9.0, 0.0, 0.0])]);
        group(&mut h, "Group", &["Member"]);
        h.engine.create_object("InsX", None).unwrap();
        group(&mut h, "Stray", &["InsX"]);
        empty(&mut h, "Inst", "Group", [0.0; 3]);
        instancing(&mut h, &["Inst"]);
        rename_last(&mut h, "InsX", b't');
        let out = h.ok("spatial.clearance", json!({"a": "Inst", "b": "Wall"}));
        assert!((mm(&out["gap_mm"]) - 3000.0).abs() < 1e-6, "{out}");
        let cut = h.ok("spatial.section", json!({"object": "Inst"}));
        assert!((cut["area"].as_f64().unwrap() - 1.0).abs() < 1e-9, "{cut}");

        // An instancer outside the scene, then a plain empty in it.
        let mut h = cubes(&[("Member", [5.0, 0.0, 0.0]), ("Wall", [9.0, 0.0, 0.0])]);
        group(&mut h, "Group", &["Member"]);
        empty(&mut h, "ProX", "Group", [0.0; 3]);
        group(&mut h, "Stray", &["ProX"]);
        h.engine.create_object("Prop", None).unwrap();
        instancing(&mut h, &["ProX"]);
        rename_last(&mut h, "ProX", b'p');
        let err = h.err("spatial.clearance", json!({"a": "Prop", "b": "Wall"}));
        assert_eq!(err.code, ErrorCode::ValidationError);
        assert_eq!(err.message, "Prop: Expected a mesh or collection instance");
    }
    #[test]
    fn what_instancers_read_joins_the_scene_a_collection_at_a_time() {
        // Three cubes and a nested instancer in one collection, the nested one's cube in
        // another, a helper one cube is parented to in a third and another's in none.
        let mut h = cubes(&[
            ("One", [0.0; 3]),
            ("Two", [2.0, 0.0, 0.0]),
            ("Three", [4.0, 0.0, 0.0]),
            ("Deep", [0.0, 2.0, 0.0]),
            ("Wall", [9.0, 0.0, 0.0]),
        ]);
        let helper = h.engine.create_object("Helper", None).unwrap();
        let two = author::object_handle(&h.engine, "Two").unwrap();
        h.engine.set_ptr(two, "parent", Some(helper)).unwrap();
        group(&mut h, "Below", &["Deep"]);
        empty(&mut h, "Nested", "Below", [0.0; 3]);
        group(&mut h, "Group", &["One", "Two", "Three", "Nested"]);
        group(&mut h, "Stray", &["Helper"]);
        let orphan = h.engine.create_object("Orphan", None).unwrap();
        let three = author::object_handle(&h.engine, "Three").unwrap();
        h.engine.set_ptr(three, "parent", Some(orphan)).unwrap();
        let scene = h.engine.active_scene().unwrap();
        let own = h.engine.ptr(scene, "master_collection").unwrap().unwrap();
        h.engine.unlink_object(own, orphan).unwrap();
        empty(&mut h, "Inst", "Group", [0.0; 3]);
        instancing(&mut h, &["Inst", "Nested"]);
        let named = |h: &Harness, kind: Kind, name: &str| Named {
            name: name.to_string(),
            old: h.engine.find(kind, name).unwrap().old(),
        };
        let object = |h: &Harness, name: &str| named(h, Kind::Object, name);
        let root = object(&h, "Inst").old;
        let linking = instances::linking(&h.engine, &[root]).unwrap();
        let mut group_needs = vec![
            object(&h, "One"),
            object(&h, "Two"),
            object(&h, "Three"),
            object(&h, "Nested"),
        ];
        let mut found = linking.collections.clone();
        for (_, needs) in &mut found {
            needs.sort_by(|a, b| a.name.cmp(&b.name));
        }
        group_needs.sort_by(|a, b| a.name.cmp(&b.name));
        assert_eq!(
            found,
            [
                (named(&h, Kind::Collection, "Group"), group_needs),
                (
                    named(&h, Kind::Collection, "Below"),
                    vec![object(&h, "Deep")]
                ),
                (
                    named(&h, Kind::Collection, "Stray"),
                    vec![object(&h, "Helper")]
                ),
            ]
        );
        assert_eq!(linking.objects, [object(&h, "Orphan")]);
        assert!(!linking.is_empty());

        // Three collections and one object are linked for seven objects, and the scene
        // measures all four cubes: a row of three along x and one beside it.
        let before = h.engine.exact_save().to_vec();
        let cut = h.ok("spatial.section", json!({"object": "Inst"}));
        assert_eq!(cut["loops"].as_array().unwrap().len(), 4, "{cut}");
        assert_eq!(cut["bounds_2d"], json!([-0.5, -0.5, 4.5, 2.5]));
        assert_eq!(h.engine.exact_save(), before.as_slice());

        // A collection that cannot be linked leaves its objects to join one by one, and an
        // object that is not the one meant is not linked in its place.
        let mut wrong = linking.clone();
        wrong.collections[0].0.old += 1;
        let mut outcome = None;
        let _ = h.engine.transaction(|scratch| -> Result<(), ShimError> {
            let linked = link_into_scene(scratch, &wrong);
            let scene = Scene::read(scratch).unwrap();
            let inside = ["One", "Two", "Three", "Deep"]
                .iter()
                .all(|name| scene.targets.contains_key(*name));
            outcome = Some((linked, inside));
            Err(ShimError::invalid("read-only"))
        });
        let (linked, inside) = outcome.unwrap();
        assert!(linked.is_ok() && inside, "{linked:?}");
        let mut mistaken = Linking::default();
        mistaken.objects.push(Named {
            name: "Helper".to_string(),
            old: 1,
        });
        let mut refused = None;
        let _ = h.engine.transaction(|scratch| -> Result<(), ShimError> {
            refused = link_into_scene(scratch, &mistaken).err();
            Err(ShimError::invalid("read-only"))
        });
        assert_eq!(
            refused.unwrap().message,
            "'Helper' of an instanced collection cannot be evaluated: another object has its name"
        );
    }

    #[test]
    fn a_name_two_objects_of_the_scene_share_is_refused() {
        let mut h = cubes(&[
            ("Wall", [9.0, 0.0, 0.0]),
            ("WalX", [0.0; 3]),
            ("Box", [3.0, 0.0, 0.0]),
        ]);
        rename_last(&mut h, "WalX", b'l');
        let before = h.engine.exact_save().to_vec();
        for params in [
            json!({"a": "Wall", "b": "Box"}),
            json!({"pairs": [["Box", "Wall"]], "frames": [1, 2]}),
        ] {
            let err = h.err("spatial.clearance", params);
            assert_eq!(err.code, ErrorCode::ValidationError);
            assert_eq!(
                err.message,
                "Wall: more than one object of the scene has this name"
            );
        }
        let err = h.err("spatial.section", json!({"object": "Wall"}));
        assert_eq!(
            err.message,
            "Wall: more than one object of the scene has this name"
        );
        assert_eq!(h.engine.exact_save(), before.as_slice());
    }
    /// What a cell of the collapse table expects of the signed distance, in millimetres.
    enum Signed {
        Exactly(f64),
        /// A depth witnessed somewhere inside: below zero, and no deeper than this.
        Within(f64),
    }

    /// The clearance between a cube of side 2 at the origin, scaled, and a cube `O`.
    fn scaled_against(scale: V3, half: f32, at: V3) -> [Value; 2] {
        let mut h = Harness::empty();
        place(&mut h, "S", &author::cube(1.0), [0.0; 3]);
        author::set_transform(&mut h.engine, "S", None, None, Some(scale)).unwrap();
        place(&mut h, "O", &author::cube(half), at);
        [("S", "O"), ("O", "S")].map(|(a, b)| h.ok("spatial.clearance", json!({"a": a, "b": b})))
    }

    #[test]
    fn a_solid_collapsed_along_any_number_of_axes_is_what_it_became() {
        use Signed::{Exactly, Within};
        let (solid, sheet, line, dot) = (
            [1.0, 1.0, 1.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
        );
        // S is the cube [-1, 1]^3, the square [-1, 1]^2 in z = 0, the segment from
        // (0, -1, 0) to (0, 1, 0) or the origin. O has half-width 0.25, or 2 to hold S.
        let off = 0.25 - f64::from(0.1f32);
        let table: [(&str, V3, f32, V3, &str, f64, Signed); 20] = [
            // Apart: O hangs over S, its underside at z = 1.75.
            (
                "solid apart",
                solid,
                0.25,
                [0.0, 0.0, 2.0],
                "DISJOINT",
                750.0,
                Exactly(750.0),
            ),
            (
                "sheet apart",
                sheet,
                0.25,
                [0.0, 0.0, 2.0],
                "DISJOINT",
                1750.0,
                Exactly(1750.0),
            ),
            (
                "line apart",
                line,
                0.25,
                [0.0, 0.0, 2.0],
                "DISJOINT",
                1750.0,
                Exactly(1750.0),
            ),
            (
                "point apart",
                dot,
                0.25,
                [0.0, 0.0, 2.0],
                "DISJOINT",
                1750.0,
                Exactly(1750.0),
            ),
            // Touching: O stands on S.
            (
                "solid touched",
                solid,
                0.25,
                [0.0, 0.0, 1.25],
                "CONTACT",
                0.0,
                Exactly(0.0),
            ),
            (
                "sheet touched",
                sheet,
                0.25,
                [0.0, 0.0, 0.25],
                "CONTACT",
                0.0,
                Exactly(0.0),
            ),
            (
                "line touched",
                line,
                0.25,
                [0.0, 0.0, 0.25],
                "CONTACT",
                0.0,
                Exactly(0.0),
            ),
            (
                "point touched",
                dot,
                0.25,
                [0.0, 0.0, 0.25],
                "CONTACT",
                0.0,
                Exactly(0.0),
            ),
            // Crossing: O sits on the rim of S. The cubes overlap by 0.25 along x; the sheet's
            // edge runs through O's centre, where it is 0.25 deep; the line ends at O's
            // centre, 0.25 deep; the point is 0.15 from the nearest face of an O set 0.1
            // off it.
            (
                "solid crossed",
                solid,
                0.25,
                [1.0, 0.0, 0.0],
                "INTERSECTING",
                0.0,
                Exactly(-250.0),
            ),
            (
                "sheet crossed",
                sheet,
                0.25,
                [1.0, 0.0, 0.0],
                "INTERSECTING",
                0.0,
                Within(250.0),
            ),
            (
                "line crossed",
                line,
                0.25,
                [0.0, 1.0, 0.0],
                "INTERSECTING",
                0.0,
                Exactly(-250.0),
            ),
            (
                "point off centre",
                dot,
                0.25,
                [0.1, 0.0, 0.0],
                "INTERSECTING",
                0.0,
                Exactly(-1000.0 * off),
            ),
            // O = [-2, 2]^3 holds S: a cube leaves it by moving 3, and each corner of the
            // sheet and each end of the line is 1 from its faces, the point 2.
            (
                "solid held",
                solid,
                2.0,
                [0.0; 3],
                "INTERSECTING",
                0.0,
                Exactly(-3000.0),
            ),
            (
                "sheet held",
                sheet,
                2.0,
                [0.0; 3],
                "INTERSECTING",
                0.0,
                Exactly(-1000.0),
            ),
            (
                "line held",
                line,
                2.0,
                [0.0; 3],
                "INTERSECTING",
                0.0,
                Exactly(-1000.0),
            ),
            (
                "point held",
                dot,
                2.0,
                [0.0; 3],
                "INTERSECTING",
                0.0,
                Exactly(-2000.0),
            ),
            // O at the middle of S: the cube holds it, 1.25 from leaving; the sheet cuts it in
            // half and the line runs through it end to end, both at most 0.25 deep, the
            // line's stretch inside deepest at the centre; the point is at its centre.
            (
                "solid holding",
                solid,
                0.25,
                [0.0; 3],
                "INTERSECTING",
                0.0,
                Exactly(-1250.0),
            ),
            (
                "sheet through",
                sheet,
                0.25,
                [0.0; 3],
                "INTERSECTING",
                0.0,
                Within(250.0),
            ),
            (
                "line through",
                line,
                0.25,
                [0.0; 3],
                "INTERSECTING",
                0.0,
                Exactly(-250.0),
            ),
            (
                "point centred",
                dot,
                0.25,
                [0.0; 3],
                "INTERSECTING",
                0.0,
                Exactly(-250.0),
            ),
        ];
        for (cell, scale, half, at, state, gap, signed) in table {
            for out in scaled_against(scale, half, at) {
                assert_eq!(out["state"], state, "{cell}: {out}");
                assert!((mm(&out["gap_mm"]) - gap).abs() < 1e-6, "{cell}: {out}");
                let found = mm(&out["signed_distance_mm"]);
                match signed {
                    Exactly(expected) => assert!((found - expected).abs() < 1e-6, "{cell}: {out}"),
                    Within(deepest) => {
                        assert!(found < 0.0 && found >= -deepest - 1e-6, "{cell}: {out}")
                    }
                }
            }
        }
    }

    #[test]
    fn flat_sheets_enclose_nothing() {
        // Two squares that were cubes cross along a line: no depth to either.
        let mut h = Harness::empty();
        place(&mut h, "A", &author::cube(1.0), [0.0; 3]);
        place(&mut h, "B", &author::cube(1.0), [0.0; 3]);
        author::set_transform(&mut h.engine, "A", None, None, Some([1.0, 1.0, 0.0])).unwrap();
        author::set_transform(&mut h.engine, "B", None, None, Some([1.0, 0.0, 1.0])).unwrap();
        let out = pair(&mut h);
        assert_eq!(out["state"], "INTERSECTING", "{out}");
        assert_eq!(
            (mm(&out["gap_mm"]), mm(&out["signed_distance_mm"])),
            (0.0, 0.0),
            "{out}"
        );

        // A rod of half-width 0.1 through the square is at most that deep in it.
        let mut h = Harness::empty();
        place(&mut h, "A", &author::cube(1.0), [0.0; 3]);
        place(&mut h, "B", &author::cube(0.1), [0.0; 3]);
        author::set_transform(&mut h.engine, "A", None, None, Some([1.0, 1.0, 0.0])).unwrap();
        author::set_transform(&mut h.engine, "B", None, None, Some([1.0, 1.0, 20.0])).unwrap();
        let out = pair(&mut h);
        assert_eq!(out["state"], "INTERSECTING", "{out}");
        let depth = -mm(&out["signed_distance_mm"]);
        assert!(depth > 0.0 && depth <= 100.0 + 1e-4, "{out}");

        // Turned a quarter about x and y the square is flat all the same.
        author::set_transform(
            &mut h.engine,
            "A",
            None,
            Some([0.7, 0.4, 0.0]),
            Some([1.0, 1.0, 0.0]),
        )
        .unwrap();
        author::set_transform(
            &mut h.engine,
            "B",
            Some([0.0, 0.0, 5.0]),
            None,
            Some([1.0; 3]),
        )
        .unwrap();
        place(&mut h, "Probe", &author::cube(0.05), [0.0, 0.0, 0.001]);
        let out = h.ok("spatial.clearance", json!({"a": "A", "b": "Probe"}));
        let depth = -mm(&out["signed_distance_mm"]);
        assert_eq!(out["state"], "INTERSECTING", "{out}");
        assert!(depth > 0.0 && depth <= 50.0 + 1e-4, "{out}");
    }

    #[test]
    fn a_flat_part_beside_a_solid_leaves_it_a_solid() {
        // A cube and, apart from it, both sides of one square.
        let cube = author::cube(1.0);
        let mut positions = cube.positions.clone();
        let mut faces = author::polygons(&cube);
        positions.extend([
            [4.0, 0.0, 0.0],
            [5.0, 0.0, 0.0],
            [5.0, 1.0, 0.0],
            [4.0, 1.0, 0.0],
        ]);
        faces.extend([
            vec![8, 9, 10],
            vec![8, 10, 11],
            vec![11, 10, 9],
            vec![11, 9, 8],
        ]);
        let mut h = Harness::empty();
        place(
            &mut h,
            "A",
            &author::from_polygons(&positions, &faces),
            [0.0; 3],
        );
        place(&mut h, "B", &author::cube(0.25), [0.0; 3]);
        // Inside the cube, 0.75 from its faces.
        let out = pair(&mut h);
        assert_eq!(out["state"], "INTERSECTING", "{out}");
        assert!(
            (mm(&out["signed_distance_mm"]) + 750.0).abs() < 1e-6,
            "{out}"
        );
        // Astride the square: it is in B, B is in nothing.
        author::set_location(&mut h.engine, "B", [4.5, 0.5, 0.0]).unwrap();
        let out = pair(&mut h);
        assert_eq!(out["state"], "INTERSECTING", "{out}");
        let depth = -mm(&out["signed_distance_mm"]);
        assert!(depth > 0.0 && depth <= 250.0 + 1e-6, "{out}");
        // Beside both.
        author::set_location(&mut h.engine, "B", [2.5, 0.0, 0.0]).unwrap();
        let out = pair(&mut h);
        assert_eq!(out["state"], "DISJOINT", "{out}");
        assert!((mm(&out["gap_mm"]) - 1250.0).abs() < 1e-6, "{out}");
    }

    #[test]
    fn a_line_through_a_solid_is_in_it_wherever_its_ends_are() {
        // The segment from (0, -2, 0) to (0, 10, 0): both ends and the middle are outside
        // the cube [-1, 1]^3, which it enters at y = -1 and leaves at y = 1.
        let mut h = Harness::empty();
        place(&mut h, "A", &author::cube(1.0), [0.0; 3]);
        place(&mut h, "B", &author::cube(1.0), [0.0, 4.0, 0.0]);
        author::set_transform(&mut h.engine, "B", None, None, Some([0.0, 6.0, 0.0])).unwrap();
        let frame = h.engine.frame();
        for out in [
            pair(&mut h),
            h.ok("spatial.clearance", json!({"a": "B", "b": "A"})),
        ] {
            assert_eq!(out["state"], "INTERSECTING", "{out}");
            assert_eq!(mm(&out["gap_mm"]), 0.0);
            // The stretch inside is deepest in its middle, the cube's centre.
            assert!(
                (mm(&out["signed_distance_mm"]) + 1000.0).abs() < 1e-6,
                "{out}"
            );
        }
        let batch = h.ok("spatial.clearance", json!({"pairs": [["A", "B"]]}));
        assert_eq!(batch["failing_frames"], json!([frame]));
        // A sphere scaled to that segment is every one of its edges along it, and no deeper.
        place(
            &mut h,
            "Ball",
            &author::uv_sphere(1.0, 24, 12),
            [0.0, 4.0, 0.0],
        );
        author::set_transform(&mut h.engine, "Ball", None, None, Some([0.0, 6.0, 0.0])).unwrap();
        let out = h.ok("spatial.clearance", json!({"a": "A", "b": "Ball"}));
        assert_eq!(out["state"], "INTERSECTING", "{out}");
        assert!(
            (mm(&out["signed_distance_mm"]) + 1000.0).abs() < 1e-6,
            "{out}"
        );

        // Turned about z, the same line through the centre of the cube at a slant.
        let (sin, cos) = 0.3f64.sin_cos();
        author::set_transform(
            &mut h.engine,
            "B",
            Some([-4.0 * sin, 4.0 * cos, 0.0]),
            Some([0.0, 0.0, 0.3]),
            None,
        )
        .unwrap();
        for name in ["B", "Ball"] {
            author::set_transform(
                &mut h.engine,
                name,
                Some([-4.0 * sin, 4.0 * cos, 0.0]),
                Some([0.0, 0.0, 0.3]),
                None,
            )
            .unwrap();
            let out = h.ok("spatial.clearance", json!({"a": "A", "b": name}));
            assert_eq!(out["state"], "INTERSECTING", "{name}: {out}");
            let depth = -mm(&out["signed_distance_mm"]);
            assert!(depth > 1.0 && depth <= 1000.0 + 1e-6, "{name}: {out}");
        }
        author::set_transform(&mut h.engine, "B", None, Some([0.0; 3]), None).unwrap();

        // Along an edge of the cube, or past it, the line is in nothing.
        author::set_location(&mut h.engine, "B", [1.0, 4.0, 1.0]).unwrap();
        let out = pair(&mut h);
        assert_eq!(out["state"], "CONTACT", "{out}");
        assert_eq!(mm(&out["signed_distance_mm"]), 0.0);
        author::set_location(&mut h.engine, "B", [1.5, 4.0, 0.0]).unwrap();
        let out = pair(&mut h);
        assert_eq!(out["state"], "DISJOINT", "{out}");
        assert!((mm(&out["gap_mm"]) - 500.0).abs() < 1e-6, "{out}");
    }
    #[test]
    fn an_instancer_that_shares_its_name_in_the_scene_is_refused() {
        // Top instances a collection holding Sub, which the scene holds too, beside
        // another object of that name somewhere else.
        let mut h = cubes(&[("Cube", [0.0; 3]), ("Wall", [12.0, 0.0, 0.0])]);
        group(&mut h, "Inner", &["Cube"]);
        empty(&mut h, "Sub", "Inner", [10.0, 0.0, 0.0]);
        let (outer, sub) = (
            h.engine.create(Kind::Collection, "Outer").unwrap(),
            author::object_handle(&h.engine, "Sub").unwrap(),
        );
        h.engine.link_object(outer, sub).unwrap();
        empty(&mut h, "Top", "Outer", [0.0; 3]);
        let other = h.engine.create_object("SuX", None).unwrap();
        h.engine
            .set_json(other, "location", json!([50.0, 0.0, 0.0]))
            .unwrap();
        instancing(&mut h, &["Sub", "Top"]);
        let unique = h.ok("spatial.clearance", json!({"a": "Top", "b": "Wall"}));
        assert!((mm(&unique["gap_mm"]) - 1000.0).abs() < 1e-6, "{unique}");
        rename_last(&mut h, "SuX", b'b');
        let before = h.engine.exact_save().to_vec();
        for (command, params) in [
            ("spatial.clearance", json!({"a": "Top", "b": "Wall"})),
            (
                "spatial.clearance",
                json!({"pairs": [["Wall", "Top"]], "frames": [1, 2]}),
            ),
            ("spatial.section", json!({"object": "Top", "frame": 3})),
        ] {
            let err = h.err(command, params);
            assert_eq!(err.code, ErrorCode::ValidationError, "{command}");
            assert_eq!(
                err.message,
                "Top: more than one object of the scene is named 'Sub'"
            );
            assert!(err.fix_hint.is_some_and(|hint| hint.starts_with("Rename")));
        }
        // Named itself, the shared instancer is refused as any shared name is.
        let err = h.err("spatial.clearance", json!({"a": "Sub", "b": "Wall"}));
        assert_eq!(
            err.message,
            "Sub: more than one object of the scene has this name"
        );
        assert_eq!(h.engine.exact_save(), before.as_slice());
    }

    #[test]
    fn a_collection_is_not_linked_when_it_would_bring_a_name_the_scene_has() {
        // Beside the cube Inst places, its collection holds an object of Inst's own name.
        let mut h = cubes(&[("Cube", [0.0; 3]), ("Wall", [12.0, 0.0, 0.0])]);
        let twin = h.engine.create_object("InsX", None).unwrap();
        h.engine
            .set_json(twin, "location", json!([50.0, 0.0, 0.0]))
            .unwrap();
        h.engine.set_json(twin, "hide_render", json!(true)).unwrap();
        group(&mut h, "Group", &["Cube", "InsX"]);
        empty(&mut h, "Inst", "Group", [10.0, 0.0, 0.0]);
        instancing(&mut h, &["Inst"]);
        rename_last(&mut h, "InsX", b't');
        // The scene's Inst is the one a request means, whichever comes first in the file.
        let root = Scene::read(&h.engine).unwrap().instancer("Inst").unwrap();
        let linking = instances::linking(&h.engine, &[root]).unwrap();
        assert_eq!(linking.collections, []);
        let names: Vec<&str> = linking.objects.iter().map(|o| o.name.as_str()).collect();
        assert_eq!(names, ["Cube"]);
        let before = h.engine.exact_save().to_vec();
        let out = h.ok("spatial.clearance", json!({"a": "Inst", "b": "Wall"}));
        assert!((mm(&out["gap_mm"]) - 1000.0).abs() < 1e-6, "{out}");
        let cut = h.ok("spatial.section", json!({"object": "Inst", "frame": 2}));
        assert_eq!(cut["bounds_2d"], json!([9.5, -0.5, 10.5, 0.5]));
        assert_eq!(h.engine.exact_save(), before.as_slice());

        // A member that itself has a name of the scene cannot be told from it.
        let mut h = cubes(&[("WalX", [0.0; 3]), ("Wall", [12.0, 0.0, 0.0])]);
        group(&mut h, "Group", &["WalX"]);
        empty(&mut h, "Inst", "Group", [10.0, 0.0, 0.0]);
        place(&mut h, "Box", &author::cube(0.5), [0.0, 5.0, 0.0]);
        instancing(&mut h, &["Inst"]);
        rename_last(&mut h, "WalX", b'l');
        let err = h.err("spatial.clearance", json!({"a": "Inst", "b": "Box"}));
        assert_eq!(err.code, ErrorCode::InvalidState);
        assert_eq!(
            err.message,
            "'Wall' of an instanced collection cannot be evaluated: another object has its name"
        );
    }
}
