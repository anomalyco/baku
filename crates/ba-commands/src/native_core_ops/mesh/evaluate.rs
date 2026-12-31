//! mesh.evaluate: an object's modifier stack evaluated in object-local space.
//!
//! The GPU solver compiles the stack for `ba-eval-gpu` from the authored mesh; the BLENDER
//! solver reads the engine's evaluated mesh. AUTO falls back from the first to the second for
//! the whole stack, never for an unsupported suffix.

use super::inspect::triangle_faces;
use crate::native_core_ops::geom::author;
use crate::native_core_ops::geom::capture::{self, ObjectInfo, Surface};
use crate::native_core_ops::geom::math::{
    M4, V3, add, column, cross, dot, invert, length, mat_mul, normalize, scale, sub,
    transform_point, translation, v3,
};
use crate::native_core_ops::geom::select::FRAME_LIMIT;
use crate::native_core_ops::support::{
    bool_param, invalid_state, not_found, shim, str_list, str_param, validation,
};
use crate::native_core_ops::{NativeCommandContext, NativeRegistry};
use ba_data_abi::blend::mesh::CustomNormals;
use ba_core::dom::{Handle, Kind, NativeEngine, ShimError, StackDecline};
use ba_eval_gpu::{DEFAULT_BUDGET, Mesh, Modifier, Output};
use ba_core::engine_abi::{CommandError, ErrorCode};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};

/// `ModifierData.mode`: shown in viewports, shown in renders.
const MODE_VIEWPORT: i64 = 1;
const MODE_RENDER: i64 = 2;
/// `RenderData.mode`: scene simplification is on.
const SCENE_SIMPLIFY: i64 = 1 << 24;
/// Modifiers that move vertices or edit attributes and leave the faces as authored.
const KEEPS_FACES: &[&str] = &[
    "ARMATURE",
    "CAST",
    "CLOTH",
    "COLLISION",
    "CORRECTIVE_SMOOTH",
    "CURVE",
    "DATA_TRANSFER",
    "DISPLACE",
    "HOOK",
    "LAPLACIAN_DEFORM",
    "LAPLACIAN_SMOOTH",
    "LATTICE",
    "MESH_CACHE",
    "MESH_DEFORM",
    "NORMAL_EDIT",
    "SHAPE_KEY",
    "SHRINKWRAP",
    "SIMPLE_DEFORM",
    "SMOOTH",
    "SOFT_BODY",
    "SURFACE_DEFORM",
    "UV_PROJECT",
    "UV_WARP",
    "WARP",
    "WAVE",
    "WEIGHTED_NORMAL",
    "WEIGHT_VG_EDIT",
    "WEIGHT_VG_MIX",
    "WEIGHT_VG_PROXIMITY",
];
/// `BevelModifierData.flags`: harden normals.
const BEVEL_HARDEN: i64 = 1 << 15;
/// `ArmatureModifierData.deformflag`: vertex groups, bone envelopes, inverted mask.
const ARMATURE_GROUPS: i64 = 1;
const ARMATURE_ENVELOPES: i64 = 2;
const ARMATURE_QUATERNION: i64 = 4;
const ARMATURE_MULTI: i64 = 8;
const ARMATURE_INVERT: i64 = 16;
const BONE_NO_DEFORM: i32 = 1 << 12;
const BONE_MULT_VG_ENV: i32 = 1 << 9;
/// The object type of an armature.
const OBJECT_ARMATURE: i64 = 25;
/// What a snapshot's name adds to its source's.
const SNAPSHOT_SUFFIX: &str = ".Evaluated";
/// `BooleanModifierData.flag`: the operand is an object, a collection.
const BOOLEAN_OBJECT: i64 = 2;
const BOOLEAN_COLLECTION: i64 = 4;
/// The object types of an empty and of a mesh.
const OBJECT_EMPTY: i32 = 0;
const OBJECT_MESH: i64 = 1;
/// `Object.transflag`: the object instances a collection.
const INSTANCES_COLLECTION: i16 = 1 << 8;
/// The layer type of a crease layer in the layer sets of an older file format.
const LAYER_CREASE: i64 = 31;
/// Why the settings viewports show could not be set for a read.
const UNSETTABLE: &str = "A modifier of a listed object, or of an object its modifiers read, shows or subdivides differently in viewports and renders and cannot be edited to evaluate the viewport settings; make the two agree.";
/// Why a stack that differs from frame to frame is not batched on the GPU.
const FRAME_RANGE: &str =
    "animated settings or target-dependent stack require Blender for frame ranges";

pub fn register(reg: &mut NativeRegistry) {
    reg.register("mesh.evaluate", handle);
}

/// One object at one frame.
struct Row {
    object: String,
    frame: i32,
    gpu: bool,
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    faces: Vec<Vec<u32>>,
    corner_normals: Option<Vec<[f32; 3]>>,
    fallback: Option<String>,
}

impl Row {
    fn elements(&self) -> usize {
        2 * self.positions.len()
            + self.corner_normals.as_ref().map_or(0, Vec::len)
            + self.faces.iter().map(Vec::len).sum::<usize>()
    }

    fn json(&self, created: Option<&str>) -> Value {
        let mut row = json!({
            "object": self.object,
            "frame": self.frame,
            "solver": if self.gpu { "GPU" } else { "BLENDER" },
            "positions": self.positions,
            "normals": self.normals,
            "faces": self.faces,
        });
        if let Some(values) = &self.corner_normals {
            row["corner_normals"] = json!(values);
        }
        if let Some(reason) = &self.fallback {
            row["fallback"] = json!(reason);
        }
        if let Some(name) = created {
            row["created"] = json!(name);
        }
        row
    }
}

/// The object named `name`, which must be a mesh object.
pub(super) fn mesh_object(engine: &NativeEngine, name: &str) -> Result<Handle, CommandError> {
    let object = author::object_handle(engine, name)?;
    if engine.value(object).map_err(shim)?.int("type") != OBJECT_MESH {
        return Err(validation(format!("{name} is not a mesh"))
            .with_hint("Name a mesh object of the scene."));
    }
    Ok(object)
}

/// The listed objects, each of which must be a mesh object of the active scene. What an
/// object is decides before any surface is read: renders tessellate curves, text and
/// metaballs, and hang the meshes of an instanced collection, unevaluated, on the empty that
/// instances it, and none of those is the mesh a command is asked about. `instances` names
/// the command for which an instancing empty is something not served yet rather than a
/// request for the wrong kind of object.
pub(super) fn scene_meshes(
    engine: &NativeEngine,
    names: &[&str],
    instances: Option<&str>,
) -> Result<Vec<Handle>, CommandError> {
    let file = engine.document();
    // What the scene knows of each object, joined by address: a linked object and a local
    // one can share a name.
    let objects: Vec<ObjectInfo> = capture::objects(engine)?;
    let held: HashSet<u64> = file
        .objects()
        .zip(&objects)
        .filter(|(_, info)| info.in_scene)
        .map(|(object, _)| object.old)
        .collect();
    let mut handles = Vec::with_capacity(names.len());
    for &name in names {
        let instancer = author::object_handle(engine, name)
            .ok()
            .and_then(|handle| file.object(handle.old()))
            .is_some_and(|object| {
                object.object_type == OBJECT_EMPTY
                    && (object.instance_collection != 0
                        || object.transflag & INSTANCES_COLLECTION != 0)
            });
        if let Some(command) = instances.filter(|_| instancer) {
            return Err(invalid_state(format!(
                "{command}: collection instance '{name}' cannot be read yet"
            ))
            .with_hint("Name the mesh objects of the instanced collection instead."));
        }
        let handle = mesh_object(engine, name)?;
        if !held.contains(&handle.old()) {
            return Err(
                not_found(format!("Object '{name}' is not in the active scene"))
                    .with_hint("Link the object to a collection of the scene first."),
            );
        }
        handles.push(handle);
    }
    Ok(handles)
}

/// The layers of a mesh in the per-domain sets of an older file format, with the index of
/// their domain (vertices, edges, faces, corners). The sets go by two namings, and each
/// counts its layers: the block that holds them may be longer.
pub(super) fn layers(mesh: ba_data_abi::blend::Value<'_>) -> Vec<(usize, ba_data_abi::blend::Value<'_>)> {
    let mut out = Vec::new();
    for (domain, sets) in [
        ["vert_data", "vdata"],
        ["edge_data", "edata"],
        ["face_data", "pdata"],
        ["corner_data", "ldata"],
    ]
    .into_iter()
    .enumerate()
    {
        for set in sets.into_iter().filter_map(|set| mesh.field(set)) {
            let count = usize::try_from(set.int("totlayer")).unwrap_or(0);
            out.extend(set.array("layers").take(count).map(|layer| (domain, layer)));
        }
    }
    out
}

/// Whether a mesh of an older file format has creases, which its vertices and edges keep in
/// a crease layer, in a layer of the crease attributes' names, or in the edge records.
fn layered_creases(mesh: ba_data_abi::blend::Value<'_>) -> bool {
    let in_layers = layers(mesh).into_iter().any(|(domain, layer)| {
        domain <= 1
            && (layer.int("type") == LAYER_CREASE
                || matches!(layer.string("name"), "crease_edge" | "crease_vert"))
    });
    let edges = usize::try_from(mesh.int("totedge")).unwrap_or(0);
    in_layers
        || mesh
            .array("medge")
            .take(edges)
            .any(|edge| edge.int("crease") != 0)
}

/// A frame number as the spec admits one: an integer, or a float without a fraction, on the
/// timeline.
pub(super) fn frame_number(value: &Value) -> Option<i32> {
    let limit = FRAME_LIMIT as f64;
    let frame = value.as_i64().or_else(|| {
        value
            .as_f64()
            .filter(|f| f.fract() == 0.0 && (-limit..=limit).contains(f))
            .map(|f| f as i64)
    })?;
    (-FRAME_LIMIT..=FRAME_LIMIT)
        .contains(&frame)
        .then_some(frame as i32)
}

fn finite(points: &[[f32; 3]]) -> bool {
    points.iter().flatten().all(|x| x.is_finite())
}

fn narrow(p: V3) -> [f32; 3] {
    p.map(|x| x as f32)
}

/// Angle-weighted vertex normals of polygon faces; a vertex no face uses points away from the
/// origin, as Blender's does.
fn vertex_normals(positions: &[[f32; 3]], faces: &[Vec<u32>]) -> Vec<[f32; 3]> {
    let points: Vec<V3> = positions.iter().map(|&p| v3(p)).collect();
    let mut sums = vec![[0.0; 3]; points.len()];
    for face in faces {
        // A face with fewer than three corners, or one off the mesh, has no normal.
        if face.len() < 3 || face.iter().any(|&v| v as usize >= points.len()) {
            continue;
        }
        let corner = |i: usize| points[face[i % face.len()] as usize];
        let origin = corner(0);
        let area = (1..face.len() - 1).fold([0.0; 3], |sum, i| {
            add(
                sum,
                cross(sub(corner(i), origin), sub(corner(i + 1), origin)),
            )
        });
        let normal = normalize(area);
        for i in 0..face.len() {
            let here = corner(i);
            let before = normalize(sub(corner(i + face.len() - 1), here));
            let after = normalize(sub(corner(i + 1), here));
            let angle = dot(before, after).clamp(-1.0, 1.0).acos();
            let sum = &mut sums[face[i] as usize];
            *sum = add(*sum, scale(normal, angle));
        }
    }
    sums.iter()
        .zip(&points)
        .map(|(&sum, &point)| {
            narrow(if length(sum) > 0.0 {
                normalize(sum)
            } else {
                normalize(point)
            })
        })
        .collect()
}

/// The authored faces as vertex index lists.
fn polygons(base: &ba_data_abi::blend::mesh::Mesh) -> Vec<Vec<u32>> {
    (0..base.face_count())
        .filter_map(|face| base.face_verts(face))
        .map(|face| face.iter().map(|&v| v.max(0) as u32).collect())
        .collect()
}

/// The shading normal of every face corner, in face-corner order, from the surface's
/// per-triangle-corner normals. `tri_face` names the authored face of each triangle when
/// `faces` are the authored polygons; otherwise each triangle is its own face.
fn split_normals(
    surface: &Surface,
    faces: &[Vec<u32>],
    tri_face: Option<&[u32]>,
) -> Option<Vec<[f32; 3]>> {
    if !surface.corner_normals || surface.normals.len() != 3 * surface.triangles.len() {
        return None;
    }
    let Some(tri_face) = tri_face else {
        return Some(surface.normals.iter().map(|&n| narrow(n)).collect());
    };
    let mut starts = Vec::with_capacity(faces.len());
    let mut total = 0;
    for face in faces {
        starts.push(total);
        total += face.len();
    }
    let mut out = vec![[0.0; 3]; total];
    // Where each vertex sits in the polygon being filled: its first corner there. One pass
    // over a polygon's corners serves every triangle of it, however many corners it has.
    let mut place = vec![(u32::MAX, 0usize); surface.positions.len()];
    let mut current = u32::MAX;
    for (index, (triangle, &face)) in surface.triangles.iter().zip(tri_face).enumerate() {
        if face == u32::MAX {
            return None;
        }
        if face != current {
            current = face;
            let (polygon, start) = (faces.get(face as usize)?, *starts.get(face as usize)?);
            for (at, &vertex) in polygon.iter().enumerate() {
                let slot = place.get_mut(vertex as usize)?;
                if slot.0 != face {
                    *slot = (face, start + at);
                }
            }
        }
        for (corner, &vertex) in triangle.iter().enumerate() {
            let &(owner, at) = place.get(vertex as usize)?;
            if owner != face {
                return None;
            }
            out[at] = narrow(surface.normals[3 * index + corner]);
        }
    }
    Some(out)
}

/// The most subdivision levels viewports show: the scene's simplification limit, when that
/// is on.
fn viewport_level_cap(engine: &NativeEngine) -> Option<i64> {
    let scene = engine
        .active_scene()
        .and_then(|scene| engine.value(scene))
        .ok()?;
    let limit = scene.field("r.simplify_subsurf")?;
    (scene.int("r.mode") & SCENE_SIMPLIFY != 0).then(|| limit.int("").max(0))
}

/// The levels a subdividing modifier subdivides to in viewports and in renders, as the engine
/// counts them; `None` for a modifier that does not subdivide. Level 0 leaves the mesh as it
/// is.
fn subdivision_levels(
    kind: &str,
    modifier: ba_data_abi::blend::Value<'_>,
    cap: Option<i64>,
) -> Option<(i64, i64)> {
    let cap = cap.unwrap_or(i64::MAX);
    match kind {
        "SUBSURF" => Some((
            modifier.int("levels").max(0).min(cap),
            modifier.int("renderLevels").max(0),
        )),
        "MULTIRES" => {
            let total = modifier.int("totlvl").clamp(0, 255);
            Some((
                modifier.int("lvl").clamp(0, total).min(cap),
                modifier.int("renderlvl").clamp(0, total),
            ))
        }
        _ => None,
    }
}

/// Whether viewports evaluate a modifier into the object's mesh: not one hidden there, not a
/// subdivision at level 0, and not a particle system, whose paths and instances a viewport
/// keeps apart from the emitter's mesh.
fn in_viewport_mesh(kind: &str, mode: i64, levels: Option<(i64, i64)>) -> bool {
    mode & MODE_VIEWPORT != 0
        && kind != "PARTICLE_SYSTEM"
        && levels.is_none_or(|(viewport, _)| viewport > 0)
}

/// What the viewport modifier stack of an object does to its authored mesh.
struct Stack {
    /// The faces stay as authored: every modifier only moves vertices or edits attributes.
    keeps_faces: bool,
    /// The evaluated mesh carries custom normals: authored ones the stack keeps, or ones a
    /// modifier writes last. Subdivision drops them.
    custom_normals: bool,
}

fn viewport_stack(
    engine: &NativeEngine,
    object: Handle,
    base: Option<&ba_data_abi::blend::mesh::Mesh>,
) -> Result<Stack, CommandError> {
    let authored = base.and_then(|base| base.custom_normals.as_ref());
    let mut stack = Stack {
        keeps_faces: true,
        // An encoded layer of zeros holds no normal of its own.
        custom_normals: match authored {
            None => false,
            Some(CustomNormals::Encoded(_, pairs)) => pairs.iter().any(|pair| *pair != [0, 0]),
            Some(CustomNormals::Float(..)) => true,
        },
    };
    let cap = viewport_level_cap(engine);
    for handle in engine.modifiers(object).map_err(shim)? {
        let m = engine.value(handle).map_err(shim)?;
        let kind = engine.modifier_kind(handle).map_err(shim)?;
        let levels = subdivision_levels(kind, m, cap);
        if !in_viewport_mesh(kind, m.int("modifier.mode"), levels) {
            continue;
        }
        stack.keeps_faces &= KEEPS_FACES.contains(&kind);
        match kind {
            "SUBSURF" | "MULTIRES" => stack.custom_normals = false,
            "WEIGHTED_NORMAL" => stack.custom_normals = true,
            "BEVEL" if m.int("flags") & BEVEL_HARDEN != 0 => stack.custom_normals = true,
            _ => {}
        }
    }
    Ok(stack)
}

/// The engine's evaluated mesh of `name` at the current frame, in object space. A mesh whose
/// vertices and faces evaluation kept (unmodified or only deformed) reports its authored
/// polygons; a generated one reports the evaluated triangles.
fn reference(engine: &NativeEngine, name: &str) -> Result<Row, CommandError> {
    let object = mesh_object(engine, name)?;
    // Where the scene's evaluator gives up on a stack the scene holds the authored mesh,
    // which is not the evaluated one. An object disabled in viewports and renders is not
    // evaluated in the scene at all: its mesh there is the authored one.
    if let Some(StackDecline::Modifier {
        name: modifier,
        kind,
        index,
    }) = engine.mesh_stack_decline(object).map_err(shim)?
    {
        return Err(invalid_state(format!(
            "{name}: the modifier stack cannot be evaluated: the BLENDER solver stops at {kind} modifier '{modifier}'"
        ))
        .with_hint("The evaluator supports the modifiers before this one and not this one as it is set, and it evaluates a stack whole or not at all. Apply or remove the modifier or change its settings, or pass solver GPU where the GPU evaluates the stack.")
        .with_details(json!({
            "object": name,
            "modifier": modifier,
            "kind": kind,
            "index": index,
            "solver": "BLENDER",
        })));
    }
    let surface = capture::surface(engine, name)?;
    let base = engine.mesh_read(object).ok();
    let stack = viewport_stack(engine, object, base.as_ref())?;
    let tri_face = base
        .as_ref()
        .filter(|_| stack.keeps_faces)
        .and_then(|base| triangle_faces(&surface, base));
    let positions: Vec<[f32; 3]> = surface.local_positions.iter().map(|&p| narrow(p)).collect();
    let faces: Vec<Vec<u32>> = match (&base, &tri_face) {
        (Some(base), Some(_)) => polygons(base),
        _ => match engine.evaluated_polygon_mesh(object) {
            Ok(Some(poly_mesh))
                if poly_mesh.positions.len() == positions.len()
                    && poly_mesh.face_offsets.len() > 1 =>
            {
                polygons(&poly_mesh)
            }
            _ => surface.triangles.iter().map(|t| t.to_vec()).collect(),
        },
    };
    let mut normals = if !surface.corner_normals && surface.normals.len() == positions.len() {
        surface.normals.iter().map(|&n| narrow(n)).collect()
    } else {
        vertex_normals(&positions, &faces)
    };
    // A single smooth fan has one custom normal per vertex. When the corners disagree, keep
    // the geometric vertex normal and return the corner column rather than choosing one.
    // Without custom normals the split shading of flat faces and sharp edges is not reported.
    let mut corner_normals = None;
    if stack.custom_normals
        && let Some(split) = split_normals(&surface, &faces, tri_face.as_deref())
    {
        let mut first = vec![None; positions.len()];
        let mut different = vec![false; positions.len()];
        for (&vertex, &normal) in faces.iter().flatten().zip(&split) {
            let Some(reference) = first.get_mut(vertex as usize) else {
                continue;
            };
            let reference = reference.get_or_insert(normal);
            different[vertex as usize] |= *reference != normal;
        }
        for (i, normal) in first.into_iter().enumerate() {
            if let Some(normal) = normal
                && !different[i]
            {
                normals[i] = normal;
            }
        }
        if different.contains(&true) {
            corner_normals = Some(split);
        }
    }
    if !finite(&positions) || !finite(&normals) || !corner_normals.as_deref().is_none_or(finite) {
        return Err(validation(format!(
            "{name}: the evaluated mesh has non-finite coordinates"
        )));
    }
    Ok(Row {
        object: name.to_string(),
        frame: engine.frame(),
        gpu: false,
        positions,
        normals,
        faces,
        corner_normals,
        fallback: None,
    })
}

/// A SHRINKWRAP target's evaluated triangles in the space of `name`, or `None` when the
/// modifier does nothing.
fn shrinkwrap(
    engine: &NativeEngine,
    name: &str,
    modifier: ba_data_abi::blend::Value<'_>,
) -> Result<Option<Modifier>, String> {
    let Some(target) = modifier.follow("target") else {
        return Ok(None);
    };
    if target.int("type") != 1 || target.id_name() == name {
        return Ok(None);
    }
    if modifier.int("shrinkType") != 0 || modifier.int("shrinkMode") != 0 {
        return Err("SHRINKWRAP requires nearest surface / on surface".into());
    }
    let world = capture::object(engine, name)
        .map_err(|e| e.message)?
        .matrix_world;
    let surface = capture::surface(engine, target.id_name()).map_err(|e| e.message)?;
    let to_local = invert(&world).ok_or("SHRINKWRAP needs a rigid relative transform")?;
    let relative = mat_mul(&to_local, &surface.matrix_world);
    let axes = [0, 1, 2].map(|c| column(&relative, c));
    if relative.iter().flatten().any(|x| !x.is_finite())
        || axes.iter().any(|&a| (dot(a, a) - 1.0).abs() > 1e-5)
        || (0..3).any(|i| dot(axes[i], axes[(i + 1) % 3]).abs() > 1e-5)
    {
        return Err("SHRINKWRAP needs a rigid relative transform".into());
    }
    if surface.is_empty() {
        return Ok(None);
    }
    if surface.triangles.len() > 1_000_000 {
        return Err("SHRINKWRAP target too large".into());
    }
    // Keep the target's own normal orientation for the near-contact offset blend, also when
    // the relative transform mirrors it.
    let mirrored = dot(axes[0], cross(axes[1], axes[2])) < 0.0;
    let local: Vec<[f32; 3]> = surface
        .positions
        .iter()
        .map(|&p| narrow(transform_point(&to_local, p)))
        .collect();
    if !finite(&local) {
        return Err("SHRINKWRAP target is out of range".into());
    }
    let triangles = surface
        .triangles
        .iter()
        .map(|&triangle| {
            let mut triangle = triangle;
            if mirrored {
                triangle.swap(1, 2);
            }
            triangle.map(|i| local[i as usize])
        })
        .collect();
    Ok(Some(Modifier::Shrinkwrap {
        triangles,
        offset: modifier.float("keepDist"),
    }))
}

/// Live armature pose binding captured during GPU stack compilation so per-frame
/// bone palettes and rig-to-mesh transforms can be batched across all requested frames.
struct ArmatureBinding {
    target: Handle,
    indices: Vec<usize>,
    rest_inv: Vec<glam::Mat4>,
    stack_index: usize,
}

fn m4_to_glam(m: &M4) -> glam::Mat4 {
    glam::Mat4::from_cols_array_2d(&[
        [m[0][0] as f32, m[0][1] as f32, m[0][2] as f32, m[0][3] as f32],
        [m[1][0] as f32, m[1][1] as f32, m[1][2] as f32, m[1][3] as f32],
        [m[2][0] as f32, m[2][1] as f32, m[2][2] as f32, m[2][3] as f32],
        [m[3][0] as f32, m[3][1] as f32, m[3][2] as f32, m[3][3] as f32],
    ])
}

/// The authored mesh of `name` and its viewport modifier stack as the GPU evaluator takes
/// them, or why the stack needs the BLENDER solver.
fn gpu_inputs(
    engine: &NativeEngine,
    name: &str,
    frames: usize,
) -> Result<(Mesh, Vec<Modifier>, Vec<ArmatureBinding>), String> {
    let object = mesh_object(engine, name).map_err(|e| e.message)?;
    let base = engine.mesh_read(object).map_err(|e| e.to_string())?;
    base.positions
        .len()
        .checked_mul(2)
        .and_then(|n| n.checked_add(base.corner_verts.len()))
        .ok_or("mesh element count overflows")?;
    if base.custom_normals.is_some() {
        return Err("existing custom normals require Blender".into());
    }
    let value = engine.value(object).map_err(|e| e.to_string())?;
    let data = value.follow("data").ok_or("missing mesh data")?;
    if data.ptr("key") != 0 {
        return Err("shape keys require Blender".into());
    }
    // Animated settings are evaluated by the engine, not stored in the document.
    let animated = value.ptr("adt") != 0 || data.ptr("adt") != 0;
    if animated && frames == 1 {
        return Err("animated settings require Blender".into());
    }
    let mut stack = Vec::new();
    let mut armatures = Vec::new();
    for handle in engine.modifiers(object).map_err(|e| e.to_string())? {
        let m = engine.value(handle).map_err(|e| e.to_string())?;
        if m.int("modifier.mode") & MODE_VIEWPORT == 0 {
            continue;
        }
        let kind = engine.modifier_kind(handle).map_err(|e| e.to_string())?;
        let mask = match kind {
            "SMOOTH" | "DISPLACE" | "CORRECTIVE_SMOOTH" | "WEIGHTED_NORMAL" => "defgrp_name",
            "SHRINKWRAP" => "vgroup_name",
            _ => "",
        };
        if !mask.is_empty() && !m.string(mask).is_empty() {
            return Err(format!("{kind} vertex mask requires Blender"));
        }
        let modifier = match kind {
            "ARMATURE" => {
                let flags = m.int("deformflag");
                let Some(rig_val) = m
                    .follow("object")
                    .filter(|rig| rig.int("type") == OBJECT_ARMATURE)
                else {
                    continue;
                };
                if m.int("multi") != 0 || flags & ARMATURE_MULTI != 0 {
                    return Err("armature modifier 'Multi Modifier' is not supported".into());
                }
                if !m.string("defgrp_name").is_empty() || flags & ARMATURE_INVERT != 0 {
                    return Err(
                        "armature modifier vertex group mask/invert is not supported".into(),
                    );
                }
                if flags & ARMATURE_ENVELOPES != 0 {
                    return Err("armature bone envelopes are not supported".into());
                }
                // Group names are on the mesh, or on the object in older files.
                let groups = engine
                    .mesh_vertex_group_names(object)
                    .map_err(|e| e.to_string())?;
                if flags & ARMATURE_GROUPS == 0 || groups.is_empty() {
                    continue;
                }
                if !stack.is_empty() {
                    return Err("armature after topology-changing modifiers requires Blender".into());
                }
                let Some(arm_data) = rig_val.follow("data") else {
                    continue;
                };
                if arm_data.ptr("adt") != 0 {
                    return Err(
                        "animated armature data can change bone membership; requires Blender"
                            .into(),
                    );
                }
                let rig_handle = engine
                    .items(Kind::Object)
                    .into_iter()
                    .find(|h| h.old() == rig_val.old())
                    .ok_or("missing armature object")?;
                let file = engine.document();
                let Some(arm_parsed) = file.armatures().find(|a| a.old == arm_data.old()) else {
                    continue;
                };
                let mut bone_info: HashMap<&str, (usize, glam::Mat4, Option<String>)> =
                    HashMap::new();
                for (bi, bone) in arm_parsed.bones.iter().enumerate() {
                    if bone.flag & BONE_NO_DEFORM != 0 {
                        continue;
                    }
                    let unsupported = if bone.segments > 1 {
                        Some(format!(
                            "B-Bone deformation on bone '{}' is not supported",
                            bone.name
                        ))
                    } else if bone.flag & BONE_MULT_VG_ENV != 0 {
                        Some(format!(
                            "bone '{}' multiplies vertex weights by its envelope",
                            bone.name
                        ))
                    } else {
                        None
                    };
                    let rest_inv = glam::Mat4::from_cols_array_2d(&bone.rest).inverse();
                    if !rest_inv.is_finite() {
                        return Err("singular armature bind transform".into());
                    }
                    bone_info.insert(bone.name.as_str(), (bi, rest_inv, unsupported));
                }
                enum SlotBinding {
                    Ignored,
                    Unsupported(String),
                    Slot(u32),
                }
                let mut bindings = Vec::with_capacity(groups.len());
                let mut indices = Vec::new();
                let mut rest_inv = Vec::new();
                for group in &groups {
                    let b = match bone_info.get(group.as_str()) {
                        Some(&(bi, inv, Some(ref reason))) => {
                            let _ = (bi, inv);
                            SlotBinding::Unsupported(reason.clone())
                        }
                        Some(&(bi, inv, None)) => {
                            let slot = indices.len() as u32;
                            indices.push(bi);
                            rest_inv.push(inv);
                            SlotBinding::Slot(slot)
                        }
                        None => SlotBinding::Ignored,
                    };
                    bindings.push(b);
                }
                let mut weights = Vec::with_capacity(base.positions.len());
                for v in 0..base.positions.len() {
                    let mut row = Vec::new();
                    if let Some(entries) = base.weights.get(v) {
                        for &(group_idx, weight) in entries {
                            if !weight.is_finite() {
                                return Err("armature vertex weight is not finite".into());
                            }
                            if weight == 0.0 {
                                continue;
                            }
                            match bindings.get(group_idx as usize) {
                                Some(SlotBinding::Slot(slot)) => row.push((*slot, weight)),
                                Some(SlotBinding::Unsupported(reason)) => {
                                    return Err(format!("armature modifier: {reason}"));
                                }
                                _ => {}
                            }
                        }
                    }
                    weights.push(row);
                }
                if indices.is_empty() {
                    continue;
                }
                armatures.push(ArmatureBinding {
                    target: rig_handle,
                    indices,
                    rest_inv,
                    stack_index: stack.len(),
                });
                Modifier::Armature {
                    weights,
                    poses: Vec::with_capacity(frames),
                    rig_to_mesh: Vec::with_capacity(frames),
                    preserve_volume: flags & ARMATURE_QUATERNION != 0,
                }
            }
            "SUBSURF" => {
                let levels = m.int("levels").max(0) as u32;
                if levels == 0 {
                    continue;
                }
                let flags = m.int("flags");
                let limit = flags & 64 == 0;
                if limit && m.int("quality") != 3 {
                    return Err("SUBSURF requires default limit quality".into());
                }
                let simplify = engine
                    .active_scene()
                    .and_then(|scene| engine.value(scene))
                    .is_ok_and(|scene| scene.int("r.mode") & SCENE_SIMPLIFY != 0);
                if simplify {
                    return Err("scene subdivision simplification requires Blender".into());
                }
                let creased = |attribute: &str| {
                    engine
                        .foreach_get_floats(object, "attributes", attribute, 1)
                        .is_ok()
                };
                if m.int("subdivType") != 0
                    || (flags & 16 != 0
                        && (creased("crease_edge")
                            || creased("crease_vert")
                            || layered_creases(data)))
                {
                    return Err("SUBSURF needs uncreased Catmull-Clark".into());
                }
                Modifier::Subsurf {
                    levels,
                    keep_corners: m.int("boundary_smooth") == 1,
                    limit,
                }
            }
            "DISPLACE" => {
                if m.ptr("texture") != 0 || m.int("space") != 0 {
                    return Err("textured or global DISPLACE requires Blender".into());
                }
                let axis = match m.int("direction") {
                    0 => Some([1.0, 0.0, 0.0]),
                    1 => Some([0.0, 1.0, 0.0]),
                    2 => Some([0.0, 0.0, 1.0]),
                    3 => None,
                    _ => return Err("unsupported DISPLACE direction".into()),
                };
                let distance = (1.0 - m.float("midlevel")) * m.float("strength");
                if !distance.is_finite() {
                    return Err("DISPLACE strength is out of range".into());
                }
                Modifier::Displace { axis, distance }
            }
            "SHRINKWRAP" => {
                let Some(modifier) = shrinkwrap(engine, name, m)? else {
                    continue;
                };
                if frames > 1 {
                    return Err(FRAME_RANGE.into());
                }
                modifier
            }
            "SMOOTH" => {
                let flags = m.int("flag");
                Modifier::Smooth {
                    factor: m.float("fac"),
                    iterations: m.int("repeat").max(0) as u32,
                    axes: [flags & 2 != 0, flags & 4 != 0, flags & 8 != 0],
                    corrective: false,
                    only_smooth: false,
                }
            }
            "CORRECTIVE_SMOOTH" => {
                let flags = m.int("flag");
                if flags & 4 != 0
                    || m.int("smooth_type") != 0
                    || m.int("rest_source") != 0
                    || m.float("scale") != 1.0
                {
                    return Err("unsupported CORRECTIVE_SMOOTH settings".into());
                }
                Modifier::Smooth {
                    factor: m.float("lambda"),
                    iterations: m.int("repeat").max(0) as u32,
                    axes: [true; 3],
                    corrective: true,
                    only_smooth: flags & 2 != 0,
                }
            }
            "WEIGHTED_NORMAL" => {
                let flags = m.int("flag");
                if flags & (1 | 4) != 0 {
                    return Err(
                        "WEIGHTED_NORMAL sharp fans or face influence require Blender".into(),
                    );
                }
                let mode = m.int("mode");
                if !(0..=2).contains(&mode) {
                    return Err("unknown weight mode".into());
                }
                Modifier::WeightedNormal {
                    weight: m.int("weight").max(0) as u32,
                    threshold: m.float("thresh"),
                    mode: mode as u32,
                }
            }
            _ => {
                return Err(format!(
                    "unsupported {kind} modifier: {}",
                    m.string("modifier.name")
                ));
            }
        };
        stack.push(modifier);
    }
    if animated {
        return Err(FRAME_RANGE.into());
    }
    let mesh = Mesh {
        faces: polygons(&base),
        edges: base
            .edges
            .iter()
            .map(|e| e.map(|v| v.max(0) as u32))
            .collect(),
        positions: base.positions,
    };
    Ok((mesh, stack, armatures))
}

/// The mesh objects the shown SHRINKWRAP modifiers of `name` wrap onto.
fn wrap_targets(engine: &NativeEngine, name: &str) -> Result<Vec<String>, CommandError> {
    let object = mesh_object(engine, name)?;
    let mut targets = Vec::new();
    for handle in engine.modifiers(object).map_err(shim)? {
        let m = engine.value(handle).map_err(shim)?;
        if m.int("modifier.mode") & MODE_VIEWPORT == 0
            || engine.modifier_kind(handle).map_err(shim)? != "SHRINKWRAP"
        {
            continue;
        }
        if let Some(target) = m.follow("target")
            && target.int("type") == OBJECT_MESH
            && target.old() != object.old()
            && !targets.iter().any(|known| known == target.id_name())
        {
            targets.push(target.id_name().to_string());
        }
    }
    Ok(targets)
}

/// Every frame of `name` on the GPU in one batch, or why not. A stack without rig poses is
/// the same at every frame, so it is read once: at the first frame asked for, or from the
/// scene as it stands. The stack is compiled from the authored settings, which viewports
/// show; only the surface a SHRINKWRAP wraps onto is evaluated, with its viewport stack.
fn gpu_batch(
    engine: &mut NativeEngine,
    name: &str,
    frames: &[i32],
    explicit: bool,
) -> Result<Output, String> {
    let count = frames.len();
    let first = frames.first().copied().filter(|_| explicit);
    let targets = wrap_targets(engine, name).map_err(|e| e.message)?;
    let read = |engine: &mut NativeEngine| {
        capture::at_frame(engine, first, |engine| Ok(gpu_inputs(engine, name, count)))
    };
    let (mesh, mut stack, bindings) = if targets.is_empty() {
        read(engine)
    } else {
        with_viewport_stacks(engine, &targets, read)
    }
    .map_err(|e| e.message)??;
    if !bindings.is_empty() {
        let mut pose_err: Option<String> = None;
        let sample_frames = explicit.then_some(frames);
        let sweep_res = sweep(engine, sample_frames, &[], |engine, _| {
            if pose_err.is_some() {
                return Ok(());
            }
            let obj_world = match capture::object(engine, name) {
                Ok(info) => m4_to_glam(&info.matrix_world),
                Err(e) => {
                    pose_err = Some(e.message);
                    return Ok(());
                }
            };
            let obj_inv = obj_world.inverse();
            if !obj_inv.is_finite() {
                pose_err = Some("singular armature bind transform".into());
                return Ok(());
            }
            for binding in &bindings {
                let eval_pose = match engine.evaluated_bone_matrices(binding.target) {
                    Ok(p) => p,
                    Err(e) => {
                        pose_err = Some(e.to_string());
                        return Ok(());
                    }
                };
                let to_mesh = obj_inv * eval_pose.world;
                if !to_mesh.inverse().is_finite() {
                    pose_err = Some("singular armature bind transform".into());
                    return Ok(());
                }
                let mut palette = Vec::with_capacity(binding.indices.len());
                for (&bi, &inv) in binding.indices.iter().zip(&binding.rest_inv) {
                    let Some(bone) = eval_pose.bones.get(bi) else {
                        pose_err = Some("missing pose bone".into());
                        return Ok(());
                    };
                    let ch = bone.matrix * inv;
                    if !ch.is_finite() {
                        pose_err = Some("singular armature bind transform".into());
                        return Ok(());
                    }
                    palette.push(ch);
                }
                if let Some(Modifier::Armature {
                    poses, rig_to_mesh, ..
                }) = stack.get_mut(binding.stack_index)
                {
                    poses.push(palette);
                    rig_to_mesh.push(to_mesh);
                }
            }
            Ok(())
        });
        sweep_res.map_err(|e| e.message)?;
        if let Some(err) = pose_err {
            return Err(err);
        }
    }
    let out =
        ba_eval_gpu::evaluate(&mesh, &stack, count, DEFAULT_BUDGET).map_err(|e| e.to_string())?;
    let vertices = out.positions.len();
    if !vertices.is_multiple_of(count)
        || out.normals.len() != vertices
        || !finite(&out.positions)
        || !finite(&out.normals)
        || out
            .faces
            .iter()
            .any(|face| face.len() < 3 || face.iter().any(|&v| v as usize >= vertices / count))
    {
        return Err("invalid evaluation buffer".into());
    }
    Ok(out)
}

/// Runs `read` on a private copy of the session and drops the copy: what `read` edits or
/// seeks never reaches the scene, its revisions or anything subscribed to it.
fn on_copy<T>(
    engine: &mut NativeEngine,
    read: impl FnOnce(&mut NativeEngine) -> Result<T, CommandError>,
) -> Result<T, CommandError> {
    let mut out = None;
    // An error is how a transaction discards its candidate.
    let _ = engine.transaction(|copy| -> Result<(), ShimError> {
        out = Some(read(copy));
        Err(ShimError::invalid("read-only"))
    });
    out.unwrap_or_else(|| {
        Err(CommandError::new(
            ErrorCode::InternalError,
            "the session could not be copied for a read",
        ))
    })
}

/// Runs `f` at each of `frames`, or once on the scene as it stands, between frames too, when
/// none were asked for. Objects of `show` that are hidden from both viewports and renders are
/// shown for the read, on a private copy, so that their modifiers are evaluated.
pub(super) fn sweep(
    engine: &mut NativeEngine,
    frames: Option<&[i32]>,
    show: &[String],
    mut f: impl FnMut(&NativeEngine, i32) -> Result<(), CommandError>,
) -> Result<(), CommandError> {
    if let Some(frames) = frames {
        return capture::at_frames_showing(engine, frames, show, f);
    }
    let frame = engine.frame();
    let hidden = |object: Handle, flag: &str| {
        engine
            .get_json(object, flag)
            .is_ok_and(|value| value == Value::Bool(true))
    };
    let disabled: Vec<Handle> = show
        .iter()
        .filter_map(|name| author::object_handle(engine, name).ok())
        .filter(|&object| hidden(object, "hide_viewport") && hidden(object, "hide_render"))
        .collect();
    if disabled.is_empty() {
        return f(engine, frame);
    }
    on_copy(engine, |copy| {
        for object in disabled {
            // A linked or driven flag cannot be cleared: that object stays its base mesh, as
            // it does when frames are asked for.
            let _ = copy.set_json(object, "hide_viewport", json!(false));
        }
        f(copy, frame)
    })
}

/// The pointers through which a modifier reads another object's evaluated geometry, and so
/// that object's own stack. An object a modifier takes only a transform or a pose from
/// (a mirror object, a rig, a projector) is not read that way, and a boolean reads its
/// object or its collection, as its operand setting says; the other pointer is a leftover.
fn geometry_pointers(kind: &str, modifier: ba_data_abi::blend::Value<'_>) -> &'static [&'static str] {
    match kind {
        "BOOLEAN" => {
            let flag = modifier.int("flag");
            if modifier.field("flag").is_none() || flag & BOOLEAN_OBJECT != 0 {
                &["object"]
            } else if flag & BOOLEAN_COLLECTION != 0 {
                &["collection"]
            } else {
                &[]
            }
        }
        "SHRINKWRAP" => &["target", "auxTarget"],
        "ARRAY" => &["start_cap", "end_cap", "curve_ob"],
        "CURVE" | "LATTICE" | "MESH_DEFORM" => &["object"],
        "SURFACE_DEFORM" => &["target"],
        "DATA_TRANSFER" => &["ob_source"],
        "WEIGHT_VG_PROXIMITY" => &["proximity_ob_target"],
        _ => &[],
    }
}

/// The addresses of the objects whose evaluated geometry a modifier reads: the objects its
/// [`geometry_pointers`] name and the members of the collections they name. Objects named
/// only in a node group's inputs are not found.
fn stack_addresses(kind: &str, modifier: ba_data_abi::blend::Value<'_>) -> Vec<u64> {
    let mut out = Vec::new();
    for pointer in geometry_pointers(kind, modifier) {
        let address = modifier.ptr(pointer);
        let Some(target) = modifier.get(address).filter(|_| address != 0) else {
            continue;
        };
        if target.ty() == "Object" {
            out.push(address);
            continue;
        }
        let mut pending = vec![target];
        let mut visited = HashSet::new();
        while let Some(collection) = pending.pop() {
            if collection.ty() != "Collection" || !visited.insert(collection.old()) {
                continue;
            }
            out.extend(
                collection
                    .list("gobject")
                    .map(|link| link.ptr("ob"))
                    .filter(|&member| member != 0),
            );
            pending.extend(
                collection
                    .list("children")
                    .filter_map(|child| child.follow("collection")),
            );
        }
    }
    out
}

/// The settings to change so that the listed mesh objects' stacks render what viewports show:
/// each modifier evaluated in renders exactly when viewports evaluate it into the mesh, and
/// at the viewport's subdivision level. The same goes for the objects those stacks read,
/// found by address, each once; a modifier viewports do not evaluate reads none. A level
/// that cannot be set is refused, since the mesh would be the render's.
fn viewport_edits(
    engine: &NativeEngine,
    names: &[String],
) -> Result<Vec<(Handle, &'static str, Value)>, CommandError> {
    let cap = viewport_level_cap(engine);
    let mut objects = Vec::new();
    for name in names {
        objects.push(mesh_object(engine, name)?);
    }
    let mut seen: HashSet<u64> = objects.iter().map(|object| object.old()).collect();
    // Every object of the file by its address, gathered when a stack first reads one.
    let mut known: Option<HashMap<u64, Handle>> = None;
    let mut edits = Vec::new();
    let mut next = 0;
    while let Some(&object) = objects.get(next) {
        next += 1;
        for handle in engine.modifiers(object).map_err(shim)? {
            let m = engine.value(handle).map_err(shim)?;
            let mode = m.int("modifier.mode");
            let kind = engine.modifier_kind(handle).map_err(shim)?;
            let levels = subdivision_levels(kind, m, cap);
            let evaluated = in_viewport_mesh(kind, mode, levels);
            if evaluated != (mode & MODE_RENDER != 0) {
                edits.push((handle, "show_render", json!(evaluated)));
            }
            if !evaluated {
                continue;
            }
            if let Some((viewport, render)) = levels.filter(|(viewport, render)| viewport != render)
            {
                if kind != "SUBSURF" && kind != "MULTIRES" {
                    return Err(invalid_state(format!(
                        "{}: {kind} modifier '{}' shows level {viewport} in viewports and level {render} in renders, and only its render level can be evaluated",
                        engine.value(object).map_err(shim)?.id_name(),
                        m.string("modifier.name")
                    ))
                    .with_hint("Set the modifier's render level to its viewport level."));
                }
                edits.push((handle, "render_levels", json!(viewport)));
            }
            for address in stack_addresses(kind, m) {
                if !seen.insert(address) {
                    continue;
                }
                let known = known.get_or_insert_with(|| {
                    engine
                        .items(Kind::Object)
                        .into_iter()
                        .map(|object| (object.old(), object))
                        .collect()
                });
                objects.extend(known.get(&address));
            }
        }
    }
    Ok(edits)
}

/// Evaluation follows what renders: a modifier's render visibility and render levels. Runs
/// `read` with the listed mesh objects' stacks rendering what viewports show, for the reads
/// that report the viewport's mesh. The settings are changed on a private copy only; when
/// viewports and renders already agree, `read` sees the session itself. A setting that
/// cannot be changed there (a linked object, a driven or out-of-range value) is a state of
/// the scene, not a fault of the request.
pub(crate) fn with_viewport_stacks<T>(
    engine: &mut NativeEngine,
    names: &[String],
    read: impl FnOnce(&mut NativeEngine) -> Result<T, CommandError>,
) -> Result<T, CommandError> {
    let edits = viewport_edits(engine, names)?;
    if edits.is_empty() {
        return read(engine);
    }
    on_copy(engine, |copy| {
        let mut refused = None;
        let set = copy.transaction(|staged| {
            for (handle, path, value) in edits {
                staged
                    .set_json(handle, path, value)
                    .inspect_err(|_| refused = Some(handle))?;
            }
            Ok(())
        });
        if let Err(error) = set {
            let owner = refused
                .and_then(|handle| {
                    let owners = copy.items(Kind::Object);
                    owners.into_iter().find(|o| o.old() == handle.owner())
                })
                .and_then(|owner| copy.value(owner).ok())
                .map_or("a modifier stack", |owner| owner.id_name());
            return Err(invalid_state(format!(
                "{owner}: the viewport modifier settings cannot be evaluated: {}",
                shim(error).message
            ))
            .with_hint(UNSETTABLE));
        }
        read(copy)
    })
}

/// The modifiers of an object's viewport stack that do nothing as they are set: one that
/// deforms by another object and names none, a boolean without its operand, a rig without
/// bones. Blender skips them; the scene's evaluator gives up on a stack that holds one.
fn idle_modifiers(engine: &NativeEngine, object: Handle) -> Result<Vec<Handle>, CommandError> {
    let cap = viewport_level_cap(engine);
    let mut idle = Vec::new();
    for handle in engine.modifiers(object).map_err(shim)? {
        let m = engine.value(handle).map_err(shim)?;
        let kind = engine.modifier_kind(handle).map_err(shim)?;
        let levels = subdivision_levels(kind, m, cap);
        if !in_viewport_mesh(kind, m.int("modifier.mode"), levels) {
            continue;
        }
        let unset = |pointer: &str| m.ptr(pointer) == 0;
        let does_nothing = match kind {
            "ARMATURE" => m
                .follow("object")
                .filter(|rig| rig.int("type") == OBJECT_ARMATURE)
                .and_then(|rig| rig.follow("data"))
                .is_none_or(|armature| armature.list("bonebase").next().is_none()),
            "BOOLEAN" => match geometry_pointers(kind, m) {
                ["object"] => m
                    .follow("object")
                    .is_none_or(|operand| operand.int("type") != OBJECT_MESH),
                operands => operands.is_empty(),
            },
            "CURVE" | "LATTICE" | "HOOK" | "MESH_DEFORM" => unset("object"),
            "SHRINKWRAP" | "SURFACE_DEFORM" => unset("target"),
            _ => false,
        };
        if does_nothing {
            idle.push(handle);
        }
    }
    Ok(idle)
}

/// Runs `read` with the idle modifiers of `name` taken out of its stack, on a private copy
/// when there are any. One that cannot be taken out stays, for the evaluator to stop at.
fn without_idle_modifiers<T>(
    engine: &mut NativeEngine,
    name: &str,
    read: impl FnOnce(&mut NativeEngine) -> Result<T, CommandError>,
) -> Result<T, CommandError> {
    let object = mesh_object(engine, name)?;
    let idle = idle_modifiers(engine, object)?;
    if idle.is_empty() {
        return read(engine);
    }
    on_copy(engine, |copy| {
        for handle in idle {
            let _ = copy.set_json(handle, "show_render", json!(false));
        }
        read(copy)
    })
}

/// The rows of every object at every frame. Frames that were not asked for (`explicit` off)
/// are not sought: the one frame is the scene as it stands.
fn evaluate(
    engine: &mut NativeEngine,
    names: &[String],
    frames: &[i32],
    explicit: bool,
    solver: &str,
) -> Result<Vec<Row>, CommandError> {
    let mut rows = Vec::new();
    let mut elements: usize = 0;
    let mut charge = |row: &Row| {
        elements = elements.checked_add(row.elements()).ok_or_else(|| {
            validation("mesh.evaluate result element count overflows")
        })?;
        Ok::<(), CommandError>(())
    };
    for name in names {
        let mut fallback = None;
        let gpu = if solver == "BLENDER" {
            None
        } else {
            match gpu_batch(engine, name, frames, explicit) {
                Ok(out) => Some(out),
                Err(reason) if solver == "AUTO" => {
                    fallback = Some(reason);
                    None
                }
                Err(reason) => {
                    return Err(invalid_state(format!("{name}: {reason}")).with_hint(
                        "Pass solver AUTO to fall back to the BLENDER solver, or solver BLENDER.",
                    ));
                }
            }
        };
        if let Some(out) = gpu {
            let n = out.positions.len() / frames.len();
            for (index, &frame) in frames.iter().enumerate() {
                let span = index * n..(index + 1) * n;
                let row = Row {
                    object: name.clone(),
                    frame,
                    gpu: true,
                    positions: out.positions[span.clone()].to_vec(),
                    normals: out.normals[span].to_vec(),
                    faces: out.faces.clone(),
                    corner_normals: None,
                    fallback: None,
                };
                charge(&row)?;
                rows.push(row);
            }
        } else {
            // Only this read needs the stack as viewports show it.
            let shown = std::slice::from_ref(name);
            with_viewport_stacks(engine, shown, |engine| {
                without_idle_modifiers(engine, name, |engine| {
                    sweep(
                        engine,
                        explicit.then_some(frames),
                        shown,
                        |engine, frame| {
                            let mut row = reference(engine, name).map_err(|mut error| {
                                // Neither solver evaluates the stack: say why the GPU did not.
                                if let (Some(reason), Some(details)) =
                                    (&fallback, error.details.as_mut())
                                {
                                    error.message =
                                        format!("{}; the GPU solver: {reason}", error.message);
                                    details["gpu"] = json!(reason);
                                }
                                error
                            })?;
                            row.frame = frame;
                            row.fallback = fallback.clone();
                            charge(&row)?;
                            rows.push(row);
                            Ok(())
                        },
                    )
                })
            })?;
        }
    }
    Ok(rows)
}

/// Location, XYZ Euler rotation and scale of an affine matrix; a mirroring matrix gets a
/// negative scale on every axis, as Blender decomposes it.
fn decompose(matrix: &M4) -> (V3, V3, V3) {
    let mut axes = [0, 1, 2].map(|c| column(matrix, c));
    let mut size = axes.map(length);
    if dot(axes[0], cross(axes[1], axes[2])) < 0.0 {
        size = size.map(|s| -s);
    }
    for (axis, &s) in axes.iter_mut().zip(&size) {
        if s != 0.0 {
            *axis = scale(*axis, 1.0 / s);
        }
    }
    let cy = axes[0][0].hypot(axes[0][1]);
    let rotation = if cy > 16.0 * f64::from(f32::EPSILON) {
        [
            axes[1][2].atan2(axes[2][2]),
            (-axes[0][2]).atan2(cy),
            axes[0][1].atan2(axes[0][0]),
        ]
    } else {
        [
            (-axes[2][1]).atan2(axes[1][1]),
            (-axes[0][2]).atan2(cy),
            0.0,
        ]
    };
    (translation(matrix), rotation, size)
}

/// The longest datablock name the file's format holds, in bytes.
fn name_limit(engine: &NativeEngine, object: Handle) -> usize {
    engine
        .value(object)
        .ok()
        .and_then(|value| value.field("id.name"))
        .map_or(63, |field| field.bytes().len().saturating_sub(3))
}

/// The name of a snapshot of `name`: the name with the snapshot suffix, shortened at a
/// character boundary to leave room for the suffix within `limit` bytes.
fn snapshot_name(name: &str, limit: usize) -> String {
    let room = limit.saturating_sub(SNAPSHOT_SUFFIX.len()).min(name.len());
    format!(
        "{}{SNAPSHOT_SUFFIX}",
        &name[..name.floor_char_boundary(room)]
    )
}

/// A new smooth-shaded object holding `row`'s mesh where `name` is evaluated, with the
/// row's vertex normals as its custom normals.
fn snapshot(engine: &mut NativeEngine, name: &str, row: &Row) -> Result<String, CommandError> {
    let matrix = capture::object(engine, name)?.matrix_world;
    let limit = name_limit(engine, author::object_handle(engine, name)?);
    let geometry = author::from_polygons(&row.positions, &row.faces);
    let created = author::create_mesh_object(engine, &snapshot_name(name, limit), &geometry, None)?;
    engine.mesh_set_smooth(&created, true).map_err(shim)?;
    let mesh = author::mesh_handle(engine, &created)?;
    let corner_count: usize = row.faces.iter().map(Vec::len).sum();
    if let Some(split) = row
        .corner_normals
        .as_deref()
        .filter(|split| split.len() == corner_count && !split.is_empty())
    {
        engine
            .foreach_set_floats(mesh, "loops", "normal", split.as_flattened())
            .map_err(shim)?;
    } else if row.normals.len() == row.positions.len() && !row.normals.is_empty() {
        engine
            .foreach_set_floats(mesh, "vertices", "normal", row.normals.as_flattened())
            .map_err(shim)?;
    }
    let (location, rotation, size) = decompose(&matrix);
    author::set_transform(engine, &created, Some(location), Some(rotation), Some(size))?;
    Ok(created)
}

fn handle(ctx: &mut NativeCommandContext<'_>, p: &Value) -> Result<Value, CommandError> {
    let names = str_list(p, "objects")
        .filter(|names| !names.is_empty())
        .ok_or_else(|| validation("objects required"))?;
    let solver = str_param(p, "solver").unwrap_or("AUTO");
    let apply = bool_param(p, "apply", false);
    let current = ctx.engine.frame();
    let listed = p.get("frames").and_then(Value::as_array);
    let frames = match listed {
        Some(list) => list
            .iter()
            .map(|x| frame_number(x).ok_or_else(|| validation("invalid frame")))
            .collect::<Result<Vec<_>, _>>()?,
        None => vec![current],
    };
    if !(1..=256).contains(&frames.len()) || (apply && (frames != [current] || names.len() != 1)) {
        return Err(validation(
            "expected 1-256 frames; apply requires one object at the current frame",
        ));
    }
    let listing: Vec<&str> = names.iter().map(String::as_str).collect();
    scene_meshes(ctx.engine, &listing, None)?;
    let rows = evaluate(ctx.engine, &names, &frames, listed.is_some(), solver)?;
    let created = match rows.first() {
        Some(row) if apply => Some(snapshot(ctx.engine, &names[0], row)?),
        _ => None,
    };
    let results: Vec<Value> = rows
        .iter()
        .map(|row| row.json(created.as_deref()))
        .collect();
    Ok(json!({"results": results}))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_core_ops::testkit::Harness;
    use ba_core::engine_abi::ErrorCode;

    fn positions(row: &Value) -> Vec<[f32; 3]> {
        serde_json::from_value(row["positions"].clone()).unwrap()
    }

    fn faces(row: &Value) -> Vec<Vec<u32>> {
        serde_json::from_value(row["faces"].clone()).unwrap()
    }

    fn close(a: &[[f32; 3]], b: &[[f32; 3]], tolerance: f32) -> bool {
        a.len() == b.len()
            && a.iter()
                .zip(b)
                .all(|(p, q)| (0..3).all(|i| (p[i] - q[i]).abs() <= tolerance))
    }

    fn bounds(points: &[[f32; 3]]) -> ([f32; 3], [f32; 3]) {
        points
            .iter()
            .fold(([f32::MAX; 3], [f32::MIN; 3]), |(lo, hi), p| {
                (
                    [0, 1, 2].map(|i| lo[i].min(p[i])),
                    [0, 1, 2].map(|i| hi[i].max(p[i])),
                )
            })
    }

    /// Writes a field of a modifier record straight into the saved document, for settings
    /// the engine does not edit.
    fn poke(h: &mut Harness, object: &str, modifier: &str, field: &str, value: &[u8]) {
        let object = author::object_handle(&h.engine, object).unwrap();
        let handle = h.engine.find_modifier(object, modifier).unwrap();
        let record = h.engine.value(handle).unwrap();
        let at = record.block(record.old()).unwrap().start + record.field(field).unwrap().offset();
        let mut bytes = h.engine.exact_save().to_vec();
        bytes[at..at + value.len()].copy_from_slice(value);
        h.engine = NativeEngine::from_bytes(&bytes).unwrap();
    }
    fn normals(row: &Value) -> Vec<[f32; 3]> {
        serde_json::from_value(row["normals"].clone()).unwrap()
    }

    /// A flat-shaded 4 x 2 x 0.4 box.
    fn slab(h: &mut Harness, name: &str) {
        let cube = author::cube(1.0);
        let positions: Vec<[f32; 3]> = cube
            .positions
            .iter()
            .map(|p| [p[0] * 2.0, p[1], p[2] * 0.2])
            .collect();
        let geometry = author::from_polygons(&positions, &author::polygons(&cube));
        author::create_mesh_object(&mut h.engine, name, &geometry, None).unwrap();
    }

    fn weighted(h: &mut Harness, name: &str) {
        let object = author::object_handle(&h.engine, name).unwrap();
        h.engine
            .create_modifier(object, "WEIGHTED_NORMAL", "Weighted")
            .unwrap();
        poke(h, name, "Weighted", "weight", &50i16.to_le_bytes());
        poke(h, name, "Weighted", "thresh", &0.01f32.to_le_bytes());
    }

    #[test]
    fn weighted_normals_are_read_from_the_evaluated_mesh() {
        let mut h = Harness::empty();
        slab(&mut h, "Slab");
        weighted(&mut h, "Slab");
        let base = author::read_mesh(&h.engine, "Slab").unwrap();
        // Each vertex takes its three faces' normals weighted by their areas: 8, 1.6 and 0.8.
        let out = h.ok(
            "mesh.evaluate",
            json!({"objects": ["Slab"], "solver": "BLENDER"}),
        );
        let row = &out["results"][0];
        assert!(row.get("corner_normals").is_none());
        for (normal, point) in normals(row).iter().zip(&base.positions) {
            let sum = [0.1, 0.2, 1.0].map(f64::from);
            let expected = narrow(normalize(
                [0, 1, 2].map(|i| sum[i] * f64::from(point[i].signum())),
            ));
            assert!(close(&[*normal], &[expected], 1e-5), "{normal:?}");
        }
        let auto = h.ok("mesh.evaluate", json!({"objects": ["Slab"]}));
        assert!(close(&normals(&auto["results"][0]), &normals(row), 1e-4));

        // Keep Sharp splits the fans at the slab's flat faces: the corners of a vertex
        // disagree, so they are returned by corner and the vertex keeps its own normal.
        poke(&mut h, "Slab", "Weighted", "flag", &[1]);
        let out = h.ok("mesh.evaluate", json!({"objects": ["Slab"]}));
        let row = &out["results"][0];
        assert_eq!(row["solver"], "BLENDER");
        let split: Vec<[f32; 3]> = serde_json::from_value(row["corner_normals"].clone()).unwrap();
        let polygons = faces(row);
        assert_eq!(polygons, author::polygons(&base));
        assert_eq!(split.len(), 24);
        for (face, corners) in polygons.iter().zip(split.chunks(4)) {
            let [a, b, c] = [0, 1, 2].map(|i| v3(base.positions[face[i] as usize]));
            let flat = narrow(normalize(cross(sub(b, a), sub(c, a))));
            assert!(close(corners, &[flat; 4], 1e-5), "{corners:?} {flat:?}");
        }
        for (normal, point) in normals(row).iter().zip(&base.positions) {
            assert!(normal[0] * point[0] > 0.0 && normal[1] * point[1] > 0.0);
        }
    }

    #[test]
    fn subdivision_drops_authored_custom_normals() {
        let mut h = Harness::empty();
        slab(&mut h, "Slab");
        let mesh = author::mesh_handle(&h.engine, "Slab").unwrap();
        let up: Vec<f32> = (0..8).flat_map(|_| [0.0, 0.0, 1.0]).collect();
        h.engine
            .foreach_set_floats(mesh, "vertices", "normal", &up)
            .unwrap();
        let request = json!({"objects": ["Slab"], "solver": "BLENDER"});
        let out = h.ok("mesh.evaluate", request.clone());
        let row = &out["results"][0];
        assert_eq!(normals(row), vec![[0.0, 0.0, 1.0]; 8]);
        assert!(row.get("corner_normals").is_none());

        // The subdivided faces are flat shaded, with no custom normal left to report.
        let object = author::object_handle(&h.engine, "Slab").unwrap();
        h.engine
            .create_modifier(object, "SUBSURF", "Subdivision")
            .unwrap();
        let out = h.ok("mesh.evaluate", request);
        let row = &out["results"][0];
        assert_eq!(positions(row).len(), 26);
        assert!(
            row.get("corner_normals").is_none(),
            "{:?}",
            row["corner_normals"][0]
        );
        assert!(normals(row).iter().any(|n| n[2] < 0.0));
    }

    #[test]
    fn rig_settings_are_checked_before_vertex_groups() {
        let mut h = Harness::factory();
        let cube = author::object_handle(&h.engine, "Cube").unwrap();
        let modifier = h
            .engine
            .create_modifier(cube, "ARMATURE", "Armature")
            .unwrap();
        let data = h
            .engine
            .create(ba_core::dom::Kind::Armature, "Rig")
            .unwrap();
        let rig = h.engine.create_object("Rig", Some(data)).unwrap();
        h.engine.set_ptr(modifier, "object", Some(rig)).unwrap();
        let fallback = |h: &mut Harness| {
            let out = h.ok("mesh.evaluate", json!({"objects": ["Cube"]}));
            assert_eq!(out["results"][0]["solver"], "BLENDER");
            out["results"][0]["fallback"].as_str().unwrap().to_string()
        };
        // Envelopes deform a mesh without vertex groups.
        poke(
            &mut h,
            "Cube",
            "Armature",
            "deformflag",
            &2i16.to_le_bytes(),
        );
        assert_eq!(
            fallback(&mut h),
            "armature bone envelopes are not supported"
        );
        let refused = h.err(
            "mesh.evaluate",
            json!({"objects": ["Cube"], "solver": "GPU"}),
        );
        assert_eq!(refused.code, ErrorCode::InvalidState);
        // Multi Modifier is refused whatever the other settings are.
        poke(
            &mut h,
            "Cube",
            "Armature",
            "deformflag",
            &0i16.to_le_bytes(),
        );
        poke(&mut h, "Cube", "Armature", "multi", &1i16.to_le_bytes());
        assert_eq!(
            fallback(&mut h),
            "armature modifier 'Multi Modifier' is not supported"
        );
        let cube = author::object_handle(&h.engine, "Cube").unwrap();
        h.engine
            .vertex_group_assign(cube, "Bone", &[0, 1], &[1.0, 1.0], 0)
            .unwrap();
        poke(
            &mut h,
            "Cube",
            "Armature",
            "deformflag",
            &1i16.to_le_bytes(),
        );
        assert_eq!(
            fallback(&mut h),
            "armature modifier 'Multi Modifier' is not supported"
        );
        poke(&mut h, "Cube", "Armature", "multi", &0i16.to_le_bytes());
        // With valid vertex-group settings, GPU armature skinning now runs (or falls back only if no GPU).
        let out = h.ok("mesh.evaluate", json!({"objects": ["Cube"]}));
        assert!(
            out["results"][0]["fallback"]
                .as_str()
                .is_none_or(|r| r != "armature poses require Blender"),
            "{out}"
        );
    }

    #[test]
    fn objects_outside_the_scene_are_refused_by_every_solver() {
        let mut h = Harness::factory();
        let scene = h.engine.active_scene().unwrap();
        let mesh = h.engine.create(ba_core::dom::Kind::Mesh, "Orphan").unwrap();
        let object = h.engine.create_object("Orphan", Some(mesh)).unwrap();
        h.engine.mesh_replace(mesh, &author::cube(1.0)).unwrap();
        h.engine.unlink_object(scene, object).unwrap();
        assert!(!capture::object(&h.engine, "Orphan").unwrap().in_scene);
        let before = h.engine.exact_save().to_vec();
        for solver in ["AUTO", "GPU", "BLENDER"] {
            let refused = h.err(
                "mesh.evaluate",
                json!({"objects": ["Cube", "Orphan"], "solver": solver}),
            );
            assert_eq!(refused.code, ErrorCode::NotFound, "{solver}");
            assert!(refused.message.contains("Orphan"), "{}", refused.message);
        }
        assert_eq!(h.engine.exact_save(), before.as_slice());
    }

    #[test]
    fn a_snapshot_name_fits_the_datablock_limit() {
        let mut h = Harness::empty();
        slab(&mut h, "Slab");
        let object = author::object_handle(&h.engine, "Slab").unwrap();
        let limit = name_limit(&h.engine, object);
        assert!(limit >= 63);
        // Two-byte letters, so that the cut would fall inside one.
        let long = "é".repeat((limit - 3) / 2);
        slab(&mut h, &long);
        let out = h.ok(
            "mesh.evaluate",
            json!({"objects": [long], "solver": "BLENDER", "apply": true}),
        );
        let created = out["results"][0]["created"].as_str().unwrap();
        assert!(created.len() <= limit && created.len() > limit - 2);
        assert!(created.ends_with(".Evaluated") && created.starts_with("éé"));
        assert!(author::object_handle(&h.engine, created).is_ok());
        // A second snapshot gets a name of its own.
        let again = h.ok(
            "mesh.evaluate",
            json!({"objects": [long], "solver": "BLENDER", "apply": true}),
        );
        let second = again["results"][0]["created"].as_str().unwrap();
        assert!(second != created && second.len() <= limit);
    }

    #[test]
    fn a_snapshot_keeps_the_evaluated_normals() {
        let mut h = Harness::empty();
        slab(&mut h, "Slab");
        weighted(&mut h, "Slab");
        let out = h.ok(
            "mesh.evaluate",
            json!({"objects": ["Slab"], "solver": "BLENDER", "apply": true}),
        );
        let row = &out["results"][0];
        let created = row["created"].as_str().unwrap();
        let copy = h.ok(
            "mesh.evaluate",
            json!({"objects": [created], "solver": "BLENDER"}),
        );
        assert!(close(&normals(&copy["results"][0]), &normals(row), 1e-6));
        assert!(normals(row).iter().all(|n| n[2].abs() > 0.97));
    }

    #[test]
    fn apply_preserves_split_corner_normals() {
        let mut h = Harness::empty();
        slab(&mut h, "Slab");
        weighted(&mut h, "Slab");
        // Enable KEEP_SHARP (bit 0) so flat faces produce distinct corner normals per face.
        poke(&mut h, "Slab", "Weighted", "flag", &[1]);
        let out = h.ok(
            "mesh.evaluate",
            json!({"objects": ["Slab"], "solver": "BLENDER", "apply": true}),
        );
        let row = &out["results"][0];
        let split: Vec<[f32; 3]> = serde_json::from_value(row["corner_normals"].clone()).unwrap();
        assert_eq!(split.len(), 24);
        let created = row["created"].as_str().unwrap();
        let created_obj = author::object_handle(&h.engine, created).unwrap();
        let created_mesh = h.engine.mesh_read(created_obj).unwrap();
        match created_mesh.custom_normals {
            Some(CustomNormals::Float(ba_data_abi::blend::mesh::MeshDomain::Corner, ref cn)) => {
                assert!(close(cn, &split, 1e-5), "split corner normals not preserved");
            }
            other => panic!("expected Corner float custom normals, got {other:?}"),
        }
    }

    #[test]
    fn whole_numbered_floats_are_frames() {
        let mut h = Harness::factory();
        let out = h.ok(
            "mesh.evaluate",
            json!({"objects": ["Cube"], "frames": [1.0, 3.0]}),
        );
        assert_eq!(out["results"][1]["frame"], 3);
        for frames in [json!([1.5]), json!([2_000_000]), json!(["1"]), json!([])] {
            let params = json!({"objects": ["Cube"], "frames": frames});
            let refused = h
                .reg
                .run(
                    "mesh.evaluate",
                    &params,
                    &mut h.engine,
                    &mut h.state,
                    &mut h.config,
                    &h.specs,
                )
                .unwrap_err();
            assert_eq!(refused.code, ErrorCode::ValidationError, "{params}");
        }
        assert_eq!(frame_number(&json!(-1048574.0)), Some(-1_048_574));
        assert_eq!(frame_number(&json!(1e300)), None);
        assert_eq!(frame_number(&json!(u64::MAX)), None);
    }

    #[test]
    fn a_disabled_object_is_evaluated_and_the_scene_is_not_republished() {
        let mut h = Harness::factory();
        let cube = author::object_handle(&h.engine, "Cube").unwrap();
        h.engine
            .create_modifier(cube, "SUBSURF", "Subdivision")
            .unwrap();
        for flag in ["hide_viewport", "hide_render"] {
            h.engine.set_json(cube, flag, json!(true)).unwrap();
        }
        let before = h.engine.exact_save().to_vec();
        let revision = h.engine.snapshot().revision();
        let out = h.ok(
            "mesh.evaluate",
            json!({"objects": ["Cube"], "solver": "BLENDER", "frames": [1, 2]}),
        );
        // One viewport level, though renders subdivide twice.
        assert_eq!(positions(&out["results"][0]).len(), 26);
        assert_eq!(positions(&out["results"][1]).len(), 26);
        assert_eq!(h.engine.snapshot().revision(), revision);
        assert_eq!(h.engine.exact_save(), before.as_slice());
        assert_eq!(h.engine.frame(), 1);
    }

    #[test]
    fn malformed_faces_get_no_normal() {
        let points = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let faces = [vec![0, 1, 2], vec![0, 1], vec![], vec![0, 1, 9]];
        let normals = vertex_normals(&points, &faces);
        assert_eq!(normals[0], [0.0, 0.0, 1.0]);
        assert_eq!(normals.len(), 3);
    }
    #[test]
    fn modifier_settings_are_read_as_the_file_stores_them() {
        // A float read as an integer, or the reverse, reads as zero or as noise.
        let settings: [(&str, &[&str], &[&str]); 9] = [
            ("ARMATURE", &["deformflag", "multi"], &[]),
            (
                "SUBSURF",
                &[
                    "levels",
                    "renderLevels",
                    "flags",
                    "quality",
                    "subdivType",
                    "boundary_smooth",
                ],
                &[],
            ),
            ("MULTIRES", &["lvl"], &[]),
            (
                "DISPLACE",
                &["space", "direction"],
                &["midlevel", "strength"],
            ),
            ("SHRINKWRAP", &["shrinkType", "shrinkMode"], &["keepDist"]),
            ("SMOOTH", &["repeat", "flag"], &["fac"]),
            (
                "CORRECTIVE_SMOOTH",
                &["repeat", "flag", "smooth_type", "rest_source"],
                &["lambda", "scale"],
            ),
            ("WEIGHTED_NORMAL", &["weight", "mode", "flag"], &["thresh"]),
            ("BEVEL", &["flags"], &[]),
        ];
        let mut h = Harness::factory();
        let cube = author::object_handle(&h.engine, "Cube").unwrap();
        for (kind, integers, floats) in settings {
            let modifier = h.engine.create_modifier(cube, kind, kind).unwrap();
            let record = h.engine.value(modifier).unwrap();
            assert!(
                record
                    .field("modifier.mode")
                    .is_some_and(|f| f.ty() != "float")
            );
            for name in integers {
                let field = record
                    .field(name)
                    .unwrap_or_else(|| panic!("{kind}.{name}"));
                assert!(
                    field.ty() != "float" && field.bytes().len() <= 8,
                    "{kind}.{name}"
                );
            }
            for name in floats {
                let field = record
                    .field(name)
                    .unwrap_or_else(|| panic!("{kind}.{name}"));
                assert!(
                    field.ty() == "float" && field.bytes().len() == 4,
                    "{kind}.{name}"
                );
            }
        }
        let scene = h.engine.active_scene().unwrap();
        let scene = h.engine.value(scene).unwrap();
        assert!(scene.field("r.mode").is_some_and(|f| f.ty() == "int"));
    }

    /// Writes a field of a record straight into the document and reopens it, for settings
    /// the engine does not edit.
    fn poke_field(h: &mut Harness, record: Handle, field: &str, value: &[u8]) {
        let mut bytes = h.engine.document().as_bytes().to_vec();
        let data = h
            .engine
            .value(record)
            .unwrap()
            .field(field)
            .unwrap()
            .bytes();
        assert!(value.len() <= data.len(), "{field}");
        let at = data.as_ptr() as usize - h.engine.document().as_bytes().as_ptr() as usize;
        bytes[at..at + value.len()].copy_from_slice(value);
        h.engine = NativeEngine::from_bytes(&bytes).unwrap();
    }

    fn multires(h: &mut Harness, object: &str, viewport: u8, render: u8, total: u8) {
        for (field, level) in [("lvl", viewport), ("renderlvl", render), ("totlvl", total)] {
            poke(h, object, "Multires", field, &[level]);
        }
    }

    #[test]
    fn multires_shows_its_viewport_level_or_is_refused() {
        let mut h = Harness::factory();
        author::create_mesh_object(&mut h.engine, "Twin", &author::cube(1.0), None).unwrap();
        let cube = author::object_handle(&h.engine, "Cube").unwrap();
        h.engine
            .create_modifier(cube, "MULTIRES", "Multires")
            .unwrap();
        let base = author::read_mesh(&h.engine, "Cube").unwrap();
        let reference = json!({"objects": ["Cube"], "solver": "BLENDER"});

        // Renders subdivide further than viewports: MULTIRES render_levels is now synced
        // to the viewport level on a private copy so evaluation succeeds at lvl=1 (26 verts, 24 quads).
        multires(&mut h, "Cube", 1, 2, 2);
        let before = h.engine.exact_save().to_vec();
        let out = h.ok("mesh.evaluate", reference.clone());
        assert_eq!(positions(&out["results"][0]).len(), 26);
        assert_eq!(faces(&out["results"][0]).len(), 24);
        assert!(faces(&out["results"][0]).iter().all(|f| f.len() == 4));
        let auto = h.ok("mesh.evaluate", json!({"objects": ["Cube"]}));
        assert_eq!(positions(&auto["results"][0]).len(), 26);
        assert_eq!(h.engine.exact_save(), before.as_slice());

        // Both levels stop at the highest one the modifier holds.
        multires(&mut h, "Cube", 3, 5, 2);
        h.ok("mesh.evaluate", reference.clone());
        multires(&mut h, "Cube", 2, 2, 2);
        h.ok("mesh.evaluate", reference.clone());

        // Level 0 in viewports is the authored cage, whatever renders subdivide to.
        multires(&mut h, "Cube", 0, 2, 2);
        let out = h.ok("mesh.evaluate", reference.clone());
        assert_eq!(positions(&out["results"][0]), base.positions);
        assert_eq!(faces(&out["results"][0]), author::polygons(&base));
        let compared = h.ok(
            "mesh.compare",
            json!({"a": "Cube", "b": "Twin", "resolution": 8}),
        );
        assert_eq!(compared["summary"]["symmetric_mm"]["max"], 0.0);
    }

    #[test]
    fn a_multires_cage_keeps_its_custom_normals() {
        let mut h = Harness::empty();
        slab(&mut h, "Slab");
        let mesh = author::mesh_handle(&h.engine, "Slab").unwrap();
        let up: Vec<f32> = (0..8).flat_map(|_| [0.0, 0.0, 1.0]).collect();
        h.engine
            .foreach_set_floats(mesh, "vertices", "normal", &up)
            .unwrap();
        let object = author::object_handle(&h.engine, "Slab").unwrap();
        h.engine
            .create_modifier(object, "MULTIRES", "Multires")
            .unwrap();
        multires(&mut h, "Slab", 0, 2, 2);
        let out = h.ok(
            "mesh.evaluate",
            json!({"objects": ["Slab"], "solver": "BLENDER"}),
        );
        let row = &out["results"][0];
        assert_eq!(positions(row).len(), 8);
        assert_eq!(normals(row), vec![[0.0, 0.0, 1.0]; 8]);
        assert!(row.get("corner_normals").is_none());
    }

    #[test]
    fn a_subdivision_at_level_zero_keeps_the_faces() {
        let mut h = Harness::factory();
        let cube = author::object_handle(&h.engine, "Cube").unwrap();
        let modifier = h
            .engine
            .create_modifier(cube, "SUBSURF", "Subdivision")
            .unwrap();
        h.engine.set_json(modifier, "levels", json!(0)).unwrap();
        assert_eq!(h.engine.get_json(modifier, "render_levels").unwrap(), 2);
        let base = author::read_mesh(&h.engine, "Cube").unwrap();
        for solver in ["BLENDER", "AUTO"] {
            let out = h.ok(
                "mesh.evaluate",
                json!({"objects": ["Cube"], "solver": solver}),
            );
            let row = &out["results"][0];
            assert!(close(&positions(row), &base.positions, 1e-6), "{solver}");
            assert_eq!(faces(row), author::polygons(&base), "{solver}");
        }
    }

    #[test]
    fn particle_systems_are_not_part_of_the_viewport_mesh() {
        let mut h = Harness::factory();
        let cube = author::object_handle(&h.engine, "Cube").unwrap();
        let particles = h
            .engine
            .create_modifier(cube, "PARTICLE_SYSTEM", "Particles")
            .unwrap();
        // A render merges the particles' surface into the emitter's; a viewport does not.
        let edits = viewport_edits(&h.engine, &["Cube".to_string()]).unwrap();
        assert_eq!(edits, [(particles, "show_render", json!(false))]);
        let base = author::read_mesh(&h.engine, "Cube").unwrap();
        let before = h.engine.exact_save().to_vec();
        let out = h.ok(
            "mesh.evaluate",
            json!({"objects": ["Cube"], "solver": "BLENDER"}),
        );
        assert_eq!(positions(&out["results"][0]), base.positions);
        assert_eq!(faces(&out["results"][0]), author::polygons(&base));
        assert_eq!(h.engine.exact_save(), before.as_slice());
    }

    #[test]
    fn scene_simplification_caps_the_viewport_levels() {
        let mut h = Harness::factory();
        let cube = author::object_handle(&h.engine, "Cube").unwrap();
        let modifier = h
            .engine
            .create_modifier(cube, "SUBSURF", "Subdivision")
            .unwrap();
        h.engine.set_json(modifier, "levels", json!(2)).unwrap();
        let count = |h: &mut Harness, solver: &str| {
            let out = h.ok(
                "mesh.evaluate",
                json!({"objects": ["Cube"], "solver": solver}),
            );
            let row = &out["results"][0];
            (positions(row).len(), faces(row).len())
        };
        assert_eq!(count(&mut h, "BLENDER").0, 98);
        let scene = h.engine.active_scene().unwrap();
        let record = h.engine.value(scene).unwrap();
        assert!(record.field("r.simplify_subsurf").is_some());
        let mode = (record.int("r.mode") | SCENE_SIMPLIFY) as i32;
        poke_field(&mut h, scene, "r.mode", &mode.to_le_bytes());
        // The file's own limit of six levels is above the modifier's two.
        assert_eq!(count(&mut h, "BLENDER").0, 98);
        let scene = h.engine.active_scene().unwrap();
        poke_field(&mut h, scene, "r.simplify_subsurf", &1i16.to_le_bytes());
        assert_eq!(count(&mut h, "BLENDER").0, 26);
        assert_eq!(count(&mut h, "AUTO").0, 26);
        let scene = h.engine.active_scene().unwrap();
        poke_field(&mut h, scene, "r.simplify_subsurf", &0i16.to_le_bytes());
        assert_eq!(count(&mut h, "BLENDER"), (8, 6));
    }

    #[test]
    fn a_driven_hidden_object_reads_alike_with_and_without_frames() {
        let mut h = Harness::factory();
        author::create_mesh_object(&mut h.engine, "Twin", &author::cube(1.0), None).unwrap();
        let cube = author::object_handle(&h.engine, "Cube").unwrap();
        h.engine.create_modifier(cube, "ARRAY", "Array").unwrap();
        for flag in ["hide_render", "hide_viewport"] {
            h.engine.set_json(cube, flag, json!(true)).unwrap();
        }
        // The driver keeps the flag from being cleared for the read.
        h.engine.driver_add(cube, "hide_viewport", 0).unwrap();
        assert!(
            h.engine
                .set_json(cube, "hide_viewport", json!(false))
                .is_err()
        );
        let frame = h.engine.frame();
        let evaluated = |h: &mut Harness, frames: Option<i32>| {
            let mut request = json!({"objects": ["Cube"], "solver": "BLENDER"});
            if let Some(frame) = frames {
                request["frames"] = json!([frame]);
            }
            positions(&h.ok("mesh.evaluate", request)["results"][0])
        };
        assert_eq!(evaluated(&mut h, None), evaluated(&mut h, Some(frame)));
        let compared = |h: &mut Harness, frames: Option<i32>| {
            let mut request = json!({"a": "Cube", "b": "Twin", "resolution": 8});
            if let Some(frame) = frames {
                request["frames"] = json!([frame]);
            }
            h.ok("mesh.compare", request)["summary"]["symmetric_mm"].clone()
        };
        assert_eq!(compared(&mut h, None), compared(&mut h, Some(frame)));
        let inspected = h.ok("mesh.inspect", json!({"object": "Cube"}));
        assert_eq!(
            inspected["vertices"].as_u64().unwrap() as usize,
            evaluated(&mut h, None).len()
        );
    }

    #[test]
    fn the_objects_a_stack_reads_show_their_viewport_stacks_too() {
        let mut h = Harness::factory();
        let sphere = author::uv_sphere(3.0, 48, 24);
        author::create_mesh_object(&mut h.engine, "Ball", &sphere, None).unwrap();
        let cube = author::object_handle(&h.engine, "Cube").unwrap();
        let ball = author::object_handle(&h.engine, "Ball").unwrap();
        let wrap = h
            .engine
            .create_modifier(cube, "SHRINKWRAP", "Wrap")
            .unwrap();
        h.engine.set_ptr(wrap, "target", Some(ball)).unwrap();
        // The target subdivides in renders only: viewports wrap onto its authored mesh.
        let smooth = h
            .engine
            .create_modifier(ball, "SUBSURF", "Subdivision")
            .unwrap();
        h.engine
            .set_json(smooth, "show_viewport", json!(false))
            .unwrap();
        let edits = viewport_edits(&h.engine, &["Cube".to_string()]).unwrap();
        assert_eq!(edits, [(smooth, "show_render", json!(false))]);
        let before = h.engine.exact_save().to_vec();
        let out = h.ok(
            "mesh.evaluate",
            json!({"objects": ["Cube"], "solver": "BLENDER"}),
        );
        for p in positions(&out["results"][0]) {
            let radius = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
            assert!(radius > 2.97 && radius < 3.0001, "{radius}");
        }
        assert_eq!(h.engine.exact_save(), before.as_slice());

        // A target that reads the wrapped object back is visited once.
        let back = h
            .engine
            .create_modifier(ball, "SHRINKWRAP", "Back")
            .unwrap();
        h.engine.set_ptr(back, "target", Some(cube)).unwrap();
        h.engine
            .set_json(back, "show_viewport", json!(false))
            .unwrap();
        let edits = viewport_edits(&h.engine, &["Cube".to_string()]).unwrap();
        assert_eq!(
            edits,
            [
                (smooth, "show_render", json!(false)),
                (back, "show_render", json!(false))
            ]
        );
    }

    /// Writes bytes into a field of a record, `skip` bytes in, and reopens the document.
    fn poke_at(h: &mut Harness, record: Handle, field: &str, skip: usize, value: &[u8]) {
        let mut bytes = h.engine.document().as_bytes().to_vec();
        let data = h
            .engine
            .value(record)
            .unwrap()
            .field(field)
            .unwrap()
            .bytes();
        assert!(skip + value.len() <= data.len(), "{field}");
        let at = data.as_ptr() as usize - h.engine.document().as_bytes().as_ptr() as usize + skip;
        bytes[at..at + value.len()].copy_from_slice(value);
        h.engine = NativeEngine::from_bytes(&bytes).unwrap();
    }

    /// A cube named "Helper" whose multires shows another level than it renders.
    fn helper(h: &mut Harness) {
        author::create_mesh_object(&mut h.engine, "Helper", &author::cube(1.0), None).unwrap();
        let object = author::object_handle(&h.engine, "Helper").unwrap();
        h.engine
            .create_modifier(object, "MULTIRES", "Multires")
            .unwrap();
        multires(h, "Helper", 1, 2, 2);
    }

    #[test]
    fn a_modifier_that_viewports_skip_names_no_object() {
        let mut h = Harness::factory();
        author::create_mesh_object(&mut h.engine, "Twin", &author::cube(1.0), None).unwrap();
        helper(&mut h);
        let cube = author::object_handle(&h.engine, "Cube").unwrap();
        let target = author::object_handle(&h.engine, "Helper").unwrap();
        let wrap = h
            .engine
            .create_modifier(cube, "SHRINKWRAP", "Wrap")
            .unwrap();
        h.engine.set_ptr(wrap, "target", Some(target)).unwrap();
        let listed = ["Cube".to_string()];
        let requests = [
            (
                "mesh.evaluate",
                json!({"objects": ["Cube"], "solver": "BLENDER"}),
            ),
            ("mesh.evaluate", json!({"objects": ["Cube"]})),
            (
                "mesh.compare",
                json!({"a": "Cube", "b": "Twin", "resolution": 8}),
            ),
        ];
        // While viewports wrap onto it, the helper's MULTIRES render_levels is scheduled for sync.
        let edits = viewport_edits(&h.engine, &listed).unwrap();
        assert_eq!(edits.len(), 1);
        assert_eq!(edits[0].1, "render_levels");
        assert_eq!(edits[0].2, json!(1));
        // Shown in renders only, then nowhere: the helper is not read.
        for render in [true, false] {
            h.engine
                .set_json(wrap, "show_viewport", json!(false))
                .unwrap();
            h.engine
                .set_json(wrap, "show_render", json!(render))
                .unwrap();
            let edits = viewport_edits(&h.engine, &listed).unwrap();
            assert_eq!(edits.len(), usize::from(render));
            for (command, params) in requests.clone() {
                h.ok(command, params);
            }
        }
    }

    #[test]
    fn a_boolean_reads_the_operand_its_setting_names() {
        let mut h = Harness::factory();
        helper(&mut h);
        let scene = h.engine.active_scene().unwrap();
        let master = h.engine.ptr(scene, "master_collection").unwrap().unwrap();
        let group = h.engine.create(Kind::Collection, "Group").unwrap();
        let member = author::object_handle(&h.engine, "Helper").unwrap();
        h.engine.link_object(group, member).unwrap();
        h.engine.unlink_object(master, member).unwrap();
        let cube = author::object_handle(&h.engine, "Cube").unwrap();
        h.engine.create_modifier(cube, "BOOLEAN", "Cut").unwrap();
        let cut = |h: &Harness| {
            let cube = author::object_handle(&h.engine, "Cube").unwrap();
            h.engine.find_modifier(cube, "Cut").unwrap()
        };
        let group = h.engine.find(Kind::Collection, "Group").unwrap();
        let record = cut(&h);
        poke_at(&mut h, record, "collection", 0, &group.old().to_le_bytes());
        let listed = ["Cube".to_string()];
        // An object operand, of which there is none: the collection is a leftover.
        let record = cut(&h);
        poke_at(&mut h, record, "flag", 0, &[2]);
        assert_eq!(viewport_edits(&h.engine, &listed).unwrap(), []);
        h.ok(
            "mesh.evaluate",
            json!({"objects": ["Cube"], "solver": "BLENDER"}),
        );
        // A collection operand: its members are cut with, so Helper's MULTIRES render_levels is scheduled.
        let record = cut(&h);
        poke_at(&mut h, record, "flag", 0, &[4]);
        let edits = viewport_edits(&h.engine, &listed).unwrap();
        assert_eq!(edits.len(), 1);
        assert_eq!(edits[0].1, "render_levels");
        assert_eq!(edits[0].2, json!(1));
    }

    #[test]
    fn only_objects_whose_geometry_a_modifier_reads_are_followed() {
        let mut h = Harness::factory();
        author::create_mesh_object(&mut h.engine, "Helper", &author::cube(1.0), None).unwrap();
        let cube = author::object_handle(&h.engine, "Cube").unwrap();
        for (kind, name) in [("UV_PROJECT", "Project"), ("ARRAY", "Array")] {
            h.engine.create_modifier(cube, kind, name).unwrap();
        }
        let helper = author::object_handle(&h.engine, "Helper").unwrap();
        let smooth = h
            .engine
            .create_modifier(helper, "SUBSURF", "Subdivision")
            .unwrap();
        h.engine
            .set_json(smooth, "show_viewport", json!(false))
            .unwrap();
        let modifier = |h: &Harness, object: &str, name: &str| {
            let object = author::object_handle(&h.engine, object).unwrap();
            h.engine.find_modifier(object, name).unwrap()
        };
        let address = helper.old();
        let listed = ["Cube".to_string()];
        // A projector gives its transform only: its own stack is not read.
        let project = modifier(&h, "Cube", "Project");
        poke_at(&mut h, project, "projectors", 8, &address.to_le_bytes());
        let project = modifier(&h, "Cube", "Project");
        let slots = h
            .engine
            .value(project)
            .unwrap()
            .field("projectors")
            .unwrap();
        assert_eq!(slots.at(1).unwrap().ptr(""), address);
        assert_eq!(viewport_edits(&h.engine, &listed).unwrap(), []);
        // A cap is copied onto the ends of the array, as its viewport stack leaves it.
        for cap in ["start_cap", "end_cap"] {
            let array = modifier(&h, "Cube", "Array");
            poke_at(&mut h, array, cap, 0, &address.to_le_bytes());
            let smooth = modifier(&h, "Helper", "Subdivision");
            let edits = viewport_edits(&h.engine, &listed).unwrap();
            assert_eq!(edits, [(smooth, "show_render", json!(false))], "{cap}");
            let array = modifier(&h, "Cube", "Array");
            poke_at(&mut h, array, cap, 0, &[0; 8]);
        }
        // An array that viewports do not show copies no cap.
        let array = modifier(&h, "Cube", "Array");
        poke_at(&mut h, array, "end_cap", 0, &address.to_le_bytes());
        let array = modifier(&h, "Cube", "Array");
        h.engine
            .set_json(array, "show_viewport", json!(false))
            .unwrap();
        let edits = viewport_edits(&h.engine, &listed).unwrap();
        assert_eq!(edits, [(array, "show_render", json!(false))]);
    }

    #[test]
    fn a_stack_that_cannot_be_set_is_a_scene_state() {
        let mut h = Harness::factory();
        author::create_mesh_object(&mut h.engine, "Twin", &author::cube(1.0), None).unwrap();
        let cube = author::object_handle(&h.engine, "Cube").unwrap();
        let smooth = h
            .engine
            .create_modifier(cube, "SUBSURF", "Subdivision")
            .unwrap();
        // One level in viewports, two in renders, and a driver on the latter.
        h.engine.driver_add(smooth, "render_levels", 0).unwrap();
        let before = h.engine.exact_save().to_vec();
        for (command, params) in [
            (
                "mesh.evaluate",
                json!({"objects": ["Cube"], "solver": "BLENDER"}),
            ),
            ("mesh.evaluate", json!({"objects": ["Cube"]})),
            (
                "mesh.compare",
                json!({"a": "Cube", "b": "Twin", "resolution": 8}),
            ),
        ] {
            let refused = h.err(command, params);
            assert_eq!(refused.code, ErrorCode::InvalidState, "{}", refused.message);
            assert!(refused.message.contains("Cube"), "{}", refused.message);
            assert!(
                refused
                    .fix_hint
                    .is_some_and(|hint| hint.contains("viewport"))
            );
        }
        assert_eq!(h.engine.exact_save(), before.as_slice());
    }

    #[test]
    fn a_rig_gives_its_pose_not_its_own_stack() {
        let mut h = Harness::factory();
        let cube = author::object_handle(&h.engine, "Cube").unwrap();
        let data = h.engine.create(Kind::Armature, "Rig").unwrap();
        let rig = h.engine.create_object("Rig", Some(data)).unwrap();
        let skin = h
            .engine
            .create_modifier(cube, "ARMATURE", "Armature")
            .unwrap();
        h.engine.set_ptr(skin, "object", Some(rig)).unwrap();
        // The rig's own stack cannot be set to its viewport levels, and need not be.
        let smooth = h
            .engine
            .create_modifier(rig, "SUBSURF", "Subdivision")
            .unwrap();
        h.engine.driver_add(smooth, "render_levels", 0).unwrap();
        assert_eq!(
            viewport_edits(&h.engine, &["Cube".to_string()]).unwrap(),
            []
        );
        let base = author::read_mesh(&h.engine, "Cube").unwrap();
        for solver in ["AUTO", "BLENDER"] {
            let out = h.ok(
                "mesh.evaluate",
                json!({"objects": ["Cube"], "solver": solver}),
            );
            assert!(close(&positions(&out["results"][0]), &base.positions, 1e-6));
        }
    }

    #[test]
    fn the_surface_the_gpu_wraps_onto_shows_its_viewport_stack() {
        let mut h = Harness::factory();
        let sphere = author::uv_sphere(3.0, 48, 24);
        author::create_mesh_object(&mut h.engine, "Ball", &sphere, None).unwrap();
        let cube = author::object_handle(&h.engine, "Cube").unwrap();
        let ball = author::object_handle(&h.engine, "Ball").unwrap();
        let wrap = h
            .engine
            .create_modifier(cube, "SHRINKWRAP", "Wrap")
            .unwrap();
        h.engine.set_ptr(wrap, "target", Some(ball)).unwrap();
        // The target is doubled in renders only: viewports wrap onto the one sphere.
        let array = h.engine.create_modifier(ball, "ARRAY", "Array").unwrap();
        h.engine
            .set_json(array, "show_viewport", json!(false))
            .unwrap();
        assert_eq!(wrap_targets(&h.engine, "Cube").unwrap(), ["Ball"]);
        let out = h.ok("mesh.evaluate", json!({"objects": ["Cube"]}));
        for p in positions(&out["results"][0]) {
            let radius = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
            assert!(radius > 2.97 && radius < 3.0001, "{radius}");
        }
        // A target whose stack cannot be set is refused by either solver.
        h.engine.driver_add(array, "show_render", 0).unwrap();
        for solver in ["AUTO", "GPU", "BLENDER"] {
            let refused = h.err(
                "mesh.evaluate",
                json!({"objects": ["Cube"], "solver": solver}),
            );
            assert_eq!(refused.code, ErrorCode::InvalidState, "{solver}");
            assert!(refused.message.contains("Ball"), "{}", refused.message);
        }
    }

    #[test]
    fn corner_normals_of_a_large_polygon_are_placed_in_one_pass() {
        let corners = super::super::inspect::LARGE_POLYGON;
        let h = Harness::factory();
        let mut surface = capture::surface(&h.engine, "Cube").unwrap();
        surface.triangles = (1..corners - 1).map(|i| [0, i, i + 1]).collect();
        surface.positions = vec![[0.0; 3]; corners as usize];
        surface.corner_normals = true;
        surface.normals = (0..3 * surface.triangles.len())
            .map(|corner| [0.0, 0.0, 1.0 + (corner % 3) as f64])
            .collect();
        let faces = vec![(0..corners).collect::<Vec<u32>>()];
        let tri_face = vec![0; surface.triangles.len()];
        let started = std::time::Instant::now();
        let split = split_normals(&surface, &faces, Some(&tri_face)).unwrap();
        assert!(started.elapsed().as_secs() < 5, "{:?}", started.elapsed());
        assert_eq!(split.len() as u32, corners);
        // Each corner holds the normal of the last triangle corner at it.
        assert_eq!(split[0], [0.0, 0.0, 1.0]);
        assert_eq!(split[1], [0.0, 0.0, 2.0]);
        assert_eq!(split[2], [0.0, 0.0, 2.0]);
        assert_eq!(split[corners as usize - 1], [0.0, 0.0, 3.0]);
        // A triangle off its polygon has no corner to go to.
        surface.triangles[5] = [0, 6, corners + 4];
        assert!(split_normals(&surface, &faces, Some(&tri_face)).is_none());
    }

    #[test]
    fn creases_of_an_older_file_are_found_where_it_keeps_them() {
        fn first_layer<'a>(mesh: ba_data_abi::blend::Value<'a>, set: &str) -> ba_data_abi::blend::Value<'a> {
            mesh.field(set).unwrap().array("layers").next().unwrap()
        }
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../ba-blend/tests/cube293.blend"
        );
        let read = std::fs::read(path).unwrap();
        let bytes = ba_data_abi::blend::Blend::parse(&read).unwrap().as_bytes().to_vec();
        let file = ba_data_abi::blend::Blend::parse(&bytes).unwrap();
        let mesh = file.ids("ME").next().unwrap();
        let at = |field: &[u8]| field.as_ptr() as usize - file.as_bytes().as_ptr() as usize;
        let creased = |edits: &[(usize, &[u8])]| {
            let mut edited = bytes.clone();
            for &(at, value) in edits {
                edited[at..at + value.len()].copy_from_slice(value);
            }
            let file = ba_data_abi::blend::Blend::parse(&edited).unwrap();
            layered_creases(file.ids("ME").next().unwrap())
        };
        // As saved, the cube has none.
        assert!(!creased(&[]));
        // A crease in an edge record.
        let edge = mesh.array("medge").nth(3).unwrap();
        assert!(creased(&[(
            at(edge.field("crease").unwrap().bytes()),
            &[128]
        )]));
        // A crease layer on the edges or the vertices, by type or by name.
        let crease = 31i32.to_le_bytes();
        let kind = |set: &str| at(first_layer(mesh, set).field("type").unwrap().bytes());
        assert!(creased(&[(kind("edata"), &crease)]));
        assert!(creased(&[(kind("vdata"), &crease)]));
        let name = at(first_layer(mesh, "edata").field("name").unwrap().bytes());
        assert!(creased(&[(name, b"crease_edge\0")]));
        assert!(creased(&[(name, b"crease_vert\0")]));
        // Not one on the faces, and not one past the set's count.
        assert!(!creased(&[(kind("pdata"), &crease)]));
        let count = at(mesh.field("edata.totlayer").unwrap().bytes());
        assert!(!creased(&[
            (kind("edata"), &crease),
            (count, &0i32.to_le_bytes())
        ]));
    }
    #[test]
    fn smoothing_runs_on_the_gpu_when_there_is_one() {
        let mut h = Harness::factory();
        let cube = author::object_handle(&h.engine, "Cube").unwrap();
        h.engine.create_modifier(cube, "SMOOTH", "Smooth").unwrap();
        poke(&mut h, "Cube", "Smooth", "fac", &0.5f32.to_le_bytes());
        poke(&mut h, "Cube", "Smooth", "repeat", &1i16.to_le_bytes());
        // Smooth along X, Y and Z.
        poke(&mut h, "Cube", "Smooth", "flag", &14i16.to_le_bytes());
        let out = h.ok("mesh.evaluate", json!({"objects": ["Cube"]}));
        let row = &out["results"][0];
        if row["solver"] == "GPU" {
            // Each corner moves halfway to the mean of its three neighbours.
            let (min, max) = bounds(&positions(row));
            for axis in 0..3 {
                assert!((max[axis] - 5.0 / 6.0).abs() < 1e-5, "{max:?}");
                assert!((min[axis] + 5.0 / 6.0).abs() < 1e-5, "{min:?}");
            }
            assert_eq!(faces(row).len(), 6);
        } else {
            assert!(!row["fallback"].as_str().unwrap().is_empty());
        }
    }

    #[test]
    fn shrinkwrap_reads_its_target_in_object_space() {
        let mut h = Harness::factory();
        let sphere = author::uv_sphere(3.0, 48, 24);
        author::create_mesh_object(&mut h.engine, "Ball", &sphere, Some([5.0, 0.0, 0.0])).unwrap();
        author::set_location(&mut h.engine, "Cube", [5.0, 0.0, 0.0]).unwrap();
        let cube = author::object_handle(&h.engine, "Cube").unwrap();
        let ball = author::object_handle(&h.engine, "Ball").unwrap();
        let wrap = h
            .engine
            .create_modifier(cube, "SHRINKWRAP", "Wrap")
            .unwrap();
        h.engine.set_ptr(wrap, "target", Some(ball)).unwrap();
        let out = h.ok("mesh.evaluate", json!({"objects": ["Cube"]}));
        let row = &out["results"][0];
        if row["solver"] == "GPU" {
            // The cube's corners land on the sphere around the cube's own origin.
            for p in positions(row) {
                let radius = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
                assert!(radius > 2.97 && radius < 3.0001, "{radius}");
            }
        }
        // A target can move between frames, so a frame range is not batched.
        let range = h.ok(
            "mesh.evaluate",
            json!({"objects": ["Cube"], "frames": [1, 2]}),
        );
        for row in range["results"].as_array().unwrap() {
            assert_eq!(row["solver"], "BLENDER");
            assert_eq!(row["fallback"], FRAME_RANGE);
        }
        let refused = h.err(
            "mesh.evaluate",
            json!({"objects": ["Cube"], "frames": [1, 2], "solver": "GPU"}),
        );
        assert_eq!(refused.code, ErrorCode::InvalidState);
        assert_eq!(h.engine.frame(), 1);
    }

    #[test]
    fn rigs_need_the_reference_evaluator() {
        let mut h = Harness::factory();
        let cube = author::object_handle(&h.engine, "Cube").unwrap();
        let modifier = h
            .engine
            .create_modifier(cube, "ARMATURE", "Armature")
            .unwrap();
        let unsupported = |row: &Value| {
            row["fallback"]
                .as_str()
                .is_some_and(|reason| reason.contains("ARMATURE") || reason.contains("armature"))
        };
        // Without a rig the modifier does nothing and the GPU may take the stack.
        let out = h.ok("mesh.evaluate", json!({"objects": ["Cube"]}));
        assert!(!unsupported(&out["results"][0]));
        let data = h
            .engine
            .create(ba_core::dom::Kind::Armature, "Rig")
            .unwrap();
        let rig = h.engine.create_object("Rig", Some(data)).unwrap();
        h.engine.set_ptr(modifier, "object", Some(rig)).unwrap();
        h.engine
            .vertex_group_assign(cube, "Bone", &[0, 1], &[1.0, 1.0], 0)
            .unwrap();
        // Add a real animated bone and verify GPU skinning batches frames and matches BLENDER.
        let _bone = h
            .engine
            .create_bone(data, "Bone", [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], None)
            .unwrap();
        let pose = h.engine.ensure_object_pose(rig).unwrap().unwrap();
        let pb = h.engine.collection_items(pose, "bones").unwrap()[0];
        h.engine.set_vec(pb, "location", &[0.0, 0.0, 0.0]).unwrap();
        h.engine.keyframe_insert(pb, "location", -1, Some(1.0)).unwrap();
        h.engine.set_vec(pb, "location", &[0.0, 1.5, 0.0]).unwrap();
        h.engine.keyframe_insert(pb, "location", -1, Some(3.0)).unwrap();

        let ref_out = h.ok(
            "mesh.evaluate",
            json!({"objects": ["Cube"], "frames": [1, 3], "solver": "BLENDER"}),
        );
        let auto = h.ok(
            "mesh.evaluate",
            json!({"objects": ["Cube"], "frames": [1, 3]}),
        );
        assert_eq!(auto["results"].as_array().unwrap().len(), 2);
        for i in 0..2 {
            assert!(
                close(
                    &positions(&auto["results"][i]),
                    &positions(&ref_out["results"][i]),
                    1e-4
                ),
                "frame index {i} mismatch: gpu={:?} ref={:?}",
                positions(&auto["results"][i]),
                positions(&ref_out["results"][i])
            );
        }
        // Frame 3 vertices 0 and 1 should have moved +1.5 along +Z (bone local +Y).
        let p1 = positions(&auto["results"][0]);
        let p3 = positions(&auto["results"][1]);
        assert!(((p3[0][2] - p1[0][2]) - 1.5).abs() < 1e-3, "dz={}", p3[0][2] - p1[0][2]);
        assert!((p3[2][2] - p1[2][2]).abs() < 1e-4, "unweighted vert moved");
    }
    #[test]
    fn an_unmodified_mesh_is_its_authored_geometry() {
        let mut h = Harness::factory();
        author::set_transform(
            &mut h.engine,
            "Cube",
            Some([5.0, 0.0, 0.0]),
            None,
            Some([2.0; 3]),
        )
        .unwrap();
        let before = h.engine.exact_save().to_vec();
        let base = author::read_mesh(&h.engine, "Cube").unwrap();
        let out = h.ok(
            "mesh.evaluate",
            json!({"objects": ["Cube"], "solver": "BLENDER"}),
        );
        let rows = out["results"].as_array().unwrap();
        assert_eq!(rows.len(), 1);
        let row = &rows[0];
        assert_eq!(row["object"], "Cube");
        assert_eq!(row["frame"], 1);
        assert_eq!(row["solver"], "BLENDER");
        assert!(row.get("fallback").is_none() && row.get("created").is_none());
        assert!(row.get("corner_normals").is_none());
        assert_eq!(positions(row), base.positions);
        assert_eq!(faces(row), author::polygons(&base));
        let normals: Vec<[f32; 3]> = serde_json::from_value(row["normals"].clone()).unwrap();
        for (normal, point) in normals.iter().zip(&base.positions) {
            for axis in 0..3 {
                let expected = point[axis].signum() / 3f32.sqrt();
                assert!((normal[axis] - expected).abs() < 1e-5, "{normal:?}");
            }
        }
        assert_eq!(h.engine.exact_save(), before.as_slice());
        assert!(!h.state.dirty);

        // AUTO takes the GPU when there is one and says why when it did not.
        let auto = h.ok("mesh.evaluate", json!({"objects": ["Cube"]}));
        let row = &auto["results"][0];
        match row["solver"].as_str().unwrap() {
            "GPU" => assert!(row.get("fallback").is_none()),
            _ => assert!(!row["fallback"].as_str().unwrap().is_empty()),
        }
        assert!(close(&positions(row), &base.positions, 1e-5));
        assert_eq!(faces(row), author::polygons(&base));
        assert_eq!(h.engine.exact_save(), before.as_slice());
    }

    #[test]
    fn generating_modifiers_change_the_mesh() {
        let mut h = Harness::factory();
        let cube = author::object_handle(&h.engine, "Cube").unwrap();
        h.engine.create_modifier(cube, "ARRAY", "Array").unwrap();
        let before = h.engine.exact_save().to_vec();
        let request = json!({"objects": ["Cube"], "solver": "BLENDER"});
        let out = h.ok("mesh.evaluate", request.clone());
        let row = &out["results"][0];
        let points = positions(row);
        assert_eq!(points.len(), 16);
        assert_eq!(faces(row).len(), 12);
        assert!(faces(row).iter().all(|face| face.len() == 4));
        assert_eq!(bounds(&points), ([-1.0; 3], [3.0, 1.0, 1.0]));
        assert_eq!(row["normals"].as_array().unwrap().len(), 16);

        // A modifier that rebuilds faces preserves polygons (quads) instead of triangulating.
        let mut other = Harness::factory();
        let cube = author::object_handle(&other.engine, "Cube").unwrap();
        other
            .engine
            .create_modifier(cube, "EDGE_SPLIT", "Split")
            .unwrap();
        // Only at edges marked sharp, of which the cube has none.
        poke(&mut other, "Cube", "Split", "flags", &4i32.to_le_bytes());
        let split = other.ok("mesh.evaluate", request.clone());
        assert_eq!(positions(&split["results"][0]).len(), 8);
        assert_eq!(faces(&split["results"][0]).len(), 6);

        // The same request gives the same answer and leaves the document alone.
        assert_eq!(h.ok("mesh.evaluate", request), out);
        assert_eq!(h.engine.exact_save(), before.as_slice());

        // AUTO names the modifier the GPU cannot evaluate; GPU refuses it.
        let auto = h.ok("mesh.evaluate", json!({"objects": ["Cube"]}));
        assert_eq!(auto["results"][0]["solver"], "BLENDER");
        assert_eq!(
            auto["results"][0]["fallback"],
            "unsupported ARRAY modifier: Array"
        );
        assert_eq!(positions(&auto["results"][0]), points);
        let refused = h.err(
            "mesh.evaluate",
            json!({"objects": ["Cube"], "solver": "GPU"}),
        );
        assert_eq!(refused.code, ErrorCode::InvalidState);
        assert_eq!(refused.message, "Cube: unsupported ARRAY modifier: Array");
        assert_eq!(h.engine.exact_save(), before.as_slice());
    }

    #[test]
    fn subdivision_uses_the_viewport_levels() {
        let mut h = Harness::factory();
        let cube = author::object_handle(&h.engine, "Cube").unwrap();
        let modifier = h
            .engine
            .create_modifier(cube, "SUBSURF", "Subdivision")
            .unwrap();
        assert_eq!(h.engine.get_json(modifier, "levels").unwrap(), 1);
        assert_eq!(h.engine.get_json(modifier, "render_levels").unwrap(), 2);
        let before = h.engine.exact_save().to_vec();
        let out = h.ok(
            "mesh.evaluate",
            json!({"objects": ["Cube"], "solver": "BLENDER"}),
        );
        let reference = positions(&out["results"][0]);
        assert_eq!(reference.len(), 26);
        assert_eq!(faces(&out["results"][0]).len(), 24);
        assert!(faces(&out["results"][0]).iter().all(|face| face.len() == 4));
        let (min, max) = bounds(&reference);
        assert!(min[0] > -1.0 && max[0] < 1.0 && max[0] > 0.5);
        assert_eq!(h.engine.exact_save(), before.as_slice());

        let auto = h.ok("mesh.evaluate", json!({"objects": ["Cube"]}));
        let row = &auto["results"][0];
        if row["solver"] == "GPU" {
            assert!(close(&positions(row), &reference, 1e-4));
            assert_eq!(faces(row).len(), 24);
            assert!(faces(row).iter().all(|face| face.len() == 4));
        } else {
            assert_eq!(positions(row), reference);
        }

        // A modifier hidden in viewports is not evaluated, whatever renders show.
        h.engine
            .set_json(modifier, "show_viewport", json!(false))
            .unwrap();
        let before = h.engine.exact_save().to_vec();
        let out = h.ok(
            "mesh.evaluate",
            json!({"objects": ["Cube"], "solver": "BLENDER"}),
        );
        assert_eq!(positions(&out["results"][0]).len(), 8);
        assert_eq!(faces(&out["results"][0]).len(), 6);
        assert_eq!(h.engine.exact_save(), before.as_slice());
    }

    #[test]
    fn displacement_moves_vertices_on_either_solver() {
        let mut h = Harness::factory();
        let cube = author::object_handle(&h.engine, "Cube").unwrap();
        h.engine
            .create_modifier(cube, "DISPLACE", "Displace")
            .unwrap();
        poke(
            &mut h,
            "Cube",
            "Displace",
            "strength",
            &0.5f32.to_le_bytes(),
        );
        poke(&mut h, "Cube", "Displace", "midlevel", &0f32.to_le_bytes());
        let base = author::read_mesh(&h.engine, "Cube").unwrap();
        let moved: Vec<[f32; 3]> = base
            .positions
            .iter()
            .map(|p| [p[0] + 0.5, p[1], p[2]])
            .collect();
        let out = h.ok(
            "mesh.evaluate",
            json!({"objects": ["Cube"], "solver": "BLENDER"}),
        );
        let row = &out["results"][0];
        assert!(close(&positions(row), &moved, 1e-6), "{row:#}");
        assert_eq!(faces(row), author::polygons(&base));
        let auto = h.ok("mesh.evaluate", json!({"objects": ["Cube"]}));
        assert!(close(&positions(&auto["results"][0]), &moved, 1e-5));
    }

    #[test]
    fn frames_are_evaluated_in_turn_and_the_timeline_is_restored() {
        let mut h = Harness::factory();
        let cube = author::object_handle(&h.engine, "Cube").unwrap();
        h.engine
            .keyframe_insert(cube, "location", -1, Some(1.0))
            .unwrap();
        author::set_location(&mut h.engine, "Cube", [10.0, 0.0, 0.0]).unwrap();
        h.engine
            .keyframe_insert(cube, "location", -1, Some(11.0))
            .unwrap();
        h.engine.frame_set(1).unwrap();
        author::create_mesh_object(&mut h.engine, "Ball", &author::uv_sphere(1.0, 8, 4), None)
            .unwrap();
        let before = h.engine.exact_save().to_vec();
        let out = h.ok(
            "mesh.evaluate",
            json!({"objects": ["Cube", "Ball"], "frames": [1, 11]}),
        );
        let rows = out["results"].as_array().unwrap();
        let order: Vec<(&str, i64)> = rows
            .iter()
            .map(|row| {
                (
                    row["object"].as_str().unwrap(),
                    row["frame"].as_i64().unwrap(),
                )
            })
            .collect();
        assert_eq!(
            order,
            [("Cube", 1), ("Cube", 11), ("Ball", 1), ("Ball", 11)]
        );
        // Object animation does not move the mesh in its own space.
        assert_eq!(rows[0]["solver"], "BLENDER");
        assert_eq!(rows[0]["fallback"], FRAME_RANGE);
        assert_eq!(positions(&rows[0]), positions(&rows[1]));
        assert_eq!(positions(&rows[2]).len(), 26);
        assert!(close(&positions(&rows[2]), &positions(&rows[3]), 0.0));
        assert_eq!(h.engine.frame(), 1);
        assert_eq!(h.engine.exact_save(), before.as_slice());
        assert!(!h.state.dirty);
    }

    #[test]
    fn apply_links_a_snapshot_where_the_object_is() {
        let mut h = Harness::factory();
        let cube = author::object_handle(&h.engine, "Cube").unwrap();
        h.engine.create_modifier(cube, "ARRAY", "Array").unwrap();
        author::set_transform(
            &mut h.engine,
            "Cube",
            Some([1.0, 2.0, 3.0]),
            Some([0.3, -0.4, 1.2]),
            Some([2.0, 1.0, 0.5]),
        )
        .unwrap();
        let source = capture::surface(&h.engine, "Cube").unwrap();
        let out = h.ok(
            "mesh.evaluate",
            json!({"objects": ["Cube"], "solver": "BLENDER", "apply": true}),
        );
        let created = out["results"][0]["created"].as_str().unwrap();
        assert_eq!(created, "Cube.Evaluated");
        assert!(h.state.dirty);
        let copy = capture::surface(&h.engine, created).unwrap();
        assert_eq!(copy.triangles.len(), source.triangles.len());
        let (lo, hi) = source.aabb().unwrap();
        let (copy_lo, copy_hi) = copy.aabb().unwrap();
        for axis in 0..3 {
            assert!((lo[axis] - copy_lo[axis]).abs() < 1e-4);
            assert!((hi[axis] - copy_hi[axis]).abs() < 1e-4);
        }
        assert!((copy.volume() - source.volume()).abs() < 1e-3);
        // The snapshot holds the evaluated mesh; it has no modifiers of its own.
        let object = author::object_handle(&h.engine, created).unwrap();
        assert!(h.engine.modifiers(object).unwrap().is_empty());
        assert_eq!(
            author::read_mesh(&h.engine, created)
                .unwrap()
                .positions
                .len(),
            16
        );
    }

    #[test]
    fn a_stack_the_reference_evaluator_gives_up_on_is_refused() {
        let mut h = Harness::factory();
        let cube = author::object_handle(&h.engine, "Cube").unwrap();
        h.engine
            .create_modifier(cube, "SUBSURF", "Subdivision")
            .unwrap();
        h.engine.create_modifier(cube, "SCREW", "Lathe").unwrap();
        let before = h.engine.exact_save().to_vec();
        let objects = capture::objects(&h.engine).unwrap().len();
        // The scene holds the authored cube for such a stack: that is not the evaluated mesh.
        let stopped = "Cube: the modifier stack cannot be evaluated: the BLENDER solver stops at SCREW modifier 'Lathe'";
        for request in [
            json!({"objects": ["Cube"], "solver": "BLENDER"}),
            json!({"objects": ["Cube"], "solver": "BLENDER", "frames": [1, 2]}),
            json!({"objects": ["Cube"], "solver": "BLENDER", "apply": true}),
        ] {
            let refused = h.err("mesh.evaluate", request);
            assert_eq!(refused.code, ErrorCode::InvalidState);
            assert_eq!(refused.message, stopped);
            assert_eq!(
                refused.details,
                Some(json!({
                    "object": "Cube",
                    "modifier": "Lathe",
                    "kind": "SCREW",
                    "index": 1,
                    "solver": "BLENDER",
                }))
            );
            assert!(refused.fix_hint.as_deref().unwrap().contains("solver GPU"));
        }
        // AUTO has tried the GPU first and says why that did not evaluate the stack either.
        let refused = h.err("mesh.evaluate", json!({"objects": ["Cube"]}));
        assert_eq!(refused.code, ErrorCode::InvalidState);
        let gpu = "unsupported SCREW modifier: Lathe";
        assert_eq!(refused.message, format!("{stopped}; the GPU solver: {gpu}"));
        let details = refused.details.unwrap();
        assert_eq!(
            (&details["modifier"], &details["gpu"]),
            (&json!("Lathe"), &json!(gpu))
        );
        assert_eq!(h.engine.exact_save(), before.as_slice());
        assert_eq!(capture::objects(&h.engine).unwrap().len(), objects);
        assert_eq!(h.engine.frame(), 1);

        // Hidden from viewports, the modifier is not part of the mesh that is asked for.
        let lathe = h.engine.find_modifier(cube, "Lathe").unwrap();
        h.engine
            .set_json(lathe, "show_viewport", json!(false))
            .unwrap();
        let out = h.ok(
            "mesh.evaluate",
            json!({"objects": ["Cube"], "solver": "BLENDER"}),
        );
        assert_eq!(positions(&out["results"][0]).len(), 26);
    }

    #[test]
    fn modifiers_that_do_nothing_as_set_do_not_stop_a_stack() {
        let mut h = Harness::factory();
        let cube = author::object_handle(&h.engine, "Cube").unwrap();
        // Each deforms by an object it does not name, which Blender skips.
        for (kind, name) in [
            ("ARMATURE", "Armature"),
            ("CURVE", "Curve"),
            ("HOOK", "Hook"),
            ("SHRINKWRAP", "Shrinkwrap"),
            ("MESH_DEFORM", "MeshDeform"),
            ("BOOLEAN", "Boolean"),
        ] {
            h.engine.create_modifier(cube, kind, name).unwrap();
        }
        h.engine
            .create_modifier(cube, "SUBSURF", "Subdivision")
            .unwrap();
        assert_eq!(idle_modifiers(&h.engine, cube).unwrap().len(), 6);
        let before = h.engine.exact_save().to_vec();
        let revision = h.engine.snapshot().revision();
        for frames in [json!(null), json!([1, 2])] {
            let mut request = json!({"objects": ["Cube"], "solver": "BLENDER"});
            if !frames.is_null() {
                request["frames"] = frames;
            }
            let out = h.ok("mesh.evaluate", request);
            for row in out["results"].as_array().unwrap() {
                // The subdivision after them is evaluated with polygons preserved.
                assert_eq!(positions(row).len(), 26);
                assert_eq!(faces(row).len(), 24);
            }
        }
        assert_eq!(h.engine.exact_save(), before.as_slice());
        assert_eq!(h.engine.snapshot().revision(), revision);

        // A rig without bones deforms nothing; one with a bone is the evaluator's to pose.
        let mut h = Harness::factory();
        let cube = author::object_handle(&h.engine, "Cube").unwrap();
        let skin = h
            .engine
            .create_modifier(cube, "ARMATURE", "Armature")
            .unwrap();
        let data = h.engine.create(Kind::Armature, "Rig").unwrap();
        let rig = h.engine.create_object("Rig", Some(data)).unwrap();
        h.engine.set_ptr(skin, "object", Some(rig)).unwrap();
        assert_eq!(idle_modifiers(&h.engine, cube).unwrap(), [skin]);
        h.engine
            .create_bone(data, "Bone", [0., 0., 0.], [0., 0., 1.], None)
            .unwrap();
        assert_eq!(idle_modifiers(&h.engine, cube).unwrap(), []);
    }
    #[test]
    fn requests_that_cannot_run_change_nothing() {
        let mut h = Harness::factory();
        author::create_mesh_object(&mut h.engine, "Ball", &author::uv_sphere(1.0, 8, 4), None)
            .unwrap();
        let before = h.engine.exact_save().to_vec();
        let missing = h.err("mesh.evaluate", json!({"objects": ["Nope"]}));
        assert_eq!(missing.code, ErrorCode::NotFound);
        let camera = h.err("mesh.evaluate", json!({"objects": ["Camera"]}));
        assert_eq!(camera.code, ErrorCode::ValidationError);
        let two = h.err(
            "mesh.evaluate",
            json!({"objects": ["Cube", "Ball"], "apply": true}),
        );
        assert_eq!(two.code, ErrorCode::ValidationError);
        let elsewhere = h.err(
            "mesh.evaluate",
            json!({"objects": ["Cube"], "frames": [5], "apply": true}),
        );
        assert_eq!(elsewhere.code, ErrorCode::ValidationError);
        let unknown = h.err(
            "mesh.evaluate",
            json!({"objects": ["Cube"], "solver": "CPU"}),
        );
        assert_eq!(unknown.code, ErrorCode::ValidationError);
        assert_eq!(h.engine.exact_save(), before.as_slice());
        assert!(!h.state.dirty);
        assert_eq!(h.engine.frame(), 1);
    }

    #[test]
    fn vertex_normals_weigh_faces_by_corner_angle() {
        let geometry = author::cube(1.0);
        let normals = vertex_normals(&geometry.positions, &author::polygons(&geometry));
        for (normal, point) in normals.iter().zip(&geometry.positions) {
            for axis in 0..3 {
                assert!((normal[axis] - point[axis] / 3f32.sqrt()).abs() < 1e-6);
            }
        }
        // A vertex without faces points away from the origin.
        let loose = vertex_normals(&[[0.0, 0.0, 2.0]], &[]);
        assert_eq!(loose, [[0.0, 0.0, 1.0]]);
    }

    #[test]
    fn matrices_decompose_into_object_transforms() {
        let mut h = Harness::factory();
        let (location, rotation, size) = ([1.0, -2.0, 0.5], [0.4, -0.7, 2.0], [2.0, 0.5, 1.5]);
        author::set_transform(
            &mut h.engine,
            "Cube",
            Some(location),
            Some(rotation),
            Some(size),
        )
        .unwrap();
        let matrix = capture::object(&h.engine, "Cube").unwrap().matrix_world;
        let (l, r, s) = decompose(&matrix);
        for axis in 0..3 {
            assert!((l[axis] - location[axis]).abs() < 1e-5);
            assert!((r[axis] - rotation[axis]).abs() < 1e-5);
            assert!((s[axis] - size[axis]).abs() < 1e-5);
        }
    }
}
