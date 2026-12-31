//! Exact Manifold CSG of evaluated world-space solids and primitives into one new object.

use super::metrics::metrics;
use crate::native_core_ops::NativeCommandContext;
use crate::native_core_ops::geom::{ObjectInfo, author, capture};
use crate::native_core_ops::support::{i64_param, invalid_state, validation};
use ba_core::dom::NativeEngine;
use ba_core::engine_abi::{CommandError, ErrorCode};
use glam::DVec3;
use manifold_rust::{
    boolean3::compose_meshes,
    disjoint_sets::DisjointSets,
    linalg::Vec3,
    manifold::Manifold,
    types::{Error, MeshGL, OpType},
};
use rayon::prelude::*;
use serde_json::{Value, json};
use std::collections::HashMap;

type Result<T> = std::result::Result<T, CommandError>;
const MAX_TRIANGLES: usize = 2_000_000;

enum Input {
    Mesh(MeshGL),
    Sphere(Vec3, f64, usize, usize),
    Box(Vec3, Vec3),
    Cylinder(Vec3, f64, f64, usize),
}

fn point(v: [f64; 3]) -> Result<Vec3> {
    if !v.iter().all(|&x| (x as f32).is_finite()) {
        return Err(validation(
            "mesh.boolean: coordinate exceeds mesh precision",
        ));
    }
    Ok(Vec3::new(v[0], v[1], v[2]))
}

fn vec3_param(params: &Value, key: &str) -> Result<Option<[f64; 3]>> {
    let Some(value) = params.get(key).filter(|value| !value.is_null()) else {
        return Ok(None);
    };
    value
        .as_array()
        .filter(|items| items.len() == 3)
        .and_then(|items| Some([items[0].as_f64()?, items[1].as_f64()?, items[2].as_f64()?]))
        .map(Some)
        .ok_or_else(|| validation(format!("'{key}' must be [x, y, z]")))
}

/// The evaluated world-space surface of a mesh object in the scene, as indexed triangles
/// wound outwards. Evaluated vertices are split along UV and normal seams, so corners at one
/// position are joined again: a solid's edges must each be shared by two triangles.
fn evaluated_solid(engine: &NativeEngine, objects: &[ObjectInfo], name: &str) -> Result<MeshGL> {
    let info = objects
        .iter()
        .find(|object| object.name == name && object.in_scene)
        .ok_or_else(|| {
            validation(format!("Unknown object: {name}"))
                .with_hint("Use a mesh object name listed by `scene.inspect`.")
        })?;
    if info.kind != "MESH" {
        let instancer = info.kind == "EMPTY"
            && author::object_handle(engine, name)
                .ok()
                .and_then(|handle| engine.document().object(handle.old()))
                .is_some_and(|object| object.instance_collection != 0);
        if instancer {
            return Err(invalid_state(format!(
                "mesh.boolean: collection instance '{name}' cannot be an operand yet"
            ))
            .with_hint("Name the collection's mesh objects as base or cutters instead."));
        }
        return Err(validation(format!(
            "{name}: Expected a mesh or collection instance"
        )));
    }
    let surface = capture::surface(engine, name)
        .map_err(|error| validation(format!("{name}: {}", error.message)))?;
    // Finite as the single-precision coordinates a mesh stores.
    let finite = |x: &f64| (*x as f32).is_finite();
    if surface.is_empty() || !surface.positions.iter().flatten().all(finite) {
        return Err(validation(format!(
            "{name}: expected a nonempty finite triangle mesh"
        )));
    }
    let mirrored = surface.mirrored();
    let mut index = HashMap::with_capacity(surface.positions.len());
    let mut vert_properties = Vec::new();
    let mut tri_verts = Vec::with_capacity(surface.triangles.len() * 3);
    for triangle in &surface.triangles {
        let mut corners = triangle.map(|vertex| {
            // Adding zero folds -0.0 into 0.0 so both key the same vertex.
            let p = surface.positions[vertex as usize].map(|x| x as f32 + 0.0);
            let next = (vert_properties.len() / 3) as u32;
            *index.entry(p.map(f32::to_bits)).or_insert_with(|| {
                vert_properties.extend(p);
                next
            })
        });
        if mirrored {
            corners.swap(1, 2);
        }
        tri_verts.extend(corners);
    }
    Ok(MeshGL {
        num_prop: 3,
        vert_properties,
        tri_verts,
        ..Default::default()
    })
}

impl Input {
    fn read(
        engine: &NativeEngine,
        objects: &[ObjectInfo],
        p: &Value,
        remaining: &mut usize,
    ) -> Result<Self> {
        // Bound aggregate work before expanding high resolution primitives.
        let mut charge = |n: usize| {
            *remaining = remaining.checked_sub(n).ok_or_else(|| {
                validation(format!(
                    "mesh.boolean: at most {MAX_TRIANGLES} input triangles"
                ))
            })?;
            Ok::<_, CommandError>(())
        };
        if let Some(name) = p.as_str() {
            let mesh = evaluated_solid(engine, objects, name)?;
            charge(mesh.tri_verts.len() / 3)?;
            return Ok(Self::Mesh(mesh));
        }
        let center = vec3_param(p, "center")?.unwrap_or_default();
        let center_point = point(center)?;
        let positive = |key: &str| {
            p[key]
                .as_f64()
                .filter(|&v| v > 0. && (v as f32).is_finite())
                .ok_or_else(|| validation(format!("mesh.boolean: expected positive {key}")))
        };
        let count = |key: &str, default: usize, min: usize, max: usize| match p.get(key) {
            None => Ok(default),
            Some(_) => i64_param(p, key)
                .and_then(|n| usize::try_from(n).ok())
                .filter(|n| (min..=max).contains(n))
                .ok_or_else(|| validation(format!("mesh.boolean: {key} must be {min}..{max}"))),
        };
        // A primitive must fit mesh precision where it reaches furthest from its centre.
        let reaching =
            |reach: [f64; 3]| point([0, 1, 2].map(|k| center[k].abs() + reach[k])).map(|_| ());
        let segments = count("segments", 32, 3, 2048)?;
        match p["type"].as_str() {
            Some("sphere") => {
                let rings = count("rings", 16, 2, 1024)?;
                charge(2 * segments * (rings - 1))?;
                let radius = positive("radius")?;
                reaching([radius; 3])?;
                Ok(Self::Sphere(center_point, radius, segments, rings))
            }
            Some("box") => {
                charge(12)?;
                let size = vec3_param(p, "size")?
                    .filter(|v| v.iter().all(|&x| x > 0.))
                    .ok_or_else(|| {
                        validation("mesh.boolean: expected three positive dimensions")
                    })?;
                reaching(size.map(|x| x / 2.))?;
                Ok(Self::Box(center_point, point(size)?))
            }
            Some("cylinder") => {
                charge(4 * segments - 4)?;
                let (radius, height) = (positive("radius")?, positive("height")?);
                reaching([radius, radius, height / 2.])?;
                Ok(Self::Cylinder(center_point, radius, height, segments))
            }
            _ => Err(validation(
                "mesh.boolean: expected a mesh name, sphere, box or cylinder",
            )),
        }
    }

    fn build(self) -> Result<Manifold> {
        // Mesh positions are stored as f32. Quantize analytic shapes on input
        // too: otherwise cutting the same cylinder twice leaves sub-ULP slivers
        // between the persisted wall and the original f64 cutter.
        let at_mesh_precision = |solid: Manifold| Manifold::from_mesh_gl(&solid.get_mesh_gl(-1));
        let m = checked(match self {
            Self::Mesh(mesh) => Manifold::from_mesh_gl(&mesh),
            Self::Box(c, size) => at_mesh_precision(Manifold::cube(size, true).translate(c)),
            Self::Cylinder(c, r, h, n) => {
                at_mesh_precision(Manifold::cylinder_centered(h, r, r, n as i32, true).translate(c))
            }
            Self::Sphere(c, r, n, rings) => Manifold::from_mesh_gl(&sphere(c, r, n, rings)),
        })?;
        // Manifold::volume() returns the absolute value. An inside-out solid
        // would invert the classification of its intersection and difference.
        let volume = m
            .as_impl()
            .get_property(manifold_rust::properties::Property::Volume);
        if !volume.is_finite() || volume <= 0. {
            return Err(validation(
                "mesh.boolean: expected a closed solid with outward facing normals and positive volume",
            ));
        }
        Ok(m)
    }
}

// UV latitude rings with a single vertex at each pole and no duplicate seam.
fn sphere(c: Vec3, r: f64, n: usize, rings: usize) -> MeshGL {
    let count = n * (rings - 1);
    let mut v = Vec::with_capacity(3 * (count + 2));
    let mut t = Vec::with_capacity(6 * count);
    let circle: Vec<_> = (0..n)
        .map(|i| (std::f64::consts::TAU * i as f64 / n as f64).sin_cos())
        .collect();
    v.extend([c.x as f32, c.y as f32, (c.z + r) as f32]);
    for j in 1..rings {
        let (s, z) = (std::f64::consts::PI * j as f64 / rings as f64).sin_cos();
        for (i, &(y, x)) in circle.iter().enumerate() {
            v.extend([
                (c.x + r * s * x) as f32,
                (c.y + r * s * y) as f32,
                (c.z + r * z) as f32,
            ]);
            let a = (1 + (j - 1) * n + i) as u32;
            let b = (1 + (j - 1) * n + (i + 1) % n) as u32;
            if j == 1 {
                t.extend([0, a, b]);
            } else {
                let prev = a - n as u32;
                t.extend([prev, a, b, prev, b, b - n as u32]);
            }
            if j == rings - 1 {
                t.extend([a, (count + 1) as u32, b]);
            }
        }
    }
    v.extend([c.x as f32, c.y as f32, (c.z - r) as f32]);
    MeshGL {
        num_prop: 3,
        vert_properties: v,
        tri_verts: t,
        ..Default::default()
    }
}

fn checked(m: Manifold) -> Result<Manifold> {
    if m.status() != Error::NoError {
        return Err(validation(format!(
            "mesh.boolean: {}. Use closed, consistently wound solids",
            m.status()
        )));
    }
    Ok(m)
}

// A fixed tree keeps scheduling from changing the result. Unlike a left fold,
// no large intermediate is rebuilt once per remaining cutter.
fn reduce(mut parts: Vec<Manifold>, op: OpType) -> Result<Manifold> {
    if parts.len() < 2 {
        return parts
            .pop()
            .ok_or_else(|| validation("mesh.boolean: expected 1..4096 cutters"));
    }
    let right = parts.split_off(parts.len() / 2);
    let (left, right) = rayon::join(|| reduce(parts, op), || reduce(right, op));
    checked(left?.boolean(&right?, op))
}

fn union(parts: Vec<Manifold>) -> Result<Manifold> {
    if parts.len() < 3 {
        return reduce(parts, OpType::Add);
    }
    let bounds: Vec<_> = parts
        .iter()
        .map(|m| {
            let b = m.bounding_box();
            [b.min, b.max].map(|p| [p.x as f32, p.y as f32, p.z as f32])
        })
        .collect();
    let sets = DisjointSets::new(parts.len() as u32);
    for (i, j) in ba_eval_gpu::cpu_pairs(&bounds) {
        sets.unite(i as u32, j as u32);
    }
    let mut groups = std::collections::BTreeMap::<_, Vec<_>>::new();
    for (i, m) in parts.into_iter().enumerate() {
        groups.entry(sets.find(i as u32)).or_default().push(m);
    }
    // No two groups can share a surface. Concatenate them without running
    // triangle intersection or allocating a second copy of every operand.
    let mut solids = groups
        .into_values()
        .collect::<Vec<_>>()
        .into_par_iter()
        .map(|g| reduce(g, OpType::Add).map(Manifold::into_impl))
        .collect::<Result<Vec<_>>>()?;
    if solids.len() == 1
        && let Some(solid) = solids.pop()
    {
        return Ok(Manifold::from_impl(solid));
    }
    checked(Manifold::from_impl(compose_meshes(&solids)))
}

fn solve(base: Input, cutters: Vec<Input>, op: OpType) -> Result<Manifold> {
    let (base, cuts) = rayon::join(
        || base.build(),
        || {
            cutters
                .into_par_iter()
                .map(Input::build)
                .collect::<Result<Vec<_>>>()
        },
    );
    let base = base?;
    let mut cuts = cuts?;
    if op == OpType::Intersect {
        cuts.push(base);
        return reduce(cuts, op);
    }
    if op == OpType::Subtract {
        let bounds = base.bounding_box();
        cuts.retain(|c| bounds.does_overlap_box(&c.bounding_box()));
        if cuts.is_empty() {
            return Ok(base);
        }
    }
    checked(base.boolean(&union(cuts)?, op))
}

fn check_name(name: &str) -> Result<()> {
    if name.trim().is_empty() || name.len() > 63 || name.contains('\0') {
        return Err(validation("expected a name of 1..63 bytes without NUL"));
    }
    Ok(())
}

/// Reads the operands. Those hidden from both viewports and renders are shown on a private
/// copy for the read, since the engine keeps such an object without its modifiers.
fn read_inputs(
    engine: &mut NativeEngine,
    base: &Value,
    cutters: &[Value],
) -> Result<(Input, Vec<Input>)> {
    let read = |shown: &NativeEngine| {
        let objects = capture::objects(shown)?;
        let mut remaining = MAX_TRIANGLES;
        let base = Input::read(shown, &objects, base, &mut remaining)?;
        let cutters = cutters
            .iter()
            .map(|v| Input::read(shown, &objects, v, &mut remaining))
            .collect::<Result<Vec<_>>>()?;
        Ok((base, cutters))
    };
    let named: Vec<String> = std::iter::once(base)
        .chain(cutters)
        .filter_map(|v| v.as_str().map(str::to_owned))
        .collect();
    let disabled = named.iter().any(|name| {
        author::object_handle(engine, name)
            .ok()
            .and_then(|handle| engine.document().object(handle.old()))
            .is_some_and(|object| object.hide_viewport && object.hide_render)
    });
    if !disabled {
        return read(engine);
    }
    let mut inputs = None;
    let frame = capture::scene_frame(engine);
    capture::at_frames_showing(engine, &[frame], &named, |shown, _| {
        inputs = Some(read(shown)?);
        Ok(())
    })?;
    inputs.ok_or_else(|| {
        CommandError::new(
            ErrorCode::InternalError,
            "mesh.boolean: the operands were not read",
        )
    })
}

pub(super) fn handle(ctx: &mut NativeCommandContext<'_>, p: &Value) -> Result<Value> {
    let op = match p["operation"].as_str() {
        Some("union") => OpType::Add,
        Some("difference") => OpType::Subtract,
        Some("intersect") => OpType::Intersect,
        _ => {
            return Err(validation(
                "mesh.boolean: expected union, difference or intersect",
            ));
        }
    };
    // Refused before any operand is read or solved, and whatever the result would be.
    let name = p["name"].as_str().unwrap_or("Boolean");
    check_name(name)?;
    let items = match &p["cutters"] {
        Value::Array(a) => a.as_slice(),
        v => std::slice::from_ref(v),
    };
    if !(1..=4096).contains(&items.len()) {
        return Err(validation("mesh.boolean: expected 1..4096 cutters"));
    }
    let (base, cutters) = read_inputs(ctx.engine, &p["base"], items)?;
    let solid = solve(base, cutters, op)?;
    if solid.is_empty() {
        return Ok(
            json!({"object":null,"vertices":0,"triangles":0,"watertight":false,
            "boundary_edges":0,"non_manifold_edges":0,"connected_components":0,"genus":null,
            "signed_volume":0.0,"bbox":null}),
        );
    }
    let mut mesh = solid.get_mesh_gl(-1);
    drop(solid);
    // MeshGL groups triangles by source IDs allocated by parallel threads.
    // Stabilize face indices (and volume summation) without changing winding.
    mesh.tri_verts.as_chunks_mut::<3>().0.sort_unstable();
    let positions = mesh.vert_properties.as_chunks::<3>().0;
    let triangles = mesh.tri_verts.as_chunks::<3>().0;
    let points: Vec<DVec3> = positions
        .iter()
        .map(|v| glam::Vec3::from_array(*v).as_dvec3())
        .collect();
    let faces: Vec<_> = triangles.iter().map(|t| t.map(|i| i as usize)).collect();
    let mut result = metrics(&points, &faces);
    if result["watertight"] != true {
        return Err(validation(
            "mesh.boolean: result is not watertight at Blender mesh precision",
        ));
    }
    // The solid is already in world space, so the new object stays at the origin.
    let mut geometry = author::from_triangles(positions, triangles);
    geometry.sharp_face.fill(false);
    result["object"] = json!(author::create_mesh_object(
        ctx.engine, name, &geometry, None
    )?);
    Ok(result)
}
