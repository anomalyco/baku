//! Exact Manifold CSG. Only evaluated inputs and one bulk upload touch Blender.
use super::{evaluated, inspect, validation, vec3_param};
use crate::{CommandContext, handlers::mesh_buffers};
use ba_protocol::CommandError;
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

impl Input {
    fn read(ctx: &CommandContext<'_>, p: &Value, remaining: &mut usize) -> Result<Self> {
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
            let ([g], _) = evaluated::read(ctx, &Value::Null, [name])?;
            // Loose vertices also consume memory on every repeated operand.
            charge(g.faces.len().max(g.points.len().div_ceil(3)))?;
            return Ok(Self::Mesh(MeshGL {
                num_prop: 3,
                vert_properties: g
                    .points
                    .iter()
                    .flat_map(|v| v.as_vec3().to_array())
                    .collect(),
                tri_verts: g.faces.iter().flatten().map(|&i| i as u32).collect(),
                ..Default::default()
            }));
        }
        let center = point(vec3_param(p, "center")?.unwrap_or_default())?;
        let positive = |key: &str| {
            p[key]
                .as_f64()
                .filter(|&v| v > 0. && (v as f32).is_finite())
                .ok_or_else(|| validation(format!("mesh.boolean: expected positive {key}")))
        };
        let count = |key: &str, default: usize, min: usize, max: usize| match p.get(key) {
            None => Ok(default),
            Some(v) => v
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .filter(|n| (min..=max).contains(n))
                .ok_or_else(|| validation(format!("mesh.boolean: {key} must be {min}..{max}"))),
        };
        let segments = count("segments", 32, 3, 2048)?;
        match p["type"].as_str() {
            Some("sphere") => {
                let rings = count("rings", 16, 2, 1024)?;
                charge(2 * segments * (rings - 1))?;
                Ok(Self::Sphere(center, positive("radius")?, segments, rings))
            }
            Some("box") => {
                charge(12)?;
                let size = vec3_param(p, "size")?
                    .filter(|v| v.iter().all(|&x| x > 0.))
                    .ok_or_else(|| {
                        validation("mesh.boolean: expected three positive dimensions")
                    })?;
                Ok(Self::Box(center, point(size)?))
            }
            Some("cylinder") => {
                charge(4 * segments - 4)?;
                Ok(Self::Cylinder(
                    center,
                    positive("radius")?,
                    positive("height")?,
                    segments,
                ))
            }
            _ => Err(validation(
                "mesh.boolean: expected a mesh name, sphere, box or cylinder",
            )),
        }
    }

    fn build(self) -> Result<Manifold> {
        // Blender stores positions as f32. Quantize analytic shapes on input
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
    if parts.len() == 1 {
        return Ok(parts.pop().unwrap());
    }
    let right = parts.split_off(parts.len() / 2);
    let (left, right) = rayon::join(|| reduce(parts, op), || reduce(right, op));
    checked(left?.boolean(&right?, op))
}

fn union(parts: Vec<Manifold>, config: &ba_protocol::BaConfig) -> Result<Manifold> {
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
    let pairs = if bounds.len() >= ba_eval_gpu::GPU_MIN_BOUNDS
        && config.gpu != ba_protocol::GpuMode::Off
        && let Ok(_slot) = crate::handlers::gpu::opportunistic_slot(config)
    {
        ba_eval_gpu::overlap_pairs(&bounds)
    } else {
        ba_eval_gpu::cpu_pairs(&bounds)
    };
    for (i, j) in pairs {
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
    if solids.len() == 1 {
        return Ok(Manifold::from_impl(solids.pop().unwrap()));
    }
    checked(Manifold::from_impl(compose_meshes(&solids)))
}

fn solve(
    base: Input,
    cutters: Vec<Input>,
    op: OpType,
    config: &ba_protocol::BaConfig,
) -> Result<Manifold> {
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
    checked(base.boolean(&union(cuts, config)?, op))
}

pub(in crate::handlers) fn handle(ctx: &mut CommandContext<'_>, p: &Value) -> Result<Value> {
    crate::eval::flush(ctx.engine, ctx.state)?;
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
    let mut remaining = MAX_TRIANGLES;
    let base = Input::read(ctx, &p["base"], &mut remaining)?;
    let items = match &p["cutters"] {
        Value::Array(a) => a.as_slice(),
        v => std::slice::from_ref(v),
    };
    if !(1..=4096).contains(&items.len()) {
        return Err(validation("mesh.boolean: expected 1..4096 cutters"));
    }
    let cutters = items
        .iter()
        .map(|v| Input::read(ctx, v, &mut remaining))
        .collect::<Result<Vec<_>>>()?;
    let solid = solve(base, cutters, op, ctx.config)?;
    if solid.is_empty() {
        return Ok(
            json!({"object":null,"vertices":0,"triangles":0,"watertight":false,
            "boundary_edges":0,"non_manifold_edges":0,"connected_components":0,"genus":null,
            "signed_volume":0.0,"bbox":null}),
        );
    }
    let mut mesh = solid.get_mesh_gl(-1);
    drop(solid);
    // MeshGL groups triangles by source IDs allocated by parallel workers.
    // Stabilize face indices (and volume summation) without changing winding.
    mesh.tri_verts.as_chunks_mut::<3>().0.sort_unstable();
    let points: Vec<DVec3> = mesh
        .vert_properties
        .as_chunks::<3>()
        .0
        .iter()
        .map(|v| glam::Vec3::from_array(*v).as_dvec3())
        .collect();
    let faces: Vec<_> = mesh
        .tri_verts
        .as_chunks::<3>()
        .0
        .iter()
        .map(|t| t.map(|i| i as usize))
        .collect();
    let mut result = inspect::metrics(&points, &faces);
    if result["watertight"] != true {
        return Err(validation(
            "mesh.boolean: result is not watertight at Blender mesh precision",
        ));
    }
    let name = mesh_buffers::create_triangles(
        ctx,
        p["name"].as_str().unwrap_or("Boolean"),
        mesh.vert_properties,
        mesh.tri_verts.into_iter().map(|v| v as i32).collect(),
    )
    .map_err(validation)?;
    result["object"] = json!(name);
    crate::eval::mark(ctx.state, crate::eval::Pending::Tagged);
    Ok(result)
}
