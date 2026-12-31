//! Pure-Rust manifold CSG for the native script stage.
use crate::{Document, Geometry};
use anyhow::{Result, anyhow, bail};
use glam::{Mat4, Vec3};
use manifold_rust::{
    boolean3::compose_meshes,
    collider::Collider,
    disjoint_sets::DisjointSets,
    linalg::Vec3 as ManifoldVec3,
    manifold::Manifold,
    properties::Property,
    types::{Box as BBox, Error, MeshGL, OpType},
};
use serde_json::Value;

const MAX_CUTTERS: usize = 4096;
type Bounds = ([f64; 3], [f64; 3]);

#[derive(Clone, Copy)]
enum Primitive {
    Sphere {
        center: [f64; 3],
        radius: f64,
        segments: usize,
        rings: usize,
    },
    Box {
        center: [f64; 3],
        size: [f64; 3],
    },
    Cylinder {
        center: [f64; 3],
        radius: f64,
        height: f64,
        segments: usize,
    },
}

fn vec3(p: &Value, key: &str) -> Result<Option<[f64; 3]>> {
    match p.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => {
            let Some(items) = value.as_array() else {
                bail!("mesh.boolean: '{key}' must be [x, y, z]");
            };
            if items.len() != 3 {
                bail!("mesh.boolean: '{key}' must be [x, y, z]");
            }
            let mut out = [0.0; 3];
            for (slot, item) in out.iter_mut().zip(items) {
                *slot = item
                    .as_f64()
                    .ok_or_else(|| anyhow!("mesh.boolean: '{key}' must be [x, y, z]"))?;
            }
            Ok(Some(out))
        }
    }
}

fn point(v: [f64; 3]) -> Result<[f64; 3]> {
    if !v.iter().all(|&x| (x as f32).is_finite()) {
        bail!("mesh.boolean: coordinate exceeds mesh precision");
    }
    Ok(v)
}

fn center(p: &Value) -> Result<[f64; 3]> {
    point(vec3(p, "center")?.unwrap_or_default())
}

fn positive(p: &Value, key: &str) -> Result<f64> {
    match p.get(key).and_then(Value::as_f64) {
        Some(value) if value > 0.0 && (value as f32).is_finite() => Ok(value),
        _ => bail!("mesh.boolean: expected positive {key}"),
    }
}

fn count(p: &Value, key: &str, default: usize, min: usize) -> Result<usize> {
    match p.get(key) {
        None => Ok(default),
        Some(value) => value
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .filter(|n| *n >= min)
            .ok_or_else(|| anyhow!("mesh.boolean: {key} must be at least {min}")),
    }
}

fn deny_unknown(p: &Value, allowed: &[&str]) -> Result<()> {
    if let Some(map) = p.as_object() {
        for key in map.keys() {
            if !allowed.contains(&key.as_str()) {
                bail!("mesh.boolean: unknown parameter '{key}'");
            }
        }
    }
    Ok(())
}

fn centered_bounds(center: [f64; 3], half: [f64; 3]) -> Bounds {
    (
        [
            center[0] - half[0],
            center[1] - half[1],
            center[2] - half[2],
        ],
        [
            center[0] + half[0],
            center[1] + half[1],
            center[2] + half[2],
        ],
    )
}

impl Primitive {
    fn parse(p: &Value) -> Result<Self> {
        let Some(kind) = p.get("type").and_then(Value::as_str) else {
            bail!("mesh.boolean: expected a mesh name, sphere, box or cylinder");
        };
        match kind {
            "sphere" => {
                deny_unknown(p, &["type", "radius", "center", "segments", "rings"])?;
                let center = center(p)?;
                let radius = positive(p, "radius")?;
                let segments = count(p, "segments", 32, 3)?;
                let rings = count(p, "rings", 16, 2)?;
                Ok(Self::Sphere {
                    center,
                    radius,
                    segments,
                    rings,
                })
            }
            "box" => {
                deny_unknown(p, &["type", "size", "center"])?;
                let center = center(p)?;
                let size = vec3(p, "size")?
                    .filter(|v| v.iter().all(|&x| x > 0.0))
                    .ok_or_else(|| anyhow!("mesh.boolean: expected three positive dimensions"))?;
                Ok(Self::Box {
                    center,
                    size: point(size)?,
                })
            }
            "cylinder" => {
                deny_unknown(p, &["type", "radius", "height", "center", "segments"])?;
                let center = center(p)?;
                let radius = positive(p, "radius")?;
                let height = positive(p, "height")?;
                let segments = count(p, "segments", 32, 3)?;
                if segments > i32::MAX as usize {
                    bail!("mesh.boolean: cylinder segments exceed i32 range");
                }
                Ok(Self::Cylinder {
                    center,
                    radius,
                    height,
                    segments,
                })
            }
            _ => bail!("mesh.boolean: expected a mesh name, sphere, box or cylinder"),
        }
    }

    fn triangles(self) -> Result<usize> {
        match self {
            Self::Sphere {
                segments, rings, ..
            } => {
                let rings_minus_one = rings
                    .checked_sub(1)
                    .ok_or_else(|| anyhow!("mesh.boolean: sphere ring count underflow"))?;
                let band_verts = segments
                    .checked_mul(rings_minus_one)
                    .ok_or_else(|| anyhow!("mesh.boolean: sphere resolution overflow"))?;
                anyhow::ensure!(
                    band_verts
                        .checked_add(2)
                        .is_some_and(|count| count <= u32::MAX as usize),
                    "mesh.boolean: sphere vertex count exceeds u32 range"
                );
                band_verts
                    .checked_mul(2)
                    .ok_or_else(|| anyhow!("mesh.boolean: sphere triangle count overflow"))
            }
            Self::Box { .. } => Ok(12),
            Self::Cylinder { segments, .. } => segments
                .checked_mul(4)
                .and_then(|count| count.checked_sub(4))
                .ok_or_else(|| anyhow!("mesh.boolean: cylinder triangle count overflow")),
        }
    }

    fn bounds(self) -> Bounds {
        match self {
            Self::Sphere { center, radius, .. } => centered_bounds(center, [radius; 3]),
            Self::Box { center, size } => {
                centered_bounds(center, [size[0] * 0.5, size[1] * 0.5, size[2] * 0.5])
            }
            Self::Cylinder {
                center,
                radius,
                height,
                ..
            } => centered_bounds(center, [radius, radius, height * 0.5]),
        }
    }

    fn solid(self) -> Result<Manifold> {
        let center = |c: [f64; 3]| ManifoldVec3::new(c[0], c[1], c[2]);
        let solid = match self {
            Self::Sphere {
                center: c,
                radius,
                segments,
                rings,
            } => Manifold::from_mesh_gl(&sphere_mesh(center(c), radius, segments, rings)),
            Self::Box {
                center: c,
                size: [x, y, z],
            } => quantize(Manifold::cube(ManifoldVec3::new(x, y, z), true).translate(center(c))),
            Self::Cylinder {
                center: c,
                radius,
                height,
                segments,
            } => quantize(
                Manifold::cylinder_centered(height, radius, radius, segments as i32, true)
                    .translate(center(c)),
            ),
        };
        input_solid(solid)
    }
}

fn quantize(solid: Manifold) -> Manifold {
    Manifold::from_mesh_gl(&solid.get_mesh_gl(-1))
}

fn checked(m: Manifold) -> Result<Manifold> {
    if m.status() != Error::NoError {
        bail!(
            "mesh.boolean: {}. Use closed, consistently wound solids",
            m.status()
        );
    }
    Ok(m)
}

fn input_solid(m: Manifold) -> Result<Manifold> {
    let m = checked(m)?;
    let volume = m.as_impl().get_property(Property::Volume);
    if !volume.is_finite() || volume <= 0.0 {
        bail!(
            "mesh.boolean: expected a closed solid with outward facing normals and positive volume"
        );
    }
    Ok(m)
}

// UV latitude rings with a single vertex at each pole and no duplicate seam.
fn sphere_mesh(c: ManifoldVec3, r: f64, n: usize, rings: usize) -> MeshGL {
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

fn overlaps(a: &Bounds, b: &Bounds) -> bool {
    a.0.iter()
        .zip(a.1.iter())
        .zip(b.0.iter().zip(b.1.iter()))
        .all(|((&a_min, &a_max), (&b_min, &b_max))| a_min <= b_max && b_min <= a_max)
}

fn mesh_bounds(geometry: &Geometry, matrix: Mat4) -> Bounds {
    let Some((first, rest)) = geometry.positions.split_first() else {
        return ([0.0; 3], [0.0; 3]);
    };
    let start = matrix.transform_point3(Vec3::from_array(*first));
    let mut min = [start.x as f64, start.y as f64, start.z as f64];
    let mut max = min;
    for p in rest {
        let v = matrix.transform_point3(Vec3::from_array(*p));
        let v = [v.x as f64, v.y as f64, v.z as f64];
        for axis in 0..3 {
            min[axis] = min[axis].min(v[axis]);
            max[axis] = max[axis].max(v[axis]);
        }
    }
    (min, max)
}

fn mesh_solid(geometry: &Geometry, matrix: Mat4, reflected: bool) -> Result<Manifold> {
    let vertex_count = geometry.positions.len();
    let mut vert_properties = Vec::with_capacity(vertex_count * 3);
    for p in &geometry.positions {
        let v = matrix.transform_point3(Vec3::from_array(*p));
        if !v.is_finite() {
            bail!("mesh.boolean: coordinate exceeds mesh precision");
        }
        vert_properties.extend(v.to_array());
    }
    let mut tri_verts = Vec::with_capacity(geometry.indices.len() * 3);
    for tri in &geometry.indices {
        if tri.iter().any(|&i| i as usize >= vertex_count) {
            bail!("mesh.boolean: triangle index out of range");
        }
        let mut tri = *tri;
        if reflected {
            tri.swap(1, 2);
        }
        tri_verts.extend(tri);
    }
    let mesh = MeshGL {
        num_prop: 3,
        vert_properties,
        tri_verts,
        ..Default::default()
    };
    input_solid(Manifold::from_mesh_gl(&mesh))
}

#[derive(Clone, Copy)]
enum Shape<'a> {
    Mesh {
        geometry: &'a Geometry,
        matrix: Mat4,
        reflected: bool,
    },
    Primitive(Primitive),
}

struct Operand<'a> {
    shape: Shape<'a>,
    triangles: usize,
    bounds: Bounds,
}

impl<'a> Operand<'a> {
    fn parse(doc: &'a Document, p: &Value) -> Result<Self> {
        let (shape, bounds, triangles) = if let Some(name) = p.as_str() {
            if name.is_empty() {
                bail!("mesh.boolean: expected a mesh name, sphere, box or cylinder");
            }
            let object = doc
                .meshes
                .iter()
                .find(|object| object.name == name)
                .ok_or_else(|| anyhow!("mesh.boolean: mesh '{name}' not found"))?;
            let matrix = object.transform.matrix();
            let bounds = mesh_bounds(&object.geometry, matrix);
            let triangles = object
                .geometry
                .indices
                .len()
                .max(object.geometry.positions.len().div_ceil(3));
            (
                Shape::Mesh {
                    geometry: &object.geometry,
                    matrix,
                    reflected: matrix.determinant() < 0.0,
                },
                bounds,
                triangles,
            )
        } else {
            let primitive = Primitive::parse(p)?;
            (
                Shape::Primitive(primitive),
                primitive.bounds(),
                primitive.triangles()?,
            )
        };
        Ok(Self {
            shape,
            bounds,
            triangles,
        })
    }

    fn solid(&self) -> Result<Manifold> {
        match self.shape {
            Shape::Mesh {
                geometry,
                matrix,
                reflected,
            } => mesh_solid(geometry, matrix, reflected),
            Shape::Primitive(primitive) => primitive.solid(),
        }
    }
}

fn solid_bounds(m: &Manifold) -> Bounds {
    let b = m.bounding_box();
    ([b.min.x, b.min.y, b.min.z], [b.max.x, b.max.y, b.max.z])
}

// A flat index list avoids a heap allocation per disjoint copy.
pub struct Groups {
    pub disjoint: bool,
    order: Vec<usize>,
    sets: DisjointSets,
}

impl Groups {
    pub(crate) fn iter(&self) -> impl Iterator<Item = &[usize]> {
        self.order
            .chunk_by(|&a, &b| self.sets.same(a as u32, b as u32))
    }
}

// A sweep on a fixed axis becomes quadratic even for a disjoint column of
// copies. Query the manifold BVH one box at a time; never store a pair list.
fn groups(bounds: impl Iterator<Item = Bounds>) -> Result<Groups> {
    let boxes: Vec<_> = bounds
        .map(|(lo, hi)| BBox {
            min: lo.into(),
            max: hi.into(),
        })
        .collect();
    let scene = boxes.iter().fold(BBox::default(), |a, b| a.union_box(b));
    let mut order: Vec<_> = boxes
        .iter()
        .enumerate()
        .map(|(i, b)| (Collider::morton_code(b.center(), &scene), i))
        .collect();
    order.sort_unstable();
    let tree = Collider::new(
        order.iter().map(|&(_, i)| boxes[i]).collect(),
        order.iter().map(|&(code, _)| code).collect(),
    );
    let sets = DisjointSets::new(boxes.len() as u32);
    let mut active = vec![false; boxes.len()];
    let mut count = 0;
    for (i, b) in boxes.iter().enumerate() {
        tree.collisions_one(b, i, |i, leaf| {
            let j = order[leaf].1;
            if i < j {
                sets.unite(i as u32, j as u32);
                for k in [i, j] {
                    if !active[k] {
                        active[k] = true;
                        count += 1;
                    }
                }
            }
        });
        if count > MAX_CUTTERS {
            bail!("reduce overlapping copies to at most {MAX_CUTTERS}");
        }
    }
    let mut order: Vec<_> = (0..boxes.len()).collect();
    if count > 0 {
        order.sort_by_key(|&i| sets.find(i as u32));
    }
    Ok(Groups {
        disjoint: count == 0,
        order,
        sets,
    })
}

// A fixed tree keeps scheduling from changing the result. Build leaves on
// demand so repeated copies need only one live subtree per level.
fn reduce(
    mut parts: impl ExactSizeIterator<Item = Result<Manifold>>,
    op: OpType,
) -> Result<Manifold> {
    fn tree(
        parts: &mut impl Iterator<Item = Result<Manifold>>,
        n: usize,
        op: OpType,
    ) -> Result<Manifold> {
        if n <= 1 {
            return parts
                .next()
                .ok_or_else(|| anyhow!("mesh.boolean: empty operand set"))?;
        }
        let left = tree(parts, n / 2, op)?;
        let right = tree(parts, n - n / 2, op)?;
        checked(left.boolean(&right, op))
    }
    let n = parts.len();
    tree(&mut parts, n, op)
}

pub fn copy_groups(g: &Geometry, transforms: &[Mat4]) -> Result<Groups> {
    groups(transforms.iter().map(|&m| mesh_bounds(g, m)))
}

fn clean_solid(solid: Manifold) -> Manifold {
    let (lo, hi) = solid_bounds(&solid);
    let span = (hi[0] - lo[0]).max(hi[1] - lo[1]).max(hi[2] - lo[2]);
    if span <= 0.0 || !span.is_finite() {
        return solid;
    }
    // Collapse sub-micron CSG slivers so downstream f32 translations do not round
    // distinct vertices onto the same ULP and create degenerate zero-area triangles.
    let tol = (span * 1e-5).max(1e-7);
    let cleaned = solid.simplify(tol);
    if cleaned.status() == Error::NoError && !cleaned.is_empty() {
        cleaned
    } else {
        solid
    }
}

pub fn union_copies(g: &Geometry, transforms: &[Mat4], group: &[usize]) -> Result<Geometry> {
    let parts = group.iter().map(|&i| mesh_solid(g, transforms[i], false));
    let solid = clean_solid(reduce(parts, OpType::Add)?);
    geometry_from_mesh(solid.get_mesh_gl(-1))
}

/// Remove sub-ULP degenerate triangles introduced by f32 rounding during transforms,
/// preserving exact manifold topology without altering visible geometry.
pub fn repair_degenerates(g: &Geometry) -> Option<Geometry> {
    let max_coord = g
        .positions
        .iter()
        .flatten()
        .map(|v| f64::from(v.abs()))
        .fold(1.0f64, f64::max);
    let mut positions = g.positions.clone();
    let mut indices = g.indices.clone();
    // Collapse edges whose endpoints rounded onto the same f32 point.
    let mut pos_map = std::collections::HashMap::<[u32; 3], u32>::with_capacity(positions.len());
    let mut remap = Vec::with_capacity(positions.len());
    let mut new_pos = Vec::with_capacity(positions.len());
    for &p in &positions {
        let key = p.map(|v| if v == 0.0 { 0u32 } else { v.to_bits() });
        let id = *pos_map.entry(key).or_insert_with(|| {
            let i = new_pos.len() as u32;
            new_pos.push(p);
            i
        });
        remap.push(id);
    }
    let mut welded = Vec::with_capacity(indices.len());
    for [a, b, c] in indices {
        let (a, b, c) = (remap[a as usize], remap[b as usize], remap[c as usize]);
        if a != b && b != c && c != a {
            welded.push([a, b, c]);
        }
    }
    positions = new_pos;
    indices = welded;
    let cand = Geometry { positions, indices };
    if let Ok(solid) = mesh_solid(&cand, Mat4::IDENTITY, false) {
        let tol = (max_coord * f64::from(f32::EPSILON) * 64.0).max(1e-6);
        let simplified = solid.simplify(tol);
        if simplified.status() == Error::NoError
            && !simplified.is_empty()
            && let Ok(out) = geometry_from_mesh(simplified.get_mesh_gl(-1))
        {
            return Some(out);
        }
    }
    Some(cand)
}

// Build one overlap group at a time and retain only compact manifold solids,
// so large input meshes and intermediates do not accumulate at peak.
fn union_cutters(operands: &[Operand<'_>], base: Option<&Bounds>) -> Result<Option<Manifold>> {
    let mut parts = Vec::new();
    for group in groups(operands.iter().map(|p| p.bounds))?.iter() {
        let mut solids = Vec::with_capacity(group.len());
        for &index in group {
            let solid = operands[index].solid()?;
            if let Some(base) = base
                && !overlaps(&solid_bounds(&solid), base)
            {
                continue;
            }
            solids.push(solid);
        }
        if solids.is_empty() {
            continue;
        }
        parts.push(reduce(solids.into_iter().map(Ok), OpType::Add)?.into_impl());
    }
    match parts.len() {
        0 => Ok(None),
        1 => Ok(Some(Manifold::from_impl(parts.pop().unwrap()))),
        _ => checked(Manifold::from_impl(compose_meshes(&parts))).map(Some),
    }
}

fn geometry_from_mesh(mut mesh: MeshGL) -> Result<Geometry> {
    if mesh.num_prop != 3
        || !mesh.vert_properties.len().is_multiple_of(3)
        || !mesh.tri_verts.len().is_multiple_of(3)
    {
        bail!("mesh.boolean: unexpected result mesh layout");
    }
    // Stabilize face indices without changing winding.
    mesh.tri_verts.as_chunks_mut::<3>().0.sort_unstable();
    Ok(Geometry {
        positions: mesh.vert_properties.as_chunks::<3>().0.to_vec(),
        indices: mesh.tri_verts.as_chunks::<3>().0.to_vec(),
    })
}



pub fn primitive(p: &Value) -> Result<Geometry> {
    let shape = Primitive::parse(p)?;
    let _ = shape.triangles()?;
    // UV spheres already have indexed, outward-wound connectivity. Avoid
    // allocating an entire manifold just to download the same buffers.
    if let Primitive::Sphere {
        center: [x, y, z],
        radius,
        segments,
        rings,
    } = shape
    {
        return geometry_from_mesh(sphere_mesh(
            ManifoldVec3::new(x, y, z),
            radius,
            segments,
            rings,
        ));
    }
    let solid = shape.solid()?;
    geometry_from_mesh(solid.get_mesh_gl(-1))
}

pub(crate) fn boolean(doc: &Document, p: &Value) -> Result<Option<Geometry>> {
    let Some(params) = p.as_object() else {
        bail!("mesh.boolean: expected parameters object");
    };
    if ["op", "a", "b", "voxel_size_mm", "smooth_radius_mm"]
        .iter()
        .any(|key| params.contains_key(*key))
    {
        bail!(crate::FallbackRequired {
            reason: "mesh.boolean voxel CSG requires Blender".into()
        });
    }
    for key in params.keys() {
        if !matches!(key.as_str(), "operation" | "base" | "cutters" | "name") {
            bail!("mesh.boolean: unknown parameter '{key}'");
        }
    }
    let op = match params.get("operation").and_then(Value::as_str) {
        Some("union") => OpType::Add,
        Some("difference") => OpType::Subtract,
        Some("intersect") => OpType::Intersect,
        Some("smooth_union" | "smooth_difference") => {
            bail!(crate::FallbackRequired {
                reason: "mesh.boolean smooth CSG requires Blender".into()
            });
        }
        _ => bail!("mesh.boolean: expected union, difference or intersect"),
    };
    if let Some(name) = params.get("name")
        && name.as_str().is_none_or(str::is_empty)
    {
        bail!("mesh.boolean: 'name' must be a non-empty string");
    }
    let base_value = params
        .get("base")
        .ok_or_else(|| anyhow!("mesh.boolean: expected a mesh name, sphere, box or cylinder"))?;
    let base = Operand::parse(doc, base_value)?;
    let items: &[Value] = match params.get("cutters") {
        Some(Value::Array(items)) => items.as_slice(),
        Some(value) => std::slice::from_ref(value),
        None => bail!("mesh.boolean: expected 1..{MAX_CUTTERS} cutters"),
    };
    if !(1..=MAX_CUTTERS).contains(&items.len()) {
        bail!("mesh.boolean: expected 1..{MAX_CUTTERS} cutters");
    }
    let mut cutters = Vec::with_capacity(items.len());
    for item in items {
        cutters.push(Operand::parse(doc, item)?);
    }
    let base = base.solid()?;
    let result = match op {
        OpType::Add => {
            let cuts = union_cutters(&cutters, None)?
                .ok_or_else(|| anyhow!("mesh.boolean: empty cutter set"))?;
            checked(base.boolean(&cuts, OpType::Add))?
        }
        OpType::Subtract => {
            // A ∖ (B ∪ C) = (A ∖ B) ∖ C. Bound the live cutter halfedges
            // and their BVHs; keep the running solid at full precision.
            let mut solid = base;
            let mut rest = cutters.as_slice();
            while let Some(first) = rest.first() {
                let mut size = first.triangles;
                let mut n = 1;
                while n < rest.len() && size + rest[n].triangles <= 75_000 {
                    size += rest[n].triangles;
                    n += 1;
                }
                let (batch, tail) = rest.split_at(n);
                rest = tail;
                if let Some(cuts) = union_cutters(batch, Some(&solid_bounds(&solid)))? {
                    solid = checked(solid.boolean(&cuts, OpType::Subtract))?;
                }
            }
            solid
        }
        OpType::Intersect => {
            let mut parts = Vec::with_capacity(cutters.len() + 1);
            parts.push(base);
            for cutter in &cutters {
                parts.push(cutter.solid()?);
            }
            reduce(parts.into_iter().map(Ok), OpType::Intersect)?
        }
    };
    if result.is_empty() {
        return Ok(None);
    }
    Ok(Some(geometry_from_mesh(result.get_mesh_gl(-1))?))
}

/// Trim a world-space solid against a plane dot(normal, p) >= offset (or <= when keep_plus is false).
pub fn trim_plane(g: &Geometry, normal: Vec3, offset: f32, keep_plus: bool) -> Result<Geometry> {
    let n = if keep_plus { normal } else { -normal }.normalize();
    let d = if keep_plus { offset } else { -offset };
    let solid = mesh_solid(g, Mat4::IDENTITY, false)?;
    let result = checked(solid.trim_by_plane(
        ManifoldVec3::new(f64::from(n.x), f64::from(n.y), f64::from(n.z)),
        f64::from(d),
    ))?;
    if result.is_empty() {
        bail!("the cut leaves nothing on the kept side | fix: move the plane inside the shape, or keep the other side");
    }
    geometry_from_mesh(clean_solid(result).get_mesh_gl(-1))
}

/// Shape handles are already in world space, with outward winding.
pub fn combine(a: &Geometry, b: &Geometry, kind: &str) -> Result<Geometry> {
    let op = match kind {
        "add" => OpType::Add,
        "cut" => OpType::Subtract,
        "intersect" => OpType::Intersect,
        _ => bail!("use add, cut or intersect"),
    };
    let left = mesh_solid(a, Mat4::IDENTITY, false)?;
    let right = mesh_solid(b, Mat4::IDENTITY, false)?;
    let result = checked(left.boolean(&right, op))?;
    if result.is_empty() {
        bail!("empty result; check overlap or cutter size");
    }
    geometry_from_mesh(clean_solid(result).get_mesh_gl(-1))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Object, Transform};
    use serde_json::json;

    fn volume(geometry: &Geometry) -> f64 {
        geometry
            .indices
            .iter()
            .map(|tri| {
                let v = |i: u32| {
                    let p = geometry.positions[i as usize];
                    [p[0] as f64, p[1] as f64, p[2] as f64]
                };
                let (a, b, c) = (v(tri[0]), v(tri[1]), v(tri[2]));
                (a[0] * (b[1] * c[2] - b[2] * c[1])
                    + a[1] * (b[2] * c[0] - b[0] * c[2])
                    + a[2] * (b[0] * c[1] - b[1] * c[0]))
                    / 6.0
            })
            .sum()
    }

    #[test]
    fn boolean_handles_transforms_primitives_and_fallback() -> Result<()> {
        let unit_box = json!({"type": "box", "size": [2, 2, 2]});
        let moved_geometry = primitive(&unit_box)?;
        assert!((volume(&moved_geometry) - 8.0).abs() < 1e-4);

        let mut doc = Document::default();
        doc.meshes.push(Object {
            name: "Moved".into(),
            transform: Transform {
                location: [1.0, 0.0, 0.0],
                ..Default::default()
            },
            geometry: moved_geometry,
            material: None,
        });

        let overlap = boolean(
            &doc,
            &json!({"operation": "intersect", "base": "Moved", "cutters": unit_box}),
        )?
        .expect("overlap is non-empty");
        assert!((volume(&overlap) - 4.0).abs() < 1e-4);

        let cut = boolean(
            &doc,
            &json!({
                "operation": "difference",
                "base": unit_box,
                "cutters": {"type": "box", "size": [1, 3, 3], "center": [0.5, 0, 0]}
            }),
        )?
        .expect("cut is non-empty");
        assert!((volume(&cut) - 4.0).abs() < 1e-4);

        let sphere = primitive(&json!({
            "type": "sphere", "radius": 1.0, "segments": 16, "rings": 8
        }))?;
        assert!(volume(&sphere) > 3.8 && volume(&sphere) < 4.2);

        let fallback = boolean(&doc, &json!({"a": "Moved", "b": "Moved", "op": "union"}))
            .expect_err("voxel form must fall back");
        assert!(fallback.downcast_ref::<crate::FallbackRequired>().is_some());
        Ok(())
    }

    #[test]
    fn primitives_accept_resolution_above_previous_caps() -> Result<()> {
        let sphere = primitive(&json!({
            "type": "sphere", "radius": 1.0, "segments": 2050, "rings": 2
        }))?;
        assert_eq!(sphere.positions.len(), 2050 + 2);
        assert_eq!(sphere.indices.len(), 2 * 2050);

        let tall = primitive(&json!({
            "type": "sphere", "radius": 1.0, "segments": 4, "rings": 1100
        }))?;
        assert_eq!(tall.positions.len(), 4 * 1099 + 2);
        assert_eq!(tall.indices.len(), 2 * 4 * 1099);

        let cylinder = Primitive::parse(&json!({
            "type": "cylinder", "radius": 1.0, "height": 2.0, "segments": 2050
        }))?;
        assert_eq!(cylinder.triangles()?, 4 * 2050 - 4);

        assert!(primitive(&json!({
            "type": "sphere", "radius": 1.0, "segments": u64::MAX
        }))
        .is_err());
        assert!(Primitive::parse(&json!({
            "type": "cylinder", "radius": 1.0, "height": 2.0, "segments": u64::MAX
        }))
        .is_err());
        Ok(())
    }
}
