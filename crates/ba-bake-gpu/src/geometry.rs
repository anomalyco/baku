use super::*;
use bevy_mikktspace::{Geometry, TangentSpace};
use bytemuck::{Pod, Zeroable};
use glam::{Vec2, Vec3};
use std::collections::HashMap;

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub(crate) struct Low {
    p: [f32; 4],
    n: [f32; 4],
    t: [f32; 4],
    cage: [f32; 4],
}
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub(crate) struct High {
    p: [f32; 4],
    n: [f32; 4],
    color: [f32; 4],
}
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub(crate) struct Node {
    min: [f32; 3],
    index: u32,
    max: [f32; 3],
    count: u32,
}
pub(crate) struct Scene {
    pub low: Vec<[Low; 3]>,
    pub high: Vec<[High; 3]>,
    pub nodes: Vec<Node>,
    pub bins: Vec<u32>,
    pub tiles: Vec<u32>,
    pub self_bake: bool,
    pub bias: f32,
}

struct Tangents<'a> {
    mesh: &'a [Triangle],
    data: Vec<[[f32; 4]; 3]>,
}
impl Geometry for Tangents<'_> {
    fn num_faces(&self) -> usize {
        self.mesh.len()
    }
    fn num_vertices_of_face(&self, _: usize) -> usize {
        3
    }
    fn position(&self, f: usize, v: usize) -> [f32; 3] {
        self.mesh[f].corners[v].position
    }
    fn normal(&self, f: usize, v: usize) -> [f32; 3] {
        self.mesh[f].corners[v].normal
    }
    fn tex_coord(&self, f: usize, v: usize) -> [f32; 2] {
        self.mesh[f].corners[v].uv
    }
    fn set_tangent(&mut self, t: Option<TangentSpace>, f: usize, v: usize) {
        if let Some(t) = t {
            self.data[f][v] = t.tangent_encoded();
        }
    }
}

#[derive(Copy, Clone)]
struct Bounds {
    min: Vec3,
    max: Vec3,
}
impl Bounds {
    const EMPTY: Self = Self {
        min: Vec3::INFINITY,
        max: Vec3::NEG_INFINITY,
    };
    fn union(self, b: Self) -> Self {
        Self {
            min: self.min.min(b.min),
            max: self.max.max(b.max),
        }
    }
    fn add(self, p: Vec3) -> Self {
        self.union(Self { min: p, max: p })
    }
    fn area(self) -> f32 {
        let d = (self.max - self.min).max(Vec3::ZERO);
        d.x * d.y + d.y * d.z + d.z * d.x
    }
}
struct Primitive {
    b: Bounds,
    center: Vec3,
    face: usize,
}

// Depth-first linearization: the miss link of an interior node is the
// first node after its right subtree. Traversal needs no per-ray stack.
fn build(nodes: &mut Vec<Node>, prims: &mut [Primitive], base: usize, depth: u32) {
    let at = nodes.len();
    let b = prims.iter().fold(Bounds::EMPTY, |b, p| b.union(p.b));
    nodes.push(Node {
        min: b.min.into(),
        max: b.max.into(),
        index: base as u32,
        count: prims.len() as u32,
    });
    if prims.len() <= 4 || depth >= 48 {
        return;
    }
    let bounds = prims.iter().fold(Bounds::EMPTY, |b, p| b.add(p.center));
    let axis = (bounds.max - bounds.min).max_position();
    let extent = bounds.max[axis] - bounds.min[axis];
    if extent <= 0. {
        return;
    }
    const B: usize = 12;
    let bin = |p: &Primitive| {
        (((p.center[axis] - bounds.min[axis]) / extent * B as f32) as usize).min(B - 1)
    };
    let mut bins = [(Bounds::EMPTY, 0usize); B];
    for p in prims.iter() {
        let (bb, n) = &mut bins[bin(p)];
        *bb = bb.union(p.b);
        *n += 1;
    }
    let mut right = [0.; B];
    let (mut bb, mut n) = (Bounds::EMPTY, 0);
    for i in (1..B).rev() {
        bb = bb.union(bins[i].0);
        n += bins[i].1;
        right[i] = bb.area() * n as f32;
    }
    let (mut cost, mut cut) = (f32::INFINITY, 0);
    let (mut bb, mut n) = (Bounds::EMPTY, 0);
    for i in 0..B - 1 {
        bb = bb.union(bins[i].0);
        n += bins[i].1;
        let c = bb.area() * n as f32 + right[i + 1];
        if c < cost {
            cost = c;
            cut = i;
        }
    }
    let mut mid = 0;
    for i in 0..prims.len() {
        if bin(&prims[i]) <= cut {
            prims.swap(i, mid);
            mid += 1;
        }
    }
    if mid == 0 || mid == prims.len() {
        return;
    }
    let (l, r) = prims.split_at_mut(mid);
    build(nodes, l, base, depth + 1);
    build(nodes, r, base + mid, depth + 1);
    nodes[at].index = nodes.len() as u32;
    nodes[at].count = 0;
}

fn key(c: Corner) -> [u32; 3] {
    c.position.map(|x| if x == 0. { 0 } else { x.to_bits() })
}
fn validate(mesh: &[Triangle]) -> Result<()> {
    ensure!(
        !mesh.is_empty() && mesh.len() <= 650_000,
        "expected 1..650000 triangles per mesh"
    );
    for tri in mesh {
        ensure!(tri.material < 1 << 24, "material index exceeds RGB24");
        for v in tri.corners {
            ensure!(
                v.position
                    .into_iter()
                    .chain(v.normal)
                    .chain(v.uv)
                    .chain(v.color)
                    .all(f32::is_finite)
                    && Vec3::from(v.normal).try_normalize().is_some(),
                "invalid corner or zero normal"
            );
        }
    }
    Ok(())
}

pub(crate) fn prepare(
    low: &[Triangle],
    high: Option<&[Triangle]>,
    cage: Option<&[Triangle]>,
    s: &Settings,
) -> Result<Scene> {
    validate(low)?;
    if let Some(h) = high {
        validate(h)?;
    }
    if let Some(c) = cage {
        ensure!(
            high.is_some() && c.len() == low.len(),
            "cage requires high and matching low topology"
        );
        ensure!(
            c.iter()
                .flat_map(|t| t.corners)
                .all(|v| Vec3::from(v.position).is_finite()),
            "invalid cage positions"
        );
    }
    let source = high.unwrap_or(low);
    let mut prims: Vec<_> = source
        .iter()
        .enumerate()
        .map(|(face, t)| {
            let b = t
                .corners
                .iter()
                .fold(Bounds::EMPTY, |b, v| b.add(v.position.into()));
            Primitive {
                b,
                center: (b.min + b.max) * 0.5,
                face,
            }
        })
        .collect();
    let mut nodes = vec![];
    build(&mut nodes, &mut prims, 0, 0);
    let size = (Vec3::from(nodes[0].max) - Vec3::from(nodes[0].min)).max_element();
    ensure!(
        size.is_finite() && size > 0.,
        "source has zero or non-finite extent"
    );
    let bias = size * 1e-6;
    let mut indices = vec![0; source.len()];
    let mut curvature = HashMap::new();
    if s.maps.contains(&Map::Curvature) {
        // Average signed normal variation over the vertex one-ring. Weld
        // coincident corners so UV cuts do not introduce a false crease.
        // Flat-shaded faces have zero within-triangle variation. Use the
        // welded normal field for this derivative only, preserving split
        // shading normals for projection, tangent and visibility results.
        let mut field = HashMap::new();
        for v in source.iter().flat_map(|t| t.corners) {
            *field.entry(key(v)).or_insert(Vec3::ZERO) += Vec3::from(v.normal);
        }
        for n in field.values_mut() {
            *n = n.normalize_or_zero();
        }
        for tri in source {
            for v in tri.corners {
                let a = curvature.entry(key(v)).or_insert((0., 0u32));
                for w in tri.corners {
                    let Some(d) = (Vec3::from(w.position) - Vec3::from(v.position)).try_normalize()
                    else {
                        continue;
                    };
                    a.0 += d.dot(field[&key(w)] - field[&key(v)]);
                    a.1 += 1;
                }
            }
        }
    }
    let high_data = prims
        .iter()
        .enumerate()
        .map(|(i, p)| {
            indices[p.face] = i as u32;
            let tri = source[p.face];
            tri.corners.map(|v| {
                let k = curvature
                    .get(&key(v))
                    .map_or(0., |(v, n)| v / (*n).max(1) as f32);
                High {
                    p: Vec3::from(v.position).extend(tri.material as f32).into(),
                    n: Vec3::from(v.normal)
                        .normalize()
                        .extend((0.5 + k * 2.).clamp(0., 1.))
                        .into(),
                    color: Vec3::from(v.color).extend(0.).into(),
                }
            })
        })
        .collect();
    let mut tangents = Tangents {
        mesh: low,
        data: vec![[[0.; 4]; 3]; low.len()],
    };
    bevy_mikktspace::generate_tangents(&mut tangents)?;
    let mut smooth = HashMap::new();
    if high.is_some() && cage.is_none() {
        for v in low.iter().flat_map(|t| t.corners) {
            *smooth.entry(key(v)).or_insert(Vec3::ZERO) += Vec3::from(v.normal);
        }
    }
    let tiles = s.resolution.div_ceil(8);
    let mut lists = vec![Vec::new(); (tiles * tiles) as usize];
    let mut refs = 0usize;
    let mut low_data = Vec::with_capacity(low.len());
    for (f, t) in low.iter().enumerate() {
        let uv = t
            .corners
            .map(|v| Vec2::new(v.uv[0], 1. - v.uv[1]) * s.resolution as f32);
        if (uv[1] - uv[0]).perp_dot(uv[2] - uv[0]) == 0. {
            continue;
        }
        let min = uv[0].min(uv[1]).min(uv[2]).max(Vec2::ZERO);
        let max = uv[0]
            .max(uv[1])
            .max(uv[2])
            .min(Vec2::splat(s.resolution as f32));
        if min.x >= max.x || min.y >= max.y {
            continue;
        }
        for y in min.y as u32 / 8..(max.y.ceil() as u32).div_ceil(8) {
            for x in min.x as u32 / 8..(max.x.ceil() as u32).div_ceil(8) {
                refs += 1;
                ensure!(refs < 16_000_000, "excessive UV overlap");
                lists[(y * tiles + x) as usize].push(low_data.len() as u32);
            }
        }
        low_data.push(std::array::from_fn(|i| {
            let v = t.corners[i];
            let p = Vec3::from(v.position);
            let n = Vec3::from(v.normal).normalize();
            let dir = smooth
                .get(&key(v))
                .and_then(|v| v.try_normalize())
                .unwrap_or(n);
            let delta = cage.map_or(dir * s.cage_extrusion, |c| {
                Vec3::from(c[f].corners[i].position) - p
            });
            Low {
                p: p.extend(uv[i].x).into(),
                n: n.extend(uv[i].y).into(),
                t: tangents.data[f][i],
                cage: delta
                    .extend(if high.is_none() {
                        indices[f] as f32
                    } else {
                        0.
                    })
                    .into(),
            }
        }));
    }
    ensure!(
        !low_data.is_empty(),
        "no nondegenerate UV triangles in [0,1]"
    );
    let mut active = vec![];
    let mut bins = vec![0; lists.len() + 1];
    for (i, list) in lists.iter().enumerate() {
        if !list.is_empty() {
            active.push(i as u32);
        }
        bins[i] = bins.len() as u32;
        bins.extend(list);
    }
    bins[lists.len()] = bins.len() as u32;
    Ok(Scene {
        low: low_data,
        high: high_data,
        nodes,
        bins,
        tiles: active,
        self_bake: high.is_none(),
        bias,
    })
}
