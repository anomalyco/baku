//! Stackless depth-first BVHs. Triangle indices survive reordering for attribute transfer.
use crate::{Mesh, Op, Settings};
use anyhow::{Result, ensure};
use bytemuck::{Pod, Zeroable};
use glam::{IVec3, Vec3};
use std::collections::HashSet;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct Node {
    lo: [f32; 3],
    index: u32,
    hi: [f32; 3],
    count: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Triangle {
    a: [f32; 3],
    face: u32,
    b: [f32; 3],
    source: u32,
    c: [f32; 3],
    pad: u32,
}
impl Triangle {
    fn points(self) -> [Vec3; 3] {
        [self.a, self.b, self.c].map(Vec3::from)
    }
}

pub(crate) struct Scene<'a> {
    pub origin: Vec3,
    pub pitch: f32,
    pub nodes: Vec<Node>,
    triangles: Vec<Triangle>,
    pub bricks: Vec<[i32; 4]>,
    pub split: u32,
    pub caps: [u32; 3],
    pub inputs: [&'a Mesh; 2],
}

fn build(nodes: &mut Vec<Node>, tris: &mut [Triangle], start: u32) {
    let mut lo = Vec3::INFINITY;
    let mut hi = Vec3::NEG_INFINITY;
    for tri in tris.iter() {
        for p in tri.points() {
            lo = lo.min(p);
            hi = hi.max(p);
        }
    }
    let idx = nodes.len();
    nodes.push(Node {
        lo: lo.to_array(),
        index: start,
        hi: hi.to_array(),
        count: tris.len() as u32,
    });
    if tris.len() > 6 {
        let k = (hi - lo).max_position();
        let mid = tris.len() / 2;
        tris.select_nth_unstable_by(mid, |x, y| {
            let center = |t: &Triangle| t.a[k] + t.b[k] + t.c[k];
            center(x).total_cmp(&center(y))
        });
        let (left, right) = tris.split_at_mut(mid);
        build(nodes, left, start);
        build(nodes, right, start + mid as u32);
        nodes[idx].index = nodes.len() as u32;
        nodes[idx].count = 0;
    }
}

// Triangle-box SAT: coordinate axes have already been tested by the AABB loop.
// A hard CSG zero lies on either input; a smooth zero is at most radius/4 away.
fn touches(p: [Vec3; 3], key: IVec3, margin: f32) -> bool {
    let center = (key * 8 + IVec3::splat(4)).as_vec3();
    let [a, b, c] = p.map(|v| v - center);
    let separates = |axis: Vec3| {
        let r = (4. + margin) * axis.abs().element_sum();
        let s = Vec3::new(a.dot(axis), b.dot(axis), c.dot(axis));
        s.min_element() > r || s.max_element() < -r
    };
    !separates((b - a).cross(c - a))
        && ![b - a, c - b, a - c]
            .into_iter()
            .any(|e| Vec3::AXES.into_iter().any(|v| separates(e.cross(v))))
}

// Splitting oversized triangles avoids a cubic bounding-box walk for long oblique faces.
fn cover(p: [Vec3; 3], margin: f32, keys: &mut HashSet<IVec3>, cap: usize) -> Result<()> {
    let [a, b, c] = p;
    let lo = ((a.min(b).min(c) - margin) / 8.).floor().as_ivec3();
    let hi = ((a.max(b).max(c) + margin) / 8.).floor().as_ivec3();
    if (hi - lo).max_element() > 4 && (a.max(b).max(c) - a.min(b).min(c)).max_element() > 16. {
        let mut v = p;
        let lengths = Vec3::new(
            a.distance_squared(b),
            b.distance_squared(c),
            c.distance_squared(a),
        );
        v.rotate_left(lengths.max_position());
        let mid = (v[0] + v[1]) * 0.5;
        cover([v[0], mid, v[2]], margin, keys, cap)?;
        return cover([mid, v[1], v[2]], margin, keys, cap);
    }
    ensure!(
        (hi - lo + IVec3::ONE).as_dvec3().element_product() <= cap as f64,
        "brick budget exceeded"
    );
    for z in lo.z..=hi.z {
        for y in lo.y..=hi.y {
            for x in lo.x..=hi.x {
                let key = IVec3::new(x, y, z);
                if !keys.contains(&key) && touches(p, key, margin) {
                    keys.insert(key);
                }
                ensure!(keys.len() <= cap, "brick budget exceeded");
            }
        }
    }
    Ok(())
}

// The algebraic boundary is usually empty. For a small crack, complete it
// with a triangle fan for integer ray winding, then subtract the fan's exact
// solid angle. The fan is never used for distances or attribute transfer.
fn boundary(mesh: &Mesh) -> Result<Vec<(u32, u32)>> {
    let mut edges = Vec::with_capacity(mesh.triangles.len() * 3);
    for &[a, b, c] in &mesh.triangles {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            edges.push((u64::from(u.min(v)) << 32) | (u64::from(u.max(v)) << 1) | u64::from(u < v));
        }
    }
    edges.sort_unstable();
    let mut result = Vec::new();
    let mut i = 0;
    while i < edges.len() {
        let e = edges[i];
        if i + 1 < edges.len() && edges[i + 1] == (e ^ 1) {
            i += 2;
            continue;
        }
        let (a, b) = ((e >> 32) as u32, (e as u32) >> 1);
        result.push(if e & 1 == 1 { (b, a) } else { (a, b) });
        ensure!(
            result.len() <= 256,
            "too many unmatched edges; close or weld the mesh first"
        );
        i += 1;
    }
    Ok(result)
}
impl<'a> Scene<'a> {
    pub fn new(a: &'a Mesh, b: Option<(&'a Mesh, Op)>, s: Settings, offset: Vec3) -> Result<Self> {
        ensure!(
            s.voxel_size.is_finite() && s.voxel_size > 0.,
            "invalid voxel size"
        );
        ensure!(
            s.smooth_radius.is_finite() && s.smooth_radius >= 0.,
            "invalid radius"
        );
        let radius = if matches!(b, Some((_, Op::SmoothUnion | Op::SmoothDifference))) {
            s.smooth_radius / s.voxel_size
        } else {
            0.
        };
        ensure!(
            radius.is_finite() && radius <= 65536.,
            "smooth radius exceeds grid range"
        );
        let inputs = [a, b.map_or(a, |p| p.0)];
        let meshes = &inputs[..1 + usize::from(b.is_some())];
        let n = meshes.iter().map(|m| m.triangles.len() as u64).sum::<u64>();
        ensure!(
            n < 1 << 29 && n * 112 + 16384 <= s.budget_bytes,
            "mesh exceeds memory budget"
        );
        let mut origin = Vec3::INFINITY;
        for mesh in meshes {
            mesh.validate()?;
            for &p in &mesh.positions {
                origin = origin.min(Vec3::from(p));
            }
        }
        origin -= offset * s.voxel_size;
        let mut scene = Self {
            origin,
            pitch: s.voxel_size,
            nodes: Vec::new(),
            triangles: Vec::with_capacity(n as usize),
            bricks: Vec::new(),
            split: 0,
            caps: [n as u32; 3],
            inputs,
        };
        let mut keys = HashSet::new();
        let cap = ((s.budget_bytes - n * 112) / 16400).min(65535) as usize;
        let mut fan = Vec::new();
        for (j, mesh) in meshes.iter().enumerate() {
            let boundary = boundary(mesh)?;
            let point = |i: u32| (Vec3::from(mesh.positions[i as usize]) - origin) / s.voxel_size;
            if !boundary.is_empty() {
                let anchor =
                    boundary.iter().map(|&(u, _)| point(u)).sum::<Vec3>() / boundary.len() as f32;
                let mut gap = Vec3::ZERO;
                for (u, v) in boundary {
                    let (a, b) = (point(u), point(v));
                    gap += (a - anchor).cross(b - anchor);
                    fan.push(Triangle {
                        a: a.to_array(),
                        b: b.to_array(),
                        c: anchor.to_array(),
                        face: 0,
                        source: j as u32,
                        pad: 0,
                    });
                }
                ensure!(
                    gap.length() <= 2.0,
                    "open surface exceeds a voxel of missing area"
                );
            }
            scene.caps[j + 1] = (n as usize + fan.len()) as u32;
            let base = scene.triangles.len();
            for (face, &tri) in mesh.triangles.iter().enumerate() {
                let p =
                    tri.map(|i| (Vec3::from(mesh.positions[i as usize]) - origin) / s.voxel_size);
                ensure!(
                    p.iter()
                        .all(|v| v.is_finite() && v.abs().max_element() < 1_000_000.),
                    "grid out of range"
                );
                let [a, b, c] = p;
                ensure!(
                    (b - a).cross(c - a).length_squared() >= f32::MIN_POSITIVE,
                    "triangle below grid precision"
                );
                cover(p, 0.01 + radius * 0.25, &mut keys, cap)?;
                scene.triangles.push(Triangle {
                    a: a.to_array(),
                    b: b.to_array(),
                    c: c.to_array(),
                    face: face as u32,
                    source: j as u32,
                    pad: 0,
                });
            }
            build(&mut scene.nodes, &mut scene.triangles[base..], base as u32);
            if j == 0 {
                scene.split = scene.nodes.len() as u32;
            }
        }
        ensure!(
            fan.len() as u64 * keys.len() as u64 <= 262144,
            "open boundary winding exceeds compute budget"
        );
        scene.triangles.extend(fan);
        scene.bricks = keys
            .into_iter()
            .map(|v| (v * 8).extend(0).to_array())
            .collect();
        scene.bricks.sort_unstable();
        Ok(scene)
    }

    pub fn triangle_data(&self) -> &[u8] {
        bytemuck::cast_slice(&self.triangles)
    }

    pub fn transfer(&self, out: &mut Mesh) {
        use rayon::prelude::*;
        let materials = self.inputs.iter().any(|m| !m.materials.is_empty());
        let uv = self.inputs.iter().any(|m| !m.uvs.is_empty());
        let owners = std::mem::take(&mut out.materials);
        if !materials && !uv {
            return;
        }
        // Project a shared vertex once. Clamping every corner to its output
        // face's source triangle creates artificial seams after coarsening:
        // even an ordinary UV sphere then has no legal QEM collapses.
        let samples = if uv {
            out.positions
                .par_iter()
                .map(|&v| {
                    let q = (Vec3::from(v) - self.origin) / self.pitch;
                    let t = self.nearest(q);
                    let source = self.inputs[t.source as usize];
                    let tex = source.uvs.get(t.face as usize).map(|corners| {
                        let [a, b, c] = corners.map(glam::Vec2::from);
                        let w = bary(q, t.points());
                        a * w.x + b * w.y + c * w.z
                    });
                    (t.source, tex)
                })
                .collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        let attrs = out
            .triangles
            .par_iter()
            .enumerate()
            .map(|(index, tri)| {
                let p =
                    tri.map(|i| (Vec3::from(out.positions[i as usize]) - self.origin) / self.pitch);
                let center = (p[0] + p[1] + p[2]) / 3.;
                let t = match owners.get(index) {
                    Some(&id) => self.query(center, Some(id)),
                    None => self.nearest(center),
                };
                let m = self.inputs[t.source as usize];
                let f = t.face as usize;
                let mat = m.materials.get(f).copied().unwrap_or_default();
                let coords = m.uvs.get(f).map_or([[0.; 2]; 3], |corners| {
                    let [u, v, w] = corners.map(glam::Vec2::from);
                    let [a, b, c] = t.points();
                    let ab = b - a;
                    let ac = c - a;
                    let n = ab.cross(ac);
                    // The local linear UV map estimates the expected footprint.
                    // On a chart discontinuity or operand switch use this
                    // face's side of the seam instead of wrapping across it.
                    let project = |d: Vec3| {
                        ((v - u) * d.cross(ac).dot(n) + (w - u) * ab.cross(d).dot(n))
                            / n.length_squared()
                    };
                    let mid = u + project(center - a);
                    std::array::from_fn(|i| {
                        let q = p[i];
                        let (source, tex) = samples[tri[i] as usize];
                        if source == t.source
                            && let Some(tex) = tex
                            && tex.distance_squared(mid)
                                <= 4. * project(q - center).length_squared() + 1e-10
                        {
                            return tex.to_array();
                        }
                        (mid + project(q - center)).to_array()
                    })
                });
                (mat, coords)
            })
            .collect::<Vec<_>>();
        if materials {
            out.materials = attrs.iter().map(|v| v.0).collect();
        }
        if uv {
            out.uvs = attrs.into_iter().map(|v| v.1).collect();
        }
    }

    pub fn distance(&self, p: Vec3) -> f32 {
        let [a, b, c] = self.nearest(p).points();
        let w = bary(p, [a, b, c]);
        p.distance(a * w.x + b * w.y + c * w.z)
    }

    fn nearest(&self, p: Vec3) -> Triangle {
        self.query(p, None)
    }
    fn query(&self, p: Vec3, owner: Option<u32>) -> Triangle {
        // A near-surface bound prunes the far side of the BVH even when
        // it is stored first. Retry unbounded for broad smooth fillets.
        self.within(p, 1., owner)
            .or_else(|| self.within(p, f32::INFINITY, owner))
            .expect("nonempty validated BVH")
    }
    fn within(&self, p: Vec3, mut best: f32, owner: Option<u32>) -> Option<Triangle> {
        let mut i = if owner == Some(1) {
            self.split as usize
        } else {
            0
        };
        let end = if owner == Some(0) {
            self.split as usize
        } else {
            self.nodes.len()
        };
        let mut result = None;
        while i < end {
            let node = self.nodes[i];
            i += 1;
            if p.distance_squared(p.clamp(node.lo.into(), node.hi.into())) > best {
                if node.count == 0 {
                    i = node.index as usize;
                }
                continue;
            }
            for j in node.index..node.index + node.count {
                let t = self.triangles[j as usize];
                let [a, b, c] = t.points();
                let w = bary(p, [a, b, c]);
                let d = p.distance_squared(a * w.x + b * w.y + c * w.z);
                if d < best {
                    best = d;
                    result = Some(t);
                }
            }
        }
        result
    }
}

// Closest point in barycentric coordinates (including edge and vertex regions).
fn bary(p: Vec3, [a, b, c]: [Vec3; 3]) -> Vec3 {
    let ab = b - a;
    let ac = c - a;
    let n = ab.cross(ac);
    let v = (p - a).cross(ac).dot(n);
    let w = ab.cross(p - a).dot(n);
    let det = n.length_squared();
    if v >= 0. && w >= 0. && v + w <= det {
        return Vec3::new(det - v - w, v, w) / det;
    }
    let mut d = f32::INFINITY;
    let mut result = Vec3::X;
    for (x, y, i, j) in [
        (a, b, Vec3::X, Vec3::Y),
        (b, c, Vec3::Y, Vec3::Z),
        (c, a, Vec3::Z, Vec3::X),
    ] {
        let t = ((p - x).dot(y - x) / (y - x).length_squared()).clamp(0., 1.);
        let dd = p.distance_squared(x.lerp(y, t));
        if dd < d {
            d = dd;
            result = i.lerp(j, t);
        }
    }
    result
}
/// Symmetric, unsquared vertex-to-opposite-triangle Chamfer in units of `pitch`.
/// Vertices are sampled uniformly by index, not weighted by incident area.
pub fn sampled_chamfer(a: &Mesh, b: &Mesh, pitch: f32) -> Result<f64> {
    use rayon::prelude::*;
    let directed = |from: &Mesh, to: &Mesh| -> Result<f64> {
        let scene = Scene::new(
            to,
            None,
            Settings {
                voxel_size: pitch,
                ..Default::default()
            },
            Vec3::ZERO,
        )?;
        let sum = from
            .positions
            .par_iter()
            .map(|&v| {
                let p = (Vec3::from(v) - scene.origin) / pitch;
                f64::from(scene.distance(p))
            })
            .sum::<f64>();
        Ok(sum / from.positions.len() as f64)
    };
    let a = a.repair_degenerates()?;
    let b = b.repair_degenerates()?;
    Ok((directed(&a, &b)? + directed(&b, &a)?) * 0.5)
}
