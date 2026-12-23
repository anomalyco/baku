//! A sticky triangle mesh is wetted on its own welded topology. One
//! state per vertex of a refined copy replaces a texel chart per triangle,
//! so contact, runoff and the contact line cross every edge of the input.
use crate::{
    DomainConfig, FluidError, FluidResult,
    collider::{ColliderPose, TriangleMeshData},
    sequence::Surface,
};
use glam::Vec3;
use std::{
    collections::{HashMap, HashSet},
    sync::OnceLock,
};

/// Longest edge of the refined copy, in receiver texel pitches.
pub(super) const EDGE_PER_PITCH: f32 = 1.5;
const MAX_TRIANGLES: usize = 6_000_000;
const ISO: f32 = 0.05;
const EMPTY: u32 = u32::MAX;
const MAX_FILM: f32 = 0.0010;
/// Low-shear thin-film wall viscosity floor (Pa·s), matching collider_sdf.wgsl.
const MIN_WALL_VISCOSITY: f32 = 0.045;
const MAX_RUNOFF_STEPS: u32 = 4096;

// Both triangles of an edge must cut it at the same point.
fn cut(a: Vec3, b: Vec3, axis: usize, limit: f32) -> Vec3 {
    let (a, b) = if a.to_array() < b.to_array() {
        (a, b)
    } else {
        (b, a)
    };
    let mut p = a.lerp(b, (limit - a[axis]) / (b[axis] - a[axis]));
    p[axis] = limit;
    p
}

// A kilometre-wide ground triangle must not be refined outside the domain.
fn clip(tri: [Vec3; 3], lo: Vec3, hi: Vec3) -> Vec<Vec3> {
    let mut poly = tri.to_vec();
    if tri.iter().all(|p| p.cmpge(lo).all() && p.cmple(hi).all()) {
        return poly;
    }
    for axis in 0..3 {
        for sign in [-1., 1.] {
            let limit = if sign > 0. { hi[axis] } else { lo[axis] };
            let Some(mut prev) = poly.last().copied() else {
                return poly;
            };
            let mut next = Vec::with_capacity(poly.len() + 1);
            for p in poly {
                let a = sign * (prev[axis] - limit);
                let b = sign * (p[axis] - limit);
                if a * b < 0. {
                    next.push(cut(prev, p, axis, limit));
                }
                if b <= 0. {
                    next.push(p);
                }
                prev = p;
            }
            poly = next;
        }
    }
    poly
}

/// A refined copy and one shading normal per vertex of it.
pub(super) struct Refined {
    pub mesh: TriangleMeshData,
    pub source_faces: Vec<u32>,
    pub normals: Vec<[f32; 3]>,
}

// Faces meeting at more than this angle keep a crease, as auto smooth does.
const CREASE_COS: f32 = 0.766; // 40°

type Corner = (u32, Vec3, u32);

/// Clip to the domain, weld coincident vertices and split every edge longer
/// than `edge`. An edge has one midpoint for both of its triangles, so the
/// result has no T-junctions. Corner normals are interpolated through every
/// split: a smooth-shaded input stays smooth however coarse its facets are.
pub(super) fn refine(m: &TriangleMeshData, d: &DomainConfig, edge: f32) -> Option<Refined> {
    let lo = Vec3::from(d.domain_min);
    let hi = Vec3::from(d.domain_max);
    let mut verts: Vec<Vec3> = Vec::new();
    let mut ids: HashMap<[i64; 3], u32> = HashMap::new();
    let mut faces: Vec<[u32; 3]> = Vec::new();
    let mut source_faces = Vec::new();
    for (face, t) in m.triangles.iter().enumerate() {
        let poly = clip(t.map(|i| Vec3::from(m.vertices[i as usize])), lo, hi);
        for i in 2..poly.len() {
            let t = [poly[0], poly[i - 1], poly[i]].map(|p| {
                let key = (p.as_dvec3() * 1e5).round().as_i64vec3().to_array();
                *ids.entry(key).or_insert_with(|| {
                    verts.push(p);
                    (verts.len() - 1) as u32
                })
            });
            let [a, b, c] = t.map(|i| verts[i as usize]);
            if (b - a).cross(c - a).length_squared() > 1e-20 {
                faces.push(t);
                source_faces.push(face as u32);
            }
        }
    }
    drop(ids);
    // Area-weighted face normals around each vertex, per smoothing group.
    let weighted = faces
        .iter()
        .map(|t| {
            let [a, b, c] = t.map(|i| verts[i as usize]);
            (b - a).cross(c - a)
        })
        .collect::<Vec<_>>();
    let mut fans = vec![Vec::new(); verts.len()];
    for (f, t) in faces.iter().enumerate() {
        for &i in t {
            fans[i as usize].push(f);
        }
    }
    let mut tris = faces
        .iter()
        .enumerate()
        .map(|(f, t)| {
            let flat = weighted[f].normalize();
            t.map(|i| {
                let sum = fans[i as usize]
                    .iter()
                    .map(|&g| weighted[g])
                    .filter(|n| n.normalize().dot(flat) > CREASE_COS)
                    .sum::<Vec3>();
                (i, sum.try_normalize().unwrap_or(flat), source_faces[f])
            })
        })
        .collect::<Vec<[Corner; 3]>>();
    drop((weighted, fans, faces));
    let limit = edge * edge;
    for _ in 0..24 {
        let mut mids: HashMap<(u32, u32), u32> = HashMap::new();
        let mut next = Vec::with_capacity(tris.len() * 2);
        for &t in &tris {
            // Midpoints of (0,1), (1,2), (2,0).
            let mut m: [Option<Corner>; 3] = [None; 3];
            for k in 0..3 {
                let (i, j) = (t[k].0, t[(k + 1) % 3].0);
                let (p, q) = (i.min(j), i.max(j));
                let (a, b) = (verts[p as usize], verts[q as usize]);
                if a.distance_squared(b) > limit {
                    let id = *mids.entry((p, q)).or_insert_with(|| {
                        verts.push((a + b) * 0.5);
                        (verts.len() - 1) as u32
                    });
                    let normal = (t[k].1 + t[(k + 1) % 3].1)
                        .try_normalize()
                        .unwrap_or(t[k].1);
                    m[k] = Some((id, normal, t[k].2));
                }
            }
            match m {
                [None, None, None] => next.push(t),
                [Some(ab), Some(bc), Some(ca)] => {
                    next.extend([[t[0], ab, ca], [ab, t[1], bc], [ca, bc, t[2]], [ab, bc, ca]])
                }
                _ => {
                    let marked = m.iter().flatten().count();
                    if marked == 1 {
                        let k = m.iter().position(Option::is_some).unwrap();
                        let [a, b, c] = [t[k], t[(k + 1) % 3], t[(k + 2) % 3]];
                        let ab = m[k].unwrap();
                        next.extend([[a, ab, c], [ab, b, c]]);
                    } else {
                        // Rotate the unsplit edge to (c, a).
                        let k = (m.iter().position(Option::is_none).unwrap() + 1) % 3;
                        let [a, b, c] = [t[k], t[(k + 1) % 3], t[(k + 2) % 3]];
                        let (ab, bc) = (m[k].unwrap(), m[(k + 1) % 3].unwrap());
                        next.push([ab, b, bc]);
                        let p = |v: Corner| verts[v.0 as usize];
                        if p(a).distance_squared(p(bc)) <= p(ab).distance_squared(p(c)) {
                            next.extend([[a, ab, bc], [a, bc, c]]);
                        } else {
                            next.extend([[a, ab, c], [ab, bc, c]]);
                        }
                    }
                }
            }
        }
        if mids.is_empty() {
            break;
        }
        tris = next;
        if tris.len() > MAX_TRIANGLES {
            break;
        }
    }
    tris.retain(|t| {
        let [a, b, c] = t.map(|v| verts[v.0 as usize]);
        (b - a).cross(c - a).length_squared() > 1e-20
    });
    if tris.is_empty() {
        return None;
    }
    // One normal per welded vertex: a film rounds a crease it runs over.
    let mut normals = vec![Vec3::ZERO; verts.len()];
    // Weighted by corner angle, so the result ignores the triangulation.
    for t in &tris {
        let p = t.map(|v| verts[v.0 as usize]);
        for k in 0..3 {
            let (u, v) = (p[(k + 1) % 3] - p[k], p[(k + 2) % 3] - p[k]);
            normals[t[k].0 as usize] += t[k].1 * u.angle_between(v);
        }
    }
    Some(Refined {
        source_faces: tris.iter().map(|t| t[0].2).collect(),
        normals: normals
            .into_iter()
            .map(|n| n.try_normalize().unwrap_or(Vec3::Z).to_array())
            .collect(),
        mesh: TriangleMeshData {
            vertices: verts.into_iter().map(|p| p.to_array()).collect(),
            triangles: tris.into_iter().map(|t| t.map(|v| v.0)).collect(),
        },
    })
}
use crate::collider::{Node, mesh_bvh};

/// Derived from the mesh alone; never stored with a cache.
#[derive(Debug, Default)]
pub(crate) struct Topology {
    normals: Vec<Vec3>,
    areas: Vec<f32>,
    start: Vec<u32>,
    nbrs: Vec<u32>,
    /// Edges of exactly one triangle: the rim of an open mesh.
    rim: HashSet<(u32, u32)>,
    bvh: OnceLock<Vec<Node>>,
}

impl Topology {
    /// `shading` are the normals a skin was refined with; a mesh without
    /// them is shaded by its own facets.
    pub(super) fn new(m: &TriangleMeshData, shading: &[[f32; 3]]) -> Self {
        let n = m.vertices.len();
        let p = |i: u32| Vec3::from(m.vertices[i as usize]);
        let mut normals = vec![Vec3::ZERO; n];
        let mut areas = vec![0.0_f32; n];
        let mut edges: HashMap<(u32, u32), u32> = HashMap::with_capacity(m.triangles.len() * 2);
        for &[a, b, c] in &m.triangles {
            let x = (p(b) - p(a)).cross(p(c) - p(a));
            for i in [a, b, c] {
                normals[i as usize] += x;
                areas[i as usize] += x.length() / 6.;
            }
            for (u, v) in [(a, b), (b, c), (c, a)] {
                *edges.entry((u.min(v), u.max(v))).or_default() += 1;
            }
        }
        for v in &mut normals {
            *v = v.try_normalize().unwrap_or(Vec3::Z);
        }
        if shading.len() == n {
            for (v, s) in normals.iter_mut().zip(shading) {
                *v = Vec3::from(*s).try_normalize().unwrap_or(*v);
            }
        }
        let mut start = vec![0_u32; n + 1];
        for &(a, b) in edges.keys() {
            start[a as usize + 1] += 1;
            start[b as usize + 1] += 1;
        }
        for i in 0..n {
            start[i + 1] += start[i];
        }
        let mut fill = start.clone();
        let mut nbrs = vec![0_u32; edges.len() * 2];
        for &(a, b) in edges.keys() {
            for (from, to) in [(a, b), (b, a)] {
                nbrs[fill[from as usize] as usize] = to;
                fill[from as usize] += 1;
            }
        }
        // Hash order must not reach the summation order of a film step.
        for i in 0..n {
            nbrs[start[i] as usize..start[i + 1] as usize].sort_unstable();
        }
        Self {
            normals,
            areas,
            start,
            nbrs,
            rim: edges
                .into_iter()
                .filter_map(|(k, count)| (count == 1).then_some(k))
                .collect(),
            bvh: OnceLock::new(),
        }
    }

    fn ring(&self, i: usize) -> &[u32] {
        &self.nbrs[self.start[i] as usize..self.start[i + 1] as usize]
    }

    pub(super) fn bvh(&self, m: &TriangleMeshData) -> &[Node] {
        self.bvh.get_or_init(|| mesh_bvh(&m.vertices, &m.triangles))
    }
}

fn hash(x: i32, y: i32, z: i32, seed: u32) -> f32 {
    let mut k = seed
        ^ (x as u32).wrapping_mul(747_796_405)
        ^ (y as u32).wrapping_mul(2_891_336_453)
        ^ (z as u32).wrapping_mul(3_639_132_858);
    k = ((k >> ((k >> 28) + 4)) ^ k).wrapping_mul(277_803_737);
    ((k ^ (k >> 22)) >> 24) as f32 / 255.
}

// Value noise fixed to the wall, as `retention` in collider_sdf.wgsl.
fn retention(p: Vec3, seed: u32) -> f32 {
    let q = p.floor();
    let f = p - q;
    let t = f * f * (Vec3::splat(3.) - 2. * f);
    let [x, y, z] = q.as_ivec3().to_array();
    let v = |i: i32, j: i32, k: i32| hash(x + i, y + j, z + k, seed);
    let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let plane = |k: i32| {
        lerp(
            lerp(v(0, 0, k), v(1, 0, k), t.x),
            lerp(v(0, 1, k), v(1, 1, k), t.x),
            t.y,
        )
    };
    lerp(plane(0), plane(1), t.z)
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0., 1.);
    t * t * (3. - 2. * t)
}

#[derive(Debug)]
struct Part {
    gravity: Vec3,
    h: Vec<f32>,
    wet: Vec<f32>,
    /// Film a full contact leaves behind: lanes that persist down a wall.
    depth: Vec<f32>,
    pull: Vec<f32>,
    reach: Vec<f32>,
    speed: Vec<f32>,
    start: Vec<u32>,
    // Downhill neighbour, volume fraction, area-adjusted thickness ratio.
    down: Vec<(u32, f32, f32)>,
    incoming: Vec<f32>,
    proposal: Vec<f32>,
    delta: Vec<f32>,
}

impl Part {
    fn new(m: &TriangleMeshData, t: &Topology, gravity: Vec3, seed: u32) -> Self {
        let n = m.vertices.len();
        let mut part = Self {
            gravity,
            h: vec![0.; n],
            wet: vec![0.; n],
            depth: Vec::with_capacity(n),
            pull: Vec::with_capacity(n),
            reach: Vec::with_capacity(n),
            speed: vec![0.; n],
            incoming: vec![0.; n],
            proposal: vec![0.; n],
            start: Vec::with_capacity(n + 1),
            down: Vec::new(),
            delta: vec![0.; n],
        };
        for i in 0..n {
            let p = Vec3::from(m.vertices[i]);
            let normal = t.normals[i];
            // Stretch the lanes along the fall line of a steep wall.
            let tall = 0.026 + (0.21 - 0.026) * (1. - normal.z.abs());
            let q = p / Vec3::new(0.026, 0.026, tall);
            let pin =
                0.68 * retention(q, seed) + 0.32 * retention(q * 2.7, seed.wrapping_add(3049));
            part.depth
                .push(0.00010 + (0.00065 - 0.00010) * smoothstep(0.22, 0.80, pin));
        }
        part.set_gravity(m, t, gravity);
        part
    }

    // Keep film and pinning in material coordinates. Only rebuild the
    // downhill stencil when rotation changes gravity in that frame.
    fn set_gravity(&mut self, m: &TriangleMeshData, t: &Topology, gravity: Vec3) {
        self.gravity = gravity;
        self.down.clear();
        self.pull.clear();
        self.reach.clear();
        self.start.clear();
        self.start.push(0);
        for (i, &vertex) in m.vertices.iter().enumerate() {
            let p = Vec3::from(vertex);
            let normal = t.normals[i];
            let slope = gravity - normal * gravity.dot(normal);
            let pull = slope.length();
            let first = self.down.len();
            let mut total = 0.;
            let mut reach = 0.;
            if pull > 1e-4 {
                let dir = slope / pull;
                let mut best: Option<(u32, f32, f32)> = None;
                for &j in t.ring(i) {
                    let e = Vec3::from(m.vertices[j as usize]) - p;
                    let len = e.length();
                    if len <= 1e-9 {
                        continue;
                    }
                    let along = (e / len).dot(dir).max(0.);
                    if along > 0.55 {
                        let w = along.powi(6);
                        self.down.push((j, w, 0.));
                        total += w;
                        reach += w * along * len;
                    } else if along > 1e-2
                        && best.is_none_or(|(_, best_along, _)| along > best_along)
                    {
                        best = Some((j, along, len));
                    }
                }
                if total == 0.
                    && let Some((j, along, len)) = best
                {
                    let w = along.powi(6).max(1e-6);
                    self.down.push((j, w, 0.));
                    total = w;
                    reach = w * along * len;
                }
            }
            for (j, share, ratio) in &mut self.down[first..] {
                *share /= total;
                *ratio = *share * t.areas[i] / t.areas[*j as usize].max(f32::MIN_POSITIVE);
            }
            self.pull.push(if total > 0. { pull } else { 0. });
            self.reach.push(if total > 0. {
                (reach / total).max(1e-9)
            } else {
                1.
            });
            self.start.push(self.down.len() as u32);
        }
    }

    /// Lubrication speed is rho |g_t| h² / (3 mu). Only the Courant
    /// number divides by the mean projected distance to downstream nodes.
    fn step(
        &mut self,
        cells: &[[f32; 4]],
        dt: f32,
        fluid: &crate::LiquidConfig,
    ) -> FluidResult<()> {
        // Thin wall films creep at low shear rate; match collider_sdf.wgsl's
        // 0.045 Pa·s wall-film viscosity floor so low-viscosity bulk liquids
        // cannot race ahead of free-falling droplets.
        let mobility = fluid.rest_density / (3. * fluid.viscosity.max(MIN_WALL_VISCOSITY));
        self.speed.fill(0.);
        for (i, cell) in cells.iter().enumerate() {
            self.h[i] = self.h[i].max(cell[0].clamp(0., 1.) * self.depth[i]);
        }
        // The fastest moving front can change after any accepted transfer.
        // Recompute its CFL interval instead of clipping the travelled
        // distance to a fixed number of edges per frame. Saturated sinks
        // cannot accept volume and must not force tiny idle steps.
        let mut remaining = f64::from(dt);
        let mut steps = 0;
        while remaining > 0. {
            let mut fastest = 0.0_f32;
            for (i, &h) in self.h.iter().enumerate() {
                let rate = mobility * self.pull[i] * h * h / self.reach[i];
                self.proposal[i] = rate;
                if rate > fastest
                    && self.down[self.start[i] as usize..self.start[i + 1] as usize]
                        .iter()
                        .any(|&(j, _, _)| self.h[j as usize] < MAX_FILM)
                {
                    fastest = rate;
                }
            }
            if fastest == 0. {
                break;
            }
            let sub = remaining.min(0.3 / f64::from(fastest));
            let next = remaining - sub;
            if !next.is_finite() || next >= remaining {
                return Err(FluidError::InvalidConfig("wetting runoff CFL cannot make time progress; check clipped edges and fluid parameters".into()));
            }
            if steps == MAX_RUNOFF_STEPS {
                return Err(FluidError::InvalidConfig(format!(
                    "wetting runoff exceeded {MAX_RUNOFF_STEPS} CFL steps; increase fps or coarsen the receiver"
                )));
            }
            steps += 1;
            remaining = next;
            self.incoming.fill(0.);
            for (i, &h) in self.h.iter().enumerate() {
                let out = h * self.proposal[i] * sub as f32;
                self.proposal[i] = out;

                if out > 0. {
                    for &(j, _, ratio) in
                        &self.down[self.start[i] as usize..self.start[i + 1] as usize]
                    {
                        self.incoming[j as usize] += out * ratio;
                    }
                }
            }
            // Each receiver publishes a common acceptance fraction. Rejected
            // volume stays at its donor; accepted volume is area weighted.
            for (take, &h) in self.incoming.iter_mut().zip(&self.h) {
                *take = if *take > 0. {
                    ((MAX_FILM - h) / *take).clamp(0., 1.)
                } else {
                    0.
                };
            }
            self.delta.fill(0.);
            for (i, &out) in self.proposal.iter().enumerate() {
                if out <= 0. {
                    continue;
                }
                let mut sent = 0.;
                for &(j, share, ratio) in
                    &self.down[self.start[i] as usize..self.start[i + 1] as usize]
                {
                    let moved = out * self.incoming[j as usize];
                    sent += moved * share;
                    self.delta[j as usize] += moved * ratio;
                }
                self.delta[i] -= sent;
                self.speed[i] += sent / self.h[i] * self.reach[i] / dt;
            }
            for (h, d) in self.h.iter_mut().zip(&self.delta) {
                *h += d;
            }
        }

        let (dry, fade) = ((-0.35 * dt).exp(), (-0.08 * dt).exp());
        for (i, cell) in cells.iter().enumerate() {
            self.h[i] *= dry;
            self.wet[i] = (self.wet[i] * fade)
                .max(cell[0].clamp(0., 1.))
                .max(smoothstep(0.00002, 0.00030, self.h[i]));
        }
        Ok(())
    }
}

/// The part of receiver wetting the GPU cannot advance: it has no mesh
/// adjacency. Contacts are still found per substep on the GPU.
#[derive(Debug, Default)]
pub(crate) struct Film {
    frame: u32,
    parts: Vec<Part>,
}

impl Film {
    /// `skins` are (first texel, mesh, topology, local gravity) in chart order.
    pub(super) fn advance(
        &mut self,
        skins: &[(usize, &TriangleMeshData, &Topology, Vec3)],
        cells: &mut [[f32; 4]],
        frame: u32,
        dt: f32,
        fluid: &crate::LiquidConfig,
    ) -> FluidResult<()> {
        let stale = self.parts.len() != skins.len()
            || frame < self.frame
            || self
                .parts
                .iter()
                .zip(skins)
                .any(|(p, s)| p.h.len() != s.1.vertices.len());
        if stale {
            self.frame = 0;
            self.parts = skins
                .iter()
                .enumerate()
                .map(|(i, (_, m, t, gravity))| {
                    Part::new(m, t, *gravity, 1_597_334_677_u32.wrapping_mul(i as u32 + 1))
                })
                .collect();
        }
        let elapsed = (frame - self.frame) as f32 * dt;
        for (part, (offset, mesh, topology, gravity)) in self.parts.iter_mut().zip(skins) {
            if part.gravity != *gravity {
                part.set_gravity(mesh, topology, *gravity);
            }
            let cells = &mut cells[*offset..*offset + part.h.len()];
            if elapsed > 0.
                && let Err(error) = part.step(cells, elapsed, fluid)
            {
                // Never expose partially advanced skins on a repeat read.
                self.parts.clear();
                return Err(error);
            }
            for (i, cell) in cells.iter_mut().enumerate() {
                let h = part.h[i];
                *cell = [h, part.speed[i], 0., part.wet[i]];
            }
        }
        self.frame = frame;
        Ok(())
    }
}

fn feather(x: f32) -> f32 {
    smoothstep(ISO, ISO + 0.07, x)
}

struct Shell<'a> {
    pose: &'a ColliderPose,
    out: &'a mut Surface,
}

impl Shell<'_> {
    // The back vertex immediately follows the front, as film_surface.rs.
    fn vertex(&mut self, p: Vec3, n: Vec3, height: f32, thickness: f32, mask: f32) -> u32 {
        let id = self.out.mesh.positions.len() as u32;
        let base = p + n * 0.00004;
        for q in [base + n * height.max(1e-6), base] {
            let world = self.pose.world(q);
            self.out.mesh.positions.push(world.to_array());
            self.out
                .mesh
                .velocities
                .push(self.pose.velocity(world).to_array());
        }
        let back = self.pose.rotation * -n;
        self.out.mesh.normals.extend([[0.; 3], back.to_array()]);
        self.out.scalars[0].1.extend([thickness; 2]);
        self.out.scalars[1].1.extend([mask; 2]);
        id
    }

    fn cap(&mut self, a: u32, b: u32, c: u32) {
        self.out.mesh.indices.extend([a, b, c, a + 1, c + 1, b + 1]);
    }

    fn wall(&mut self, a: u32, b: u32) {
        self.out.mesh.indices.extend([b, a, a + 1, b, a + 1, b + 1]);
    }
}

/// A closed shell over the wet part of the mesh. The contact line is the
/// iso-contour of a smoothed wetness, so it cuts through triangles and
/// never follows their edges.
pub(super) fn surface(
    m: &TriangleMeshData,
    t: &Topology,
    cells: &[[f32; 4]],
    pose: &ColliderPose,
    out: &mut Surface,
) {
    let n = m.vertices.len();
    if !cells[..n].iter().any(|c| c[0] > 1e-6 || c[3] > 0.02) {
        return;
    }
    // signal, visible height, mask: the three channels of `filter`.
    let mut field = cells[..n]
        .iter()
        .map(|&[height, _, _, mask]| {
            let mask = mask.clamp(0., 1.);
            let signal = if height > 1e-6 || mask > 0.02 {
                0.4 + 0.6 * mask.max(height / 0.00045).min(1.).sqrt()
            } else {
                0.
            };
            Vec3::new(signal, height.max(mask * 0.00042), mask)
        })
        .collect::<Vec<_>>();
    for _ in 0..2 {
        let old = field.clone();
        for (i, f) in field.iter_mut().enumerate() {
            let ring = t.ring(i);
            if ring.is_empty() {
                continue;
            }
            let mean = ring.iter().map(|&j| old[j as usize]).sum::<Vec3>() / ring.len() as f32;
            *f = 0.5 * (old[i] + mean);
        }
    }
    let first = out.mesh.positions.len();
    let first_index = out.mesh.indices.len();
    let p = |i: u32| Vec3::from(m.vertices[i as usize]);
    let inside = |i: u32| field[i as usize].x > ISO;
    let mut own = vec![EMPTY; n];
    let mut cuts: HashMap<(u32, u32), u32> = HashMap::new();
    let mut shell = Shell { pose, out };
    for &tri in &m.triangles {
        let flags = tri.map(inside);
        if !flags.contains(&true) {
            continue;
        }
        shell.out.mesh.active_cells += 1;
        // Polygon vertex and whether the edge leaving it lies on the mesh
        // edge `k` (true) or on the contact line (false).
        let mut polygon = [(0_u32, 0_usize, false); 4];
        let mut count = 0;
        for k in 0..3 {
            let (a, b) = (tri[k], tri[(k + 1) % 3]);
            if flags[k] {
                if own[a as usize] == EMPTY {
                    let f = field[a as usize];
                    let fade = feather(f.x);
                    let mask = cells[a as usize][3].clamp(0., 1.).max(f.z).min(1.) * fade;
                    own[a as usize] = shell.vertex(
                        p(a),
                        t.normals[a as usize],
                        f.y * fade,
                        cells[a as usize][0],
                        mask,
                    );
                }
                polygon[count] = (own[a as usize], k, true);
                count += 1;
            }
            if flags[k] != flags[(k + 1) % 3] {
                let (lo, hi) = (a.min(b), a.max(b));
                let id = *cuts.entry((lo, hi)).or_insert_with(|| {
                    let (fa, fb) = (field[lo as usize].x, field[hi as usize].x);
                    let s = ((ISO - fa) / (fb - fa)).clamp(0.01, 0.99);
                    let normal = t.normals[lo as usize]
                        .lerp(t.normals[hi as usize], s)
                        .try_normalize()
                        .unwrap_or(t.normals[lo as usize]);
                    shell.vertex(p(lo).lerp(p(hi), s), normal, 0., 0., 0.)
                });
                polygon[count] = (id, k, !flags[k]);
                count += 1;
            }
        }
        let polygon = &polygon[..count];
        for i in 2..count {
            shell.cap(polygon[0].0, polygon[i - 1].0, polygon[i].0);
        }
        for (i, &(a, k, on_edge)) in polygon.iter().enumerate() {
            let b = polygon[(i + 1) % count].0;
            let (u, v) = (tri[k], tri[(k + 1) % 3]);
            if !on_edge || t.rim.contains(&(u.min(v), u.max(v))) {
                shell.wall(a, b);
            }
        }
    }
    // The free surface is shaded as the wall is, tilted by the relief of
    // the film alone: the facets of a coarse smooth mesh must not return.
    let mesh = &mut shell.out.mesh;
    let pairs = (mesh.positions.len() - first) / 2;
    let mut relief = vec![[Vec3::ZERO; 2]; pairs];
    for tri in mesh.indices[first_index..].as_chunks::<3>().0 {
        let [a, b, c] = tri.map(|i| i as usize);
        if [a, b, c].iter().any(|i| i % 2 != first % 2) {
            continue;
        }
        for (side, sum) in [0, 1].into_iter().enumerate() {
            let [pa, pb, pc] = [a, b, c].map(|i| Vec3::from(mesh.positions[i + side]));
            let x = (pb - pa).cross(pc - pa);
            for i in [a, b, c] {
                relief[(i - first) / 2][sum] += x;
            }
        }
    }
    for (pair, [top, wall]) in relief.into_iter().enumerate() {
        let i = first + 2 * pair;
        let shade = -Vec3::from(mesh.normals[i + 1]);
        let tilt = top.normalize_or_zero() - wall.normalize_or_zero();
        mesh.normals[i] = (shade + tilt).try_normalize().unwrap_or(shade).to_array();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Quat;

    fn domain() -> DomainConfig {
        DomainConfig {
            domain_min: [-1.; 3],
            domain_max: [1.; 3],
            ..Default::default()
        }
    }

    fn wall() -> TriangleMeshData {
        // Outward +Y, 0.4 m wide and 0.6 m tall, two triangles.
        TriangleMeshData {
            vertices: vec![
                [-0.2, 0., 0.1],
                [-0.2, 0., 0.7],
                [0.2, 0., 0.7],
                [0.2, 0., 0.1],
            ],
            triangles: vec![[0, 1, 2], [0, 2, 3]],
        }
    }

    fn cube() -> TriangleMeshData {
        let v = |i: u32| {
            [
                (i & 1) as f32 * 0.5 - 0.25,
                (i >> 1 & 1) as f32 * 0.5 - 0.25,
                (i >> 2) as f32 * 0.5 - 0.25,
            ]
        };
        TriangleMeshData {
            vertices: (0..8).map(v).collect(),
            triangles: vec![
                [0, 2, 3],
                [0, 3, 1],
                [4, 5, 7],
                [4, 7, 6],
                [0, 1, 5],
                [0, 5, 4],
                [2, 6, 7],
                [2, 7, 3],
                [0, 4, 6],
                [0, 6, 2],
                [1, 3, 7],
                [1, 7, 5],
            ],
        }
    }

    fn area(m: &TriangleMeshData) -> f32 {
        m.triangles
            .iter()
            .map(|t| {
                let [a, b, c] = t.map(|i| Vec3::from(m.vertices[i as usize]));
                0.5 * (b - a).cross(c - a).length()
            })
            .sum()
    }

    #[test]
    fn refinement_is_conforming_and_keeps_area_and_orientation() {
        let cube = cube();
        let m = refine(&cube, &domain(), 0.03).unwrap().mesh;
        assert!((area(&m) - 6. * 0.25).abs() < 1e-4);
        let t = Topology::new(&m, &[]);
        assert!(t.rim.is_empty(), "a closed mesh must stay closed");
        for tri in &m.triangles {
            let [a, b, c] = tri.map(|i| Vec3::from(m.vertices[i as usize]));
            for (p, q) in [(a, b), (b, c), (c, a)] {
                assert!(p.distance(q) <= 0.03 + 1e-6);
            }
            // The cube is centred on the origin: outward means away from it.
            assert!((b - a).cross(c - a).dot(a + b + c) > 0.);
        }
        // Coarser than the mesh: unchanged.
        let same = refine(&cube, &domain(), 9.).unwrap();
        assert_eq!(same.mesh.triangles.len(), 12);
        // Three faces meet at 90° in a corner: its one normal is their mean.
        for (p, n) in same.mesh.vertices.iter().zip(&same.normals) {
            assert!(Vec3::from(*n).dot(Vec3::from(*p).normalize()) > 0.999);
        }
    }

    #[test]
    fn a_coarse_smooth_mesh_is_shaded_smooth_and_a_cube_face_stays_flat() {
        // An octahedron: every dihedral is 109.5° inside, so 70.5° between
        // normals. Creased. Bend it flatter and it must shade as a sphere.
        let ring = (0..12).map(|i| {
            let (s, c) = (std::f32::consts::TAU * i as f32 / 12.).sin_cos();
            [0.3 * c, 0.3 * s, 0.]
        });
        let mut vertices = ring.collect::<Vec<_>>();
        vertices.extend([[0., 0., 0.12], [0., 0., -0.12]]);
        let mut triangles = Vec::new();
        for i in 0..12 {
            triangles.push([i, (i + 1) % 12, 12]);
            triangles.push([(i + 1) % 12, i, 13]);
        }
        let lens = refine(
            &TriangleMeshData {
                vertices,
                triangles,
            },
            &domain(),
            0.02,
        )
        .unwrap();
        // Inside one facet of the upper cone the normal turns with azimuth.
        let facet = lens
            .mesh
            .vertices
            .iter()
            .zip(&lens.normals)
            .filter(|(p, _)| {
                p[2] > 0.02 && p[2] < 0.1 && p[0] > 0. && p[1] > 0. && p[1] < 0.4 * p[0]
            })
            .map(|(_, n)| n[1] / n[0])
            .collect::<Vec<_>>();
        let (lo, hi) = facet
            .iter()
            .fold((f32::MAX, f32::MIN), |(lo, hi), &a| (lo.min(a), hi.max(a)));
        assert!(
            facet.len() > 20 && hi - lo > 0.2,
            "{} {lo}..{hi}",
            facet.len()
        );
        let cube = refine(&cube(), &domain(), 0.03).unwrap();
        for (p, n) in cube.mesh.vertices.iter().zip(&cube.normals) {
            if p[0] == 0.25 && p[1].abs() < 0.24 && p[2].abs() < 0.24 {
                assert_eq!(*n, [1., 0., 0.]);
            }
        }
    }

    #[test]
    fn a_mesh_larger_than_the_domain_is_refined_only_inside_it() {
        let ground = TriangleMeshData {
            vertices: vec![[-900., -900., 0.], [900., -900., 0.], [0., 900., 0.]],
            triangles: vec![[0, 1, 2]],
        };
        let m = refine(&ground, &domain(), 0.05).unwrap().mesh;
        assert!((area(&m) - 4.).abs() < 1e-3);
        assert!(m.triangles.len() < 20_000);
    }

    #[test]
    fn inviscid_bulk_has_finite_wall_speed_and_runoff_fails_closed() {
        let mesh = wall();
        let topology = Topology::new(&mesh, &[]);
        let mut part = Part::new(&mesh, &topology, Vec3::NEG_Z * 9.81, 17);
        // Periodic uniform film: one equal-area downstream neighbour per
        // node. No draining boundary can empty the fixture before the guard.
        part.start = (0..=4).collect();
        part.down = (0..4).map(|i| ((i + 1) % 4, 1., 1.)).collect();
        part.h.fill(0.0005);
        part.pull.fill(9.81);
        part.reach.fill(0.0005);
        let mut fluid = crate::LiquidConfig::from_preset(crate::LiquidPreset::Water);
        fluid.viscosity = 0.;
        let cells = [[0.; 4]; 4];
        part.step(&cells, 1. / 24., &fluid).unwrap();
        let expected = fluid.rest_density * 9.81 * 0.0005f32.powi(2) / (3. * MIN_WALL_VISCOSITY);
        assert!(
            (part.speed[0] - expected).abs() < 1e-4,
            "speed={} expected={expected}",
            part.speed[0]
        );

        fluid.rest_density = 1e5;
        part.pull.fill(1e4);
        part.reach.fill(50e-6);
        let err = part.step(&cells, 1. / 24., &fluid).unwrap_err();
        assert!(err.to_string().contains("4096"), "{err}");
        // Even the first CFL interval is below the ULP of elapsed time.
        part.h.fill(0.0009);
        part.reach.fill(1e-12);
        let err = part.step(&cells, 4., &fluid).unwrap_err();
        assert!(err.to_string().contains("progress"), "{err}");
    }

    #[test]
    fn fine_runoff_travels_the_whole_frame() {
        // Translationally uniform ring stencil: every downward edge
        // advances exactly 0.5 mm even on the triangulation diagonals.
        let mut m = TriangleMeshData {
            vertices: vec![],
            triangles: vec![],
        };
        for row in 0..640u32 {
            for (x, y) in [(0., 0.), (0.001, 0.), (0.001, 0.001), (0., 0.001)] {
                m.vertices.push([x, y, -(row as f32) * 0.0005]);
            }
            if row > 0 {
                for k in 0..4 {
                    let i = 4 * (row - 1) + k;
                    let j = 4 * (row - 1) + (k + 1) % 4;
                    m.triangles.extend([[i, j, i + 4], [j, j + 4, i + 4]]);
                }
            }
        }
        let topology = Topology::new(&m, &[]);
        let mut film = Part::new(&m, &topology, Vec3::NEG_Z * 9.81, 17);
        film.h.fill(0.0005);
        let water = crate::LiquidConfig::from_preset(crate::LiquidPreset::Water);
        let cells = vec![[0.; 4]; m.vertices.len()];
        film.step(&cells, 1. / 24., &water).unwrap();
        let middle = 4 * 320;
        let expected = water.rest_density * 9.81 * 0.0005f32.powi(2) / (3. * MIN_WALL_VISCOSITY);
        eprintln!(
            "0.5 mm film: reach={} speed={} expected={expected}",
            film.reach[middle], film.speed[middle]
        );
        assert!((film.reach[middle] - 0.0005).abs() < 1e-7);
        assert!((film.speed[middle] - expected).abs() < 1e-4);
    }

    #[test]
    fn lubrication_speed_is_material_not_mesh_dependent() {
        let mut fluid = crate::LiquidConfig::from_preset(crate::LiquidPreset::Water);
        fluid.viscosity = 0.05;
        for pitch in [0.04, 0.02, 0.01] {
            let m = refine(&wall(), &domain(), pitch).unwrap().mesh;
            let t = Topology::new(&m, &[]);
            let mut part = Part::new(&m, &t, Vec3::NEG_Z * 9.81, 2);
            let cells = vec![[0.; 4]; m.vertices.len()];
            for factor in [1., 2.] {
                let mut recipe = fluid;
                recipe.viscosity *= factor;
                part.h.fill(0.0002);
                part.step(&cells, 1e-5, &recipe).unwrap();
                let expected = recipe.rest_density * 9.81 * 0.0002f32.powi(2)
                    / (3. * recipe.viscosity.max(MIN_WALL_VISCOSITY));
                for (i, v) in m.vertices.iter().enumerate() {
                    if v[2] > 0.2 {
                        assert!((part.speed[i] / expected - 1.).abs() < 1e-5);
                    }
                }
            }
            part.h.fill(MAX_FILM);
            part.step(&cells, 0.01, &fluid).unwrap();
            assert!(part.speed.iter().all(|u| *u == 0.));
            assert!(
                part.h
                    .iter()
                    .all(|h| (*h - MAX_FILM * (-0.0035f32).exp()).abs() < 1e-8)
            );
        }
    }

    #[test]
    fn film_runs_down_a_wall_across_triangle_edges_and_keeps_its_volume() {
        let m = refine(&wall(), &domain(), 0.01).unwrap().mesh;
        let t = Topology::new(&m, &[]);
        let mut part = Part::new(&m, &t, Vec3::new(0., 0., -9.81), 7);
        let volume = |p: &Part| p.h.iter().zip(&t.areas).map(|(h, a)| h * a).sum::<f32>();
        let height = |p: &Part| {
            p.h.iter()
                .zip(&t.areas)
                .zip(&m.vertices)
                .map(|((h, a), v)| h * a * v[2])
                .sum::<f32>()
                / volume(p)
        };
        // A band across the diagonal shared by the two input triangles.
        let mut cells = vec![[0.; 4]; m.vertices.len()];
        for (cell, v) in cells.iter_mut().zip(&m.vertices) {
            if (0.45..0.6).contains(&v[2]) {
                cell[0] = 1.;
            }
        }
        let recipe = domain().liquid;
        part.step(&cells, 1e-6, &recipe).unwrap();
        let (v0, z0) = (volume(&part), height(&part));
        cells.fill([0.; 4]);
        for _ in 0..72 {
            part.step(&cells, 1. / 24., &recipe).unwrap();
        }
        let kept = volume(&part) / (v0 * (-0.35_f32 * 3.).exp());
        assert!((0.97..=1.0001).contains(&kept), "volume ratio {kept}");
        assert!(height(&part) < z0 - 0.02, "{} -> {}", z0, height(&part));
        let below = part
            .wet
            .iter()
            .zip(&m.vertices)
            .filter(|(w, v)| **w > 0.5 && v[2] < 0.43)
            .count();
        assert!(
            below > 20,
            "runoff wets the wall below the contact: {below}"
        );
    }

    #[test]
    fn arterial_blood_runoff_stays_slow_viscous_creep_and_tight_to_fall_line() {
        let m = refine(&wall(), &domain(), 0.01).unwrap().mesh;
        let t = Topology::new(&m, &[]);
        let mut part = Part::new(&m, &t, Vec3::new(0., 0., -9.81), 7);
        let mut drip = vec![[0.; 4]; m.vertices.len()];
        for (cell, v) in drip.iter_mut().zip(&m.vertices) {
            if v[0].abs() <= 0.015 && (0.58..=0.64).contains(&v[2]) {
                cell[0] = 1.;
            }
        }
        let empty = vec![[0.; 4]; m.vertices.len()];
        let blood = crate::LiquidConfig::from_preset(crate::LiquidPreset::ArterialBlood);
        let mut peak_speed = 0.0_f32;
        // 1 s of continuous rim-drip contact, followed by 1 s of viscous drainage.
        for frame in 0..48 {
            let cells = if frame < 24 { &drip } else { &empty };
            part.step(cells, 1. / 24., &blood).unwrap();
            for &s in &part.speed {
                peak_speed = peak_speed.max(s);
            }
        }
        eprintln!("ArterialBlood rim drip peak_speed={peak_speed:.4} m/s");
        assert!(
            peak_speed > 0.005 && peak_speed <= 0.12,
            "ArterialBlood wall film must creep viscously (<= 0.12 m/s), got {peak_speed} m/s"
        );
        let runoff: Vec<[f32; 3]> = part
            .wet
            .iter()
            .zip(&m.vertices)
            .filter(|(w, v)| **w > 0.05 && v[2] < 0.56)
            .map(|(_, &v)| v)
            .collect();
        assert!(
            runoff.len() >= 5,
            "viscous rivulet must creep downward below the drip contact (got {} vertices)",
            runoff.len()
        );
        let min_z = runoff.iter().map(|v| v[2]).fold(f32::INFINITY, f32::min);
        let max_abs_x = runoff.iter().map(|v| v[0].abs()).fold(0.0_f32, f32::max);
        eprintln!(
            "ArterialBlood rim drip runoff: count={} min_z={min_z:.4} max_abs_x={max_abs_x:.4}",
            runoff.len()
        );
        assert!(
            max_abs_x <= 0.045,
            "rivulet fanned out laterally to |x|={max_abs_x} m (expected tight fall-line <= 0.045 m)"
        );
    }

    #[test]
    fn shell_is_closed_and_its_contact_line_leaves_the_mesh_edges() {
        let m = refine(&wall(), &domain(), 0.02).unwrap().mesh;
        let t = Topology::new(&m, &[]);
        let mut cells = vec![[0.; 4]; m.vertices.len()];
        for (cell, v) in cells.iter_mut().zip(&m.vertices) {
            let d = Vec3::from(*v).distance(Vec3::new(0.2, 0., 0.5));
            if d < 0.13 {
                *cell = [0.001, 0., 0., 1.];
            }
        }
        let pose = ColliderPose {
            pivot: Vec3::ZERO,
            translation: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            linear_velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
        };
        let mut out = Surface {
            mesh: Default::default(),
            scalars: vec![
                ("thickness", vec![]),
                ("wet_mask", vec![]),
                ("receiver", vec![]),
            ],
        };
        surface(&m, &t, &cells, &pose, &mut out);
        assert!(!out.mesh.is_empty());
        // The stain reaches the open rim of the wall and is still closed.
        assert_eq!(out.mesh.open_boundary_stats(), (0, 0));
        crate::export::validate_mesh(&out.mesh).unwrap();
        let mut on_line = 0;
        for (pair, mask) in out
            .mesh
            .positions
            .as_chunks::<2>()
            .0
            .iter()
            .zip(out.scalars[1].1.as_chunks::<2>().0)
        {
            let (top, back) = (Vec3::from(pair[0]), Vec3::from(pair[1]));
            assert!((back.y - 0.00004).abs() < 1e-6 && top.y >= back.y);
            if mask[0] == 0. {
                on_line += 1;
                // A point of the contact line is not a vertex of the mesh.
                assert!(
                    m.vertices
                        .iter()
                        .all(|v| Vec3::from(*v).distance(back) > 1e-4)
                );
            }
        }
        assert!(on_line > 12);
        for (p, n) in out.mesh.positions.iter().zip(&out.mesh.normals).step_by(2) {
            assert!(Vec3::from(*n).dot(Vec3::Y) > 0.5, "{p:?} {n:?}");
        }
    }
}
