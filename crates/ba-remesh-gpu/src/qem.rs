use crate::{Decimate, Mesh};
use anyhow::{Result, bail, ensure};
use rayon::prelude::*;

const NONE: u32 = u32::MAX;
const SHARP_COS: f64 = 0.866_025_403_784_438_6; // cos(30 degrees)
const UV_EPS_SQ: f64 = 1e-12;

#[derive(Clone, Copy, Default)]
struct Quadric {
    a00: f64,
    a01: f64,
    a02: f64,
    a11: f64,
    a12: f64,
    a22: f64,
    b0: f64,
    b1: f64,
    b2: f64,
    c: f64,
}

impl Quadric {
    #[inline]
    fn add_plane(&mut self, n: [f64; 3], d: f64, w: f64) {
        let [x, y, z] = n;
        let wx = w * x;
        let wy = w * y;
        let wz = w * z;
        self.a00 += wx * x;
        self.a01 += wx * y;
        self.a02 += wx * z;
        self.a11 += wy * y;
        self.a12 += wy * z;
        self.a22 += wz * z;
        self.b0 += w * d * x;
        self.b1 += w * d * y;
        self.b2 += w * d * z;
        self.c += w * d * d;
    }

    #[inline]
    fn add(&mut self, o: &Self) {
        self.a00 += o.a00;
        self.a01 += o.a01;
        self.a02 += o.a02;
        self.a11 += o.a11;
        self.a12 += o.a12;
        self.a22 += o.a22;
        self.b0 += o.b0;
        self.b1 += o.b1;
        self.b2 += o.b2;
        self.c += o.c;
    }

    #[inline]
    fn eval(&self, p: [f64; 3]) -> f64 {
        let [x, y, z] = p;
        let quad = self.a00 * x * x
            + self.a11 * y * y
            + self.a22 * z * z
            + 2.0 * (self.a01 * x * y + self.a02 * x * z + self.a12 * y * z);
        let lin = 2.0 * (self.b0 * x + self.b1 * y + self.b2 * z);
        let e = quad + lin + self.c;
        if e > 0.0 { e } else { 0.0 }
    }

    fn optimal(&self) -> Option<[f64; 3]> {
        let tr = self.a00 + self.a11 + self.a22;
        if !tr.is_finite() || tr <= 0.0 {
            return None;
        }
        let a = self.a00;
        let b = self.a01;
        let c = self.a02;
        let d = self.a11;
        let e = self.a12;
        let f = self.a22;
        let det = a * (d * f - e * e) - b * (b * f - e * c) + c * (b * e - d * c);
        if !det.is_finite() || det <= 1e-12 * tr * tr * tr {
            return None;
        }
        let r0 = -self.b0;
        let r1 = -self.b1;
        let r2 = -self.b2;
        let det0 = r0 * (d * f - e * e) - b * (r1 * f - e * r2) + c * (r1 * e - d * r2);
        let det1 = a * (r1 * f - e * r2) - r0 * (b * f - e * c) + c * (b * r2 - r1 * c);
        let det2 = a * (d * r2 - r1 * e) - b * (b * r2 - r1 * c) + r0 * (b * e - d * c);
        let x = det0 / det;
        let y = det1 / det;
        let z = det2 / det;
        if x.is_finite() && y.is_finite() && z.is_finite() {
            Some([x, y, z])
        } else {
            None
        }
    }
}

#[derive(Clone, Copy, Default)]
struct FaceGeom {
    normal: [f64; 3],
    area: f64,
    d: f64,
}

#[derive(Clone, Copy, Default)]
struct Face {
    verts: [u32; 3],
    material: u32,
    uvs: [[f32; 2]; 3],
    alive: bool,
}

struct EdgeInfo {
    u: u32,
    v: u32,
    faces: [u32; 2],
    opp: [u32; 2],
    count: u16,
}

impl EdgeInfo {
    fn add_face(&mut self, face: u32, opp: u32) {
        match self.count {
            0 => {
                self.faces[0] = face;
                self.opp[0] = opp;
                self.count = 1;
            }
            1 => {
                self.faces[1] = face;
                self.opp[1] = opp;
                self.count = 2;
            }
            _ => self.count = 3,
        }
    }
}

struct EdgeTable {
    keys: Vec<u64>,
    vals: Vec<u32>,
    mask: usize,
}

impl EdgeTable {
    fn new(half_edges: usize) -> Self {
        let need = (half_edges.saturating_mul(3) / 2 + 1).max(16);
        let cap = need.next_power_of_two();
        Self {
            keys: vec![0; cap],
            vals: vec![0; cap],
            mask: cap - 1,
        }
    }

    #[inline]
    fn hash(key: u64) -> usize {
        let mut z = key.wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (z ^ (z >> 31)) as usize
    }

    fn insert_face(
        &mut self,
        key: u64,
        edges: &mut Vec<EdgeInfo>,
        u: u32,
        v: u32,
        face: u32,
        opp: u32,
    ) {
        let mut idx = Self::hash(key) & self.mask;
        loop {
            let slot = self.vals[idx];
            if slot == 0 {
                let ei = edges.len() as u32;
                edges.push(EdgeInfo {
                    u,
                    v,
                    faces: [NONE; 2],
                    opp: [NONE; 2],
                    count: 0,
                });
                edges[ei as usize].add_face(face, opp);
                self.keys[idx] = key;
                self.vals[idx] = ei + 1;
                return;
            }
            if self.keys[idx] == key {
                edges[(slot - 1) as usize].add_face(face, opp);
                return;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    fn find(&self, key: u64) -> Option<usize> {
        let mut idx = Self::hash(key) & self.mask;
        loop {
            let slot = self.vals[idx];
            if slot == 0 {
                return None;
            }
            if self.keys[idx] == key {
                return Some((slot - 1) as usize);
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

#[inline]
fn edge_key(u: u32, v: u32) -> u64 {
    let (a, b) = if u < v { (u, v) } else { (v, u) };
    ((a as u64) << 32) | b as u64
}

struct Topology {
    offsets: Vec<usize>,
    vfaces: Vec<u32>,
    edges: Vec<EdgeInfo>,
    table: EdgeTable,
}

impl Topology {
    fn build(faces: &[Face], nverts: usize) -> Self {
        let mut deg = vec![0usize; nverts];
        let mut alive_faces = 0usize;
        for face in faces {
            if face.alive {
                alive_faces += 1;
                for &v in &face.verts {
                    deg[v as usize] += 1;
                }
            }
        }
        let mut offsets = vec![0usize; nverts + 1];
        for i in 0..nverts {
            offsets[i + 1] = offsets[i] + deg[i];
        }
        let mut cursor = offsets[..nverts].to_vec();
        let mut vfaces = vec![0u32; offsets[nverts]];
        let mut table = EdgeTable::new(alive_faces.saturating_mul(3));
        let mut edges = Vec::with_capacity(alive_faces.saturating_mul(3) / 2 + 1);
        for (face_index, face) in faces.iter().enumerate() {
            if !face.alive {
                continue;
            }
            let fi = face_index as u32;
            let tri = face.verts;
            for &v in &tri {
                let p = &mut cursor[v as usize];
                vfaces[*p] = fi;
                *p += 1;
            }
            let pairs = [
                (tri[0], tri[1], tri[2]),
                (tri[1], tri[2], tri[0]),
                (tri[2], tri[0], tri[1]),
            ];
            for (a, b, opp) in pairs {
                let (u, v) = if a < b { (a, b) } else { (b, a) };
                table.insert_face(edge_key(u, v), &mut edges, u, v, fi, opp);
            }
        }
        Self {
            offsets,
            vfaces,
            edges,
            table,
        }
    }

    #[inline]
    fn vertex_faces(&self, v: u32) -> &[u32] {
        let i = v as usize;
        &self.vfaces[self.offsets[i]..self.offsets[i + 1]]
    }

    #[inline]
    fn has_edge(&self, a: u32, b: u32) -> bool {
        self.table.find(edge_key(a, b)).is_some()
    }
}

#[inline]
fn v3(p: [f32; 3]) -> [f64; 3] {
    [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])]
}

#[inline]
fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn face_geometries(faces: &[Face], pos: &[[f32; 3]]) -> Vec<FaceGeom> {
    faces
        .par_iter()
        .map(|face| {
            if !face.alive {
                return FaceGeom::default();
            }
            let a = v3(pos[face.verts[0] as usize]);
            let b = v3(pos[face.verts[1] as usize]);
            let c = v3(pos[face.verts[2] as usize]);
            let n = cross(sub(b, a), sub(c, a));
            let len2 = dot(n, n);
            if !len2.is_finite() || len2 <= 0.0 {
                return FaceGeom::default();
            }
            let len = len2.sqrt();
            let normal = [n[0] / len, n[1] / len, n[2] / len];
            let d = -dot(normal, a);
            FaceGeom {
                normal,
                area: 0.5 * len,
                d,
            }
        })
        .collect()
}

fn build_quadrics(
    pos: &[[f32; 3]],
    geom: &[FaceGeom],
    topo: &Topology,
    add_boundary: bool,
) -> Vec<Quadric> {
    let nverts = pos.len();
    let mut quads: Vec<Quadric> = (0..nverts)
        .into_par_iter()
        .map(|v| {
            let mut q = Quadric::default();
            for &fi in topo.vertex_faces(v as u32) {
                let f = fi as usize;
                let g = geom[f];
                if g.area > 0.0 {
                    q.add_plane(g.normal, g.d, g.area);
                }
            }
            q
        })
        .collect();
    if add_boundary {
        for e in &topo.edges {
            if e.count == 1 {
                let f = e.faces[0] as usize;
                if f == NONE as usize {
                    continue;
                }
                let n = geom[f].normal;
                let pu = v3(pos[e.u as usize]);
                let pv = v3(pos[e.v as usize]);
                let edge = sub(pv, pu);
                let len2 = dot(edge, edge);
                if len2 <= 0.0 {
                    continue;
                }
                let m = cross(edge, n);
                let mlen2 = dot(m, m);
                if mlen2 <= 0.0 {
                    continue;
                }
                let inv = 1.0 / mlen2.sqrt();
                let mn = [m[0] * inv, m[1] * inv, m[2] * inv];
                let d = -dot(mn, pu);
                let w = 0.5 * len2;
                quads[e.u as usize].add_plane(mn, d, w);
                quads[e.v as usize].add_plane(mn, d, w);
            }
        }
    }
    quads
}

fn corner_of(face: &Face, v: u32) -> Option<usize> {
    if face.verts[0] == v {
        Some(0)
    } else if face.verts[1] == v {
        Some(1)
    } else if face.verts[2] == v {
        Some(2)
    } else {
        None
    }
}

fn uv_at(face: &Face, v: u32) -> Option<[f64; 2]> {
    let c = corner_of(face, v)?;
    let uv = face.uvs[c];
    Some([f64::from(uv[0]), f64::from(uv[1])])
}

fn uv_differs(a: [f64; 2], b: [f64; 2]) -> bool {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    dx * dx + dy * dy > UV_EPS_SQ
}

fn compute_locked(
    faces: &[Face],
    geom: &[FaceGeom],
    topo: &Topology,
    nverts: usize,
    settings: &Decimate,
    has_uvs: bool,
) -> Vec<bool> {
    let mut locked = vec![false; nverts];
    for e in &topo.edges {
        let mut protect = false;
        match e.count {
            0 => {}
            1 => {
                if settings.preserve_boundaries {
                    protect = true;
                }
            }
            2 => {
                let f0 = e.faces[0] as usize;
                let f1 = e.faces[1] as usize;
                if faces[f0].material != faces[f1].material {
                    protect = true;
                }
                if settings.preserve_uv_seams && has_uvs {
                    let u0 = uv_at(&faces[f0], e.u);
                    let u1 = uv_at(&faces[f1], e.u);
                    let v0 = uv_at(&faces[f0], e.v);
                    let v1 = uv_at(&faces[f1], e.v);
                    if matches!((u0, u1), (Some(a), Some(b)) if uv_differs(a, b))
                        || matches!((v0, v1), (Some(a), Some(b)) if uv_differs(a, b))
                    {
                        protect = true;
                    }
                }
                if settings.preserve_sharp {
                    let d = dot(geom[f0].normal, geom[f1].normal);
                    if d < SHARP_COS {
                        protect = true;
                    }
                }
            }
            _ => protect = true,
        }
        if protect {
            locked[e.u as usize] = true;
            locked[e.v as usize] = true;
        }
    }
    locked
}

fn link_condition(topo: &Topology, faces: &[Face], edge: &EdgeInfo) -> bool {
    if edge.count != 1 && edge.count != 2 {
        return false;
    }
    let u = edge.u;
    let v = edge.v;
    let e0 = edge.opp[0];
    let e1 = if edge.count == 2 { edge.opp[1] } else { NONE };
    if e0 == NONE || e0 == u || e0 == v {
        return false;
    }
    if edge.count == 2 && (e1 == NONE || e1 == e0 || e1 == u || e1 == v) {
        return false;
    }
    // Sharing a link *edge* is also illegal: on a tetrahedron the two
    // surviving faces would coincide even though the neighbor test passes.
    if edge.count == 2
        && [u, v].iter().all(|&x| {
            topo.vertex_faces(x).iter().any(|&f| {
                let t = faces[f as usize].verts;
                t.contains(&e0) && t.contains(&e1)
            })
        })
    {
        return false;
    }
    let fu = topo.vertex_faces(u);
    let fv = topo.vertex_faces(v);
    let (s, other) = if fu.len() <= fv.len() { (u, v) } else { (v, u) };
    for &fi in topo.vertex_faces(s) {
        let tri = faces[fi as usize].verts;
        for &w in &tri {
            if w == s || w == other {
                continue;
            }
            if w != e0 && w != e1 && topo.has_edge(other, w) {
                return false;
            }
        }
    }
    true
}

struct EvalCtx<'a> {
    pos: &'a [[f32; 3]],
    faces: &'a [Face],
    geom: &'a [FaceGeom],
    quads: &'a [Quadric],
    topo: &'a Topology,
    locked: &'a [bool],
}

#[derive(Clone, Copy)]
struct Candidate {
    cost: f64,
    u: u32,
    v: u32,
    pos: [f32; 3],
    reduction: u8,
}

fn face_flips(ctx: &EvalCtx<'_>, fi: u32, u: u32, v: u32, x: [f64; 3]) -> bool {
    let face = &ctx.faces[fi as usize];
    let tri = face.verts;
    let has_u = tri[0] == u || tri[1] == u || tri[2] == u;
    let has_v = tri[0] == v || tri[1] == v || tri[2] == v;
    if has_u && has_v {
        return false;
    }
    let mut p = [[0.0; 3]; 3];
    for (k, &vi) in tri.iter().enumerate() {
        p[k] = if vi == u || vi == v {
            x
        } else {
            v3(ctx.pos[vi as usize])
        };
    }
    let n = cross(sub(p[1], p[0]), sub(p[2], p[0]));
    let len2 = dot(n, n);
    if !len2.is_finite() || len2 <= 0.0 {
        return true;
    }
    dot(n, ctx.geom[fi as usize].normal) <= 0.0
}

fn no_flip(ctx: &EvalCtx<'_>, u: u32, v: u32, x: [f64; 3]) -> bool {
    for &fi in ctx.topo.vertex_faces(u) {
        if face_flips(ctx, fi, u, v, x) {
            return false;
        }
    }
    for &fi in ctx.topo.vertex_faces(v) {
        if face_flips(ctx, fi, u, v, x) {
            return false;
        }
    }
    true
}

fn eval_edge(ctx: &EvalCtx<'_>, edge: &EdgeInfo) -> Option<Candidate> {
    if edge.count != 1 && edge.count != 2 {
        return None;
    }
    let u = edge.u;
    let v = edge.v;
    if ctx.locked[u as usize] || ctx.locked[v as usize] {
        return None;
    }
    if !link_condition(ctx.topo, ctx.faces, edge) {
        return None;
    }
    let mut q = ctx.quads[u as usize];
    q.add(&ctx.quads[v as usize]);
    let pu = v3(ctx.pos[u as usize]);
    let pv = v3(ctx.pos[v as usize]);
    let mut raw = [[0.0; 3]; 4];
    let mut raw_n = 0usize;
    if let Some(x) = q.optimal() {
        raw[raw_n] = x;
        raw_n += 1;
    }
    raw[raw_n] = [
        (pu[0] + pv[0]) * 0.5,
        (pu[1] + pv[1]) * 0.5,
        (pu[2] + pv[2]) * 0.5,
    ];
    raw_n += 1;
    raw[raw_n] = pu;
    raw_n += 1;
    raw[raw_n] = pv;
    raw_n += 1;

    let mut xs = [[0.0f32; 3]; 4];
    let mut errs = [0.0f64; 4];
    let mut order = [0u8; 4];
    let mut n = 0usize;
    for (ri, r) in raw[..raw_n].iter().enumerate() {
        let x32 = [r[0] as f32, r[1] as f32, r[2] as f32];
        if !x32.iter().all(|c| c.is_finite()) {
            continue;
        }
        if xs[..n].contains(&x32) {
            continue;
        }
        let xf = v3(x32);
        let err = q.eval(xf);
        if !err.is_finite() {
            continue;
        }
        xs[n] = x32;
        errs[n] = err;
        order[n] = ri as u8;
        n += 1;
    }
    if n == 0 {
        return None;
    }
    let mut idx = [0usize; 4];
    for (i, slot) in idx.iter_mut().enumerate().take(n) {
        *slot = i;
    }
    for i in 1..n {
        let key = idx[i];
        let mut j = i;
        while j > 0 {
            let prev = idx[j - 1];
            let cmp = errs[prev]
                .total_cmp(&errs[key])
                .then_with(|| order[prev].cmp(&order[key]));
            if cmp != std::cmp::Ordering::Greater {
                break;
            }
            idx[j] = prev;
            j -= 1;
        }
        idx[j] = key;
    }
    for &slot in idx.iter().take(n) {
        let x32 = xs[slot];
        let xf = v3(x32);
        if no_flip(ctx, u, v, xf) {
            return Some(Candidate {
                cost: errs[slot],
                u,
                v,
                pos: x32,
                reduction: edge.count as u8,
            });
        }
    }
    None
}

fn apply_collapses(
    selected: &[Candidate],
    topo: &Topology,
    faces: &mut [Face],
    pos: &mut [[f32; 3]],
    has_uvs: bool,
) {
    for c in selected {
        let u = c.u;
        let v = c.v;
        let ui = u as usize;
        let vi = v as usize;
        let pu = v3(pos[ui]);
        let pv = v3(pos[vi]);
        // Each side of a seam has its own pair of corner UVs. When unlocking
        // seams interpolate only the matching wedge, never an arbitrary face
        // from the endpoint's one-ring.
        let mut wedges = [None; 2];
        if has_uvs {
            let xf = v3(c.pos);
            let d = sub(pv, pu);
            let l2 = dot(d, d);
            let t = if l2 > 0. {
                (dot(sub(xf, pu), d) / l2).clamp(0., 1.)
            } else {
                0.5
            };
            for (slot, &fi) in wedges.iter_mut().zip(
                topo.vertex_faces(u)
                    .iter()
                    .filter(|&&fi| faces[fi as usize].verts.contains(&v)),
            ) {
                let face = &faces[fi as usize];
                if let (Some(a), Some(b)) = (uv_at(face, u), uv_at(face, v)) {
                    let uv = std::array::from_fn(|i| (a[i] + (b[i] - a[i]) * t) as f32);
                    *slot = Some(([a, b], uv));
                }
            }
        }
        let interpolate = |face: &mut Face, index: usize, side: usize| {
            let current = face.uvs[index].map(f64::from);
            if let Some((_, uv)) = wedges
                .iter()
                .flatten()
                .find(|(pair, _)| !uv_differs(pair[side], current))
            {
                face.uvs[index] = *uv;
            }
        };

        for &fi in topo.vertex_faces(u) {
            let face = &mut faces[fi as usize];
            if !face.alive {
                continue;
            }
            let tri = face.verts;
            let has_v = tri[0] == v || tri[1] == v || tri[2] == v;
            if has_v {
                face.alive = false;
            } else if has_uvs && let Some(corner) = corner_of(face, u) {
                interpolate(face, corner, 0);
            }
        }

        for &fi in topo.vertex_faces(v) {
            let face = &mut faces[fi as usize];
            if !face.alive {
                continue;
            }
            if let Some(corner) = corner_of(face, v) {
                face.verts[corner] = u;
                if has_uvs {
                    interpolate(face, corner, 1);
                }
            }
        }

        pos[ui] = c.pos;
        pos[vi] = c.pos;
    }
}

pub fn decimate(mesh: &Mesh, settings: Decimate) -> Result<Mesh> {
    simplify(mesh, settings, true)
}
/// For ratios and adaptivity, keep the last legal mesh if constraints
/// prevent reaching the requested reduction. Explicit targets stay exact.
pub fn decimate_best_effort(mesh: &Mesh, settings: Decimate) -> Result<Mesh> {
    simplify(mesh, settings, false)
}
fn simplify(mesh: &Mesh, settings: Decimate, exact: bool) -> Result<Mesh> {
    let raw_tris = mesh.triangles.len();
    let cleaned = mesh.repair_degenerates()?;
    let mesh = cleaned.as_ref();
    let input_tris = mesh.triangles.len();
    let target = settings.target_tris;
    ensure!(target > 0, "target_tris must be at least 1");
    if target == input_tris || (!exact && target > input_tris && target <= raw_tris) {
        return Ok(cleaned.into_owned());
    }
    ensure!(
        target < input_tris,
        "target_tris {target} exceeds input triangle count {input_tris}"
    );

    let has_materials = !mesh.materials.is_empty();
    let has_uvs = !mesh.uvs.is_empty();
    let mut pos = mesh.positions.clone();
    let mut faces: Vec<Face> = mesh
        .triangles
        .iter()
        .enumerate()
        .map(|(i, &tri)| Face {
            verts: tri,
            material: if has_materials { mesh.materials[i] } else { 0 },
            uvs: if has_uvs { mesh.uvs[i] } else { [[0.0; 2]; 3] },
            alive: true,
        })
        .collect();
    let nverts = pos.len();
    let mut current_tris = input_tris;

    // Keep accumulated input-plane error across rounds instead of fitting
    // only the already simplified faces.
    let mut accumulated = None;
    let mut closed = false;
    while current_tris > target {
        let topo = Topology::build(&faces, nverts);
        let geom = face_geometries(&faces, &pos);
        let quads = accumulated.get_or_insert_with(|| {
            closed = topo.edges.iter().all(|e| e.count == 2);
            build_quadrics(&pos, &geom, &topo, !settings.preserve_boundaries)
        });
        ensure!(
            !exact || !closed || target.is_multiple_of(2),
            "a closed mesh requires an even triangle target"
        );
        let locked = compute_locked(&faces, &geom, &topo, nverts, &settings, has_uvs);
        let ctx = EvalCtx {
            pos: &pos,
            faces: &faces,
            geom: &geom,
            quads,
            topo: &topo,
            locked: &locked,
        };
        let mut candidates: Vec<Candidate> = topo
            .edges
            .par_iter()
            .filter_map(|e| eval_edge(&ctx, e))
            .collect();
        candidates.par_sort_unstable_by(|a, b| {
            a.cost
                .total_cmp(&b.cost)
                .then_with(|| a.u.cmp(&b.u))
                .then_with(|| a.v.cmp(&b.v))
        });

        let remaining = current_tris - target;
        let mut reduction_sum = 0usize;
        let mut used_v = vec![false; nverts];

        let mut selected = Vec::new();
        for c in candidates {
            let red = usize::from(c.reduction);
            if reduction_sum + red > remaining {
                continue;
            }
            if used_v[c.u as usize] || used_v[c.v as usize] {
                continue;
            }
            // Lock the whole one-ring. No later collapse in this batch can
            // change a face whose flip test used either endpoint.
            for v in [c.u, c.v] {
                for &fi in topo.vertex_faces(v) {
                    for w in faces[fi as usize].verts {
                        used_v[w as usize] = true;
                    }
                }
            }
            selected.push(c);
            reduction_sum += red;
            if reduction_sum == remaining {
                break;
            }
        }
        if selected.is_empty() {
            if !exact {
                break;
            }
            bail!(
                "cannot decimate to exact target_tris {target}: stopped at {current_tris} triangles"
            );
        }
        for c in &selected {
            let other = quads[c.v as usize];
            quads[c.u as usize].add(&other);
        }
        apply_collapses(&selected, &topo, &mut faces, &mut pos, has_uvs);
        faces.retain(|f| f.alive);
        current_tris -= reduction_sum;
    }

    if current_tris == input_tris {
        return Ok(mesh.clone());
    }
    let target = if exact { target } else { current_tris };
    let mut alive_faces = Vec::with_capacity(target);
    let mut used_vertex = vec![false; nverts];
    for (fi, face) in faces.iter().enumerate() {
        if face.alive {
            alive_faces.push(fi);
            for &v in &face.verts {
                used_vertex[v as usize] = true;
            }
        }
    }
    ensure!(
        alive_faces.len() == target,
        "internal decimation count mismatch: {} != {target}",
        alive_faces.len()
    );
    let mut remap = vec![NONE; nverts];
    let mut out_positions = Vec::with_capacity(nverts);
    for (i, &used) in used_vertex.iter().enumerate() {
        if used {
            remap[i] = out_positions.len() as u32;
            out_positions.push(pos[i]);
        }
    }
    let mut out_triangles = Vec::with_capacity(target);
    let mut out_materials = if has_materials {
        Vec::with_capacity(target)
    } else {
        Vec::new()
    };
    let mut out_uvs = if has_uvs {
        Vec::with_capacity(target)
    } else {
        Vec::new()
    };
    for fi in alive_faces {
        let face = &faces[fi];
        out_triangles.push([
            remap[face.verts[0] as usize],
            remap[face.verts[1] as usize],
            remap[face.verts[2] as usize],
        ]);
        if has_materials {
            out_materials.push(face.material);
        }
        if has_uvs {
            out_uvs.push(face.uvs);
        }
    }
    let out = Mesh {
        positions: out_positions,
        triangles: out_triangles,
        materials: out_materials,
        uvs: out_uvs,
    };
    if closed {
        crate::check_closed(&out)?;
    } else {
        out.validate()?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid(nx: usize, ny: usize) -> Mesh {
        let mut positions = Vec::with_capacity((nx + 1) * (ny + 1));
        for y in 0..=ny {
            for x in 0..=nx {
                positions.push([x as f32, y as f32, 0.0]);
            }
        }
        let stride = nx + 1;
        let mut triangles = Vec::new();
        let mut uvs = Vec::new();
        for y in 0..ny {
            for x in 0..nx {
                let a = (y * stride + x) as u32;
                let b = (y * stride + x + 1) as u32;
                let c = ((y + 1) * stride + x) as u32;
                let d = ((y + 1) * stride + x + 1) as u32;
                triangles.push([a, b, d]);
                triangles.push([a, d, c]);
                let uv = |i: u32| {
                    let x = (i as usize % stride) as f32 / nx as f32;
                    let y = (i as usize / stride) as f32 / ny as f32;
                    [x, y]
                };
                uvs.push([uv(a), uv(b), uv(d)]);
                uvs.push([uv(a), uv(d), uv(c)]);
            }
        }
        Mesh {
            positions,
            triangles,
            materials: Vec::new(),
            uvs,
        }
    }

    fn tetrahedron() -> Mesh {
        Mesh {
            positions: vec![
                [1.0, 1.0, 1.0],
                [-1.0, -1.0, 1.0],
                [-1.0, 1.0, -1.0],
                [1.0, -1.0, -1.0],
            ],
            triangles: vec![[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]],
            materials: Vec::new(),
            uvs: Vec::new(),
        }
    }

    fn cube() -> Mesh {
        let positions = vec![
            [-1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0],
            [1.0, 1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0],
            [1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0],
        ];
        let triangles = vec![
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [1, 2, 6],
            [1, 6, 5],
            [3, 0, 4],
            [3, 4, 7],
        ];
        Mesh {
            positions,
            triangles,
            materials: Vec::new(),
            uvs: Vec::new(),
        }
    }

    fn settings(
        target_tris: usize,
        preserve_uv_seams: bool,
        preserve_boundaries: bool,
        preserve_sharp: bool,
    ) -> Decimate {
        Decimate {
            target_tris,
            preserve_uv_seams,
            preserve_boundaries,
            preserve_sharp,
        }
    }

    #[test]
    fn reaches_exact_target_and_is_deterministic() {
        let mesh = grid(8, 8);
        let cfg = settings(70, false, false, false);
        let a = decimate(&mesh, cfg).unwrap();
        let b = decimate(&mesh, cfg).unwrap();
        assert_eq!(a.triangles.len(), 70);
        assert_eq!(a, b);
        assert_eq!(a.uvs.len(), a.triangles.len());
        a.validate().unwrap();
    }

    #[test]
    fn rejects_bad_targets_and_impossible_parity() {
        let mesh = tetrahedron();
        assert!(decimate(&mesh, settings(0, true, true, true)).is_err());
        assert!(decimate(&mesh, settings(5, true, true, true)).is_err());
        assert_eq!(
            decimate(&mesh, settings(4, true, true, true)).unwrap(),
            mesh
        );
        assert!(decimate(&mesh, settings(3, true, true, true)).is_err());
    }

    #[test]
    fn preserves_boundary_vertices() {
        let mesh = grid(5, 5);
        let cfg = settings(30, false, true, false);
        let out = decimate(&mesh, cfg).unwrap();
        assert_eq!(out.triangles.len(), 30);
        let original_boundary: Vec<_> = mesh
            .positions
            .iter()
            .enumerate()
            .filter(|(i, _)| {
                let x = i % 6;
                let y = i / 6;
                x == 0 || y == 0 || x == 5 || y == 5
            })
            .map(|(_, &p)| p)
            .collect();
        for p in original_boundary {
            assert!(out.positions.contains(&p));
        }
    }

    fn triangle_centroid(mesh: &Mesh, tri: &[u32; 3]) -> [f64; 3] {
        let a = v3(mesh.positions[tri[0] as usize]);
        let b = v3(mesh.positions[tri[1] as usize]);
        let c = v3(mesh.positions[tri[2] as usize]);
        [
            (a[0] + b[0] + c[0]) / 3.0,
            (a[1] + b[1] + c[1]) / 3.0,
            (a[2] + b[2] + c[2]) / 3.0,
        ]
    }

    #[test]
    fn preserves_material_seams() {
        let mut mesh = grid(6, 6);
        mesh.materials = mesh
            .triangles
            .iter()
            .map(|tri| usize::from(triangle_centroid(&mesh, tri)[0] >= 3.0) as u32)
            .collect();
        let cfg = settings(40, false, true, false);
        let out = decimate(&mesh, cfg).unwrap();
        assert_eq!(out.triangles.len(), 40);
        assert!(out.materials.contains(&0));
        assert!(out.materials.contains(&1));
        out.validate().unwrap();
        for y in 0..=6 {
            assert!(out.positions.contains(&[3.0, y as f32, 0.0]));
        }
    }

    #[test]
    fn preserves_uv_seams() {
        let mut mesh = grid(6, 6);
        for (i, tri) in mesh.triangles.iter().enumerate() {
            if triangle_centroid(&mesh, tri)[0] >= 3.0 {
                for uv in &mut mesh.uvs[i] {
                    uv[0] += 0.5;
                }
            }
        }
        let cfg = settings(40, true, true, false);
        let out = decimate(&mesh, cfg).unwrap();
        assert_eq!(out.triangles.len(), 40);
        out.validate().unwrap();
        assert_eq!(out.uvs.len(), out.triangles.len());
        for y in 0..=6 {
            assert!(out.positions.contains(&[3.0, y as f32, 0.0]));
        }
    }

    #[test]
    fn preserves_sharp_creases() {
        let mut mesh = grid(6, 6);
        for p in &mut mesh.positions {
            p[2] = -(p[0] - 3.0).abs();
        }
        let cfg = settings(40, false, true, true);
        let out = decimate(&mesh, cfg).unwrap();
        assert_eq!(out.triangles.len(), 40);
        out.validate().unwrap();
        for y in 0..=6 {
            assert!(out.positions.contains(&[3.0, y as f32, 0.0]));
        }
    }

    #[test]
    fn cube_keeps_closed_orientation_and_sharp_corners() {
        let mesh = cube();
        assert!(decimate(&mesh, settings(10, true, true, true)).is_err());
        let cfg = settings(10, true, true, false);
        let out = decimate(&mesh, cfg).unwrap();
        assert_eq!(out.triangles.len(), 10);
        out.validate().unwrap();
        for tri in &out.triangles {
            let a = v3(out.positions[tri[0] as usize]);
            let b = v3(out.positions[tri[1] as usize]);
            let c = v3(out.positions[tri[2] as usize]);
            let n = cross(sub(b, a), sub(c, a));
            let center = [
                (a[0] + b[0] + c[0]) / 3.0,
                (a[1] + b[1] + c[1]) / 3.0,
                (a[2] + b[2] + c[2]) / 3.0,
            ];
            assert!(dot(n, center) > 0.0);
        }
    }

    #[test]
    fn rejects_invalid_input() {
        let mut mesh = tetrahedron();
        mesh.positions[0] = [f32::NAN, 0.0, 0.0];
        assert!(decimate(&mesh, settings(2, true, true, true)).is_err());
    }
    #[test]
    fn unlocking_a_seam_keeps_each_surviving_corner_on_its_chart() {
        let mut mesh = grid(6, 6);
        for (i, tri) in mesh.triangles.iter().enumerate() {
            if triangle_centroid(&mesh, tri)[0] >= 3. {
                for uv in &mut mesh.uvs[i] {
                    uv[0] += 10.;
                }
            }
        }
        let out = decimate(&mesh, settings(40, false, true, false)).unwrap();
        for corners in out.uvs {
            assert!(corners.iter().all(|p| p[0] < 5.) || corners.iter().all(|p| p[0] > 5.));
        }
    }
}
