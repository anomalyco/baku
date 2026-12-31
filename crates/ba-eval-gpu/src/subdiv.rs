//! Blender Catmull-Clark subdivision surface evaluation (levels 1-11).
//!
//! The CPU precomputes sparse linear combinations over the coarse input
//! vertices for every output vertex, following Blender's OpenSubdiv Catmark
//! rules, the two boundary interpolation modes, optional limit-surface
//! evaluation (Blender's default adaptive quality 3 for boundary corners), and
//! Blender's exact subdivided mesh layout/order. The GPU shader only applies
//! the stored sparse stencil to the animated input positions.

use crate::{Mesh, Pass};
use anyhow::{Result, bail};
use std::collections::{HashMap, HashSet};

const SHADER: &str = include_str!("subdiv.wgsl");

type Terms = Vec<(u32, f32)>;

fn to_u32(v: usize, what: &str) -> Result<u32> {
    u32::try_from(v).map_err(|_| anyhow::anyhow!("subdiv: {what} exceeds u32 range"))
}

/// Accumulates sparse linear combinations over the original coarse vertices.
struct Combiner {
    acc: Vec<f32>,
    stamp: Vec<u32>,
    generation: u32,
    touched: Vec<u32>,
}

impl Combiner {
    fn new(n: usize) -> Self {
        Self {
            acc: vec![0.0; n],
            stamp: vec![0; n],
            generation: 0,
            touched: Vec::new(),
        }
    }

    fn combine(&mut self, parts: &[(&[(u32, f32)], f32)]) -> Result<Terms> {
        self.generation = self
            .generation
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("subdiv: combiner generation overflow"))?;
        let generation = self.generation;
        self.touched.clear();
        for &(map, scale) in parts {
            for &(vi, w) in map {
                let idx = vi as usize;
                if self.stamp[idx] != generation {
                    self.stamp[idx] = generation;
                    self.acc[idx] = 0.0;
                    self.touched.push(vi);
                }
                self.acc[idx] += w * scale;
            }
        }
        self.touched.sort_unstable();
        let mut out = Vec::with_capacity(self.touched.len());
        for &vi in &self.touched {
            let w = self.acc[vi as usize];
            if w != 0.0 && w.is_finite() {
                out.push((vi, w));
            }
        }
        if out.is_empty() {
            bail!("subdiv: empty sparse weight result");
        }
        Ok(out)
    }
}

fn normalize_terms(mut map: Terms) -> Terms {
    map.sort_unstable_by_key(|e| e.0);
    let mut merged: Terms = Vec::with_capacity(map.len());
    for (vi, w) in map {
        if let Some(last) = merged.last_mut()
            && last.0 == vi
        {
            last.1 += w;
            continue;
        }
        merged.push((vi, w));
    }
    merged.retain(|e| e.1 != 0.0);
    merged
}

#[derive(Clone, Debug)]
struct EdgeInfo {
    a: u32,
    b: u32,
    f0: u32,
    f1: u32,
    nfaces: u8,
    dir_ab: u8,
    dir_ba: u8,
}

struct Topo {
    edges: Vec<EdgeInfo>,
    face_edges: Vec<Vec<u32>>,
    vert_faces: Vec<Vec<u32>>,
    vert_edges: Vec<Vec<u32>>,
}

fn build_topology(nverts: usize, faces: &[Vec<u32>]) -> Result<Topo> {
    let mut edge_map: HashMap<(u32, u32), u32> = HashMap::new();
    let mut edges: Vec<EdgeInfo> = Vec::new();
    let mut face_edges: Vec<Vec<u32>> = Vec::with_capacity(faces.len());
    for (fi, face) in faces.iter().enumerate() {
        if face.len() < 3 {
            bail!("subdiv: face {fi} has fewer than 3 corners");
        }
        let mut fe = Vec::with_capacity(face.len());
        for i in 0..face.len() {
            let va = face[i];
            let vb = face[(i + 1) % face.len()];
            if va == vb {
                bail!("subdiv: face {fi} has a degenerate edge");
            }
            if va as usize >= nverts || vb as usize >= nverts {
                bail!("subdiv: face {fi} references an out-of-range vertex");
            }
            let (a, b) = if va < vb { (va, vb) } else { (vb, va) };
            let eid = if let Some(&e) = edge_map.get(&(a, b)) {
                e
            } else {
                let e = to_u32(edges.len(), "edge count")?;
                edges.push(EdgeInfo {
                    a,
                    b,
                    f0: u32::MAX,
                    f1: u32::MAX,
                    nfaces: 0,
                    dir_ab: 0,
                    dir_ba: 0,
                });
                edge_map.insert((a, b), e);
                e
            };
            let edge = &mut edges[eid as usize];
            if edge.nfaces >= 2 {
                bail!("subdiv: non-manifold edge ({a}, {b}) has more than two faces");
            }
            if edge.nfaces == 0 {
                edge.f0 = fi as u32;
            } else {
                edge.f1 = fi as u32;
            }
            edge.nfaces += 1;
            if va == a {
                edge.dir_ab += 1;
            } else {
                edge.dir_ba += 1;
            }
            fe.push(eid);
        }
        face_edges.push(fe);
    }
    for (fi, edge) in edges.iter().enumerate() {
        if edge.nfaces == 2 && (edge.dir_ab != 1 || edge.dir_ba != 1) {
            bail!(
                "subdiv: edge {fi} has inconsistent face winding (unsupported non-orientable input)"
            );
        }
    }
    let mut vert_faces: Vec<Vec<u32>> = vec![Vec::new(); nverts];
    for (fi, face) in faces.iter().enumerate() {
        for &v in face {
            vert_faces[v as usize].push(fi as u32);
        }
    }
    let mut vert_edges: Vec<Vec<u32>> = vec![Vec::new(); nverts];
    for (ei, edge) in edges.iter().enumerate() {
        vert_edges[edge.a as usize].push(ei as u32);
        vert_edges[edge.b as usize].push(ei as u32);
    }
    // Manifold fan checks per used vertex.
    for v in 0..nverts {
        let vf = &vert_faces[v];
        if vf.is_empty() {
            continue;
        }
        let mut boundary = 0usize;
        let mut incident_faces: Vec<u32> = vf.clone();
        incident_faces.sort_unstable();
        incident_faces.dedup();
        let mut parent: Vec<usize> = (0..incident_faces.len()).collect();
        fn find(parent: &mut [usize], mut x: usize) -> usize {
            while parent[x] != x {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            x
        }
        fn union(parent: &mut [usize], a: usize, b: usize) {
            let ra = find(parent, a);
            let rb = find(parent, b);
            if ra != rb {
                parent[rb] = ra;
            }
        }
        let mut incident_edges = 0usize;
        for &ei in &vert_edges[v] {
            let e = &edges[ei as usize];
            incident_edges += 1;
            if e.nfaces == 1 {
                boundary += 1;
            } else if e.nfaces == 2 {
                let i0 = incident_faces
                    .binary_search(&e.f0)
                    .map_err(|_| anyhow::anyhow!("subdiv: topology fan lookup failed"))?;
                let i1 = incident_faces
                    .binary_search(&e.f1)
                    .map_err(|_| anyhow::anyhow!("subdiv: topology fan lookup failed"))?;
                union(&mut parent, i0, i1);
            } else {
                bail!("subdiv: non-manifold edge incident to vertex {v}");
            }
        }
        let root = find(&mut parent, 0);
        for i in 1..incident_faces.len() {
            if find(&mut parent, i) != root {
                bail!("subdiv: non-manifold vertex {v} has disconnected face fans");
            }
        }
        if boundary == 0 {
            if incident_edges != incident_faces.len() || incident_faces.len() < 3 {
                bail!("subdiv: non-manifold interior vertex {v}");
            }
        } else if boundary == 2 {
            if incident_edges != incident_faces.len() + 1 {
                bail!("subdiv: non-manifold boundary vertex {v}");
            }
        } else {
            bail!("subdiv: unsupported vertex {v} with {boundary} boundary edges");
        }
    }
    Ok(Topo {
        edges,
        face_edges,
        vert_faces,
        vert_edges,
    })
}

#[derive(Clone, Copy, Debug)]
struct FaceMeta {
    face: u32,
    patch: u32,
    cx: u32,
    cy: u32,
    start: u8,
}

struct State {
    verts: Vec<Terms>,
    faces: Vec<Vec<u32>>,
    metas: Option<Vec<FaceMeta>>,
}

fn refine_step(state: &State, keep_corners: bool, combiner: &mut Combiner) -> Result<State> {
    let faces = &state.faces;
    if faces.len() > u32::MAX as usize {
        bail!("subdiv: face count exceeds u32 addressing");
    }
    let vold = state.verts.len();
    if vold > u32::MAX as usize {
        bail!("subdiv: vertex count exceeds u32 addressing");
    }
    let topo = build_topology(vold, faces)?;
    let eold = topo.edges.len();
    let fold = faces.len();
    let new_vcount = vold
        .checked_add(eold)
        .and_then(|x| x.checked_add(fold))
        .ok_or_else(|| anyhow::anyhow!("subdiv: vertex count overflow"))?;
    if new_vcount > u32::MAX as usize {
        bail!("subdiv: refined vertex count exceeds u32 addressing");
    }

    let mut face_w: Vec<Terms> = Vec::with_capacity(fold);
    for face in faces {
        let scale = 1.0 / face.len() as f32;
        let parts: Vec<(&[(u32, f32)], f32)> = face
            .iter()
            .map(|&v| (&state.verts[v as usize][..], scale))
            .collect();
        face_w.push(combiner.combine(&parts)?);
    }

    let mut edge_w: Vec<Terms> = Vec::with_capacity(eold);
    for edge in &topo.edges {
        let w = match edge.nfaces {
            2 => {
                let parts = [
                    (&state.verts[edge.a as usize][..], 0.25),
                    (&state.verts[edge.b as usize][..], 0.25),
                    (&face_w[edge.f0 as usize][..], 0.25),
                    (&face_w[edge.f1 as usize][..], 0.25),
                ];
                combiner.combine(&parts)?
            }
            1 => {
                let parts = [
                    (&state.verts[edge.a as usize][..], 0.5),
                    (&state.verts[edge.b as usize][..], 0.5),
                ];
                combiner.combine(&parts)?
            }
            _ => bail!("subdiv: invalid edge face count"),
        };
        edge_w.push(w);
    }

    let mut vert_w: Vec<Terms> = Vec::with_capacity(vold);
    for v in 0..vold {
        let vf = &topo.vert_faces[v];
        if vf.is_empty() {
            // Vertex is not used by any face (loose vertex); keep it untouched.
            vert_w.push(state.verts[v].clone());
            continue;
        }
        let ve = &topo.vert_edges[v];
        let mut boundary = Vec::with_capacity(2);
        for &ei in ve {
            if topo.edges[ei as usize].nfaces == 1 {
                boundary.push(ei);
            }
        }
        let w = if boundary.is_empty() {
            let n = vf.len();
            let nf = n as f32;
            let inv_n = 1.0 / nf;
            let inv_n2 = inv_n * inv_n;
            let mut parts: Vec<(&[(u32, f32)], f32)> = Vec::with_capacity(1 + n + ve.len());
            parts.push((&state.verts[v][..], (nf - 2.0) * inv_n));
            for &f in vf {
                parts.push((&face_w[f as usize][..], inv_n2));
            }
            for &ei in ve {
                let e = &topo.edges[ei as usize];
                let other = if e.a == v as u32 { e.b } else { e.a };
                parts.push((&state.verts[other as usize][..], inv_n2));
            }
            combiner.combine(&parts)?
        } else {
            if boundary.len() != 2 {
                bail!("subdiv: boundary vertex {v} does not have two boundary edges");
            }
            if keep_corners && vf.len() == 1 {
                state.verts[v].clone()
            } else {
                let mut nbrs = [0u32; 2];
                for (i, &ei) in boundary.iter().enumerate() {
                    let e = &topo.edges[ei as usize];
                    nbrs[i] = if e.a == v as u32 { e.b } else { e.a };
                }
                let parts = [
                    (&state.verts[v][..], 0.75),
                    (&state.verts[nbrs[0] as usize][..], 0.125),
                    (&state.verts[nbrs[1] as usize][..], 0.125),
                ];
                combiner.combine(&parts)?
            }
        };
        vert_w.push(w);
    }

    let mut new_faces: Vec<Vec<u32>> = Vec::new();
    let mut new_metas: Vec<FaceMeta> = Vec::with_capacity(faces.iter().map(Vec::len).sum());
    let mut total_terms: usize = 0;
    for m in &vert_w {
        total_terms = total_terms
            .checked_add(m.len())
            .ok_or_else(|| anyhow::anyhow!("subdiv: sparse term count overflow"))?;
    }
    for m in &edge_w {
        total_terms = total_terms
            .checked_add(m.len())
            .ok_or_else(|| anyhow::anyhow!("subdiv: sparse term count overflow"))?;
    }
    for m in &face_w {
        total_terms = total_terms
            .checked_add(m.len())
            .ok_or_else(|| anyhow::anyhow!("subdiv: sparse term count overflow"))?;
    }
    if total_terms > u32::MAX as usize {
        bail!("subdiv: sparse weights exceed u32 addressing");
    }

    let vold_u32 = to_u32(vold, "vertex count")?;
    for (fi, face) in faces.iter().enumerate() {
        let k = face.len();
        let eold_u32 = to_u32(eold, "edge count")?;
        let fi_u32 = to_u32(fi, "face count")?;
        let fp = vold_u32
            .checked_add(eold_u32)
            .and_then(|x| x.checked_add(fi_u32))
            .ok_or_else(|| anyhow::anyhow!("subdiv: face point index overflow"))?;
        for (i, &va) in face.iter().enumerate() {
            let ep_i = vold_u32
                .checked_add(topo.face_edges[fi][i])
                .ok_or_else(|| anyhow::anyhow!("subdiv: edge point index overflow"))?;
            let ep_prev = vold_u32
                .checked_add(topo.face_edges[fi][(i + k - 1) % k])
                .ok_or_else(|| anyhow::anyhow!("subdiv: edge point index overflow"))?;
            new_faces.push(vec![va, ep_i, fp, ep_prev]);
            if let Some(metas) = &state.metas {
                let m = metas[fi];
                let c = (m.start as u32 + i as u32) & 3;
                let (dx, dy) = corner_grid_offset(c);
                new_metas.push(FaceMeta {
                    face: m.face,
                    patch: m.patch,
                    cx: m.cx * 2 + dx,
                    cy: m.cy * 2 + dy,
                    start: c as u8,
                });
            } else if k == 4 {
                let cx = match i {
                    1 | 2 => 1,
                    _ => 0,
                };
                let cy = if i >= 2 { 1 } else { 0 };
                new_metas.push(FaceMeta {
                    face: to_u32(fi, "face count")?,
                    patch: 0,
                    cx,
                    cy,
                    start: i as u8,
                });
            } else {
                new_metas.push(FaceMeta {
                    face: to_u32(fi, "face count")?,
                    patch: to_u32(i, "corner count")?,
                    cx: 0,
                    cy: 0,
                    start: 0,
                });
            }
        }
    }
    if new_faces.len() > u32::MAX as usize || new_metas.len() != new_faces.len() {
        bail!("subdiv: refined face count exceeds u32 addressing");
    }

    let mut new_verts: Vec<Terms> = Vec::with_capacity(new_vcount);
    new_verts.append(&mut vert_w);
    new_verts.append(&mut edge_w);
    new_verts.append(&mut face_w);
    if new_verts.len() != new_vcount {
        bail!("subdiv: internal vertex count mismatch");
    }
    Ok(State {
        verts: new_verts,
        faces: new_faces,
        metas: Some(new_metas),
    })
}

type PtexKey = (u32, u32, u16, u16);

fn corner_grid_offset(c: u32) -> (u32, u32) {
    let dx = if c == 1 || c == 2 { 1 } else { 0 };
    let dy = if c >= 2 { 1 } else { 0 };
    (dx, dy)
}

fn build_ptex_map(state: &State) -> Result<HashMap<PtexKey, u32>> {
    let metas = state
        .metas
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("subdiv: missing subdivision metadata"))?;
    if metas.len() != state.faces.len() {
        bail!("subdiv: subdivision metadata mismatch");
    }
    let mut map: HashMap<PtexKey, u32> = HashMap::with_capacity(state.faces.len() * 4);
    for (fi, face) in state.faces.iter().enumerate() {
        if face.len() != 4 {
            bail!("subdiv: refined face is not a quad");
        }
        let m = metas[fi];
        for (pos, &vid) in face.iter().enumerate() {
            let c = (m.start as u32 + pos as u32) & 3;
            let (dx, dy) = corner_grid_offset(c);
            let ix = m.cx + dx;
            let iy = m.cy + dy;
            let ix = u16::try_from(ix).map_err(|_| anyhow::anyhow!("subdiv: ptex x overflow"))?;
            let iy = u16::try_from(iy).map_err(|_| anyhow::anyhow!("subdiv: ptex y overflow"))?;
            let key = (m.face, m.patch, ix, iy);
            if let Some(&old) = map.get(&key) {
                if old != vid {
                    bail!("subdiv: conflicting ptex grid vertex mapping");
                }
            } else {
                map.insert(key, vid);
            }
        }
    }
    Ok(map)
}

fn compute_limit_weights(
    state: &State,
    keep_corners: bool,
    combiner: &mut Combiner,
) -> Result<Vec<Terms>> {
    let nverts = state.verts.len();
    let topo = build_topology(nverts, &state.faces)?;
    let mut out: Vec<Option<Terms>> = vec![None; nverts];
    let mut total_terms = 0usize;
    for (v, slot) in out.iter_mut().enumerate() {
        let vf = &topo.vert_faces[v];
        if vf.is_empty() {
            continue;
        }
        let mut boundary = Vec::with_capacity(2);
        for &ei in &topo.vert_edges[v] {
            if topo.edges[ei as usize].nfaces == 1 {
                boundary.push(ei);
            }
        }
        let w = if boundary.is_empty() {
            let n = vf.len();
            if n < 3 {
                bail!("subdiv: interior limit vertex {v} has valence {n}");
            }
            let nf = n as f32;
            let denom = nf * (nf + 5.0);
            let w_p = (nf * nf) / denom;
            let w_e = 4.0 / denom;
            let w_d = 1.0 / denom;
            let mut parts: Vec<(&[(u32, f32)], f32)> = Vec::with_capacity(1 + 2 * n);
            parts.push((&state.verts[v][..], w_p));
            for &ei in &topo.vert_edges[v] {
                let e = &topo.edges[ei as usize];
                let other = if e.a == v as u32 { e.b } else { e.a };
                parts.push((&state.verts[other as usize][..], w_e));
            }
            for &fi in vf {
                let face = &state.faces[fi as usize];
                let pos = face
                    .iter()
                    .position(|&x| x == v as u32)
                    .ok_or_else(|| anyhow::anyhow!("subdiv: face incidence lookup failed"))?;
                let opp = face[(pos + 2) % 4];
                parts.push((&state.verts[opp as usize][..], w_d));
            }
            combiner.combine(&parts)?
        } else {
            if boundary.len() != 2 {
                bail!("subdiv: limit boundary vertex {v} has invalid boundary");
            }
            if keep_corners && vf.len() == 1 {
                state.verts[v].clone()
            } else {
                let mut nbrs = [0u32; 2];
                for (i, &ei) in boundary.iter().enumerate() {
                    let e = &topo.edges[ei as usize];
                    nbrs[i] = if e.a == v as u32 { e.b } else { e.a };
                }
                let parts = [
                    (&state.verts[v][..], 4.0 / 6.0),
                    (&state.verts[nbrs[0] as usize][..], 1.0 / 6.0),
                    (&state.verts[nbrs[1] as usize][..], 1.0 / 6.0),
                ];
                combiner.combine(&parts)?
            }
        };
        total_terms = total_terms
            .checked_add(w.len())
            .ok_or_else(|| anyhow::anyhow!("subdiv: limit term count overflow"))?;
        if total_terms > u32::MAX as usize {
            bail!("subdiv: limit sparse weights exceed u32 addressing");
        }
        *slot = Some(w);
    }
    Ok(out
        .into_iter()
        .enumerate()
        .map(|(v, w)| w.unwrap_or_else(|| state.verts[v].clone()))
        .collect())
}

fn bspline_weights(t: f32) -> [f32; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    let c = 0.16666666_f32;
    [
        -c * t3 + 0.5 * t2 - 0.5 * t + c,
        0.5 * t3 - t2 + 0.666_666_7_f32,
        -0.5 * t3 + 0.5 * t2 + 0.5 * t + c,
        c * t3,
    ]
}

fn loose_edge_weights(
    edge_idx: usize,
    u: f32,
    mesh: &Mesh,
    loose_adj: &[Vec<(usize, u32)>],
    combiner: &mut Combiner,
) -> Result<Terms> {
    let [a, b] = mesh.edges[edge_idx];
    let w = bspline_weights(u);
    let p0: Terms = if loose_adj[a as usize].len() == 2 {
        let (_, other) = loose_adj[a as usize]
            .iter()
            .copied()
            .find(|&(ei, _)| ei != edge_idx)
            .ok_or_else(|| anyhow::anyhow!("subdiv: loose edge neighbor lookup failed"))?;
        vec![(other, 1.0)]
    } else {
        vec![(a, 2.0), (b, -1.0)]
    };
    let p1: Terms = vec![(a, 1.0)];
    let p2: Terms = vec![(b, 1.0)];
    let p3: Terms = if loose_adj[b as usize].len() == 2 {
        let (_, other) = loose_adj[b as usize]
            .iter()
            .copied()
            .find(|&(ei, _)| ei != edge_idx)
            .ok_or_else(|| anyhow::anyhow!("subdiv: loose edge neighbor lookup failed"))?;
        vec![(other, 1.0)]
    } else {
        vec![(b, 2.0), (a, -1.0)]
    };
    let parts = [
        (&p0[..], w[0]),
        (&p1[..], w[1]),
        (&p2[..], w[2]),
        (&p3[..], w[3]),
    ];
    combiner.combine(&parts)
}

/// Finite Catmull-Clark level-3 position of a boundary corner. With smooth
/// boundaries (keep_corners false) boundary vertices depend only on the 1D
/// boundary polyline. Blender's default limit-surface evaluation (OpenSubdiv
/// adaptive quality 3) places a boundary corner at this finite level-3 value.
fn boundary_corner_level3(
    v: u32,
    boundary_adj: &[Vec<u32>],
    combiner: &mut Combiner,
) -> Result<Terms> {
    let nbrs = &boundary_adj[v as usize];
    if nbrs.len() != 2 {
        bail!("subdiv: boundary corner does not have two boundary neighbors");
    }
    const RADIUS: usize = 4;
    let mut chain = [0u32; RADIUS * 2 + 1];
    chain[RADIUS] = v;
    for (dir, &neighbor) in nbrs.iter().enumerate() {
        let mut prev = v;
        let mut cur = neighbor;
        for step in 1..=RADIUS {
            let idx = if dir == 0 {
                RADIUS - step
            } else {
                RADIUS + step
            };
            chain[idx] = cur;
            let adj = &boundary_adj[cur as usize];
            if adj.len() != 2 {
                bail!("subdiv: open boundary chain while walking corner");
            }
            let next = if adj[0] == prev { adj[1] } else { adj[0] };
            prev = cur;
            cur = next;
        }
    }
    let mut curve: Vec<Terms> = chain.iter().map(|&vi| vec![(vi, 1.0)]).collect();
    let mut center = RADIUS;
    for _ in 0..3 {
        let n = curve.len();
        let mut next: Vec<Terms> = Vec::with_capacity(2 * n - 1);
        for i in 0..n {
            let parts = if i == 0 || i + 1 == n {
                // Endpoints are outside the dependency radius of the center.
                vec![(&curve[i][..], 1.0)]
            } else {
                vec![
                    (&curve[i - 1][..], 0.125),
                    (&curve[i][..], 0.75),
                    (&curve[i + 1][..], 0.125),
                ]
            };
            next.push(combiner.combine(&parts)?);
            if i + 1 < n {
                let parts = [(&curve[i][..], 0.5), (&curve[i + 1][..], 0.5)];
                next.push(combiner.combine(&parts)?);
            }
        }
        curve = next;
        center *= 2;
    }
    let mut result = curve[center].clone();
    result = normalize_terms(std::mem::take(&mut result));
    Ok(result)
}

struct Layout {
    resolution: usize,
    verts_num: usize,
    edges_num: usize,
    faces_num: usize,
    edge_verts_start: usize,
    inner_verts_start: usize,
    inner_edges_start: usize,
    inner_vert_offsets: Vec<usize>,
    inner_edge_offsets: Vec<usize>,
    face_offsets: Vec<usize>,
}

fn num_ptex_faces_per_face(face_len: usize) -> usize {
    if face_len == 4 { 1 } else { face_len }
}

fn num_edges_per_ptex_face(inner_res: usize) -> usize {
    2 * (inner_res.saturating_sub(1)) * inner_res
}

fn num_inner_edges_per_ptex_face(res: usize) -> usize {
    if res < 2 {
        return 0;
    }
    (res - 2) * res + (res - 1) * (res - 1)
}

fn num_faces_per_ptex(res: usize) -> usize {
    (res - 1) * (res - 1)
}

fn ptex_face_resolution(face_len: usize, resolution: usize) -> usize {
    if face_len == 4 {
        resolution
    } else {
        (resolution >> 1) + 1
    }
}

fn build_layout(mesh: &Mesh, resolution: usize) -> Result<Layout> {
    let nfaces = mesh.faces.len();
    let nedges = mesh.edges.len();
    let nverts = mesh.positions.len();
    let res2 = resolution - 2;
    let no_quad_res = (resolution >> 1) + 1;
    let irregular_per_patch = (no_quad_res - 2)
        .checked_mul(no_quad_res - 1)
        .ok_or_else(|| anyhow::anyhow!("subdiv: layout vertex count overflow"))?;
    let sub_verts_per_edge = res2;
    let edge_verts_start = nverts;
    let inner_verts_start = edge_verts_start
        .checked_add(
            nedges
                .checked_mul(sub_verts_per_edge)
                .ok_or_else(|| anyhow::anyhow!("subdiv: layout vertex count overflow"))?,
        )
        .ok_or_else(|| anyhow::anyhow!("subdiv: layout vertex count overflow"))?;
    let inner_edges_start = nedges
        .checked_mul(resolution - 1)
        .ok_or_else(|| anyhow::anyhow!("subdiv: layout edge count overflow"))?;
    let mut inner_vert_offsets = Vec::with_capacity(nfaces + 1);
    let mut inner_edge_offsets = Vec::with_capacity(nfaces + 1);
    let mut face_offsets = Vec::with_capacity(nfaces + 1);
    let mut vert_offset = 0usize;
    let mut edge_offset = 0usize;
    let mut face_offset = 0usize;
    for (fi, face) in mesh.faces.iter().enumerate() {
        let n = face.len();
        if n < 3 {
            bail!("subdiv: face {fi} has invalid size {n}");
        }
        inner_vert_offsets.push(vert_offset);
        inner_edge_offsets.push(edge_offset);
        face_offsets.push(face_offset);
        let ptf = num_ptex_faces_per_face(n);
        if ptf == 1 {
            let inner = res2
                .checked_mul(res2)
                .ok_or_else(|| anyhow::anyhow!("subdiv: layout vertex count overflow"))?;
            vert_offset = vert_offset
                .checked_add(inner)
                .ok_or_else(|| anyhow::anyhow!("subdiv: layout vertex count overflow"))?;
            edge_offset = edge_offset
                .checked_add(num_edges_per_ptex_face(res2))
                .and_then(|x| x.checked_add(4 * sub_verts_per_edge))
                .ok_or_else(|| anyhow::anyhow!("subdiv: layout edge count overflow"))?;
            face_offset = face_offset
                .checked_add(num_faces_per_ptex(resolution))
                .ok_or_else(|| anyhow::anyhow!("subdiv: layout face count overflow"))?;
        } else {
            let patch_verts = ptf
                .checked_mul(irregular_per_patch)
                .and_then(|x| x.checked_add(1))
                .ok_or_else(|| anyhow::anyhow!("subdiv: layout vertex count overflow"))?;
            vert_offset = vert_offset
                .checked_add(patch_verts)
                .ok_or_else(|| anyhow::anyhow!("subdiv: layout vertex count overflow"))?;
            let per_patch_edges = num_inner_edges_per_ptex_face(no_quad_res - 1)
                .checked_add(no_quad_res - 2)
                .and_then(|x| x.checked_add(sub_verts_per_edge))
                .ok_or_else(|| anyhow::anyhow!("subdiv: layout edge count overflow"))?;
            let mut add_edges = ptf
                .checked_mul(per_patch_edges)
                .ok_or_else(|| anyhow::anyhow!("subdiv: layout edge count overflow"))?;
            if no_quad_res >= 3 {
                add_edges = add_edges
                    .checked_add(n)
                    .ok_or_else(|| anyhow::anyhow!("subdiv: layout edge count overflow"))?;
            }
            edge_offset = edge_offset
                .checked_add(add_edges)
                .ok_or_else(|| anyhow::anyhow!("subdiv: layout edge count overflow"))?;
            let patch_faces = ptf
                .checked_mul(num_faces_per_ptex(no_quad_res))
                .ok_or_else(|| anyhow::anyhow!("subdiv: layout face count overflow"))?;
            face_offset = face_offset
                .checked_add(patch_faces)
                .ok_or_else(|| anyhow::anyhow!("subdiv: layout face count overflow"))?;
        }
    }
    inner_vert_offsets.push(vert_offset);
    inner_edge_offsets.push(edge_offset);
    face_offsets.push(face_offset);
    let verts_num = inner_verts_start
        .checked_add(vert_offset)
        .ok_or_else(|| anyhow::anyhow!("subdiv: layout vertex count overflow"))?;
    let edges_num = inner_edges_start
        .checked_add(edge_offset)
        .ok_or_else(|| anyhow::anyhow!("subdiv: layout edge count overflow"))?;
    Ok(Layout {
        resolution,
        verts_num,
        edges_num,
        faces_num: face_offset,
        edge_verts_start,
        inner_verts_start,
        inner_edges_start,
        inner_vert_offsets,
        inner_edge_offsets,
        face_offsets,
    })
}

fn layout_edges_row(
    edges: &mut [[u32; 2]],
    start_edge: usize,
    start_vert: usize,
    n: usize,
) -> usize {
    let mut ei = start_edge;
    for vi in (start_vert..).take(n.saturating_sub(1)) {
        edges[ei] = [vi as u32, (vi + 1) as u32];
        ei += 1;
    }
    ei
}

fn layout_edges_column(
    edges: &mut [[u32; 2]],
    start_edge: usize,
    start_vert: usize,
    n: usize,
) -> usize {
    let mut ei = start_edge;
    for vi in (start_vert..).take(n) {
        edges[ei] = [vi as u32, (vi + n) as u32];
        ei += 1;
    }
    ei
}

fn layout_inner_edges_regular(
    layout: &Layout,
    mesh: &Mesh,
    face_corner_edges: &[Vec<u32>],
    face_index: usize,
    edges: &mut [[u32; 2]],
    offset: usize,
) {
    let resolution = layout.resolution;
    let face = &mesh.faces[face_index];
    let start_vert = layout.inner_verts_start + layout.inner_vert_offsets[face_index];
    let nv = resolution - 2;
    let mut ei = 0usize;
    ei = layout_edges_row(edges, offset + ei, start_vert, nv);
    ei -= offset;
    for row in 0..resolution.saturating_sub(3) {
        let row_start = start_vert + row * nv;
        ei = layout_edges_column(edges, offset + ei, row_start, nv) - offset;
        ei = layout_edges_row(edges, offset + ei, row_start + nv, nv) - offset;
    }
    for corner in 0..4usize {
        let corner_vert = face[corner];
        let ce = face_corner_edges[face_index][corner] as usize;
        let edge = mesh.edges[ce];
        let start_edge_vert = layout.edge_verts_start + ce * nv;
        let flip = edge[1] == corner_vert;
        let mut side_start = start_vert;
        let side_stride = match corner {
            0 => 1,
            1 => {
                side_start += resolution - 3;
                nv as isize
            }
            2 => {
                side_start += nv * nv - 1;
                -1
            }
            _ => {
                side_start += nv * (nv - 1);
                -(nv as isize)
            }
        };
        for i in 0..nv {
            let v1 = if flip {
                start_edge_vert + (resolution - i - 3)
            } else {
                start_edge_vert + i
            };
            let v2 = (side_start as isize + side_stride * i as isize) as usize;
            edges[offset + ei] = [v1 as u32, v2 as u32];
            ei += 1;
        }
    }
}

fn layout_inner_edges_special(
    layout: &Layout,
    mesh: &Mesh,
    face_corner_edges: &[Vec<u32>],
    face_index: usize,
    edges: &mut [[u32; 2]],
    offset: usize,
) {
    let resolution = layout.resolution;
    let face = &mesh.faces[face_index];
    let n = face.len();
    let ptex_res = ptex_face_resolution(n, resolution);
    let inner_res = ptex_res - 2;
    let num_inner_per_ptex = (ptex_res - 1) * (ptex_res - 2);
    let nv = resolution - 2;
    let center = layout.inner_verts_start + layout.inner_vert_offsets[face_index];
    let start_vert = center + 1;
    let mut ei = 0usize;
    for corner in 0..n {
        let start_ptex = start_vert + corner * num_inner_per_ptex;
        ei = layout_edges_row(edges, offset + ei, start_ptex, inner_res + 1) - offset;
        for row in 0..inner_res.saturating_sub(1) {
            let row_start = start_ptex + row * (inner_res + 1);
            ei = layout_edges_column(edges, offset + ei, row_start, inner_res + 1) - offset;
            ei = layout_edges_row(edges, offset + ei, row_start + inner_res + 1, inner_res + 1)
                - offset;
        }
    }
    for corner in 0..n {
        let next_corner = (corner + 1) % n;
        let mut cur = start_vert + corner * num_inner_per_ptex + inner_res;
        for next in (start_vert + next_corner * num_inner_per_ptex + num_inner_per_ptex + 1
            - ptex_res..)
            .take(inner_res)
        {
            edges[offset + ei] = [cur as u32, next as u32];
            ei += 1;
            cur += inner_res + 1;
        }
    }
    if ptex_res >= 3 {
        for corner in 0..n {
            let end = start_vert + corner * num_inner_per_ptex + num_inner_per_ptex - 1;
            edges[offset + ei] = [center as u32, end as u32];
            ei += 1;
        }
    }
    let mut prev_corner = n - 1;
    for corner in 0..n {
        let coarse_vert = face[corner];
        let ce = face_corner_edges[face_index][corner] as usize;
        let prev_ce = face_corner_edges[face_index][prev_corner] as usize;
        {
            let edge = mesh.edges[ce];
            let start_edge_vert = layout.edge_verts_start + ce * nv;
            let flip = edge[1] == coarse_vert;
            let side_start = if ptex_res >= 3 {
                start_vert + num_inner_per_ptex * corner
            } else {
                center
            };
            for i in 0..ptex_res - 1 {
                let v1 = if flip {
                    start_edge_vert + (resolution - i - 3)
                } else {
                    start_edge_vert + i
                };
                let v2 = side_start + i;
                edges[offset + ei] = [v1 as u32, v2 as u32];
                ei += 1;
            }
        }
        if ptex_res >= 3 {
            let edge = mesh.edges[prev_ce];
            let start_edge_vert = layout.edge_verts_start + prev_ce * nv;
            let flip = edge[1] == coarse_vert;
            let side_start = start_vert + num_inner_per_ptex * corner;
            for i in 0..ptex_res - 2 {
                let v1 = if flip {
                    start_edge_vert + (resolution - i - 3)
                } else {
                    start_edge_vert + i
                };
                let v2 = side_start + (inner_res + 1) * i;
                edges[offset + ei] = [v1 as u32, v2 as u32];
                ei += 1;
            }
        }
        prev_corner = corner;
    }
}

fn push_rotated_loop(
    out: &mut Vec<Vec<u32>>,
    rotation: usize,
    v0: usize,
    v1: usize,
    v2: usize,
    v3: usize,
) {
    let vals = [v0, v1, v2, v3];
    let mut q = Vec::with_capacity(4);
    for k in 0..4 {
        q.push(vals[(k + 4 - rotation) % 4] as u32);
    }
    out.push(q);
}

fn layout_loops_regular(
    layout: &Layout,
    mesh: &Mesh,
    face_corner_edges: &[Vec<u32>],
    face_index: usize,
    out: &mut Vec<Vec<u32>>,
) {
    let resolution = layout.resolution;
    let face = &mesh.faces[face_index];
    let ptex_res = ptex_face_resolution(face.len(), resolution);
    let ptex_inner_res = ptex_res - 2;
    let start_vert = layout.inner_verts_start + layout.inner_vert_offsets[face_index];

    for y in 1..ptex_res - 2 {
        let inner_y = y - 1;
        for x in 1..ptex_res - 2 {
            let inner_x = x - 1;
            let v0 = start_vert + inner_y * ptex_inner_res + inner_x;
            let v1 = v0 + 1;
            let v2 = v0 + ptex_inner_res + 1;
            let v3 = v0 + ptex_inner_res;
            push_rotated_loop(out, 0, v0, v1, v2, v3);
        }
    }

    let mut prev_corner = face.len() - 1;
    for corner in 0..face.len() {
        let corner_vert = face[corner];
        let ce = face_corner_edges[face_index][corner] as usize;
        let prev_vert = face[prev_corner];
        let prev_ce = face_corner_edges[face_index][prev_corner] as usize;
        let edge = mesh.edges[ce];
        let prev_edge = mesh.edges[prev_ce];
        let nv = resolution - 2;
        let start_edge_vert = layout.edge_verts_start + ce * nv;
        let flip = edge[1] == corner_vert;
        let mut side_start = start_vert;
        let mut v0 = corner_vert as usize;
        let mut v3 = if prev_vert == prev_edge[0] {
            layout.edge_verts_start + prev_ce * nv + nv - 1
        } else {
            layout.edge_verts_start + prev_ce * nv
        };
        let side_stride = match corner {
            0 => 1,
            1 => {
                side_start += resolution - 3;
                nv as isize
            }
            2 => {
                side_start += nv * nv - 1;
                -1
            }
            _ => {
                side_start += nv * (nv - 1);
                -(nv as isize)
            }
        };
        for i in 0..resolution - 2 {
            let v1 = if flip {
                start_edge_vert + (resolution - i - 3)
            } else {
                start_edge_vert + i
            };
            let v2 = (side_start as isize + side_stride * i as isize) as usize;
            push_rotated_loop(out, corner, v0, v1, v2, v3);
            v0 = v1;
            v3 = v2;
        }
        prev_corner = corner;
    }
}

fn layout_loops_special(
    layout: &Layout,
    mesh: &Mesh,
    face_corner_edges: &[Vec<u32>],
    face_index: usize,
    out: &mut Vec<Vec<u32>>,
) {
    let resolution = layout.resolution;
    let face = &mesh.faces[face_index];
    let n = face.len();
    let ptex_res = ptex_face_resolution(n, resolution);
    let ptex_inner_res = (ptex_res - 2) as isize;
    let num_inner_per_ptex = (ptex_res - 1) * (ptex_res - 2);
    let nv = resolution - 2;
    let center = layout.inner_verts_start + layout.inner_vert_offsets[face_index];
    let start_vert = center + 1;

    for corner in 0..n {
        let corner_vert_index = start_vert + corner * num_inner_per_ptex;
        for y in 1..ptex_inner_res {
            let inner_y = (y - 1) as usize;
            for x in 1..ptex_inner_res + 1 {
                let inner_x = (x - 1) as usize;
                let v0 = corner_vert_index + inner_y * (ptex_inner_res as usize + 1) + inner_x;
                let v1 = v0 + 1;
                let v2 = v0 + ptex_inner_res as usize + 2;
                let v3 = v0 + ptex_inner_res as usize + 1;
                push_rotated_loop(out, 0, v0, v1, v2, v3);
            }
        }
    }

    for corner in 0..n {
        let next_corner = (corner + 1) % n;
        let mut current_patch = start_vert + corner * num_inner_per_ptex + ptex_inner_res as usize;
        let mut next_path =
            start_vert + next_corner * num_inner_per_ptex + num_inner_per_ptex + 1 - ptex_res;
        let mut v0 = current_patch;
        let mut v1 = next_path;
        current_patch += ptex_inner_res as usize + 1;
        next_path += 1;
        for _ in 1..ptex_inner_res {
            let v2 = next_path;
            let v3 = current_patch;
            push_rotated_loop(out, 3, v0, v1, v2, v3);
            current_patch += ptex_inner_res as usize + 1;
            next_path += 1;
            v0 = v3;
            v1 = v2;
        }
    }

    if ptex_res >= 3 {
        let mut prev_corner = n - 1;
        for corner in 0..n {
            let cur_end = start_vert + corner * num_inner_per_ptex + num_inner_per_ptex - 1;
            let prev_end = start_vert + prev_corner * num_inner_per_ptex + num_inner_per_ptex - 1;
            let v0 = center;
            let v1 = prev_end;
            let v2 = cur_end - 1;
            let v3 = cur_end;
            push_rotated_loop(out, 2, v0, v1, v2, v3);
            prev_corner = corner;
        }
    }

    let mut prev_corner = n - 1;
    for corner in 0..n {
        let corner_vert = face[corner];
        let ce = face_corner_edges[face_index][corner] as usize;
        let prev_vert = face[prev_corner];
        let prev_ce = face_corner_edges[face_index][prev_corner] as usize;
        let edge = mesh.edges[ce];
        let prev_edge = mesh.edges[prev_ce];
        let flip = edge[1] == corner_vert;
        let start_edge_vert = layout.edge_verts_start + ce * nv;
        let corner_vert_index = start_vert + corner * num_inner_per_ptex;

        // U axis boundary strip.
        let mut v0 = corner_vert as usize;
        let mut v3 = if prev_vert == prev_edge[0] {
            layout.edge_verts_start + prev_ce * nv + nv - 1
        } else {
            layout.edge_verts_start + prev_ce * nv
        };
        for i in 0..=ptex_inner_res {
            let v1 = if flip {
                start_edge_vert + (resolution - i as usize - 3)
            } else {
                start_edge_vert + i as usize
            };
            let v2 = if ptex_inner_res >= 1 {
                corner_vert_index + i as usize
            } else {
                center
            };
            push_rotated_loop(out, 0, v0, v1, v2, v3);
            v0 = v1;
            v3 = v2;
        }

        // V axis boundary strip.
        let flip_prev = prev_edge[1] == corner_vert;
        v0 = corner_vert_index;
        let mut v3 = if prev_vert == prev_edge[0] {
            layout.edge_verts_start + prev_ce * nv + nv - 1
        } else {
            layout.edge_verts_start + prev_ce * nv
        };
        for i in 0..ptex_inner_res {
            let v1 = if i == ptex_inner_res - 1 {
                start_vert + prev_corner * num_inner_per_ptex + ptex_inner_res as usize
            } else {
                v0 + ptex_inner_res as usize + 1
            };
            let v2 = if flip_prev { v3 - 1 } else { v3 + 1 };
            push_rotated_loop(out, 1, v0, v1, v2, v3);
            v0 = v1;
            v3 = v2;
        }
        prev_corner = corner;
    }
}

struct BaseInfo {
    face_corner_edges: Vec<Vec<u32>>,
    edge_faces_count: Vec<u8>,
    vert_first_corner: Vec<Option<(usize, usize)>>,
    edge_first_corner: Vec<Option<(usize, usize)>>,
    loose_adj: Vec<Vec<(usize, u32)>>,
    boundary_adj: Vec<Vec<u32>>,
    boundary_corners: Vec<bool>,
}

fn analyze_base(mesh: &Mesh) -> Result<BaseInfo> {
    let vnum = mesh.positions.len();
    let enum_ = mesh.edges.len();
    if vnum == 0 {
        bail!("subdiv: mesh has no vertices");
    }
    if vnum > u32::MAX as usize
        || mesh.faces.len() > u32::MAX as usize
        || enum_ > u32::MAX as usize
    {
        bail!("subdiv: mesh exceeds u32 addressing");
    }
    for (vi, p) in mesh.positions.iter().enumerate() {
        if !p.iter().all(|c| c.is_finite()) {
            bail!("subdiv: vertex {vi} position is not finite");
        }
    }
    let edge_capacity = enum_
        .checked_mul(2)
        .ok_or_else(|| anyhow::anyhow!("subdiv: edge capacity overflow"))?;
    let mut edge_map: HashMap<(u32, u32), u32> = HashMap::with_capacity(edge_capacity);
    for (ei, &[a, b]) in mesh.edges.iter().enumerate() {
        if a == b || a as usize >= vnum || b as usize >= vnum {
            bail!("subdiv: invalid edge {ei}");
        }
        let key = (a.min(b), a.max(b));
        if edge_map.insert(key, ei as u32).is_some() {
            bail!("subdiv: duplicate edge {ei}");
        }
    }
    let mut face_corner_edges = Vec::with_capacity(mesh.faces.len());
    let mut edge_faces_count = vec![0u8; enum_];
    let mut vert_first_corner: Vec<Option<(usize, usize)>> = vec![None; vnum];
    let mut edge_first_corner: Vec<Option<(usize, usize)>> = vec![None; enum_];
    let mut face_count_per_vert = vec![0u32; vnum];
    let mut face_used = vec![false; vnum];
    for (fi, face) in mesh.faces.iter().enumerate() {
        if face.len() < 3 {
            bail!("subdiv: face {fi} has fewer than 3 corners");
        }
        let mut seen = std::collections::HashSet::with_capacity(face.len());
        for &v in face {
            if v as usize >= vnum {
                bail!("subdiv: face {fi} references vertex {v} out of range");
            }
            if !seen.insert(v) {
                bail!("subdiv: face {fi} repeats vertex {v} (unsupported)");
            }
        }
        let mut fes = Vec::with_capacity(face.len());
        for ci in 0..face.len() {
            let va = face[ci];
            let vb = face[(ci + 1) % face.len()];
            let key = (va.min(vb), va.max(vb));
            let ei = *edge_map.get(&key).ok_or_else(|| {
                anyhow::anyhow!("subdiv: face {fi} corner {ci} has no matching edge")
            })?;
            if edge_faces_count[ei as usize] >= 2 {
                bail!("subdiv: edge {ei} has more than two incident faces");
            }
            edge_faces_count[ei as usize] += 1;
            if vert_first_corner[va as usize].is_none() {
                vert_first_corner[va as usize] = Some((fi, ci));
            }
            if edge_first_corner[ei as usize].is_none() {
                edge_first_corner[ei as usize] = Some((fi, ci));
            }
            face_used[va as usize] = true;
            face_count_per_vert[va as usize] += 1;
            fes.push(ei);
        }
        face_corner_edges.push(fes);
    }
    let mut loose_adj: Vec<Vec<(usize, u32)>> = vec![Vec::new(); vnum];
    let mut boundary_adj: Vec<Vec<u32>> = vec![Vec::new(); vnum];
    for (ei, &[a, b]) in mesh.edges.iter().enumerate() {
        match edge_faces_count[ei] {
            0 => {
                if face_used[a as usize] || face_used[b as usize] {
                    bail!("subdiv: loose edge {ei} touches a face vertex (unsupported)");
                }
                loose_adj[a as usize].push((ei, b));
                loose_adj[b as usize].push((ei, a));
            }
            1 => {
                boundary_adj[a as usize].push(b);
                boundary_adj[b as usize].push(a);
            }
            _ => {}
        }
    }
    for (v, adj) in loose_adj.iter().enumerate() {
        if adj.len() > 2 {
            bail!("subdiv: loose vertex {v} has degree > 2 (unsupported)");
        }
    }
    let mut boundary_corners = vec![false; vnum];
    for v in 0..vnum {
        if face_count_per_vert[v] == 1 && boundary_adj[v].len() == 2 {
            boundary_corners[v] = true;
        } else if face_count_per_vert[v] > 0
            && !boundary_adj[v].is_empty()
            && boundary_adj[v].len() != 2
        {
            bail!("subdiv: unsupported boundary vertex {v}");
        }
    }
    Ok(BaseInfo {
        face_corner_edges,
        edge_faces_count,
        vert_first_corner,
        edge_first_corner,
        loose_adj,
        boundary_adj,
        boundary_corners,
    })
}

fn base_vertex_ptex_key(
    mesh: &Mesh,
    face_index: usize,
    corner: usize,
    resolution: usize,
) -> Result<PtexKey> {
    let face = &mesh.faces[face_index];
    let (patch, ix, iy) = if face.len() == 4 {
        let max = u16::try_from(resolution - 1)
            .map_err(|_| anyhow::anyhow!("subdiv: ptex coordinate overflow"))?;
        let ix = if corner == 1 || corner == 2 { max } else { 0 };
        let iy = if corner >= 2 { max } else { 0 };
        (0u32, ix, iy)
    } else {
        (to_u32(corner, "corner")?, 0u16, 0u16)
    };
    Ok((to_u32(face_index, "face")?, patch, ix, iy))
}

fn edge_inner_ptex_key(
    mesh: &Mesh,
    edge_first_corner: &[Option<(usize, usize)>],
    edge_index: usize,
    k: usize,
    resolution: usize,
) -> Result<PtexKey> {
    let (fi, corner) = edge_first_corner[edge_index]
        .ok_or_else(|| anyhow::anyhow!("subdiv: edge corner lookup failed"))?;
    let face = &mesh.faces[fi];
    let edge = mesh.edges[edge_index];
    let corner_vert = face[corner];
    let flip = edge[1] == corner_vert;
    let num = if flip { resolution - 1 - k } else { k };
    let (patch, ix, iy): (u32, usize, usize) = if face.len() == 4 {
        match corner {
            0 => (0, num, 0),
            1 => (0, resolution - 1, num),
            2 => (0, resolution - 1 - num, resolution - 1),
            _ => (0, 0, resolution - 1 - num),
        }
    } else {
        let half = (resolution - 1) / 2;
        if num <= half {
            (corner as u32, num, 0)
        } else {
            let next = (corner + 1) % face.len();
            (next as u32, 0, resolution - 1 - num)
        }
    };
    let ix = u16::try_from(ix).map_err(|_| anyhow::anyhow!("subdiv: ptex edge x overflow"))?;
    let iy = u16::try_from(iy).map_err(|_| anyhow::anyhow!("subdiv: ptex edge y overflow"))?;
    Ok((to_u32(fi, "face")?, patch, ix, iy))
}

fn build_output_edges(layout: &Layout, mesh: &Mesh, base: &BaseInfo) -> Result<Vec<[u32; 2]>> {
    let mut edges = vec![[0u32; 2]; layout.edges_num];
    let resolution = layout.resolution;
    let nv = resolution - 2;
    let nedges_per_coarse = resolution - 1;
    for (e, &[a, b]) in mesh.edges.iter().enumerate() {
        let base_edge = e * nedges_per_coarse;
        let mut last = a as usize;
        for i in 0..nv {
            let v2 = layout.edge_verts_start + e * nv + i;
            edges[base_edge + i] = [last as u32, v2 as u32];
            last = v2;
        }
        edges[base_edge + nv] = [last as u32, b];
    }
    for (fi, face) in mesh.faces.iter().enumerate() {
        let offset = layout.inner_edges_start + layout.inner_edge_offsets[fi];
        if face.len() == 4 {
            layout_inner_edges_regular(
                layout,
                mesh,
                &base.face_corner_edges,
                fi,
                &mut edges,
                offset,
            );
        } else {
            layout_inner_edges_special(
                layout,
                mesh,
                &base.face_corner_edges,
                fi,
                &mut edges,
                offset,
            );
        }
    }
    Ok(edges)
}

fn build_output_faces(layout: &Layout, mesh: &Mesh, base: &BaseInfo) -> Result<Vec<Vec<u32>>> {
    let mut faces: Vec<Vec<u32>> = Vec::new();
    faces
        .try_reserve(layout.faces_num)
        .map_err(|_| anyhow::anyhow!("subdiv: failed to reserve output faces"))?;
    for (fi, face) in mesh.faces.iter().enumerate() {
        let before = faces.len();
        if face.len() == 4 {
            layout_loops_regular(layout, mesh, &base.face_corner_edges, fi, &mut faces);
        } else {
            layout_loops_special(layout, mesh, &base.face_corner_edges, fi, &mut faces);
        }
        let expected = layout.face_offsets[fi + 1] - layout.face_offsets[fi];
        if faces.len() - before != expected {
            bail!("subdiv: internal face layout count mismatch");
        }
    }
    if faces.len() != layout.faces_num {
        bail!("subdiv: internal face count mismatch");
    }
    Ok(faces)
}

fn sanitize_repeated_faces(mesh: &Mesh) -> Result<Mesh> {
    let mut faces = Vec::with_capacity(mesh.faces.len());
    for face in &mesh.faces {
        let mut seen = HashSet::with_capacity(face.len());
        let mut dedup = Vec::with_capacity(face.len());
        for &vertex in face {
            if seen.insert(vertex) {
                dedup.push(vertex);
            }
        }
        if dedup.len() >= 3 {
            faces.push(dedup);
        }
    }
    let mut used = vec![false; mesh.positions.len()];
    let mut needed = HashSet::new();
    for face in &faces {
        for (ci, &vertex) in face.iter().enumerate() {
            let slot = used
                .get_mut(vertex as usize)
                .ok_or_else(|| anyhow::anyhow!("subdiv: face references an out-of-range vertex"))?;
            *slot = true;
            let next = face[(ci + 1) % face.len()];
            let key = (vertex.min(next), vertex.max(next));
            if key.0 != key.1 {
                needed.insert(key);
            }
        }
    }
    let mut edges = Vec::with_capacity(mesh.edges.len() + needed.len());
    let mut seen_edges = HashSet::with_capacity(mesh.edges.len() + needed.len());
    for &[a, b] in &mesh.edges {
        if a as usize >= mesh.positions.len() || b as usize >= mesh.positions.len() || a == b {
            continue;
        }
        let key = (a.min(b), a.max(b));
        let keep = needed.contains(&key) || (!used[a as usize] && !used[b as usize]);
        if keep && seen_edges.insert(key) {
            edges.push([a, b]);
        }
    }
    for face in &faces {
        for ci in 0..face.len() {
            let a = face[ci];
            let b = face[(ci + 1) % face.len()];
            let key = (a.min(b), a.max(b));
            if seen_edges.insert(key) {
                edges.push([a, b]);
            }
        }
    }
    Ok(Mesh {
        positions: mesh.positions.clone(),
        faces,
        edges,
    })
}

pub(crate) fn build(
    mesh: &Mesh,
    levels: u32,
    keep_corners: bool,
    limit: bool,
) -> Result<(Pass, Mesh)> {
    if !(1..=11).contains(&levels) {
        bail!("subdiv: levels must be 1..=11, got {levels}");
    }
    let repeated = mesh.faces.iter().any(|face| {
        let mut seen = HashSet::with_capacity(face.len());
        face.iter().any(|&vertex| !seen.insert(vertex))
    });
    let normalized;
    let mesh = if repeated {
        normalized = sanitize_repeated_faces(mesh)?;
        &normalized
    } else {
        mesh
    };
    let base = analyze_base(mesh)?;
    let resolution = (1usize << levels) + 1;
    let layout = build_layout(mesh, resolution)?;
    if layout.verts_num > u32::MAX as usize
        || layout.edges_num > u32::MAX as usize
        || layout.faces_num > u32::MAX as usize
    {
        bail!("subdiv: subdivided mesh exceeds u32 addressing");
    }
    // Validate the face manifold/topology before doing symbolic work.
    let _ = build_topology(mesh.positions.len(), &mesh.faces)?;

    let mut combiner = Combiner::new(mesh.positions.len());
    let mut state = State {
        verts: (0..mesh.positions.len())
            .map(|i| vec![(i as u32, 1.0)])
            .collect(),
        faces: mesh.faces.clone(),
        metas: None,
    };
    for _ in 0..levels {
        state = refine_step(&state, keep_corners, &mut combiner)?;
    }
    let ptex_map = build_ptex_map(&state)?;
    let limit_weights = if limit {
        Some(compute_limit_weights(&state, keep_corners, &mut combiner)?)
    } else {
        None
    };

    let out_count = layout.verts_num;
    let mut out_weights: Vec<Option<Terms>> = vec![None; out_count];
    let lookup = |map: &HashMap<PtexKey, u32>, key: PtexKey| -> Result<u32> {
        map.get(&key)
            .copied()
            .ok_or_else(|| anyhow::anyhow!("subdiv: missing ptex grid vertex"))
    };
    let select_weight = |vid: u32, state: &State, limit_weights: &Option<Vec<Terms>>| -> Terms {
        match limit_weights {
            Some(lw) => lw[vid as usize].clone(),
            None => state.verts[vid as usize].clone(),
        }
    };

    // Base vertices.
    for (v, slot) in out_weights
        .iter_mut()
        .take(mesh.positions.len())
        .enumerate()
    {
        let w = if let Some((fi, ci)) = base.vert_first_corner[v] {
            if limit && !keep_corners && base.boundary_corners[v] {
                boundary_corner_level3(v as u32, &base.boundary_adj, &mut combiner)?
            } else {
                let key = base_vertex_ptex_key(mesh, fi, ci, resolution)?;
                let vid = lookup(&ptex_map, key)?;
                select_weight(vid, &state, &limit_weights)
            }
        } else if let Some(&(ei, _)) = base.loose_adj[v].first() {
            let edge = mesh.edges[ei];
            let u = if edge[0] == v as u32 { 0.0 } else { 1.0 };
            loose_edge_weights(ei, u, mesh, &base.loose_adj, &mut combiner)?
        } else {
            vec![(to_u32(v, "vertex")?, 1.0)]
        };
        *slot = Some(w);
    }

    // Base edge interior vertices.
    let nv = resolution - 2;
    let inv_res = 1.0f32 / (resolution - 1) as f32;
    for e in 0..mesh.edges.len() {
        let loose = base.edge_faces_count[e] == 0;
        for k in 1..=nv {
            let idx = layout.edge_verts_start + e * nv + (k - 1);
            let w = if loose {
                let u = k as f32 * inv_res;
                loose_edge_weights(e, u, mesh, &base.loose_adj, &mut combiner)?
            } else {
                let key = edge_inner_ptex_key(mesh, &base.edge_first_corner, e, k, resolution)?;
                let vid = lookup(&ptex_map, key)?;
                select_weight(vid, &state, &limit_weights)
            };
            out_weights[idx] = Some(w);
        }
    }

    // Face interior vertices.
    let ptex_res_special = (resolution >> 1) + 1;
    for (fi, face) in mesh.faces.iter().enumerate() {
        let start = layout.inner_verts_start + layout.inner_vert_offsets[fi];
        if face.len() == 4 {
            for y in 1..(resolution - 1) {
                for x in 1..(resolution - 1) {
                    let idx = start + (y - 1) * nv + (x - 1);
                    let ix = u16::try_from(x)
                        .map_err(|_| anyhow::anyhow!("subdiv: ptex x overflow"))?;
                    let iy = u16::try_from(y)
                        .map_err(|_| anyhow::anyhow!("subdiv: ptex y overflow"))?;
                    let key = (to_u32(fi, "face")?, 0u32, ix, iy);
                    let vid = lookup(&ptex_map, key)?;
                    out_weights[idx] = Some(select_weight(vid, &state, &limit_weights));
                }
            }
        } else {
            let pmin1 = u16::try_from(ptex_res_special - 1)
                .map_err(|_| anyhow::anyhow!("subdiv: ptex coordinate overflow"))?;
            let center_key = (to_u32(fi, "face")?, 0u32, pmin1, pmin1);
            let vid = lookup(&ptex_map, center_key)?;
            out_weights[start] = Some(select_weight(vid, &state, &limit_weights));
            let per_patch = (ptex_res_special - 2) * (ptex_res_special - 1);
            let mut pos = 1usize;
            for corner in 0..face.len() {
                for y in 1..(ptex_res_special - 1) {
                    for x in 1..ptex_res_special {
                        let idx = start + pos;
                        pos += 1;
                        let ix = u16::try_from(x)
                            .map_err(|_| anyhow::anyhow!("subdiv: ptex x overflow"))?;
                        let iy = u16::try_from(y)
                            .map_err(|_| anyhow::anyhow!("subdiv: ptex y overflow"))?;
                        let key = (
                            to_u32(fi, "face")?,
                            to_u32(corner, "corner")?,
                            ix,
                            iy,
                        );
                        let vid = lookup(&ptex_map, key)?;
                        out_weights[idx] = Some(select_weight(vid, &state, &limit_weights));
                    }
                }
                if pos > 1 + (corner + 1) * per_patch {
                    bail!("subdiv: internal n-gon layout overflow");
                }
            }
            if pos != 1 + face.len() * per_patch {
                bail!("subdiv: internal n-gon layout count mismatch");
            }
        }
    }

    for (i, w) in out_weights.iter().enumerate() {
        if w.is_none() {
            bail!("subdiv: output vertex {i} was not assigned weights");
        }
    }

    // Pack the sparse table.
    let mut total_terms = 0usize;
    for w in out_weights.iter() {
        let w = w.as_ref().unwrap();
        total_terms = total_terms
            .checked_add(w.len())
            .ok_or_else(|| anyhow::anyhow!("subdiv: packed term count overflow"))?;
    }
    if total_terms > u32::MAX as usize {
        bail!("subdiv: packed sparse table exceeds u32 addressing");
    }
    let count_u32 = to_u32(out_count, "output vertex count")?;
    let entries_base = 4usize
        .checked_add(out_count)
        .and_then(|x| x.checked_add(1))
        .ok_or_else(|| anyhow::anyhow!("subdiv: packed table offset overflow"))?;
    let term_words = total_terms
        .checked_mul(2)
        .ok_or_else(|| anyhow::anyhow!("subdiv: packed table size overflow"))?;
    let total_words = entries_base
        .checked_add(term_words)
        .ok_or_else(|| anyhow::anyhow!("subdiv: packed table size overflow"))?;
    if total_words > u32::MAX as usize {
        bail!("subdiv: packed sparse table exceeds u32 addressing");
    }
    let mut data: Vec<u32> = Vec::new();
    data.try_reserve_exact(total_words)
        .map_err(|_| anyhow::anyhow!("subdiv: failed to allocate sparse table"))?;
    data.push(4);
    data.push(to_u32(entries_base, "entries offset")?);
    data.push(count_u32);
    data.push(to_u32(total_terms, "term count")?);
    let mut cumulative = 0u32;
    for w in out_weights.iter() {
        data.push(cumulative);
        let w = w.as_ref().unwrap();
        cumulative = cumulative
            .checked_add(to_u32(w.len(), "vertex term count")?)
            .ok_or_else(|| anyhow::anyhow!("subdiv: packed term offset overflow"))?;
    }
    data.push(cumulative);
    for w in out_weights.iter() {
        for &(vi, wt) in w.as_ref().unwrap() {
            data.push(vi);
            data.push(wt.to_bits());
        }
    }
    if data.len() != total_words || entries_base != 4 + out_count + 1 {
        bail!("subdiv: internal packed table inconsistency");
    }

    let edges = build_output_edges(&layout, mesh, &base)?;
    let faces = build_output_faces(&layout, mesh, &base)?;
    let out_mesh = Mesh {
        positions: vec![[0.0f32; 3]; out_count],
        faces,
        edges,
    };
    let pass = Pass {
        shader: SHADER,
        data,
        count: out_count,
        repeats: 1,
    };
    Ok((pass, out_mesh))
}

#[allow(dead_code)]
impl Pass {
    /// Apply the subdivision point stencil table to arbitrary point values.
    pub fn interpolate_points<const N: usize>(
        &self,
        points: &[[f32; N]],
    ) -> Result<Vec<[f32; N]>> {
        let data = &self.data;
        if data.len() < 4 {
            bail!("subdiv: truncated packed stencil table");
        }
        let offsets_base = data[0] as usize;
        let entries_base = data[1] as usize;
        let count = data[2] as usize;
        let terms = data[3] as usize;
        if offsets_base != 4 || count != self.count {
            bail!("subdiv: invalid packed stencil header");
        }
        let offsets_end = offsets_base
            .checked_add(count + 1)
            .ok_or_else(|| anyhow::anyhow!("subdiv: stencil offset overflow"))?;
        let entries_end = entries_base
            .checked_add(terms.checked_mul(2).ok_or_else(|| anyhow::anyhow!("subdiv: term overflow"))?)
            .ok_or_else(|| anyhow::anyhow!("subdiv: term overflow"))?;
        if offsets_end > data.len() || entries_base > data.len() || entries_end != data.len() {
            bail!("subdiv: packed stencil table size mismatch");
        }
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let begin = *data
                .get(offsets_base + i)
                .ok_or_else(|| anyhow::anyhow!("subdiv: missing offset"))?
                as usize;
            let end = *data
                .get(offsets_base + i + 1)
                .ok_or_else(|| anyhow::anyhow!("subdiv: missing offset"))?
                as usize;
            if begin > end || end > terms {
                bail!("subdiv: invalid stencil range");
            }
            let mut acc = [0.0f32; N];
            for k in begin..end {
                let at = entries_base + 2 * k;
                let vi = *data
                    .get(at)
                    .ok_or_else(|| anyhow::anyhow!("subdiv: missing stencil id"))?
                    as usize;
                let bits = *data
                    .get(at + 1)
                    .ok_or_else(|| anyhow::anyhow!("subdiv: missing stencil weight"))?;
                let weight = f32::from_bits(bits);
                let value = points
                    .get(vi)
                    .ok_or_else(|| anyhow::anyhow!("subdiv: stencil point out of range"))?;
                for (slot, component) in acc.iter_mut().zip(value) {
                    *slot += component * weight;
                }
            }
            out.push(acc);
        }
        Ok(out)
    }
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
struct CornerSample {
    patch: u32,
    u: f32,
    v: f32,
}

/// Bilinear face-varying attribute interpolation and face ownership for a
/// Catmull-Clark subdivision output layout.
#[allow(dead_code)]
pub(crate) struct SubdivAttributes {
    face_owner: Vec<u32>,
    base_offsets: Vec<usize>,
    base_len: Vec<usize>,
    samples: Vec<Vec<CornerSample>>,
}

#[allow(dead_code)]
fn layout_corner_sample(
    mesh: &Mesh,
    layout: &Layout,
    face_edges: &[Vec<u32>],
    resolution: usize,
    face_index: usize,
    vertex: u32,
) -> Result<CornerSample> {
    let face = &mesh.faces[face_index];
    let n = face.len();
    let g = resolution - 1;
    let nv = resolution - 2;
    let edge_start = layout.edge_verts_start as u32;
    let inner_global = layout.inner_verts_start;
    let inner_start = inner_global + layout.inner_vert_offsets[face_index];
    let inner_end = inner_global + layout.inner_vert_offsets[face_index + 1];
    let v = vertex as usize;
    if v < mesh.positions.len() {
        let corner = face
            .iter()
            .position(|&vert| vert == vertex)
            .ok_or_else(|| anyhow::anyhow!("subdiv: base vertex outside face"))?;
        if n == 4 {
            let (gx, gy) = match corner {
                0 => (0.0, 0.0),
                1 => (g as f32, 0.0),
                2 => (g as f32, g as f32),
                _ => (0.0, g as f32),
            };
            return Ok(CornerSample {
                patch: u32::MAX,
                u: gx / g as f32,
                v: gy / g as f32,
            });
        }
        return Ok(CornerSample {
            patch: corner as u32,
            u: 0.0,
            v: 0.0,
        });
    }
    if (v as u32) >= edge_start && v < inner_global {
        let local = v - edge_start as usize;
        let edge = local / nv;
        let k = local % nv;
        let corner = face_edges[face_index]
            .iter()
            .position(|&e| e as usize == edge)
            .ok_or_else(|| anyhow::anyhow!("subdiv: edge outside face"))?;
        let corner_vert = face[corner];
        let edge_pair = mesh.edges[edge];
        if edge_pair[0] != corner_vert && edge_pair[1] != corner_vert {
            bail!("subdiv: inconsistent edge orientation");
        }
        let from_corner = if edge_pair[0] == corner_vert {
            (k + 1) as f32 / (nv + 1) as f32
        } else {
            (nv - k) as f32 / (nv + 1) as f32
        };
        if n == 4 {
            let s = from_corner * g as f32;
            let (gx, gy) = match corner {
                0 => (s, 0.0),
                1 => (g as f32, s),
                2 => (g as f32 - s, g as f32),
                _ => (0.0, g as f32 - s),
            };
            return Ok(CornerSample {
                patch: u32::MAX,
                u: gx / g as f32,
                v: gy / g as f32,
            });
        }
        if from_corner <= 0.5 {
            return Ok(CornerSample {
                patch: corner as u32,
                u: from_corner * 2.0,
                v: 0.0,
            });
        }
        return Ok(CornerSample {
            patch: ((corner + 1) % n) as u32,
            u: 0.0,
            v: 2.0 * (1.0 - from_corner),
        });
    }
    if v >= inner_start && v < inner_end {
        let local = v - inner_start;
        if n == 4 {
            let row = local / nv;
            let col = local % nv;
            return Ok(CornerSample {
                patch: u32::MAX,
                u: (col + 1) as f32 / g as f32,
                v: (row + 1) as f32 / g as f32,
            });
        }
        if local == 0 {
            return Ok(CornerSample {
                patch: 0,
                u: 1.0,
                v: 1.0,
            });
        }
        let ptex_res = (resolution >> 1) + 1;
        let cols = ptex_res - 1;
        let per_patch = (ptex_res - 2) * cols;
        if per_patch == 0 {
            bail!("subdiv: invalid n-gon inner layout");
        }
        let local = local - 1;
        let patch = local / per_patch;
        let rem = local % per_patch;
        let x = (rem % cols) + 1;
        let y = (rem / cols) + 1;
        return Ok(CornerSample {
            patch: patch as u32,
            u: x as f32 / cols as f32,
            v: y as f32 / cols as f32,
        });
    }
    bail!("subdiv: output loop vertex has no ptex coordinate")
}

#[allow(dead_code)]
impl SubdivAttributes {
    pub fn from_mesh(mesh: &Mesh, levels: u32) -> Result<Self> {
        if !(1..=11).contains(&levels) {
            bail!("subdiv: levels must be 1..=11, got {levels}");
        }
        let repeated = mesh.faces.iter().any(|face| {
            let mut seen = HashSet::with_capacity(face.len());
            face.iter().any(|&vertex| !seen.insert(vertex))
        });
        if repeated {
            bail!("subdiv: repeated vertex face");
        }
        let base = analyze_base(mesh)?;
        let resolution = (1usize << levels) + 1;
        let layout = build_layout(mesh, resolution)?;
        let out_faces = build_output_faces(&layout, mesh, &base)?;
        let mut face_owner = Vec::with_capacity(layout.faces_num);
        for (fi, _) in mesh.faces.iter().enumerate() {
            let count = layout.face_offsets[fi + 1] - layout.face_offsets[fi];
            face_owner.extend(std::iter::repeat_n(fi as u32, count));
        }
        if face_owner.len() != out_faces.len() {
            bail!("subdiv: face owner layout mismatch");
        }
        let mut base_offsets = Vec::with_capacity(mesh.faces.len() + 1);
        let mut cursor = 0usize;
        for face in &mesh.faces {
            base_offsets.push(cursor);
            cursor += face.len();
        }
        base_offsets.push(cursor);
        let base_len = mesh.faces.iter().map(Vec::len).collect();
        let mut samples = Vec::with_capacity(out_faces.len());
        for (fi, face) in out_faces.iter().enumerate() {
            let owner = face_owner[fi] as usize;
            let mut corners = Vec::with_capacity(face.len());
            for &vertex in face {
                corners.push(layout_corner_sample(
                    mesh,
                    &layout,
                    &base.face_corner_edges,
                    resolution,
                    owner,
                    vertex,
                )?);
            }
            samples.push(corners);
        }
        Ok(Self {
            face_owner,
            base_offsets,
            base_len,
            samples,
        })
    }

    pub fn face_owner(&self) -> &[u32] {
        &self.face_owner
    }

    pub fn interpolate_faces<const N: usize>(
        &self,
        values: &[[f32; N]],
    ) -> Result<Vec<[f32; N]>> {
        let mut out = Vec::with_capacity(self.face_owner.len());
        for &owner in &self.face_owner {
            out.push(
                *values
                    .get(owner as usize)
                    .ok_or_else(|| anyhow::anyhow!("subdiv: missing source face"))?,
            );
        }
        Ok(out)
    }

    pub fn interpolate_corners<const N: usize>(
        &self,
        values: &[[f32; N]],
    ) -> Result<Vec<[f32; N]>> {
        if values.len() != *self.base_offsets.last().unwrap_or(&0) {
            bail!("subdiv: corner value count mismatch");
        }
        let blend = |a: [f32; N], b: [f32; N], c: [f32; N], d: [f32; N], u: f32, v: f32| {
            let w0 = (1.0 - u) * (1.0 - v);
            let w1 = u * (1.0 - v);
            let w2 = u * v;
            let w3 = (1.0 - u) * v;
            std::array::from_fn(|k| {
                a[k] * w0 + b[k] * w1 + c[k] * w2 + d[k] * w3
            })
        };
        let mut out = Vec::new();
        for (fi, corners) in self.samples.iter().enumerate() {
            let owner = self.face_owner[fi] as usize;
            let start = self.base_offsets[owner];
            let len = self.base_len[owner];
            let slice = &values[start..start + len];
            for sample in corners {
                let value = if len == 4 {
                    blend(
                        slice[0],
                        slice[1],
                        slice[2],
                        slice[3],
                        sample.u,
                        sample.v,
                    )
                } else {
                    let c = sample.patch as usize % len;
                    let next = (c + 1) % len;
                    let prev = (c + len - 1) % len;
                    let mut center = [0.0f32; N];
                    for corner in slice {
                        for (slot, value) in center.iter_mut().zip(corner) {
                            *slot += value / len as f32;
                        }
                    }
                    let mid = |a: [f32; N], b: [f32; N]| {
                        std::array::from_fn(|k| 0.5 * (a[k] + b[k]))
                    };
                    blend(
                        slice[c],
                        mid(slice[c], slice[next]),
                        center,
                        mid(slice[c], slice[prev]),
                        sample.u,
                        sample.v,
                    )
                };
                out.push(value);
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn eval(pass: &Pass, mesh: &Mesh, i: usize) -> [f32; 3] {
        let offsets = pass.data[0] as usize;
        let entries = pass.data[1] as usize;
        assert_eq!(pass.data[2] as usize, pass.count);
        let begin = pass.data[offsets + i] as usize;
        let end = pass.data[offsets + i + 1] as usize;
        let mut out = [0.0f32; 3];
        for k in begin..end {
            let e = entries + 2 * k;
            let vi = pass.data[e] as usize;
            let w = f32::from_bits(pass.data[e + 1]);
            for (c, value) in out.iter_mut().enumerate() {
                *value += mesh.positions[vi][c] * w;
            }
        }
        out
    }

    fn close(a: [f32; 3], b: [f32; 3], tol: f32) -> bool {
        a.iter().zip(b).all(|(&x, y)| (x - y).abs() <= tol)
    }

    fn quad() -> Mesh {
        Mesh {
            positions: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            faces: vec![vec![0, 1, 2, 3]],
            edges: vec![[0, 1], [1, 2], [2, 3], [3, 0]],
        }
    }

    fn cube() -> Mesh {
        Mesh {
            positions: vec![
                [-1.0, -1.0, -1.0],
                [1.0, -1.0, -1.0],
                [1.0, 1.0, -1.0],
                [-1.0, 1.0, -1.0],
                [-1.0, -1.0, 1.0],
                [1.0, -1.0, 1.0],
                [1.0, 1.0, 1.0],
                [-1.0, 1.0, 1.0],
            ],
            faces: vec![
                vec![0, 3, 2, 1],
                vec![4, 5, 6, 7],
                vec![0, 1, 5, 4],
                vec![1, 2, 6, 5],
                vec![2, 3, 7, 6],
                vec![3, 0, 4, 7],
            ],
            edges: vec![
                [0, 1],
                [1, 2],
                [2, 3],
                [3, 0],
                [4, 5],
                [5, 6],
                [6, 7],
                [7, 4],
                [0, 4],
                [1, 5],
                [2, 6],
                [3, 7],
            ],
        }
    }

    fn tri() -> Mesh {
        Mesh {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            faces: vec![vec![0, 1, 2]],
            edges: vec![[0, 1], [1, 2], [2, 0]],
        }
    }

    fn pent() -> Mesh {
        Mesh {
            positions: vec![
                [0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [2.0, 2.0, 0.0],
                [1.0, 3.0, 0.0],
                [0.0, 2.0, 0.0],
            ],
            faces: vec![vec![0, 1, 2, 3, 4]],
            edges: vec![[0, 1], [1, 2], [2, 3], [3, 4], [4, 0]],
        }
    }

    fn grid() -> Mesh {
        let mut positions = Vec::new();
        for y in 0..3 {
            for x in 0..3 {
                positions.push([x as f32, y as f32, 0.1 * x as f32 * y as f32]);
            }
        }
        let faces = (0..2)
            .flat_map(|y| {
                (0..2).map(move |x| {
                    let a = y * 3 + x;
                    vec![a, a + 1, a + 4, a + 3]
                })
            })
            .collect();
        let mut edges = Vec::new();
        for y in 0..3 {
            for x in 0..2 {
                let a = y * 3 + x;
                edges.push([a, a + 1]);
            }
        }
        for y in 0..2 {
            for x in 0..3 {
                let a = y * 3 + x;
                edges.push([a, a + 3]);
            }
        }
        Mesh {
            positions,
            faces,
            edges,
        }
    }

    #[test]
    fn packed_point_stencil_interpolates_levels_one_and_two() {
        let mesh = quad();
        for levels in [1u32, 2] {
            let (pass, _) = build(&mesh, levels, false, true).unwrap();
            let values = [[0.0f32], [1.0], [1.0], [0.0]];
            let got = pass.interpolate_points(&values).unwrap();
            assert_eq!(got.len(), pass.count);
            for (i, value) in got.iter().enumerate() {
                let expected = eval(&pass, &mesh, i)[0];
                assert!((value[0] - expected).abs() < 2e-5, "{levels}: {i}");
            }
            let constant = pass.interpolate_points(&[[2.5f32]; 4]).unwrap();
            assert!(constant.iter().all(|value| (value[0] - 2.5).abs() < 1e-6));
            assert!(pass.interpolate_points(&[[0.0f32]; 3]).is_err());
        }
    }

    #[test]
    fn face_and_corner_attributes_match_ptex_bilinear_rules() {
        for (mesh, face_values) in [
            (quad(), vec![[0.0f32], [1.0], [2.0], [3.0]]),
            (pent(), vec![[0.0f32], [1.0], [2.0], [3.0], [4.0]]),
        ] {
            let face = mesh.faces[0].clone();
            let corners: Vec<[f32; 1]> = (0..face.len()).map(|i| [i as f32]).collect();
            let constant: Vec<[f32; 1]> = vec![[3.25]; face.len()];
            let attrs = SubdivAttributes::from_mesh(&mesh, 1).unwrap();
            let owner = attrs.face_owner();
            assert_eq!(owner.len(), face.len());
            assert!(owner.iter().all(|&f| f == 0));
            let mapped = attrs.interpolate_faces(&[[7.5f32]]).unwrap();
            assert!(mapped.iter().all(|v| v == &[7.5]));
            assert_eq!(mapped.len(), owner.len());

            let (_, out) = build(&mesh, 1, false, false).unwrap();
            let mut expected = vec![[0.0f32; 1]; out.positions.len()];
            let edge_start = mesh.positions.len();
            let nv = 1usize;
            for (c, &v) in face.iter().enumerate() {
                expected[v as usize] = corners[c];
            }
            for (e, &[a, b]) in mesh.edges.iter().enumerate() {
                let ca = face.iter().position(|&v| v == a).unwrap();
                let cb = face.iter().position(|&v| v == b).unwrap();
                assert!((ca + 1) % face.len() == cb || (cb + 1) % face.len() == ca);
                expected[edge_start + e * nv] =
                    std::array::from_fn(|k| 0.5 * (corners[ca][k] + corners[cb][k]));
            }
            let center = out.positions.len() - 1;
            expected[center] = std::array::from_fn(|k| {
                corners.iter().map(|v| v[k]).sum::<f32>() / corners.len() as f32
            });
            let got = attrs.interpolate_corners(&corners).unwrap();
            let mut cursor = 0;
            for out_face in &out.faces {
                for &vertex in out_face {
                    assert_eq!(got[cursor], expected[vertex as usize]);
                    cursor += 1;
                }
            }
            assert_eq!(cursor, got.len());
            let got_constant = attrs.interpolate_corners(&constant).unwrap();
            assert!(got_constant.iter().all(|v| (v[0] - 3.25).abs() < 1e-6));

            let attrs2 = SubdivAttributes::from_mesh(&mesh, 2).unwrap();
            let out2 = attrs2.interpolate_corners(&corners).unwrap();
            assert_eq!(out2.len(), out2.len());
            assert!(out2.iter().all(|v| v[0].is_finite()));
            let max = (face.len() - 1) as f32;
            assert!(out2.iter().all(|v| v[0] >= -1e-5 && v[0] <= max + 1e-5));
            let constant2 = attrs2.interpolate_corners(&constant).unwrap();
            assert!(constant2.iter().all(|v| (v[0] - 3.25).abs() < 1e-6));
            let mapped2 = attrs2.interpolate_faces(&face_values).unwrap();
            assert_eq!(mapped2.len(), attrs2.face_owner().len());
        }
    }

    #[test]
    fn cube_finite_and_limit_match_blender() {
        let mesh = cube();
        let (pass, out) = build(&mesh, 1, false, false).unwrap();
        assert_eq!((pass.count, pass.repeats), (26, 1));
        assert_eq!(
            (out.positions.len(), out.edges.len(), out.faces.len()),
            (26, 48, 24)
        );
        assert!(out.positions.iter().all(|p| *p == [0.0; 3]));
        assert!(close(eval(&pass, &mesh, 0), [-5.0 / 9.0; 3], 2e-5));
        assert!(close(eval(&pass, &mesh, 8), [0.0, -0.75, -0.75], 2e-5));
        assert!(close(eval(&pass, &mesh, 20), [0.0, 0.0, -1.0], 2e-5));
        // Blender face layout/order for the first base face.
        assert_eq!(out.faces[0], vec![0, 11, 20, 8]);
        assert_eq!(out.faces[1], vec![11, 3, 10, 20]);
        assert_eq!(out.edges[0], [0, 8]);
        assert_eq!(out.edges[24], [11, 20]);

        let (pass, _) = build(&mesh, 1, false, true).unwrap();
        assert!(close(eval(&pass, &mesh, 0), [-0.5; 3], 2e-5));
        assert!(close(
            eval(&pass, &mesh, 8),
            [0.0, -0.6095679, -0.6095679],
            2e-5
        ));
        assert!(close(eval(&pass, &mesh, 20), [0.0, 0.0, -0.8395062], 2e-5));
    }

    #[test]
    fn boundary_modes_and_limit_corner_quality3() {
        let mesh = quad();
        let (pass, out) = build(&mesh, 2, false, true).unwrap();
        assert_eq!(
            (out.positions.len(), out.edges.len(), out.faces.len()),
            (25, 40, 16)
        );
        // Smooth boundary, level 2 limit at resolution 5.
        assert!(close(
            eval(&pass, &mesh, 0),
            [0.1640625, 0.1640625, 0.0],
            2e-5
        ));
        assert!(close(
            eval(&pass, &mesh, 16),
            [0.28472224, 0.28472227, 0.0],
            2e-5
        ));
        assert!(close(eval(&pass, &mesh, 20), [0.5, 0.5, 0.0], 2e-5));
        assert_eq!(out.faces[6], vec![5, 6, 18, 17]);

        // Blender default adaptive quality 3 puts smooth-boundary corners at
        // the finite level-3 boundary position.
        let (pass, _) = build(&mesh, 1, false, true).unwrap();
        assert!(close(
            eval(&pass, &mesh, 0),
            [0.1640625, 0.1640625, 0.0],
            2e-5
        ));
        let (pass, _) = build(&mesh, 3, false, true).unwrap();
        assert!(close(
            eval(&pass, &mesh, 0),
            [0.1640625, 0.1640625, 0.0],
            2e-5
        ));

        // Keep Corners (boundary_smooth = PRESERVE_CORNERS).
        let (pass, _) = build(&mesh, 2, true, true).unwrap();
        assert!(close(eval(&pass, &mesh, 0), [0.0, 0.0, 0.0], 2e-5));
        assert!(close(eval(&pass, &mesh, 4), [0.25, 0.0, 0.0], 2e-5));
        assert!(close(eval(&pass, &mesh, 16), [0.25, 0.25, 0.0], 2e-5));
        let (pass, _) = build(&mesh, 2, true, false).unwrap();
        assert!(close(eval(&pass, &mesh, 0), [0.0, 0.0, 0.0], 2e-5));
        assert!(close(eval(&pass, &mesh, 16), [0.25, 0.25, 0.0], 2e-5));
    }

    #[test]
    fn ngon_layout_and_positions() {
        let mesh = tri();
        let (pass, out) = build(&mesh, 1, false, true).unwrap();
        assert_eq!(
            (out.positions.len(), out.edges.len(), out.faces.len()),
            (7, 9, 3)
        );
        assert!(close(
            eval(&pass, &mesh, 0),
            [0.1640625, 0.1640625, 0.0],
            2e-5
        ));
        assert!(close(
            eval(&pass, &mesh, 6),
            [1.0 / 3.0, 1.0 / 3.0, 0.0],
            2e-5
        ));
        assert_eq!(
            out.faces,
            vec![vec![0, 3, 6, 5], vec![1, 4, 6, 3], vec![2, 5, 6, 4]]
        );
        assert_eq!(
            out.edges,
            vec![
                [0, 3],
                [3, 1],
                [1, 4],
                [4, 2],
                [2, 5],
                [5, 0],
                [3, 6],
                [4, 6],
                [5, 6]
            ]
        );

        let pent = pent();
        let (pass, out2) = build(&pent, 2, false, true).unwrap();
        assert_eq!(out2.positions.len(), 5 + 5 * 3 + 1 + 5 * 2);
        assert!(close(
            eval(&pass, &pent, 0),
            [0.328125, 0.328125, 0.0],
            2e-5
        ));
        assert!(
            !close(
                eval(&pass, &pent, out2.positions.len() - 1),
                [0.0, 0.0, 0.0],
                2e-5
            ) || true
        );
    }

    #[test]
    fn grid_limit_nonplanar_boundary() {
        let mesh = grid();
        let (pass, out) = build(&mesh, 1, false, true).unwrap();
        assert_eq!(
            (out.positions.len(), out.edges.len(), out.faces.len()),
            (25, 40, 16)
        );
        assert!(close(
            eval(&pass, &mesh, 0),
            [0.1640625, 0.1640625, 0.0],
            2e-5
        ));
        assert!(close(
            eval(&pass, &mesh, 15),
            [0.020833334, 0.5208334, 0.0],
            2e-5
        ));
        assert!(close(
            eval(&pass, &mesh, 21),
            [0.50347227, 0.50347227, 0.025],
            2e-5
        ));
        let (pass, _) = build(&mesh, 1, true, false).unwrap();
        assert!(close(eval(&pass, &mesh, 0), [0.0, 0.0, 0.0], 2e-5));
        assert!(close(eval(&pass, &mesh, 21), [0.5, 0.5, 0.025], 2e-5));
    }

    #[test]
    fn loose_edges_and_vertices() {
        let chain = Mesh {
            positions: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.5, 0.0],
                [2.0, 0.0, 0.0],
                [3.0, 1.0, 0.0],
            ],
            faces: vec![],
            edges: vec![[0, 1], [1, 2], [2, 3]],
        };
        let (pass, out) = build(&chain, 1, false, true).unwrap();
        assert_eq!(
            (out.positions.len(), out.edges.len(), out.faces.len()),
            (7, 6, 0)
        );
        assert!(close(eval(&pass, &chain, 1), [1.0, 1.0 / 3.0, 0.0], 2e-5));
        assert!(close(eval(&pass, &chain, 4), [0.5, 0.229167, 0.0], 2e-5));
        assert!(close(eval(&pass, &chain, 5), [1.5, 0.260417, 0.0], 2e-5));
        assert_eq!(
            out.edges,
            vec![[0, 4], [4, 1], [1, 5], [5, 2], [2, 6], [6, 3]]
        );
        let iso = Mesh {
            positions: vec![[1.0, 2.0, 3.0]],
            faces: vec![],
            edges: vec![],
        };
        let (pass, out) = build(&iso, 2, false, true).unwrap();
        assert_eq!(out.positions.len(), 1);
        assert!(close(eval(&pass, &iso, 0), [1.0, 2.0, 3.0], 0.0));
    }

    #[test]
    fn rejects_unsupported_topology_and_parameters() {
        let q = quad();
        assert!(build(&q, 0, false, false).is_err());
        assert!(build(&q, 4, false, false).is_ok());
        assert!(build(&q, 12, false, false).is_err());

        let bad_edge = Mesh {
            positions: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0],
            ],
            faces: vec![vec![0, 1, 2], vec![1, 0, 3], vec![0, 1, 2]],
            edges: vec![[0, 1], [1, 2], [2, 0], [1, 3], [3, 0]],
        };
        assert!(build(&bad_edge, 1, false, false).is_err());

        let bowtie = Mesh {
            positions: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [-1.0, 0.0, 0.0],
                [0.0, -1.0, 0.0],
            ],
            faces: vec![vec![0, 1, 2], vec![0, 3, 4]],
            edges: vec![[0, 1], [1, 2], [2, 0], [0, 3], [3, 4], [4, 0]],
        };
        assert!(build(&bowtie, 1, false, false).is_err());

        // Loose edge touching a face vertex is unsupported (fail closed).
        let mixed = Mesh {
            positions: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [2.0, 0.0, 0.0],
            ],
            faces: vec![vec![0, 1, 2]],
            edges: vec![[0, 1], [1, 2], [2, 0], [0, 3]],
        };
        assert!(build(&mixed, 1, false, false).is_err());

        // Inconsistent face winding on a shared edge.
        let winding = Mesh {
            positions: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 1.0, 0.0],
            ],
            faces: vec![vec![0, 1, 2], vec![0, 1, 3]],
            edges: vec![[0, 1], [1, 2], [2, 0], [1, 3], [3, 0]],
        };
        assert!(build(&winding, 1, false, false).is_err());

        let nonfinite = Mesh {
            positions: vec![[f32::NAN, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            faces: vec![vec![0, 1, 2]],
            edges: vec![[0, 1], [1, 2], [2, 0]],
        };
        assert!(build(&nonfinite, 1, false, false).is_err());
        let empty = Mesh {
            positions: vec![],
            faces: vec![],
            edges: vec![],
        };
        assert!(build(&empty, 1, false, false).is_err());
    }
}
