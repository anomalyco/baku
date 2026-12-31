use crate::det::DetHashMap;

use crate::{Engine, Mesh, Result, Topology, Vec2, Vec4, anyhow, check_size, ensure, gather};

const WGSL: &str = r#"
@group(0) @binding(0) var<storage, read> src_pos: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> src_uv: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> st_off: array<u32>;
@group(0) @binding(3) var<storage, read> st_id: array<u32>;
@group(0) @binding(4) var<storage, read> st_w: array<f32>;
@group(0) @binding(5) var<storage, read_write> dst_pos: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> dst_uv: array<vec2<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= arrayLength(&dst_pos)) {
        return;
    }
    let start = st_off[i];
    let end = st_off[i + 1u];
    var p = vec4<f32>(0.0);
    var uv = vec2<f32>(0.0);
    for (var k = start; k < end; k = k + 1u) {
        let id = st_id[k];
        let w = st_w[k];
        p = p + src_pos[id] * w;
        uv = uv + src_uv[id] * w;
    }
    p.w = 1.0;
    dst_pos[i] = p;
    dst_uv[i] = uv;
}
"#;

const SHARPNESS_INFINITE: f32 = 10.0;

pub type EdgeCrease = (u32, u32, f32);

fn crease_to_sharpness(crease: f32) -> f32 {
    if !crease.is_finite() || crease <= 0.0 {
        0.0
    } else if crease >= 1.0 {
        SHARPNESS_INFINITE
    } else {
        crease * crease * SHARPNESS_INFINITE
    }
}

fn decrement_sharpness(s: f32) -> f32 {
    if s <= 0.0 {
        0.0
    } else if s >= SHARPNESS_INFINITE {
        SHARPNESS_INFINITE
    } else if s > 1.0 {
        s - 1.0
    } else {
        0.0
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum VertexRule {
    Smooth,
    Crease,
    Corner,
}

fn vertex_rule(sharp_count: usize) -> VertexRule {
    match sharp_count {
        0 | 1 => VertexRule::Smooth,
        2 => VertexRule::Crease,
        _ => VertexRule::Corner,
    }
}

#[derive(Clone, Debug)]
pub struct Subsurf {
    pub levels: u32,
    pub simple: bool,
}

struct EdgeRec {
    a: u32,
    b: u32,
    f0: u32,
    f1: u32,
    face_count: u32,
    first_forward: bool,
    flipped: bool,
}

struct Plan {
    offsets: Vec<u32>,
    ids: Vec<u32>,
    weights: Vec<f32>,
    topology: Topology,
    face_owner: Vec<u32>,
    vertex_count: usize,
    sharp_edges: Vec<EdgeCrease>,
}

fn edge_key(a: u32, b: u32) -> (u32, u32) {
    if a < b { (a, b) } else { (b, a) }
}

fn add_contrib(atom: &mut Vec<(u32, f32)>, id: u32, w: f32) {
    atom.push((id, w));
}

fn normalize_atom(mut atom: Vec<(u32, f32)>) -> Vec<(u32, f32)> {
    atom.sort_unstable_by_key(|&(id, _)| id);
    atom.dedup_by(|next, previous| {
        if next.0 != previous.0 {
            return false;
        }
        previous.1 += next.1;
        true
    });
    atom
}

fn blend_atoms(a: &[(u32, f32)], wa: f32, b: &[(u32, f32)], wb: f32) -> Vec<(u32, f32)> {
    let mut atom = Vec::with_capacity(a.len() + b.len());
    for &(id, w) in a {
        add_contrib(&mut atom, id, wa * w);
    }
    for &(id, w) in b {
        add_contrib(&mut atom, id, wb * w);
    }
    normalize_atom(atom)
}

fn smooth_vertex_atom(
    v: u32,
    faces: &[&[u32]],
    edges: &[EdgeRec],
    inc_edges: &[u32],
    inc_faces: &[u32],
) -> Result<Vec<(u32, f32)>> {
    if inc_faces.is_empty() {
        return Ok(vec![(v, 1.0)]);
    }
    let mut a: Vec<(u32, f32)> = Vec::new();
    let n = inc_edges.len();
    let n_f = n as f32;
    let nf_f = inc_faces.len() as f32;
    add_contrib(&mut a, v, (n_f - 3.0) / n_f);
    for &fi in inc_faces {
        let face = faces
            .get(fi as usize)
            .ok_or_else(|| anyhow!("subsurf: invalid face"))?;
        let w = 1.0 / (n_f * nf_f * face.len() as f32);
        for &u in face.iter() {
            add_contrib(&mut a, u, w);
        }
    }
    let w_edge = 1.0 / (n_f * n_f);
    for &ei in inc_edges {
        let ed = edges
            .get(ei as usize)
            .ok_or_else(|| anyhow!("subsurf: invalid edge"))?;
        add_contrib(&mut a, ed.a, w_edge);
        add_contrib(&mut a, ed.b, w_edge);
    }
    Ok(normalize_atom(a))
}

fn append_composed(
    atom: &[(u32, f32)],
    cur_off: &[u32],
    cur_ids: &[u32],
    cur_w: &[f32],
    new_off: &mut Vec<u32>,
    new_ids: &mut Vec<u32>,
    new_w: &mut Vec<f32>,
) -> Result<()> {
    let mut entries: Vec<(u32, f32)> = Vec::new();
    for &(old_v, aw) in atom {
        let ov = old_v as usize;
        let start = *cur_off
            .get(ov)
            .ok_or_else(|| anyhow!("subsurf: invalid stencil offset"))?
            as usize;
        let end = *cur_off
            .get(ov + 1)
            .ok_or_else(|| anyhow!("subsurf: invalid stencil offset"))? as usize;
        ensure!(
            end <= cur_ids.len() && end <= cur_w.len(),
            "subsurf: invalid stencil range"
        );
        for k in start..end {
            let id = *cur_ids
                .get(k)
                .ok_or_else(|| anyhow!("subsurf: invalid stencil id"))?;
            let cw = *cur_w
                .get(k)
                .ok_or_else(|| anyhow!("subsurf: invalid stencil weight"))?;
            entries.push((id, aw * cw));
        }
    }
    entries.sort_unstable_by_key(|&(id, _)| id);
    let start = new_ids.len();
    for (id, w) in entries {
        if new_ids.len() != start && new_ids.last() == Some(&id) {
            *new_w.last_mut().unwrap() += w;
        } else {
            ensure!(
                new_ids
                    .len()
                    .checked_add(1)
                    .and_then(|n| u32::try_from(n).ok())
                    .is_some(),
                "subsurf: stencil table index overflow"
            );
            new_ids.push(id);
            new_w.push(w);
        }
    }
    new_off.push(new_ids.len() as u32);
    Ok(())
}

fn validate_topology(t: &Topology) -> Result<()> {
    ensure!(!t.face_offsets.is_empty(), "subsurf: missing face offsets");
    ensure!(
        t.face_offsets[0] == 0,
        "subsurf: face offsets must start at zero"
    );
    let last = *t
        .face_offsets
        .last()
        .ok_or_else(|| anyhow!("subsurf: missing face offsets"))?;
    ensure!(
        last as usize == t.indices.len(),
        "subsurf: face offsets do not match indices"
    );
    for w in t.face_offsets.windows(2) {
        ensure!(w[0] <= w[1], "subsurf: face offsets must be nondecreasing");
    }
    Ok(())
}

// Find vertices where two separate fans touch but share no edge. A
// boundary chain meeting a closed fan is a corner, not a smooth rim.
// Only the original vertex IDs can have disconnected fans: each refined
// edge and face point belongs to a connected neighborhood.
pub fn subdivision_junctions(mesh: &Mesh) -> Result<Vec<bool>> {
    let topology = &mesh.topology;
    validate_topology(topology)?;
    let mut parent: Vec<usize> = (0..topology.indices.len()).collect();
    fn root(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    let mut halves = DetHashMap::default();
    for (f, face) in topology.faces().enumerate() {
        let n = face.len();
        let start = topology.face_offsets[f] as usize;
        for (i, &v) in face.iter().enumerate() {
            for w in [face[(i + n - 1) % n], face[(i + 1) % n]] {
                if let Some(&other) = halves.get(&(v, w)) {
                    let a = root(&mut parent, start + i);
                    let b = root(&mut parent, other);
                    parent[a] = b;
                } else {
                    halves.insert((v, w), start + i);
                }
            }
        }
    }
    let mut seen = vec![None; mesh.vertex_count()];
    let mut pins = vec![false; mesh.vertex_count()];
    for (i, &v) in topology.indices.iter().enumerate() {
        let v = v as usize;
        ensure!(v < seen.len(), "subsurf: invalid vertex");
        let component = root(&mut parent, i);
        if let Some(old) = seen[v].replace(component)
            && old != component
        {
            pins[v] = true;
        }
    }
    Ok(pins)
}

fn build_plan(
    m: &Mesh,
    levels: u32,
    simple: bool,
    creases: &[EdgeCrease],
) -> Result<Plan> {
    let orig_v = m.vertex_count();
    let orig_faces = m.topology.face_count();
    validate_topology(&m.topology)?;
    ensure!(orig_v <= u32::MAX as usize, "subsurf: too many vertices");
    ensure!(orig_faces <= u32::MAX as usize, "subsurf: too many faces");

    let pins = if simple {
        Vec::new()
    } else {
        subdivision_junctions(m)?
    };
    let mut cur_v = orig_v;
    let mut cur_faces = orig_faces;
    let mut cur_indices = m.topology.indices.clone();
    let mut cur_face_offsets = m.topology.face_offsets.clone();
    let mut cur_owner: Vec<u32> = (0..orig_faces).map(|i| i as u32).collect();

    let mut off: Vec<u32> = (0..=orig_v).map(|i| i as u32).collect();
    let mut ids: Vec<u32> = (0..orig_v as u32).collect();
    let mut weights: Vec<f32> = vec![1.0; orig_v];
    let mut prev_sharp: DetHashMap<(u32, u32), f32> = DetHashMap::default();
    if !simple {
        for &(a, b, crease) in creases {
            if a == b {
                continue;
            }
            let s = crease_to_sharpness(crease);
            if s > 0.0 {
                let key = edge_key(a, b);
                let old = prev_sharp.get(&key).copied().unwrap_or(0.0);
                prev_sharp.insert(key, old.max(s));
            }
        }
    }

    for _ in 0..levels {
        let topo = Topology {
            indices: cur_indices,
            face_offsets: cur_face_offsets,
        };
        let faces: Vec<&[u32]> = topo.faces().collect();
        ensure!(
            faces.len() == cur_faces,
            "subsurf: inconsistent topology face count"
        );

        let mut edge_map: DetHashMap<(u32, u32), u32> = DetHashMap::default();
        let mut edges: Vec<EdgeRec> = Vec::new();
        for (fi, face) in faces.iter().enumerate() {
            ensure!(
                face.len() >= 3,
                "subsurf: face {} has fewer than three vertices",
                fi
            );
            for &v in face.iter() {
                ensure!((v as usize) < cur_v, "subsurf: vertex {} out of range", v);
            }
            let fi_u = u32::try_from(fi).map_err(|_| anyhow!("subsurf: too many faces"))?;
            for i in 0..face.len() {
                let a = face[i];
                let b = face[(i + 1) % face.len()];
                ensure!(a != b, "subsurf: degenerate edge");
                let key = edge_key(a, b);
                let idx = if let Some(&idx) = edge_map.get(&key) {
                    idx
                } else {
                    let idx = u32::try_from(edges.len())
                        .map_err(|_| anyhow!("subsurf: too many edges"))?;
                    edge_map.insert(key, idx);
                    edges.push(EdgeRec {
                        a: key.0,
                        b: key.1,
                        f0: u32::MAX,
                        f1: u32::MAX,
                        face_count: 0,
                        first_forward: a < b,
                        flipped: false,
                    });
                    idx
                };
                let ed = edges
                    .get_mut(idx as usize)
                    .ok_or_else(|| anyhow!("subsurf: invalid edge index"))?;
                if ed.face_count == 0 {
                    ed.f0 = fi_u;
                } else if ed.face_count == 1 {
                    ed.f1 = fi_u;
                    ed.flipped = ed.first_forward == (a < b);
                }
                ed.face_count = ed
                    .face_count
                    .checked_add(1)
                    .ok_or_else(|| anyhow!("subsurf: edge face count overflow"))?;
            }
        }

        let e_count = edges.len();
        let mut edge_sharp = vec![0.0f32; e_count];
        if !simple {
            for (ei, ed) in edges.iter().enumerate() {
                edge_sharp[ei] = if ed.face_count != 2 || ed.flipped {
                    SHARPNESS_INFINITE
                } else {
                    prev_sharp
                        .get(&edge_key(ed.a, ed.b))
                        .copied()
                        .unwrap_or(0.0)
                };
            }
        }
        let f_count = faces.len();
        let new_v = cur_v
            .checked_add(e_count)
            .and_then(|x| x.checked_add(f_count))
            .ok_or_else(|| anyhow!("subsurf: vertex count overflow"))?;
        check_size(new_v)?;

        let new_face_count = faces.iter().try_fold(0usize, |acc, f| {
            acc.checked_add(f.len())
                .ok_or_else(|| anyhow!("subsurf: face count overflow"))
        })?;
        check_size(new_face_count)?;
        let new_idx_len = new_face_count
            .checked_mul(4)
            .ok_or_else(|| anyhow!("subsurf: index count overflow"))?;
        check_size(new_idx_len)?;

        let cur_v_u = u32::try_from(cur_v).map_err(|_| anyhow!("subsurf: too many vertices"))?;
        let e_count_u = u32::try_from(e_count).map_err(|_| anyhow!("subsurf: too many edges"))?;

        let mut vert_edge_offsets = vec![0u32; cur_v + 1];
        for ed in &edges {
            vert_edge_offsets[ed.a as usize + 1] += 1;
            vert_edge_offsets[ed.b as usize + 1] += 1;
        }
        for i in 0..cur_v {
            vert_edge_offsets[i + 1] += vert_edge_offsets[i];
        }
        let mut vert_edge_cursor = vert_edge_offsets[..cur_v].to_vec();
        let mut vert_edges = vec![0u32; vert_edge_offsets[cur_v] as usize];
        for (ei, ed) in edges.iter().enumerate() {
            let ei_u = u32::try_from(ei).map_err(|_| anyhow!("subsurf: too many edges"))?;
            for v in [ed.a, ed.b] {
                let dst = &mut vert_edge_cursor[v as usize];
                vert_edges[*dst as usize] = ei_u;
                *dst += 1;
            }
        }
        let mut vert_face_offsets = vec![0u32; cur_v + 1];
        for face in &faces {
            for &v in face.iter() {
                vert_face_offsets[v as usize + 1] += 1;
            }
        }
        for i in 0..cur_v {
            vert_face_offsets[i + 1] += vert_face_offsets[i];
        }
        let mut vert_face_cursor = vert_face_offsets[..cur_v].to_vec();
        let mut vert_faces = vec![0u32; vert_face_offsets[cur_v] as usize];
        for (fi, face) in faces.iter().enumerate() {
            let fi_u = u32::try_from(fi).map_err(|_| anyhow!("subsurf: too many faces"))?;
            for &v in face.iter() {
                let dst = &mut vert_face_cursor[v as usize];
                vert_faces[*dst as usize] = fi_u;
                *dst += 1;
            }
        }
        let mut new_off: Vec<u32> = Vec::with_capacity(new_v + 1);
        new_off.push(0);
        let mut new_ids: Vec<u32> = Vec::new();
        let mut new_w: Vec<f32> = Vec::new();

        for vi in 0..cur_v {
            let v = vi as u32;
            let atom = if simple || pins.get(vi) == Some(&true) {
                vec![(v, 1.0)]
            } else {
                let inc_edges =
                    &vert_edges[vert_edge_offsets[vi] as usize..vert_edge_offsets[vi + 1] as usize];
                let inc_faces = &vert_faces
                    [vert_face_offsets[vi] as usize..vert_face_offsets[vi + 1] as usize];
                if inc_edges.is_empty() {
                    vec![(v, 1.0)]
                } else {
                    let mut boundary: Vec<u32> = Vec::new();
                    let mut non_manifold = 0;
                    let mut interior_crease = 0usize;
                    for &ei in inc_edges {
                        let ed = edges
                            .get(ei as usize)
                            .ok_or_else(|| anyhow!("subsurf: invalid edge"))?;
                        // OpenSubdiv treats a non-manifold edge as an
                        // infinitely sharp crease, just like a boundary.
                        non_manifold += usize::from(ed.face_count > 2 || ed.flipped);
                        if ed.face_count != 2 || ed.flipped {
                            boundary.push(if ed.a == v { ed.b } else { ed.a });
                        } else if edge_sharp[ei as usize] > 0.0 {
                            interior_crease += 1;
                        }
                    }
                    if !boundary.is_empty() {
                        let mut a: Vec<(u32, f32)> = Vec::new();
                        if interior_crease == 0 {
                            if boundary.len() == 2 && non_manifold != 1 {
                                add_contrib(&mut a, v, 6.0 / 8.0);
                                add_contrib(&mut a, boundary[0], 1.0 / 8.0);
                                add_contrib(&mut a, boundary[1], 1.0 / 8.0);
                            } else if boundary.len() == 1 && non_manifold == 0 {
                                add_contrib(&mut a, v, 3.0 / 4.0);
                                add_contrib(&mut a, boundary[0], 1.0 / 4.0);
                            } else {
                                add_contrib(&mut a, v, 1.0);
                            }
                        } else {
                            let mut sharp_neighbors: Vec<u32> = Vec::new();
                            for &ei in inc_edges {
                                let ed = edges
                                    .get(ei as usize)
                                    .ok_or_else(|| anyhow!("subsurf: invalid edge"))?;
                                if ed.face_count != 2
                                    || ed.flipped
                                    || edge_sharp[ei as usize] > 0.0
                                {
                                    sharp_neighbors.push(if ed.a == v { ed.b } else { ed.a });
                                }
                            }
                            if sharp_neighbors.len() >= 3 {
                                add_contrib(&mut a, v, 1.0);
                            } else if sharp_neighbors.len() == 2 {
                                add_contrib(&mut a, v, 0.75);
                                add_contrib(&mut a, sharp_neighbors[0], 0.125);
                                add_contrib(&mut a, sharp_neighbors[1], 0.125);
                            } else if sharp_neighbors.len() == 1 && non_manifold == 0 {
                                add_contrib(&mut a, v, 3.0 / 4.0);
                                add_contrib(&mut a, sharp_neighbors[0], 1.0 / 4.0);
                            } else {
                                add_contrib(&mut a, v, 1.0);
                            }
                        }
                        normalize_atom(a)
                    } else {
                        let mut sharp: Vec<(u32, f32)> = Vec::new();
                        for &ei in inc_edges {
                            let ed = edges
                                .get(ei as usize)
                                .ok_or_else(|| anyhow!("subsurf: invalid edge"))?;
                            let s = edge_sharp[ei as usize];
                            if s > 0.0 {
                                sharp.push((if ed.a == v { ed.b } else { ed.a }, s));
                            }
                        }
                        if sharp.len() <= 1 {
                            smooth_vertex_atom(
                                v,
                                faces.as_slice(),
                                &edges,
                                inc_edges,
                                inc_faces,
                            )?
                        } else {
                            let parent_rule = vertex_rule(sharp.len());
                            let parent_mask = match parent_rule {
                                VertexRule::Crease => {
                                    vec![(v, 0.75), (sharp[0].0, 0.125), (sharp[1].0, 0.125)]
                                }
                                VertexRule::Corner | VertexRule::Smooth => vec![(v, 1.0)],
                            };
                            let child_edges: Vec<(u32, f32)> = sharp
                                .iter()
                                .copied()
                                .filter(|&(_, s)| decrement_sharpness(s) > 0.0)
                                .collect();
                            let child_rule = vertex_rule(child_edges.len());
                            if parent_rule == child_rule {
                                parent_mask
                            } else {
                                let mut sum = 0.0f32;
                                let mut count = 0usize;
                                for &(_, s) in &sharp {
                                    if s <= 1.0 {
                                        sum += s;
                                        count += 1;
                                    }
                                }
                                let p_weight = if count == 0 {
                                    0.0
                                } else {
                                    (sum / count as f32).clamp(0.0, 1.0)
                                };
                                let child_mask = match child_rule {
                                    VertexRule::Crease => vec![
                                        (v, 0.75),
                                        (child_edges[0].0, 0.125),
                                        (child_edges[1].0, 0.125),
                                    ],
                                    VertexRule::Corner => vec![(v, 1.0)],
                                    VertexRule::Smooth => smooth_vertex_atom(
                                        v,
                                        faces.as_slice(),
                                        &edges,
                                        inc_edges,
                                        inc_faces,
                                    )?,
                                };
                                blend_atoms(&parent_mask, p_weight, &child_mask, 1.0 - p_weight)
                            }
                        }
                    }
                }
            };
            append_composed(
                &atom,
                &off,
                &ids,
                &weights,
                &mut new_off,
                &mut new_ids,
                &mut new_w,
            )?;
        }

        for (ei, &s) in edge_sharp.iter().enumerate().take(e_count) {
            let ed = edges
                .get(ei)
                .ok_or_else(|| anyhow!("subsurf: invalid edge"))?;
            let atom = if simple {
                vec![(ed.a, 0.5), (ed.b, 0.5)]
            } else if ed.face_count == 2 && !ed.flipped {
                if s <= 0.0 {
                    let mut a = vec![(ed.a, 0.25), (ed.b, 0.25)];
                    let f0 = ed.f0 as usize;
                    let f1 = ed.f1 as usize;
                    for &fi in &[f0, f1] {
                        let face = faces
                            .get(fi)
                            .ok_or_else(|| anyhow!("subsurf: invalid adjacent face"))?;
                        let w = 0.25 / face.len() as f32;
                        for &u in face.iter() {
                            add_contrib(&mut a, u, w);
                        }
                    }
                    normalize_atom(a)
                } else if s >= 1.0 {
                    vec![(ed.a, 0.5), (ed.b, 0.5)]
                } else {
                    let w_end = 0.25 + 0.25 * s;
                    let mut a = vec![(ed.a, w_end), (ed.b, w_end)];
                    let face_w = 0.25 * (1.0 - s);
                    let f0 = ed.f0 as usize;
                    let f1 = ed.f1 as usize;
                    for &fi in &[f0, f1] {
                        let face = faces
                            .get(fi)
                            .ok_or_else(|| anyhow!("subsurf: invalid adjacent face"))?;
                        let w = face_w / face.len() as f32;
                        for &u in face.iter() {
                            add_contrib(&mut a, u, w);
                        }
                    }
                    normalize_atom(a)
                }
            } else {
                vec![(ed.a, 0.5), (ed.b, 0.5)]
            };
            append_composed(
                &atom,
                &off,
                &ids,
                &weights,
                &mut new_off,
                &mut new_ids,
                &mut new_w,
            )?;
        }

        let mut next_sharp: DetHashMap<(u32, u32), f32> = DetHashMap::default();
        if !simple {
            for (ei, ed) in edges.iter().enumerate() {
                if ed.face_count != 2 || ed.flipped {
                    continue;
                }
                let s = edge_sharp[ei];
                if s <= 0.0 {
                    continue;
                }
                let child = decrement_sharpness(s);
                if child <= 0.0 {
                    continue;
                }
                let ei_u = u32::try_from(ei).map_err(|_| anyhow!("subsurf: too many edges"))?;
                let ep = cur_v_u + ei_u;
                next_sharp.insert(edge_key(ed.a, ep), child);
                next_sharp.insert(edge_key(ep, ed.b), child);
            }
        }

        for face in faces.iter() {
            let w = 1.0 / face.len() as f32;
            let mut a: Vec<(u32, f32)> = Vec::with_capacity(face.len());
            for &v in face.iter() {
                add_contrib(&mut a, v, w);
            }
            let atom = normalize_atom(a);
            append_composed(
                &atom,
                &off,
                &ids,
                &weights,
                &mut new_off,
                &mut new_ids,
                &mut new_w,
            )?;
        }
        ensure!(
            new_off.len() == new_v + 1,
            "subsurf: stencil offset count mismatch"
        );

        let mut new_indices = Vec::with_capacity(new_idx_len);
        let mut new_face_offsets = Vec::with_capacity(new_face_count + 1);
        new_face_offsets.push(0);
        let mut new_owner = Vec::with_capacity(new_face_count);
        for (fi, face) in faces.iter().enumerate() {
            let owner = *cur_owner
                .get(fi)
                .ok_or_else(|| anyhow!("subsurf: missing face owner"))?;
            let fi_u = u32::try_from(fi).map_err(|_| anyhow!("subsurf: too many faces"))?;
            let fp = cur_v_u + e_count_u + fi_u;
            let n = face.len();
            for i in 0..n {
                let v = face[i];
                let v_next = face[(i + 1) % n];
                let v_prev = face[(i + n - 1) % n];
                let e_next = *edge_map
                    .get(&edge_key(v, v_next))
                    .ok_or_else(|| anyhow!("subsurf: missing edge"))?;
                let e_prev = *edge_map
                    .get(&edge_key(v_prev, v))
                    .ok_or_else(|| anyhow!("subsurf: missing edge"))?;
                new_indices.extend_from_slice(&[v, cur_v_u + e_next, fp, cur_v_u + e_prev]);
                new_face_offsets.push(
                    u32::try_from(new_indices.len())
                        .map_err(|_| anyhow!("subsurf: index overflow"))?,
                );
                new_owner.push(owner);
            }
        }
        ensure!(
            new_indices.len() == new_idx_len,
            "subsurf: index count mismatch"
        );
        ensure!(
            new_owner.len() == new_face_count,
            "subsurf: face owner count mismatch"
        );

        cur_v = new_v;
        cur_faces = new_face_count;
        cur_indices = new_indices;
        cur_face_offsets = new_face_offsets;
        cur_owner = new_owner;
        off = new_off;
        ids = new_ids;
        weights = new_w;
        prev_sharp = next_sharp;
    }

    let mut sharp_edges: Vec<EdgeCrease> = prev_sharp
        .into_iter()
        .filter(|&(_, s)| s > 0.0)
        .map(|((a, b), s)| (a, b, s))
        .collect();
    sharp_edges.sort_unstable_by_key(|&(a, b, _)| (a, b));
    Ok(Plan {
        offsets: off,
        ids,
        weights,
        topology: Topology {
            indices: cur_indices,
            face_offsets: cur_face_offsets,
        },
        face_owner: cur_owner,
        vertex_count: cur_v,
        sharp_edges,
    })
}

impl Subsurf {
    pub fn apply(&self, e: &Engine, m: &Mesh) -> Result<Mesh> {
        Ok(self.apply_with_creases(e, m, &[])?.0)
    }

    pub fn apply_with_creases(
        &self,
        e: &Engine,
        m: &Mesh,
        creases: &[EdgeCrease],
    ) -> Result<(Mesh, Vec<EdgeCrease>)> {
        m.validate()?;
        let orig_v = m.vertex_count();
        if self.levels == 0 || orig_v == 0 || m.topology.face_count() == 0 {
            return Ok((m.clone(), Vec::new()));
        }
        ensure!(
            m.uvs.is_empty() || m.uvs.len() == orig_v,
            "subsurf: uv count does not match vertex count"
        );

        let mut out_faces = m.topology.indices.len();
        for _ in 1..self.levels {
            check_size(out_faces)?;
            out_faces *= 4;
        }
        check_size(out_faces)?;
        let mut plan = build_plan(m, self.levels, self.simple, creases)?;
        let sharp_edges = std::mem::take(&mut plan.sharp_edges);

        let (out_pos, out_uv) = if e.is_gpu() {
            let off_buf = e.upload(&plan.offsets)?;
            let id_buf = e.upload(&plan.ids)?;
            let w_buf = e.upload(&plan.weights)?;
            let uv_in = if m.uvs.is_empty() {
                let zeros = vec![Vec2::ZERO; orig_v];
                e.upload(&zeros)?
            } else {
                m.uvs.clone()
            };
            let out_pos = e.alloc::<Vec4>(plan.vertex_count)?;
            let out_uv = e.alloc::<Vec2>(plan.vertex_count)?;
            e.dispatch(
                "subsurf",
                WGSL,
                plan.vertex_count,
                &[
                    &m.positions,
                    &uv_in,
                    &off_buf,
                    &id_buf,
                    &w_buf,
                    &out_pos,
                    &out_uv,
                ],
            )?;
            (out_pos, out_uv)
        } else {
            let src_pos = m.positions.cpu()?;
            ensure!(
                src_pos.len() >= orig_v,
                "subsurf: position buffer is too short"
            );
            let src_uv = if m.uvs.is_empty() {
                None
            } else {
                Some(m.uvs.cpu()?)
            };
            if let Some(uvs) = src_uv {
                ensure!(uvs.len() >= orig_v, "subsurf: uv buffer is too short");
            }
            let mut out_pos = Vec::with_capacity(plan.vertex_count);
            let mut out_uv = Vec::with_capacity(plan.vertex_count);
            for i in 0..plan.vertex_count {
                let start = *plan
                    .offsets
                    .get(i)
                    .ok_or_else(|| anyhow!("subsurf: missing stencil offset"))?
                    as usize;
                let end = *plan
                    .offsets
                    .get(i + 1)
                    .ok_or_else(|| anyhow!("subsurf: missing stencil offset"))?
                    as usize;
                let mut p = Vec4::ZERO;
                let mut uv = Vec2::ZERO;
                for k in start..end {
                    let id = *plan
                        .ids
                        .get(k)
                        .ok_or_else(|| anyhow!("subsurf: missing stencil id"))?
                        as usize;
                    let w = *plan
                        .weights
                        .get(k)
                        .ok_or_else(|| anyhow!("subsurf: missing stencil weight"))?;
                    let sp = *src_pos
                        .get(id)
                        .ok_or_else(|| anyhow!("subsurf: stencil vertex out of range"))?;
                    p += sp * w;
                    if let Some(uvs) = src_uv {
                        let suv = *uvs
                            .get(id)
                            .ok_or_else(|| anyhow!("subsurf: stencil uv out of range"))?;
                        uv += suv * w;
                    }
                }
                p.w = 1.0;
                out_pos.push(p);
                out_uv.push(uv);
            }
            (e.upload_owned(out_pos)?, e.upload_owned(out_uv)?)
        };

        let out_materials = gather(e, &m.materials, &plan.face_owner)?;
        let out_smooth = gather(e, &m.smooth, &plan.face_owner)?;
        let mesh = Mesh::from_parts(e, out_pos, out_uv, plan.topology, out_materials, out_smooth)?;
        Ok((mesh, sharp_edges))
    }

    /// Source face index of every face produced by this subdivision.
    pub fn face_owner(&self, m: &Mesh) -> Result<Vec<u32>> {
        m.validate()?;
        let faces = m.topology.face_count();
        if self.levels == 0 || m.vertex_count() == 0 || faces == 0 {
            return Ok((0..faces as u32).collect());
        }
        let plan = build_plan(m, self.levels, self.simple, &[])?;
        Ok(plan.face_owner)
    }

    /// Apply the subdivision vertex stencil to arbitrary per-point values.
    pub fn interpolate_points<const N: usize>(
        &self,
        m: &Mesh,
        values: &[[f32; N]],
    ) -> Result<Vec<[f32; N]>> {
        m.validate()?;
        ensure!(
            values.len() == m.vertex_count(),
            "subsurf: point value count does not match vertex count"
        );
        if self.levels == 0 || values.is_empty() || m.topology.face_count() == 0 {
            return Ok(values.to_vec());
        }
        let plan = build_plan(m, self.levels, self.simple, &[])?;
        let mut out = Vec::with_capacity(plan.vertex_count);
        for i in 0..plan.vertex_count {
            let start = plan
                .offsets
                .get(i)
                .copied()
                .ok_or_else(|| anyhow!("subsurf: missing stencil offset"))?
                as usize;
            let end = plan
                .offsets
                .get(i + 1)
                .copied()
                .ok_or_else(|| anyhow!("subsurf: missing stencil offset"))?
                as usize;
            let mut acc = [0.0f32; N];
            for k in start..end {
                let id = *plan
                    .ids
                    .get(k)
                    .ok_or_else(|| anyhow!("subsurf: missing stencil id"))?
                    as usize;
                let weight = *plan
                    .weights
                    .get(k)
                    .ok_or_else(|| anyhow!("subsurf: missing stencil weight"))?;
                let value = values
                    .get(id)
                    .ok_or_else(|| anyhow!("subsurf: stencil vertex out of range"))?;
                for (slot, component) in acc.iter_mut().zip(value) {
                    *slot += component * weight;
                }
            }
            ensure!(
                acc.iter().all(|value| value.is_finite()),
                "subsurf: non-finite interpolated point"
            );
            out.push(acc);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Engine;
    use crate::Vec3;

    fn quad() -> (Engine, Mesh) {
        let engine = Engine::cpu();
        let mut topology = Topology::default();
        topology.push(&[0, 1, 2, 3]);
        let positions = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ];
        let mesh = Mesh::new(&engine, &positions, topology, &[]).unwrap();
        (engine, mesh)
    }

    #[test]
    fn point_stencils_and_face_owners_match_refinement() -> Result<()> {
        let (engine, mesh) = quad();
        let op = Subsurf {
            levels: 1,
            simple: false,
        };
        let out = op.apply(&engine, &mesh)?;
        let scalar = [[0.0f32], [1.0], [1.0], [0.0]];
        let values = op.interpolate_points(&mesh, &scalar)?;
        assert_eq!(values.len(), out.vertex_count());
        let positions: Vec<_> = out
            .positions
            .cpu()?
            .iter()
            .map(|p| p.x)
            .collect();
        for (value, x) in values.iter().zip(positions) {
            assert!((value[0] - x).abs() < 1e-6);
        }
        let owners = op.face_owner(&mesh)?;
        assert_eq!(owners, vec![0; 4]);

        let op2 = Subsurf {
            levels: 2,
            simple: false,
        };
        let out2 = op2.apply(&engine, &mesh)?;
        let values2 = op2.interpolate_points(&mesh, &scalar)?;
        assert_eq!(values2.len(), out2.vertex_count());
        let owners2 = op2.face_owner(&mesh)?;
        assert_eq!(owners2.len(), out2.topology.face_count());
        assert!(owners2.iter().all(|&owner| owner == 0));

        let simple = Subsurf {
            levels: 2,
            simple: true,
        };
        let simple_values = simple.interpolate_points(&mesh, &scalar)?;
        let simple_out = simple.apply(&engine, &mesh)?;
        assert_eq!(simple_values.len(), simple_out.vertex_count());
        assert!(simple_values.iter().all(|value| value[0].is_finite()));
        assert_eq!(simple_values[0], [0.0]);
        assert_eq!(simple_values[1], [1.0]);
        let simple_owners = simple.face_owner(&mesh)?;
        assert_eq!(simple_owners.len(), simple_out.topology.face_count());
        assert!(simple_owners.iter().all(|&owner| owner == 0));
        Ok(())
    }

    fn cube() -> (Engine, Mesh) {
        let engine = Engine::cpu();
        let mut topology = Topology::default();
        for face in [
            [0, 3, 2, 1],
            [4, 5, 6, 7],
            [0, 1, 5, 4],
            [3, 7, 6, 2],
            [0, 4, 7, 3],
            [1, 2, 6, 5],
        ] {
            topology.push(&face);
        }
        let positions = [
            Vec3::new(-0.5, -0.5, -0.5),
            Vec3::new(0.5, -0.5, -0.5),
            Vec3::new(0.5, 0.5, -0.5),
            Vec3::new(-0.5, 0.5, -0.5),
            Vec3::new(-0.5, -0.5, 0.5),
            Vec3::new(0.5, -0.5, 0.5),
            Vec3::new(0.5, 0.5, 0.5),
            Vec3::new(-0.5, 0.5, 0.5),
        ];
        let mesh = Mesh::new(&engine, &positions, topology, &[]).unwrap();
        (engine, mesh)
    }

    fn max_extent(mesh: &Mesh) -> f32 {
        mesh.positions
            .cpu()
            .unwrap()
            .iter()
            .map(|p| p.x.abs().max(p.y.abs()).max(p.z.abs()))
            .fold(0.0, f32::max)
    }

    #[test]
    fn creases_sharpen_and_propagate() -> Result<()> {
        let (engine, mesh) = cube();
        let op = Subsurf {
            levels: 2,
            simple: false,
        };
        let smooth = op.apply(&engine, &mesh)?;
        let (from_empty, sharp_edges) = op.apply_with_creases(&engine, &mesh, &[])?;
        assert!(sharp_edges.is_empty());
        let smooth_pos = smooth.positions.cpu()?;
        let empty_pos = from_empty.positions.cpu()?;
        assert_eq!(smooth_pos.len(), empty_pos.len());
        for (a, b) in smooth_pos.iter().zip(empty_pos.iter()) {
            assert_eq!((a.x, a.y, a.z), (b.x, b.y, b.z));
        }
        let smooth_extent = max_extent(&smooth);
        // Exact unprojected Catmull-Clark level-2 control-cage extent of [-0.5, 0.5]^3 is 253/576.
        assert!((smooth_extent - 253.0 / 576.0).abs() < 1e-5, "got {smooth_extent}");

        let all_edges: Vec<EdgeCrease> = [
            (0, 1),
            (1, 2),
            (2, 3),
            (0, 3),
            (4, 5),
            (5, 6),
            (6, 7),
            (4, 7),
            (0, 4),
            (1, 5),
            (2, 6),
            (3, 7),
        ]
        .into_iter()
        .map(|(a, b)| (a, b, 1.0))
        .collect();
        let (sharp, sharp_edges) = op.apply_with_creases(&engine, &mesh, &all_edges)?;
        assert_eq!(sharp_edges.len(), 12 * 4);
        assert!(
            sharp_edges
                .windows(2)
                .all(|w| (w[0].0, w[0].1) < (w[1].0, w[1].1))
        );
        assert!(sharp_edges.iter().all(|&(a, b, s)| {
            a < b
                && b < sharp.vertex_count() as u32
                && (s - SHARPNESS_INFINITE).abs() < 1e-6
        }));
        let sharp_extent = max_extent(&sharp);
        assert!((sharp_extent - 0.5).abs() < 1e-6);

        let semi_edges: Vec<EdgeCrease> =
            all_edges.iter().map(|&(a, b, _)| (a, b, 0.25)).collect();
        let (semi, semi_sharp) = op.apply_with_creases(&engine, &mesh, &semi_edges)?;
        assert!(semi_sharp.is_empty());
        let semi_extent = max_extent(&semi);
        assert!(semi_extent > smooth_extent + 1e-4);
        assert!(semi_extent < sharp_extent - 1e-4);
        Ok(())
    }
}
