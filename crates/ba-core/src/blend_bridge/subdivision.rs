//! The subdivision planner returns a refined control cage. Blender's default
//! Catmull-Clark modifier samples the *limit* surface at those vertices.
//! After the first subdivision all faces are quads, so the limit masks use
//! only the one-ring, even at extraordinary vertices.
use anyhow::{Result, ensure};
use ba_blend::mesh::Mesh;
use ba_geonodes_gpu::{Engine, Mesh as Cage};
use glam::Vec3;
use std::collections::HashMap;

#[derive(Default, Clone, Copy)]
struct Ring {
    valence: u32,
    neighbors: Vec3,
    diagonal: Vec3,
    boundary: Vec3,
    ends: u32,
}

pub(super) fn project(engine: &Engine, mesh: &mut Cage) -> Result<()> {
    let positions = mesh.positions.cpu()?;
    let mut rings = vec![Ring::default(); positions.len()];
    let mut open = HashMap::new();
    for face in mesh.topology.faces() {
        ensure!(face.len() == 4, "invalid subdivision quad");
        for i in 0..4 {
            let a = face[i];
            let b = face[(i + 1) % 4];
            let r = &mut rings[a as usize];
            r.valence += 1;
            r.neighbors += positions[b as usize].truncate();
            r.diagonal += positions[face[(i + 2) % 4] as usize].truncate();
            if open.remove(&(b, a)).is_none() && open.insert((a, b), ()).is_some() {
                // No unambiguous limit on this non-manifold cage. Retain
                // the planner's complete, finite refinement.
                return Ok(());
            }
        }
    }
    for ((a, b), ()) in open {
        for (v, w) in [(a, b), (b, a)] {
            rings[v as usize].ends += 1;
            rings[v as usize].boundary += positions[w as usize].truncate();
        }
    }
    let mut result = Vec::with_capacity(positions.len());
    for (p, r) in positions.iter().zip(rings) {
        let p = p.truncate();
        let n = r.valence as f32;
        let point = match r.ends {
            0 if r.valence >= 3 => (p * (n * n) + 4. * r.neighbors + r.diagonal) / (n * (n + 5.)),
            2 => (4. * p + r.boundary) / 6.,
            _ => p,
        };
        ensure!(point.is_finite(), "non-finite subdivision limit");
        result.push(point.extend(1.));
    }
    *mesh = mesh.with_positions(engine, engine.upload(&result)?)?;
    Ok(())
}

// The evaluator numbers new edge points in first-loop order, while
// Blender uses the original Mesh edge domain. Only reindex a single
// refinement of the original cage. Corner-domain attributes don't move.
pub(super) fn restore_order(original: &Mesh, output: &mut Mesh) {
    let first = original.positions.len();
    if original.corner_edges.len() != original.corner_verts.len()
        || first + original.edges.len() + original.face_count() != output.positions.len()
    {
        return;
    }
    let mut seen = vec![false; original.edges.len()];
    let mut indices = Vec::with_capacity(original.edges.len());
    for &edge in &original.corner_edges {
        let Some(used) = seen.get_mut(edge as usize) else {
            return;
        };
        if !*used {
            *used = true;
            indices.push(first + edge as usize);
        }
    }
    if indices.len() != original.edges.len() {
        return;
    }
    let old = output.positions[first..first + indices.len()].to_vec();
    for (&dest, p) in indices.iter().zip(old) {
        output.positions[dest] = p;
    }
    for v in &mut output.corner_verts {
        if let Some(&index) = (*v as usize)
            .checked_sub(first)
            .and_then(|i| indices.get(i))
        {
            *v = index as i32;
        }
    }
}

// Blender evaluates Catmull-Clark at resolution (1 << levels) + 1 and lays
// out the result as: coarse vertices, then every coarse edge's interior in
// edge-list order from edge[0] to edge[1], then each face's grid (rows along
// the face's corner order). The planner instead keeps the nested refinement
// vertex order, so replay its topology with the authored edge directions and
// map each nested vertex back to Blender's layout. A cage made of repeated
// copies of the authored mesh (Array without merging) inherits the authored
// edge order and directions per copy.
struct BaseCage {
    faces: Vec<Vec<u32>>,
    edges: Vec<[u32; 2]>,
    edge_map: HashMap<(u32, u32), usize>,
}

fn base_edge_key(a: u32, b: u32) -> (u32, u32) {
    if a < b { (a, b) } else { (b, a) }
}

fn repeated_faces(authored: &Mesh, faces: &[Vec<u32>], copies: usize) -> bool {
    if authored.face_count().checked_mul(copies) != Some(faces.len()) {
        return false;
    }
    for copy in 0..copies {
        let offset = (copy * authored.positions.len()) as u32;
        for fi in 0..authored.face_count() {
            let Some(expected) = authored.face_verts(fi) else {
                return false;
            };
            let actual = &faces[copy * authored.face_count() + fi];
            if expected.len() != actual.len() {
                return false;
            }
            let direct = expected
                .iter()
                .zip(actual)
                .all(|(&v, &w)| w == v as u32 + offset);
            let reverse = expected
                .iter()
                .rev()
                .zip(actual)
                .all(|(&v, &w)| w == v as u32 + offset);
            if !direct && !reverse {
                return false;
            }
        }
    }
    true
}

impl BaseCage {
    fn new(authored: &Mesh, cage: &Cage) -> Option<Self> {
        let faces: Vec<Vec<u32>> = cage.topology.faces().map(|f| f.to_vec()).collect();
        if faces.is_empty() || authored.positions.is_empty() {
            return None;
        }
        let n = cage.vertex_count();
        let mut edges: Vec<[u32; 2]> = Vec::new();
        let authored_edges = |offset: u32| -> Option<Vec<[u32; 2]>> {
            let mut out = Vec::with_capacity(authored.edges.len());
            for &[a, b] in &authored.edges {
                if a < 0 || b < 0 {
                    return None;
                }
                let a = a as u32 + offset;
                let b = b as u32 + offset;
                if a as usize >= n || b as usize >= n || a == b {
                    return None;
                }
                out.push([a, b]);
            }
            Some(out)
        };
        let direct = authored.positions.len() == n
            && faces.len() == authored.face_count()
            && (0..authored.face_count()).all(|fi| {
                authored
                    .face_verts(fi)
                    .is_some_and(|f| f.iter().map(|&v| v as u32).eq(faces[fi].iter().copied()))
            });
        if direct {
            edges = authored_edges(0)?;
        } else {
            let v = authored.positions.len();
            if v == 0 || !n.is_multiple_of(v) {
                return None;
            }
            let copies = n / v;
            if copies < 2 || !repeated_faces(authored, &faces, copies) {
                return None;
            }
            for copy in 0..copies {
                edges.extend(authored_edges((copy * v) as u32)?);
            }
        }
        if edges.is_empty() {
            return None;
        }
        let mut edge_map = HashMap::with_capacity(edges.len());
        for (i, &[a, b]) in edges.iter().enumerate() {
            if edge_map.insert(base_edge_key(a, b), i).is_some() {
                return None;
            }
        }
        for face in &faces {
            for i in 0..face.len() {
                let a = face[i];
                let b = face[(i + 1) % face.len()];
                if !edge_map.contains_key(&base_edge_key(a, b)) {
                    return None;
                }
            }
        }
        Some(Self {
            faces,
            edges,
            edge_map,
        })
    }
}

#[derive(Clone, Copy)]
struct PtexMeta {
    face: u32,
    patch: u32,
    cx: u32,
    cy: u32,
    start: u8,
}

fn corner_offset(c: u32) -> (u32, u32) {
    (
        if c == 1 || c == 2 { 1 } else { 0 },
        if c >= 2 { 1 } else { 0 },
    )
}

fn edge_target(
    base: &BaseCage,
    face: &[u32],
    corner: usize,
    s: u32,
    max: u32,
    nv: usize,
    edge_start: usize,
) -> Option<usize> {
    let va = face[corner];
    let vb = face[(corner + 1) % face.len()];
    let &e = base.edge_map.get(&base_edge_key(va, vb))?;
    let [a, b] = base.edges[e];
    let k = if a == va && b == vb {
        s
    } else if a == vb && b == va {
        max.checked_sub(s)?
    } else {
        return None;
    };
    if k == 0 || k >= max || k as usize > nv {
        return None;
    }
    Some(edge_start + e * nv + (k as usize - 1))
}

fn ptex_target(
    base: &BaseCage,
    key: (u32, u32, u32, u32),
    max: u32,
    nv: usize,
    edge_start: usize,
    inner_starts: &[usize],
) -> Option<usize> {
    let (face_id, patch, ix, iy) = key;
    let face = base.faces.get(face_id as usize)?;
    let n = face.len();
    let start = *inner_starts.get(face_id as usize)?;
    if n == 4 {
        if patch != 0 || ix > max || iy > max {
            return None;
        }
        if ix == 0 && iy == 0 {
            return Some(face[0] as usize);
        }
        if ix == max && iy == 0 {
            return Some(face[1] as usize);
        }
        if ix == max && iy == max {
            return Some(face[2] as usize);
        }
        if ix == 0 && iy == max {
            return Some(face[3] as usize);
        }
        let (corner, s) = if iy == 0 {
            (0, ix)
        } else if ix == max {
            (1, iy)
        } else if iy == max {
            (2, max - ix)
        } else if ix == 0 {
            (3, max - iy)
        } else {
            if ix >= max || iy >= max {
                return None;
            }
            return Some(start + (iy as usize - 1) * nv + (ix as usize - 1));
        };
        return edge_target(base, face, corner, s, max, nv, edge_start);
    }
    let half = max / 2;
    if patch as usize >= n || ix > half || iy > half {
        return None;
    }
    let patch_i = patch as usize;
    if ix == 0 && iy == 0 {
        return Some(face[patch_i] as usize);
    }
    if iy == 0 {
        return edge_target(base, face, patch_i, ix, max, nv, edge_start);
    }
    if ix == 0 {
        let prev = (patch_i + n - 1) % n;
        return edge_target(base, face, prev, max - iy, max, nv, edge_start);
    }
    if ix == half && iy == half {
        return Some(start);
    }
    let per_patch = (half as usize - 1) * half as usize;
    if iy == half {
        if ix >= half {
            return None;
        }
        let prev = (patch_i + n - 1) % n;
        let pos = (ix as usize - 1) * half as usize + (half as usize - 1);
        return Some(start + 1 + prev * per_patch + pos);
    }
    if ix <= half && iy >= 1 && iy < half {
        let pos = (iy as usize - 1) * half as usize + (ix as usize - 1);
        return Some(start + 1 + patch_i * per_patch + pos);
    }
    None
}

pub(super) fn restore_level_order(authored: &Mesh, cage: &Cage, levels: u32, output: &mut Mesh) {
    if !(2..=4).contains(&levels) {
        return;
    }
    let Some(base) = BaseCage::new(authored, cage) else {
        return;
    };
    let Some(max) = 1u32.checked_shl(levels) else {
        return;
    };
    let nverts = cage.vertex_count();
    let mut sim_faces = base.faces.clone();
    let mut metas: Option<Vec<PtexMeta>> = None;
    let mut vcount = nverts;
    for _ in 0..levels {
        let fold = sim_faces.len();
        let mut edge_ids: HashMap<(u32, u32), u32> = HashMap::new();
        let mut face_edges: Vec<Vec<u32>> = Vec::with_capacity(fold);
        for face in &sim_faces {
            let mut fe = Vec::with_capacity(face.len());
            for i in 0..face.len() {
                let key = base_edge_key(face[i], face[(i + 1) % face.len()]);
                let e = if let Some(&e) = edge_ids.get(&key) {
                    e
                } else {
                    let Some(e) = u32::try_from(edge_ids.len()).ok() else {
                        return;
                    };
                    edge_ids.insert(key, e);
                    e
                };
                fe.push(e);
            }
            face_edges.push(fe);
        }
        let eold = edge_ids.len();
        let Some(old_v) = u32::try_from(vcount).ok() else {
            return;
        };
        let Some(eold_u) = u32::try_from(eold).ok() else {
            return;
        };
        let mut new_faces = Vec::with_capacity(fold.saturating_mul(4).max(fold));
        let mut new_metas = Vec::with_capacity(fold.saturating_mul(4).max(fold));
        for (fi, face) in sim_faces.iter().enumerate() {
            let k = face.len();
            let Some(fp) = old_v
                .checked_add(eold_u)
                .and_then(|x| x.checked_add(fi as u32))
            else {
                return;
            };
            for i in 0..k {
                let v = face[i];
                let ep_i = old_v + face_edges[fi][i];
                let ep_prev = old_v + face_edges[fi][(i + k - 1) % k];
                new_faces.push(vec![v, ep_i, fp, ep_prev]);
                let meta = if let Some(ms) = &metas {
                    let m = ms[fi];
                    let c = (m.start as u32 + i as u32) & 3;
                    let (dx, dy) = corner_offset(c);
                    PtexMeta {
                        face: m.face,
                        patch: m.patch,
                        cx: m.cx * 2 + dx,
                        cy: m.cy * 2 + dy,
                        start: c as u8,
                    }
                } else if k == 4 {
                    PtexMeta {
                        face: fi as u32,
                        patch: 0,
                        cx: if i == 1 || i == 2 { 1 } else { 0 },
                        cy: if i >= 2 { 1 } else { 0 },
                        start: i as u8,
                    }
                } else {
                    PtexMeta {
                        face: fi as u32,
                        patch: i as u32,
                        cx: 0,
                        cy: 0,
                        start: 0,
                    }
                };
                new_metas.push(meta);
            }
        }
        vcount = match vcount.checked_add(eold).and_then(|x| x.checked_add(fold)) {
            Some(v) => v,
            None => return,
        };
        sim_faces = new_faces;
        metas = Some(new_metas);
    }
    if vcount != output.positions.len() || output.face_offsets.len() != sim_faces.len() + 1 {
        return;
    }
    for (fi, face) in sim_faces.iter().enumerate() {
        let Some(start) = usize::try_from(output.face_offsets[fi]).ok() else {
            return;
        };
        let Some(end) = usize::try_from(output.face_offsets[fi + 1]).ok() else {
            return;
        };
        if end.checked_sub(start) != Some(face.len())
            || output.face_offsets[fi] < 0
            || output.face_offsets[fi + 1] < 0
        {
            return;
        }
        for (i, &v) in face.iter().enumerate() {
            if output.corner_verts.get(start + i).copied() != Some(v as i32) {
                return;
            }
        }
    }
    let Some(metas) = metas else {
        return;
    };
    if metas.len() != sim_faces.len() {
        return;
    }
    let max_usize = max as usize;
    let nv = max_usize - 1;
    let edge_start = nverts;
    let Some(edge_slots) = base.edges.len().checked_mul(nv) else {
        return;
    };
    let Some(mut cursor) = edge_start.checked_add(edge_slots) else {
        return;
    };
    let mut inner_starts = Vec::with_capacity(base.faces.len());
    for face in &base.faces {
        inner_starts.push(cursor);
        let n = face.len();
        let add = if n == 4 {
            let Some(add) = nv.checked_mul(nv) else {
                return;
            };
            add
        } else {
            let half = max_usize / 2;
            let Some(per_patch) = (half - 1).checked_mul(half) else {
                return;
            };
            let Some(add) = per_patch.checked_mul(n).and_then(|x| x.checked_add(1)) else {
                return;
            };
            add
        };
        cursor = match cursor.checked_add(add) {
            Some(c) => c,
            None => return,
        };
    }
    if cursor != vcount {
        return;
    }
    let mut key_to_vid: HashMap<(u32, u32, u32, u32), u32> =
        HashMap::with_capacity(sim_faces.len() * 4);
    for (fi, face) in sim_faces.iter().enumerate() {
        let m = metas[fi];
        for (pos, &vid) in face.iter().enumerate() {
            let c = (m.start as u32 + pos as u32) & 3;
            let (dx, dy) = corner_offset(c);
            let key = (m.face, m.patch, m.cx + dx, m.cy + dy);
            if let Some(&old) = key_to_vid.get(&key) {
                if old != vid {
                    return;
                }
            } else {
                key_to_vid.insert(key, vid);
            }
        }
    }
    let mut target = vec![usize::MAX; vcount];
    for (i, t) in target.iter_mut().enumerate().take(edge_start) {
        *t = i;
    }
    for (&key, &vid) in &key_to_vid {
        let Some(t) = ptex_target(&base, key, max, nv, edge_start, &inner_starts) else {
            return;
        };
        let vi = vid as usize;
        if vi >= vcount {
            return;
        }
        if target[vi] != usize::MAX && target[vi] != t {
            return;
        }
        target[vi] = t;
    }
    if target.contains(&usize::MAX) {
        return;
    }
    let mut seen = vec![false; vcount];
    for &t in &target {
        if t >= vcount || seen[t] {
            return;
        }
        seen[t] = true;
    }
    let mut corners = Vec::with_capacity(output.corner_verts.len());
    for &v in &output.corner_verts {
        let Some(&dest) = usize::try_from(v).ok().and_then(|i| target.get(i)) else {
            return;
        };
        corners.push(dest as i32);
    }
    let mut positions = vec![[0.0f32; 3]; vcount];
    for (old, &p) in output.positions.iter().enumerate() {
        let Some(&dest) = target.get(old) else {
            return;
        };
        positions[dest] = p;
    }
    output.positions = positions;
    output.corner_verts = corners;
}
