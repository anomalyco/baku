//! The subdivision planner returns a refined control cage. Blender's default
//! Catmull-Clark modifier samples the *limit* surface at those vertices.
//! After the first subdivision all faces are quads, so the limit masks use
//! only the one-ring, even at extraordinary vertices.
use anyhow::{Result, ensure};
use ba_blend::mesh::Mesh;
use ba_geonodes_gpu::{Engine, Mesh as Cage};
use glam::{Vec3, Vec4};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;

#[derive(Default)]
pub(super) struct LimitTangents {
    offsets: Vec<u32>,
    ids: Vec<u32>,
    values: Vec<[f32; 3]>,
}

impl LimitTangents {
    pub(super) fn lookup(&self, vertex: u32, neighbor: u32) -> Option<Vec3> {
        let u = vertex as usize;
        let start = *self.offsets.get(u)? as usize;
        let end = *self.offsets.get(u + 1)? as usize;
        (start..end)
            .find_map(|k| (self.ids.get(k) == Some(&neighbor)).then(|| Vec3::from(self.values[k])))
    }

    fn remap(&mut self, map: &[u32]) {
        let n = map.len();
        let old_n = self.offsets.len().saturating_sub(1);
        let mut counts = vec![0u32; n];
        for old_u in 0..old_n {
            let new_u = map[old_u] as usize;
            if new_u >= n {
                continue;
            }
            let start = self.offsets[old_u] as usize;
            let end = self.offsets[old_u + 1] as usize;
            for &old_v in &self.ids[start..end] {
                let old_v = old_v as usize;
                if old_v < map.len() && (map[old_v] as usize) < n {
                    counts[new_u] += 1;
                }
            }
        }
        let mut offsets = vec![0u32; n + 1];
        for i in 0..n {
            offsets[i + 1] = offsets[i] + counts[i];
        }
        let mut cursor = offsets[..n].to_vec();
        let mut ids = vec![0u32; offsets[n] as usize];
        let mut values = vec![[0.0f32; 3]; offsets[n] as usize];
        for old_u in 0..old_n {
            let new_u = map[old_u] as usize;
            if new_u >= n {
                continue;
            }
            let start = self.offsets[old_u] as usize;
            let end = self.offsets[old_u + 1] as usize;
            for k in start..end {
                let old_v = self.ids[k] as usize;
                if old_v >= map.len() {
                    continue;
                }
                let new_v = map[old_v];
                if new_v as usize >= n {
                    continue;
                }
                let slot = cursor[new_u] as usize;
                cursor[new_u] += 1;
                ids[slot] = new_v;
                values[slot] = self.values[k];
            }
        }
        *self = Self {
            offsets,
            ids,
            values,
        };
    }
}

thread_local! {
    static CAPTURE_TANGENTS: Cell<bool> = const { Cell::new(false) };
    static LIMIT_TANGENTS: RefCell<Option<LimitTangents>> = const { RefCell::new(None) };
}

pub(super) fn begin_limit_tangents() {
    CAPTURE_TANGENTS.with(|a| a.set(true));
    LIMIT_TANGENTS.with(|t| *t.borrow_mut() = None);
}

pub(super) fn take_limit_tangents() -> Option<LimitTangents> {
    CAPTURE_TANGENTS.with(|a| a.set(false));
    LIMIT_TANGENTS.with(|t| t.borrow_mut().take())
}

fn remap_limit_tangents(map: &[u32]) {
    LIMIT_TANGENTS.with(|cell| {
        if let Some(t) = cell.borrow_mut().as_mut() {
            t.remap(map);
        }
    });
}

fn build_limit_tangents(positions: &[Vec4], mesh: &Cage) -> Option<LimitTangents> {
    let nv = positions.len();
    let mut counts = vec![0u32; nv];
    let mut face_count = 0usize;
    for face in mesh.topology.faces() {
        if face.len() != 4 {
            return None;
        }
        for &v in face {
            let v = v as usize;
            if v >= nv {
                return None;
            }
            counts[v] += 1;
        }
        face_count += 1;
    }
    if face_count == 0 {
        return None;
    }
    let mut offsets = vec![0u32; nv + 1];
    for i in 0..nv {
        offsets[i + 1] = offsets[i] + counts[i];
    }
    let total = offsets[nv] as usize;
    let mut cursor = offsets[..nv].to_vec();
    let mut next = vec![0u32; total];
    let mut prev = vec![0u32; total];
    let mut diag = vec![0u32; total];
    for face in mesh.topology.faces() {
        for k in 0..4 {
            let v = face[k] as usize;
            let slot = cursor[v] as usize;
            cursor[v] += 1;
            next[slot] = face[(k + 1) % 4];
            prev[slot] = face[(k + 3) % 4];
            diag[slot] = face[(k + 2) % 4];
        }
    }
    let mut out_offsets = Vec::with_capacity(nv + 1);
    let mut out_ids = Vec::new();
    let mut out_values = Vec::new();
    for v in 0..nv {
        out_offsets.push(out_ids.len() as u32);
        let start = offsets[v] as usize;
        let end = offsets[v + 1] as usize;
        let n = end - start;
        // The stencil below is quadratic in the valence. A larger fan
        // keeps the finite-difference frame.
        if !(3..=64).contains(&n) {
            continue;
        }
        let mut local: Vec<(u32, u32, u32)> =
            (start..end).map(|k| (next[k], prev[k], diag[k])).collect();
        local.sort_unstable_by_key(|e| e.0);
        if local.windows(2).any(|w| w[0].0 == w[1].0) {
            continue;
        }
        let mut edges = Vec::with_capacity(n);
        let mut diags = Vec::with_capacity(n);
        let first = local[0].0;
        let mut cur = first;
        let mut ok = true;
        for _ in 0..n {
            let Ok(idx) = local.binary_search_by_key(&cur, |e| e.0) else {
                ok = false;
                break;
            };
            edges.push(cur);
            diags.push(local[idx].2);
            cur = local[idx].1;
        }
        if !ok || cur != first {
            continue;
        }
        let mut unique = edges.clone();
        unique.sort_unstable();
        unique.dedup();
        if unique.len() != n {
            continue;
        }
        let nf = n as f64;
        let theta = std::f64::consts::TAU / nf;
        let ct = theta.cos();
        let divisor = (ct + 5.0) + ((ct + 9.0) * (ct + 1.0)).sqrt();
        if divisor <= 0.0 {
            continue;
        }
        let coeff = (16.0 / nf / divisor) * 0.5 / (nf + 5.0);
        for (j, &neighbor) in edges.iter().enumerate() {
            let mut t = [0.0f64; 3];
            for i in 0..n {
                let a = (i as f64 - j as f64) * theta;
                // The first Fourier mode of the ring's left eigenvector.
                let we = coeff * (1.0 + ct + ((1.0 + ct) * (9.0 + ct)).sqrt()) * a.cos();
                let wd = coeff * (a.cos() + (a + theta).cos());
                let pe = positions[edges[i] as usize].truncate();
                let pd = positions[diags[i] as usize].truncate();
                t[0] += we * pe.x as f64 + wd * pd.x as f64;
                t[1] += we * pe.y as f64 + wd * pd.y as f64;
                t[2] += we * pe.z as f64 + wd * pd.z as f64;
            }
            out_ids.push(neighbor);
            out_values.push([t[0] as f32, t[1] as f32, t[2] as f32]);
        }
    }
    out_offsets.push(out_ids.len() as u32);
    Some(LimitTangents {
        offsets: out_offsets,
        ids: out_ids,
        values: out_values,
    })
}

#[derive(Default, Clone, Copy)]
struct Ring {
    valence: u32,
    neighbors: Vec3,
    diagonal: Vec3,
    boundary: Vec3,
    ends: u32,
    non_manifold: u32,
}

pub(super) fn project(
    engine: &Engine,
    mesh: &mut Cage,
    corners: Option<(&Cage, u32)>,
) -> Result<()> {
    let positions = mesh.positions.cpu()?;
    if CAPTURE_TANGENTS.with(|a| a.get())
        && let Some(tangents) = build_limit_tangents(positions, mesh)
    {
        LIMIT_TANGENTS.with(|cell| *cell.borrow_mut() = Some(tangents));
    }
    let mut rings = vec![Ring::default(); positions.len()];
    let mut incidence = HashMap::new();
    for face in mesh.topology.faces() {
        ensure!(face.len() == 4, "invalid subdivision quad");
        for i in 0..4 {
            let a = face[i];
            let b = face[(i + 1) % 4];
            let r = &mut rings[a as usize];
            r.valence += 1;
            r.neighbors += positions[b as usize].truncate();
            r.diagonal += positions[face[(i + 2) % 4] as usize].truncate();
            let (count, balance) = incidence.entry(base_edge_key(a, b)).or_insert((0u32, 0i32));
            *count += 1;
            *balance += if a < b { 1 } else { -1 };
        }
    }
    for ((a, b), (count, balance)) in incidence {
        if count == 2 && balance == 0 {
            continue;
        }
        for (v, w) in [(a, b), (b, a)] {
            rings[v as usize].ends += 1;
            rings[v as usize].non_manifold += u32::from(count >= 2);
            rings[v as usize].boundary += positions[w as usize].truncate();
        }
    }
    let mut result = Vec::with_capacity(positions.len());
    let mut controls = None;
    let mut pins = Vec::new();
    if let Some((coarse, quality)) = corners {
        pins = ba_geonodes_gpu::subdivision_junctions(coarse)?;
        controls = Some((coarse.positions.cpu()?, 0.25f32.powi(quality as i32)));
    }
    for (index, (p, r)) in positions.iter().zip(rings).enumerate() {
        let p = p.truncate();
        let n = r.valence as f32;
        let point = match r.ends {
            _ if pins.get(index) == Some(&true) => p,
            0 if r.valence >= 3 => (p * (n * n) + 4. * r.neighbors + r.diagonal) / (n * (n + 5.)),
            // A crease ending at an open edge is a pinned junction,
            // not a smooth two-sided boundary.
            2 if r.non_manifold != 1 => {
                let limit = (4. * p + r.boundary) / 6.;
                // OpenSubdiv terminates a single-face boundary corner at
                // the requested isolation depth. Its displacement from the
                // cubic limit shrinks by 1/4 per step, independent of the
                // output sampling resolution. Other boundary points are
                // ordinary limit samples.
                if r.valence == 1
                    && let Some((source, weight)) = controls
                    && let Some(original) = source.get(index)
                {
                    limit + (original.truncate() - limit) * weight
                } else {
                    limit
                }
            }
            _ => p,
        };
        ensure!(point.is_finite(), "non-finite subdivision limit");
        result.push(point.extend(1.));
    }
    *mesh = mesh.with_positions(engine, engine.upload_owned(result)?)?;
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
    let mut map: Vec<u32> = (0..output.positions.len() as u32).collect();
    for (k, &dest) in indices.iter().enumerate() {
        if first + k < map.len() && dest < map.len() {
            map[first + k] = dest as u32;
        }
    }
    remap_limit_tangents(&map);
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
// vertex order, so use the authored edge directions and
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
            let mirror = expected[..1]
                .iter()
                .chain(expected[1..].iter().rev())
                .zip(actual)
                .all(|(&v, &w)| w == v as u32 + offset);
            if !direct && !reverse && !mirror {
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
    if !(1..=6).contains(&levels) {
        return;
    }
    let Some(base) = BaseCage::new(authored, cage) else {
        return;
    };
    let Some(max) = 1u32.checked_shl(levels) else {
        return;
    };
    let nverts = cage.vertex_count();
    let vcount = output.positions.len();
    let per_corner = 4usize.pow(levels - 1);
    let (quads, tail) = output.corner_verts.as_chunks::<4>();
    if !tail.is_empty()
        || cage.topology.indices.len().checked_mul(per_corner) != Some(quads.len())
        || output.face_offsets.len() != quads.len() + 1
        || output
            .face_offsets
            .iter()
            .enumerate()
            .any(|(i, &v)| v as usize != 4 * i)
    {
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
    // A patch coordinate determines its Blender index directly. Check
    // consistency through the vertex permutation instead of materializing
    // four hash entries per quad and then walking that table again.
    let mut target = vec![usize::MAX; vcount];
    for (i, t) in target.iter_mut().take(edge_start).enumerate() {
        *t = i;
    }
    // The planner emits children in parent-loop order. A quad's
    // ordinal within a coarse corner is therefore a base-four address:
    // each digit selects the next rotated child. Decode directly from
    // the final stream instead of rebuilding every intermediate cage.
    let mut blocks = quads.chunks_exact(per_corner);
    for (fi, face) in base.faces.iter().enumerate() {
        for loop_index in 0..face.len() {
            let Some(block) = blocks.next() else {
                return;
            };
            for (ordinal, quad) in block.iter().enumerate() {
                let (patch, mut start, mut x, mut y) = if face.len() == 4 {
                    let corner = loop_index as u32;
                    let (dx, dy) = corner_offset(corner);
                    (0, corner, dx, dy)
                } else {
                    (loop_index as u32, 0, 0, 0)
                };
                for depth in (0..levels - 1).rev() {
                    let child = ((ordinal >> (2 * depth)) & 3) as u32;
                    start = (start + child) & 3;
                    let (dx, dy) = corner_offset(start);
                    x = 2 * x + dx;
                    y = 2 * y + dy;
                }
                for (pos, &vid) in quad.iter().enumerate() {
                    let (dx, dy) = corner_offset((start + pos as u32) & 3);
                    let key = (fi as u32, patch, x + dx, y + dy);
                    let Some(dest) = ptex_target(&base, key, max, nv, edge_start, &inner_starts)
                    else {
                        return;
                    };
                    let Some(slot) = target.get_mut(vid as usize) else {
                        return;
                    };
                    if *slot != usize::MAX && *slot != dest {
                        return;
                    }
                    *slot = dest;
                }
            }
        }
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
    let map: Vec<u32> = target.iter().map(|&t| t as u32).collect();
    remap_limit_tangents(&map);
    // Every corner index and permutation slot was validated above.
    for index in &mut output.corner_verts {
        *index = target[*index as usize] as i32;
    }
    let mut positions = vec![[0.0f32; 3]; vcount];
    for (&dest, &point) in target.iter().zip(&output.positions) {
        positions[dest] = point;
    }
    output.positions = positions;
}
