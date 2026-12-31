//! The subdivision planner returns a refined control cage. Blender's default
//! Catmull-Clark modifier samples the *limit* surface at those vertices.
//! After the first subdivision all faces are quads, so the limit masks use
//! only the one-ring, even at extraordinary vertices.
use anyhow::{Result, ensure};
use ba_data_abi::blend::mesh::Mesh;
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
        if n < 3 {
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

const CREASE_INFINITE: f32 = 10.0;

fn child_sharpness(s: f32) -> f32 {
    if s <= 0.0 {
        0.0
    } else if s >= CREASE_INFINITE {
        CREASE_INFINITE
    } else if s > 1.0 {
        s - 1.0
    } else {
        0.0
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LimitRule {
    Smooth,
    Crease,
    Corner,
}

fn limit_rule(sharp_count: usize) -> LimitRule {
    match sharp_count {
        0 | 1 => LimitRule::Smooth,
        2 => LimitRule::Crease,
        _ => LimitRule::Corner,
    }
}

fn closed_limit_point(
    p: Vec3,
    r: &Ring,
    n: f32,
    sharp: &[(u32, f32)],
    positions: &[Vec4],
) -> Vec3 {
    let smooth = (p * (n * n) + 4. * r.neighbors + r.diagonal) / (n * (n + 5.));
    let parent = limit_rule(sharp.len());
    if parent == LimitRule::Smooth {
        return smooth;
    }
    let parent_point = match parent {
        LimitRule::Corner => p,
        LimitRule::Crease => {
            let n1 = positions[sharp[0].0 as usize].truncate();
            let n2 = positions[sharp[1].0 as usize].truncate();
            (4. * p + n1 + n2) / 6.
        }
        LimitRule::Smooth => smooth,
    };
    let child: Vec<(u32, f32)> = sharp
        .iter()
        .copied()
        .filter(|&(_, s)| child_sharpness(s) > 0.0)
        .collect();
    let child_rule = limit_rule(child.len());
    let child_point = match child_rule {
        LimitRule::Corner => p,
        LimitRule::Crease => {
            let n1 = positions[child[0].0 as usize].truncate();
            let n2 = positions[child[1].0 as usize].truncate();
            (4. * p + n1 + n2) / 6.
        }
        LimitRule::Smooth => smooth,
    };
    if parent == child_rule {
        return parent_point;
    }
    let mut sum = 0.0f32;
    let mut count = 0usize;
    for &(_, s) in sharp {
        if s > 0.0 && s <= 1.0 {
            sum += s;
            count += 1;
        }
    }
    let p_weight = if count == 0 {
        0.0
    } else {
        (sum / count as f32).clamp(0.0, 1.0)
    };
    parent_point * p_weight + child_point * (1.0 - p_weight)
}

pub(super) fn project(
    engine: &Engine,
    mesh: &mut Cage,
    corners: Option<(&Cage, u32, u32)>,
    creased: bool,
    sharp_edges: &[(u32, u32, f32)],
) -> Result<()> {
    if !creased
        && !CAPTURE_TANGENTS.with(Cell::get)
        && let Some((coarse, levels, quality)) = corners
        && super::osd_limit::try_project(engine, coarse, mesh, levels, quality)?
    {
        return Ok(());
    }
    let positions = mesh.positions.cpu()?;
    if CAPTURE_TANGENTS.with(|a| a.get())
        && let Some(tangents) = build_limit_tangents(positions, mesh)
    {
        LIMIT_TANGENTS.with(|cell| *cell.borrow_mut() = Some(tangents));
    }
    let mut sharp_map: HashMap<(u32, u32), f32> = HashMap::new();
    for &(a, b, s) in sharp_edges {
        if a != b && s.is_finite() && s > 0.0 {
            sharp_map.insert(base_edge_key(a, b), s);
        }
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
    let mut interior_sharp: Vec<Vec<(u32, f32)>> = vec![Vec::new(); positions.len()];
    for (&(a, b), &(count, balance)) in &incidence {
        if count == 2 && balance == 0 {
            if let Some(&s) = sharp_map.get(&base_edge_key(a, b))
                && s > 0.0
                && a != b
            {
                let (ua, ub) = (a as usize, b as usize);
                if ua < interior_sharp.len() && ub < interior_sharp.len() {
                    if ua < ub {
                        let (left, right) = interior_sharp.split_at_mut(ub);
                        left[ua].push((b, s));
                        right[0].push((a, s));
                    } else {
                        let (left, right) = interior_sharp.split_at_mut(ua);
                        left[ub].push((a, s));
                        right[0].push((b, s));
                    }
                }
            }
            continue;
        }
        for (v, w) in [(a, b), (b, a)] {
            rings[v as usize].ends += 1;
            rings[v as usize].non_manifold += u32::from(count >= 2);
            rings[v as usize].boundary += positions[w as usize].truncate();
        }
    }
    for list in &mut interior_sharp {
        list.sort_unstable_by_key(|&(neighbor, _)| neighbor);
    }
    let mut result = Vec::with_capacity(positions.len());
    let mut controls = None;
    let mut pins = Vec::new();
    if let Some((coarse, _, quality)) = corners {
        pins = ba_geonodes_gpu::subdivision_junctions(coarse)?;
        controls = Some((coarse.positions.cpu()?, 0.25f32.powi(quality as i32)));
    }
    for (index, (p, r)) in positions.iter().zip(rings).enumerate() {
        let p = p.truncate();
        let n = r.valence as f32;
        let point = match r.ends {
            _ if pins.get(index) == Some(&true) => p,
            0 if r.valence >= 3 => {
                closed_limit_point(p, &r, n, &interior_sharp[index], positions)
            }
            // A crease ending at an open edge is a pinned junction,
            // not a smooth two-sided boundary.
            2 if r.non_manifold != 1 => {
                if !interior_sharp[index].is_empty() {
                    p
                } else {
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
            }
            1 if interior_sharp[index].len() == 1 => match interior_sharp[index][0] {
                (nb, _) if (nb as usize) < positions.len() => {
                    (4. * p + r.boundary + positions[nb as usize].truncate()) / 6.
                }
                _ => p,
            },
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
    if output.weights.len() == output.positions.len() {
        let old_w = output.weights[first..first + indices.len()].to_vec();
        for (&dest, w) in indices.iter().zip(old_w) {
            output.weights[dest] = w;
        }
    }
    for color in &mut output.colors {
        if color.domain == ba_data_abi::blend::mesh::MeshDomain::Point
            && color.values.len() == output.positions.len()
        {
            let old_c = color.values[first..first + indices.len()].to_vec();
            for (&dest, c) in indices.iter().zip(old_c) {
                color.values[dest] = c;
            }
        }
    }
    for attr in &mut output.float2_attributes {
        if attr.domain == ba_data_abi::blend::mesh::MeshDomain::Point
            && attr.values.len() == output.positions.len()
        {
            let mut vals = attr.values.to_vec();
            let old_a = vals[first..first + indices.len()].to_vec();
            for (&dest, a) in indices.iter().zip(old_a) {
                vals[dest] = a;
            }
            attr.values = vals.into();
        }
    }
    for v in &mut output.corner_verts {
        if let Some(&index) = (*v as usize)
            .checked_sub(first)
            .and_then(|i| indices.get(i))
        {
            *v = index as i32;
        }
    }
    // Multires reads its displacement grids in planner order first.
    if !CAPTURE_TANGENTS.with(Cell::get) {
        restore_loop_order(original, 1, output);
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
    verts: usize,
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
        Self::from_parts(n, faces, edges)
    }

    fn authored(mesh: &Mesh) -> Option<Self> {
        let n = mesh.positions.len();
        let mut faces = Vec::with_capacity(mesh.face_count());
        for fi in 0..mesh.face_count() {
            let face = mesh.face_verts(fi)?;
            if face.iter().any(|&v| v < 0 || v as usize >= n) {
                return None;
            }
            faces.push(face.iter().map(|&v| v as u32).collect());
        }
        let mut edges = Vec::with_capacity(mesh.edges.len());
        for &[a, b] in &mesh.edges {
            if a < 0 || b < 0 || a as usize >= n || b as usize >= n || a == b {
                return None;
            }
            edges.push([a as u32, b as u32]);
        }
        Self::from_parts(n, faces, edges)
    }

    fn from_parts(verts: usize, faces: Vec<Vec<u32>>, edges: Vec<[u32; 2]>) -> Option<Self> {
        if faces.is_empty() || edges.is_empty() {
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
            verts,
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

// Start of every coarse face's interior block in Blender's vertex layout.
fn inner_starts(base: &BaseCage, max: u32, vcount: usize) -> Option<Vec<usize>> {
    let nv = max as usize - 1;
    let half = max as usize / 2;
    let mut cursor = base.verts.checked_add(base.edges.len().checked_mul(nv)?)?;
    let mut starts = Vec::with_capacity(base.faces.len());
    for face in &base.faces {
        starts.push(cursor);
        let add = if face.len() == 4 {
            nv.checked_mul(nv)?
        } else {
            ((half - 1).checked_mul(half)?)
                .checked_mul(face.len())?
                .checked_add(1)?
        };
        cursor = cursor.checked_add(add)?;
    }
    (cursor == vcount).then_some(starts)
}

pub(super) fn restore_level_order(authored: &Mesh, cage: &Cage, levels: u32, output: &mut Mesh) {
    if !(1..=11).contains(&levels) {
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
    let nv = max as usize - 1;
    let edge_start = nverts;
    let Some(inner_starts) = inner_starts(&base, max, vcount) else {
        return;
    };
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
    if output.weights.len() == vcount {
        let mut weights = vec![Vec::new(); vcount];
        for (&dest, w) in target.iter().zip(std::mem::take(&mut output.weights)) {
            weights[dest] = w;
        }
        output.weights = weights;
    }
    for color in &mut output.colors {
        if color.domain == ba_data_abi::blend::mesh::MeshDomain::Point && color.values.len() == vcount {
            let mut vals = vec![[0.0f32; 4]; vcount];
            for (&dest, &c) in target.iter().zip(&color.values) {
                vals[dest] = c;
            }
            color.values = vals;
        }
    }
    for attr in &mut output.float2_attributes {
        if attr.domain == ba_data_abi::blend::mesh::MeshDomain::Point && attr.values.len() == vcount {
            let mut vals = vec![[0.0f32; 2]; vcount];
            for (&dest, &a) in target.iter().zip(attr.values.iter()) {
                vals[dest] = a;
            }
            attr.values = vals.into();
        }
    }
    // Multires reads its displacement grids in planner order first.
    if !CAPTURE_TANGENTS.with(Cell::get) {
        reorder_loops(&base, levels, output);
    }
}

fn rotated(quad: [usize; 4], rotation: usize) -> [usize; 4] {
    std::array::from_fn(|k| quad[(k + 4 - rotation) % 4])
}

// subdiv_foreach_loops: the quads of every coarse face in Blender's order,
// each starting at the corner nearest its ptex grid origin.
fn subdivided_loops(base: &BaseCage, max: u32, inner_starts: &[usize]) -> Option<Vec<[usize; 4]>> {
    let edge_start = base.verts;
    let nv = max as usize - 1;
    let half = max as usize / 2;
    let mut out = Vec::new();
    for (face, &start) in base.faces.iter().zip(inner_starts) {
        let n = face.len();
        let inner = half - 1;
        let per_patch = half * inner;
        let first = start + 1;
        if n == 4 {
            for y in 1..nv {
                for x in 1..nv {
                    let v0 = start + (y - 1) * nv + (x - 1);
                    out.push([v0, v0 + 1, v0 + nv + 1, v0 + nv]);
                }
            }
        } else {
            for corner in 0..n {
                let patch = first + corner * per_patch;
                for y in 1..inner {
                    for x in 1..=inner {
                        let v0 = patch + (y - 1) * (inner + 1) + (x - 1);
                        out.push([v0, v0 + 1, v0 + inner + 2, v0 + inner + 1]);
                    }
                }
            }
            for corner in 0..n {
                if inner < 2 {
                    break;
                }
                let next = (corner + 1) % n;
                let mut current = first + corner * per_patch + inner;
                let mut other = first + next * per_patch + per_patch - half;
                let (mut v0, mut v1) = (current, other);
                for _ in 1..inner {
                    current += inner + 1;
                    other += 1;
                    out.push(rotated([v0, v1, other, current], 3));
                    (v0, v1) = (current, other);
                }
            }
            for corner in 0..n {
                if half < 2 {
                    break;
                }
                let end = first + corner * per_patch + per_patch - 1;
                let prev_end = first + ((corner + n - 1) % n) * per_patch + per_patch - 1;
                out.push(rotated([start, prev_end, end - 1, end], 2));
            }
        }
        for corner in 0..n {
            let prev = (corner + n - 1) % n;
            let (vert, prev_vert) = (face[corner], face[prev]);
            let &edge = base
                .edge_map
                .get(&base_edge_key(vert, face[(corner + 1) % n]))?;
            let &prev_edge = base.edge_map.get(&base_edge_key(prev_vert, vert))?;
            let flip = base.edges[edge][1] == vert;
            let prev_end = edge_start
                + prev_edge * nv
                + if base.edges[prev_edge][0] == prev_vert {
                    nv - 1
                } else {
                    0
                };
            let (mut v0, mut v3) = (vert as usize, prev_end);
            if n == 4 {
                let (side, stride) = match corner {
                    0 => (start, 1),
                    1 => (start + nv - 1, nv as isize),
                    2 => (start + nv * nv - 1, -1),
                    _ => (start + nv * (nv - 1), -(nv as isize)),
                };
                for i in 0..nv {
                    let v1 = edge_start + edge * nv + if flip { nv - 1 - i } else { i };
                    let v2 = side.checked_add_signed(stride * i as isize)?;
                    out.push(rotated([v0, v1, v2, v3], corner));
                    (v0, v3) = (v1, v2);
                }
                continue;
            }
            let patch = first + corner * per_patch;
            for i in 0..=inner {
                let v1 = edge_start + edge * nv + if flip { nv - 1 - i } else { i };
                let v2 = if inner >= 1 { patch + i } else { start };
                out.push([v0, v1, v2, v3]);
                (v0, v3) = (v1, v2);
            }
            let flip_prev = base.edges[prev_edge][1] == vert;
            (v0, v3) = (patch, prev_end);
            for i in 0..inner {
                let v1 = if i + 1 == inner {
                    first + prev * per_patch + inner
                } else {
                    v0 + inner + 1
                };
                let v2 = if flip_prev {
                    v3.checked_sub(1)?
                } else {
                    v3 + 1
                };
                out.push(rotated([v0, v1, v2, v3], 1));
                (v0, v3) = (v1, v2);
            }
        }
    }
    Some(out)
}

fn canonical(quad: [i32; 4]) -> ([i32; 4], usize) {
    let shift = (0..4).min_by_key(|&k| quad[k]).unwrap_or(0);
    (std::array::from_fn(|k| quad[(shift + k) % 4]), shift)
}

// Vertices already follow Blender's layout. Reorder the quads, and rotate
// each one, to the loop stream subdiv_to_mesh writes. Corner and face
// values move with them.
fn reorder_loops(base: &BaseCage, levels: u32, output: &mut Mesh) -> Option<()> {
    if !(1..=11).contains(&levels) {
        return None;
    }
    let max = 1u32 << levels;
    let corners = output.corner_verts.len();
    let nverts = output.positions.len();
    let (quads, tail) = output.corner_verts.as_chunks::<4>();
    let optional = |len: usize, domain: usize| len == 0 || len == domain;
    let valid_domain = |d: ba_data_abi::blend::mesh::MeshDomain, len: usize| match d {
        ba_data_abi::blend::mesh::MeshDomain::Corner => len == corners,
        ba_data_abi::blend::mesh::MeshDomain::Point => len == nverts,
        ba_data_abi::blend::mesh::MeshDomain::Face => len == quads.len(),
        _ => false,
    };
    if !tail.is_empty()
        || output.face_offsets.len() != quads.len() + 1
        || output
            .face_offsets
            .iter()
            .enumerate()
            .any(|(i, &v)| v as usize != 4 * i)
        || !optional(output.uvs.len(), corners)
        || !optional(output.corner_edges.len(), corners)
        || !optional(output.material_indices.len(), quads.len())
        || !optional(output.sharp_face.len(), quads.len())
        || output
            .uv_maps
            .iter()
            .any(|l| l.domain != ba_data_abi::blend::mesh::MeshDomain::Corner || l.values.len() != corners)
        || output
            .float2_attributes
            .iter()
            .any(|l| !valid_domain(l.domain, l.values.len()))
        || output
            .colors
            .iter()
            .any(|c| !valid_domain(c.domain, c.values.len()))
        || output.custom_normals.is_some()
    {
        return None;
    }
    let starts = inner_starts(base, max, output.positions.len())?;
    let loops = subdivided_loops(base, max, &starts)?;
    if loops.len() != quads.len() {
        return None;
    }
    let mut lookup = HashMap::with_capacity(quads.len());
    for (face, &quad) in quads.iter().enumerate() {
        let (key, shift) = canonical(quad);
        if lookup.insert(key, (face, shift)).is_some() {
            return None;
        }
    }
    // Source corner of every output corner.
    let mut order = Vec::with_capacity(corners);
    let mut faces = Vec::with_capacity(quads.len());
    let mut verts = Vec::with_capacity(corners);
    for quad in loops {
        let quad = quad.map(|v| v as i32);
        let (key, shift) = canonical(quad);
        let (face, source_shift) = lookup.remove(&key)?;
        faces.push(face);
        for k in 0..4 {
            order.push(4 * face + (source_shift + 4 - shift + k) % 4);
        }
        verts.extend(quad);
    }
    output.corner_verts = verts;
    let active_idx = output
        .uv_maps
        .iter()
        .position(|l| std::sync::Arc::ptr_eq(&output.uvs, &l.values));
    if !output.uvs.is_empty() {
        output.uvs = order.iter().map(|&c| output.uvs[c]).collect();
    }
    for (idx, layer) in output.uv_maps.iter_mut().enumerate() {
        if Some(idx) == active_idx {
            layer.values = output.uvs.clone();
        } else {
            layer.values = order.iter().map(|&c| layer.values[c]).collect();
        }
    }
    for attr in &mut output.float2_attributes {
        match attr.domain {
            ba_data_abi::blend::mesh::MeshDomain::Corner => {
                if let Some(m) = output.uv_maps.iter().find(|l| l.name == attr.name) {
                    attr.values = m.values.clone();
                } else {
                    attr.values = order.iter().map(|&c| attr.values[c]).collect();
                }
            }
            ba_data_abi::blend::mesh::MeshDomain::Face => {
                attr.values = faces.iter().map(|&f| attr.values[f]).collect();
            }
            _ => {}
        }
    }
    for color in &mut output.colors {
        match color.domain {
            ba_data_abi::blend::mesh::MeshDomain::Corner => {
                color.values = order.iter().map(|&c| color.values[c]).collect();
            }
            ba_data_abi::blend::mesh::MeshDomain::Face => {
                color.values = faces.iter().map(|&f| color.values[f]).collect();
            }
            _ => {}
        }
    }
    if !output.corner_edges.is_empty() {
        output.corner_edges = order.iter().map(|&c| output.corner_edges[c]).collect();
    }
    if !output.material_indices.is_empty() {
        output.material_indices = faces.iter().map(|&f| output.material_indices[f]).collect();
    }
    if !output.sharp_face.is_empty() {
        output.sharp_face = faces.iter().map(|&f| output.sharp_face[f]).collect();
    }
    Some(())
}

/// Reorders a subdivided authored cage whose vertices follow Blender's
/// layout to Blender's face and corner order.
pub(super) fn restore_loop_order(authored: &Mesh, levels: u32, output: &mut Mesh) {
    if let Some(base) = BaseCage::authored(authored) {
        reorder_loops(&base, levels, output);
    }
}
