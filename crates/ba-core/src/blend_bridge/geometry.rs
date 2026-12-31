//! Geometry conversion between Blender polygon meshes and BSG1 triangles.
//!
//! BSG1 stores triangle lists with either one normal per vertex or one normal
//! per triangle corner, while Blender stores polygons with corner attributes.
//! Lowering triangulates polygons in corner space, carries UV and material slots, and
//! expands corner normals only when flat or custom shading needs them.

use anyhow::{Result, anyhow, bail, ensure};
use ba_data_abi::blend::{
    mesh::{CustomNormals, Mesh as BlendMesh, MeshDomain},
    writer::Geometry,
};
use ba_data_abi::scene_graph::{Id, Mesh as SceneMesh, MeshView};
use std::collections::{HashMap, hash_map::Entry};

#[path = "corner_tris.rs"]
pub(super) mod corner_tris;

// A face whose ear clipping runs out of work keeps the bounded fallback and
// clears `exact`. So does the rest of the mesh after it: a mesh pays for
// that search once.
fn triangulate(
    count: usize,
    point: impl Fn(usize) -> [f32; 3],
    output: &mut Vec<[usize; 3]>,
    exact: &mut bool,
) -> Result<()> {
    if *exact {
        if corner_tris::corner_tris(count, &point, output) {
            return Ok(());
        }
        *exact = false;
    }
    crate::triangulate::triangles(count, point, output)
}

/// Expand polygon corners into triangle corners and their owning face indices,
/// in the same loop order as lowering. Degenerate triangles are skipped like
/// the lowering path.
pub(super) fn expanded_faces(
    mesh: &BlendMesh,
    positions: &[[f32; 3]],
) -> Result<(Vec<usize>, Vec<usize>)> {
    for &vertex in &mesh.corner_verts {
        if vertex < 0 || vertex as usize >= positions.len() {
            bail!("corner vertex index out of range");
        }
    }
    let mut corners = Vec::new();
    let mut faces = Vec::new();
    let mut triangles = Vec::new();
    let mut exact = true;
    for (face, pair) in mesh.face_offsets.windows(2).enumerate() {
        let start = usize::try_from(pair[0]).map_err(|_| anyhow!("negative face offset"))?;
        let end = usize::try_from(pair[1]).map_err(|_| anyhow!("negative face offset"))?;
        if start > end || end > mesh.corner_verts.len() {
            bail!("invalid face offsets");
        }
        triangles.clear();
        triangulate(
            end - start,
            |i| positions[mesh.corner_verts[start + i] as usize],
            &mut triangles,
            &mut exact,
        )?;
        for triangle in &triangles {
            let raw = [start + triangle[0], start + triangle[1], start + triangle[2]];
            let verts = [
                mesh.corner_verts[raw[0]],
                mesh.corner_verts[raw[1]],
                mesh.corner_verts[raw[2]],
            ];
            if verts[0] == verts[1] || verts[1] == verts[2] || verts[0] == verts[2] {
                continue;
            }
            for &corner in &raw {
                corners.push(corner);
                faces.push(face);
            }
        }
    }
    Ok((corners, faces))
}

/// Blender 5.3 stores flat faces in the optional `sharp_face` boolean layer.
/// When the layer is absent (or shorter) every face is smooth, matching RNA
/// `use_smooth` and Cycles' smooth flag.
fn is_smooth(m: &BlendMesh, face: usize) -> bool {
    !m.sharp_face.get(face).copied().unwrap_or(false)
}

fn checked_normal(normal: [f32; 3], what: &str) -> Result<[f32; 3]> {
    if normal.iter().any(|value| !value.is_finite()) {
        bail!("non-finite {what}");
    }
    let v = glam::DVec3::from_array(normal.map(f64::from));
    Ok(v.try_normalize()
        .unwrap_or(glam::DVec3::Z)
        .as_vec3()
        .to_array())
}

fn polygon_normal(positions: &[[f32; 3]], verts: &[i32]) -> [f32; 3] {
    let mut normal = [0f32; 3];
    let mut a = positions[verts[verts.len() - 1] as usize];
    for &vertex in verts {
        let b = positions[vertex as usize];
        normal[0] += (a[1] - b[1]) * (a[2] + b[2]);
        normal[1] += (a[2] - b[2]) * (a[0] + b[0]);
        normal[2] += (a[0] - b[0]) * (a[1] + b[1]);
        a = b;
    }
    let length_squared = normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2];
    if length_squared > 1e-35 && length_squared.is_finite() {
        let scale = 1. / length_squared.sqrt();
        let result = normal.map(|value| value * scale);
        if result.iter().all(|value| value.is_finite()) {
            return result;
        }
    }
    [0., 0., 1.]
}

fn corner_angle(dot: f32) -> f32 {
    use std::f32::consts::{FRAC_PI_2, PI};
    let m = 1. - (1. - dot.abs().min(1.));
    let angle =
        (1. - m).sqrt() * (FRAC_PI_2 + m * (-0.213_300_99 + m * (0.077_980_48 - m * 0.021_640_95)));
    if dot < 0. { PI - angle } else { angle }
}

fn normalize(mut vector: [f32; 3]) -> [f32; 3] {
    let length = (vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2]).sqrt();
    if length > 0. && length.is_finite() {
        vector[0] /= length;
        vector[1] /= length;
        vector[2] /= length;
        vector
    } else {
        [0.; 3]
    }
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn compute_vertex_normals(
    positions: &[[f32; 3]],
    corner_verts: &[i32],
    face_offsets: &[i32],
    face_normals: &[[f32; 3]],
) -> Vec<[f32; 3]> {
    let mut sums = vec![[0f32; 3]; positions.len()];
    let mut used = vec![false; positions.len()];
    for (face, pair) in face_offsets.windows(2).enumerate() {
        let start = pair[0] as usize;
        let end = pair[1] as usize;
        let verts = &corner_verts[start..end];
        let normal = face_normals[face];
        for (i, &vertex) in verts.iter().enumerate() {
            let index = vertex as usize;
            let p = positions[index];
            let prev = positions[verts[(i + verts.len() - 1) % verts.len()] as usize];
            let next = positions[verts[(i + 1) % verts.len()] as usize];
            let angle = corner_angle(dot(normalize(sub(prev, p)), normalize(sub(next, p))));
            used[index] = true;
            for (sum, value) in sums[index].iter_mut().zip(normal) {
                *sum += value * angle;
            }
        }
    }
    sums.into_iter()
        .zip(used)
        .enumerate()
        .map(|(index, (sum, used))| {
            let normal = if used {
                normalize(sum)
            } else {
                normalize(positions[index])
            };
            if dot(normal, normal) > 0. {
                normal
            } else {
                [0., 0., 1.]
            }
        })
        .collect()
}

const CUSTOM_NORMAL_NONE: u32 = u32::MAX;
const CUSTOM_NORMAL_SHARP: u32 = CUSTOM_NORMAL_NONE - 1;

fn decode_corner_normal(
    n: [f32; 3],
    first: [f32; 3],
    last: [f32; 3],
    alpha: f32,
    pair: [i16; 2],
) -> [f32; 3] {
    use std::f32::consts::TAU;
    const LIMIT: f32 = 1. - 1e-4;
    let a = dot(n, first);
    let b = dot(n, last);
    if pair[0] == 0 || a.abs() >= LIMIT || b.abs() >= LIMIT || alpha == 0. {
        return n;
    }
    let x = normalize(sub(first, n.map(|v| v * a)));
    let y = normalize([
        n[1] * x[2] - n[2] * x[1],
        n[2] * x[0] - n[0] * x[2],
        n[0] * x[1] - n[1] * x[0],
    ]);
    let end = normalize(sub(last, n.map(|v| v * b)));
    let cos = dot(x, end);
    let beta = if cos >= LIMIT {
        TAU
    } else if dot(y, end) < 0. {
        TAU - corner_angle(cos)
    } else {
        corner_angle(cos)
    };
    let angle =
        |q: i16, limit: f32| f32::from(q) / 32767. * if q > 0 { limit } else { TAU - limit };
    let (sa, ca) = angle(pair[0], alpha).sin_cos();
    let (sb, cb) = angle(pair[1], beta).sin_cos();
    std::array::from_fn(|k| ca * n[k] + sa * (cb * x[k] + sb * y[k]))
}

/// Encode a unit custom normal into Blender's `INT16_2D` corner-normal-space
/// representation (`BKE_lnor_space_custom_normal_to_data`), the exact inverse
/// of `decode_corner_normal`.
fn encode_corner_normal(
    n: [f32; 3],
    first: [f32; 3],
    last: [f32; 3],
    ref_alpha: f32,
    custom: [f32; 3],
) -> [i16; 2] {
    use std::f32::consts::TAU;
    const LIMIT: f32 = 1. - 1e-4;
    let a = dot(n, first);
    let b = dot(n, last);
    if a.abs() >= LIMIT || b.abs() >= LIMIT || ref_alpha == 0. {
        return [0, 0];
    }
    let cos_a = dot(n, custom);
    if cos_a >= 1. - 1e-6 {
        return [0, 0];
    }
    let x = normalize(sub(first, n.map(|v| v * a)));
    let y = normalize([
        n[1] * x[2] - n[2] * x[1],
        n[2] * x[0] - n[0] * x[2],
        n[0] * x[1] - n[1] * x[0],
    ]);
    let end = normalize(sub(last, n.map(|v| v * b)));
    let cos_end = dot(x, end);
    let ref_beta = if cos_end >= LIMIT {
        TAU
    } else if dot(y, end) < 0. {
        TAU - corner_angle(cos_end)
    } else {
        corner_angle(cos_end)
    };
    let alpha = corner_angle(cos_a);
    let proj = normalize(sub(custom, n.map(|v| v * cos_a)));
    let beta = if dot(proj, proj) == 0. {
        0.
    } else {
        let cos_b = dot(x, proj);
        if dot(y, proj) < 0. {
            TAU - corner_angle(cos_b)
        } else {
            corner_angle(cos_b)
        }
    };
    let quant = |ang: f32, limit: f32| -> i16 {
        let f = if ang <= limit {
            if limit > 0. { ang / limit } else { 0. }
        } else {
            let rem = TAU - limit;
            if rem > 0. { (ang - TAU) / rem } else { 0. }
        };
        (f * 32767.).round().clamp(-32767., 32767.) as i16
    };
    [quant(alpha, ref_alpha), quant(beta, ref_beta)]
}

/// Encode optional per-corner custom normals into Blender's smooth-fan
/// `INT16_2D` representation, average per smooth fan, and decode back to
/// unit corner normals (matching `BKE_lnor_space_custom_normal_to_data` +
/// `Mesh::corner_normals`, as used by `bevel_harden_normals`).
pub(super) fn roundtrip_fan_normals(
    m: &BlendMesh,
    custom: &[Option<[f32; 3]>],
) -> Result<Vec<[f32; 3]>> {
    let fno = face_normals(m, 1);
    fan_normals_inner(m, &fno, None, Some(custom))
}

/// Walk sharp-edge fans in Blender order, optionally decoding custom normals. Each signed short pair stores
/// angles relative to the ordered smooth fan at the corner, not an octahedral
/// direction; zero pairs are no-ops left to the normal shading path.
pub(super) fn fan_normals(
    m: &BlendMesh,
    face_normals: &[[f32; 3]],
    pairs: Option<&[[i16; 2]]>,
) -> Result<Vec<[f32; 3]>> {
    fan_normals_inner(m, face_normals, pairs, None)
}

fn fan_normals_inner(
    m: &BlendMesh,
    face_normals: &[[f32; 3]],
    pairs: Option<&[[i16; 2]]>,
    custom_in: Option<&[Option<[f32; 3]>]>,
) -> Result<Vec<[f32; 3]>> {
    let count = m.corner_verts.len();
    // An evaluated cage may carry no edge domain. Plain fans only need to
    // know which corners share an edge, so number the vertex pairs.
    let numbered;
    let (corner_edges, edges): (&[i32], usize) = if m.corner_edges.len() == count {
        (&m.corner_edges, m.edges.len())
    } else if m.corner_edges.is_empty() && pairs.is_none() && !m.sharp_edge.contains(&true) {
        let mut ids = HashMap::new();
        let mut list = Vec::with_capacity(count);
        for pair in m.face_offsets.windows(2) {
            let (start, end) = (pair[0] as usize, pair[1] as usize);
            for c in start..end {
                let (a, b) = (
                    m.corner_verts[c],
                    m.corner_verts[if c + 1 == end { start } else { c + 1 }],
                );
                let next = ids.len() as i32;
                list.push(*ids.entry((a.min(b), a.max(b))).or_insert(next));
            }
        }
        numbered = list;
        (&numbered, ids.len())
    } else {
        bail!("missing custom normal topology");
    };
    if pairs.is_some_and(|p| p.len() != count) {
        bail!("missing custom normal topology");
    }
    let mut owner = vec![0u32; count];
    let mut sides = vec![[CUSTOM_NORMAL_NONE; 2]; edges];
    for (f, pair) in m.face_offsets.windows(2).enumerate() {
        let start = pair[0] as usize;
        let end = pair[1] as usize;
        owner[start..end].fill(f as u32);
        for (k, &edge) in corner_edges
            .get(start..end)
            .unwrap_or_default()
            .iter()
            .enumerate()
        {
            let c = start + k;
            let edge = edge as usize;
            let side = sides
                .get_mut(edge)
                .ok_or_else(|| anyhow!("invalid custom normal edge"))?;
            if m.sharp_face.get(f) == Some(&true)
                || m.sharp_edge.get(edge) == Some(&true)
                || side[1] != CUSTOM_NORMAL_NONE
            {
                *side = [CUSTOM_NORMAL_SHARP; 2];
            } else if side[0] == CUSTOM_NORMAL_NONE {
                side[0] = c as u32;
            } else {
                side[1] = c as u32;
            }
        }
    }
    let next = |c: usize| {
        let f = owner[c] as usize;
        if c + 1 == m.face_offsets[f + 1] as usize {
            m.face_offsets[f] as usize
        } else {
            c + 1
        }
    };
    let prev = |c: usize| {
        let f = owner[c] as usize;
        if c == m.face_offsets[f] as usize {
            m.face_offsets[f + 1] as usize - 1
        } else {
            c - 1
        }
    };
    // Link a corner across its incoming edge to the adjacent face. Walking
    // from an outgoing boundary gives Blender's reference edge; a closed fan
    // starts at the smallest corner number.
    let mut link = vec![CUSTOM_NORMAL_NONE; count];
    let mut boundary = vec![true; count];
    for [a, b] in sides {
        if b >= CUSTOM_NORMAL_SHARP {
            continue;
        }
        let (a, b) = (a as usize, b as usize);
        if m.corner_verts[a] == m.corner_verts[next(b)]
            && m.corner_verts[b] == m.corner_verts[next(a)]
        {
            link[next(a)] = b as u32;
            link[next(b)] = a as u32;
            boundary[a] = false;
            boundary[b] = false;
        }
    }
    let point = |i: usize| m.positions[m.corner_verts[i] as usize];
    let mut result = vec![[0.; 3]; count];
    let mut fan = Vec::new();
    for open in [true, false] {
        for (start, &outside) in boundary.iter().enumerate() {
            if outside != open || link[start] == CUSTOM_NORMAL_SHARP {
                continue;
            }
            let center = point(start);
            let direction = |i: usize| normalize(sub(point(i), center));
            fan.clear();
            let mut c = start;
            let mut n = [0.; 3];
            let mut sum = [0i64; 2];
            loop {
                fan.push(c);
                let angle = corner_angle(dot(direction(prev(c)), direction(next(c))));
                let normal = face_normals[owner[c] as usize];
                for k in 0..3 {
                    n[k] += normal[k] * angle;
                }
                if let Some(pairs) = pairs {
                    for (s, q) in sum.iter_mut().zip(pairs[c]) {
                        *s += i64::from(q);
                    }
                }
                let other = std::mem::replace(&mut link[c], CUSTOM_NORMAL_SHARP);
                if other == CUSTOM_NORMAL_NONE || other as usize == start {
                    break;
                }
                if other == CUSTOM_NORMAL_SHARP || fan.len() > count {
                    bail!("invalid corner fan");
                }
                c = other as usize;
            }
            n = if fan.len() == 1 || dot(n, n) == 0. {
                face_normals[owner[start] as usize]
            } else {
                normalize(n)
            };
            let has_custom_in = custom_in.is_some_and(|ci| fan.iter().any(|&i| ci[i].is_some()));
            if sum == [0, 0] && !has_custom_in {
                for &i in &fan {
                    result[i] = n;
                }
                continue;
            }
            let first = direction(next(start));
            let last = direction(prev(c));
            let mut alpha = fan
                .iter()
                .map(|&i| corner_angle(dot(n, direction(next(i)))))
                .sum::<f32>();
            if open {
                alpha += corner_angle(dot(n, last));
            }
            alpha /= (fan.len() + usize::from(open)) as f32;
            if let Some(ci) = custom_in {
                for &i in &fan {
                    if let Some(cn) = ci[i] {
                        let q = encode_corner_normal(n, first, last, alpha, cn);
                        sum[0] += i64::from(q[0]);
                        sum[1] += i64::from(q[1]);
                    }
                }
                if sum == [0, 0] {
                    for &i in &fan {
                        result[i] = n;
                    }
                    continue;
                }
            }
            let value = decode_corner_normal(
                n,
                first,
                last,
                alpha,
                sum.map(|x| (x / fan.len() as i64) as i16),
            );
            for &i in &fan {
                result[i] = value;
            }
        }
    }
    Ok(result)
}

/// Split triangle fans only at boundaries, non-manifold edges and creases.
pub fn smooth_by_angle(mesh: &mut ba_data_abi::scene_graph::Mesh, degrees: f32) -> Result<()> {
    ensure!(
        mesh.indices.len() <= i32::MAX as usize / 3
            && mesh
                .indices
                .iter()
                .flatten()
                .all(|&i| (i as usize) < mesh.positions.len() && i <= i32::MAX as u32),
        "invalid smooth topology"
    );
    let mut m = BlendMesh {
        positions: std::mem::take(&mut mesh.positions),
        corner_verts: mesh.indices.iter().flatten().map(|&i| i as i32).collect(),
        face_offsets: (0..=mesh.indices.len()).map(|i| (3 * i) as i32).collect(),
        ..Default::default()
    };
    let faces = face_normals(&m, 1);
    let threshold = degrees.to_radians().cos();
    let mut edges = HashMap::new();
    for (f, &[i, j, k]) in mesh.indices.iter().enumerate() {
        for (a, b) in [(i, j), (j, k), (k, i)] {
            let (edge, other) = *edges.entry((a.min(b), a.max(b))).or_insert_with(|| {
                m.edges.push([a as i32, b as i32]);
                m.sharp_edge.push(false);
                (m.edges.len() - 1, f)
            });
            m.corner_edges.push(edge as i32);
            if f != other && glam::Vec3::from(faces[f]).dot(faces[other].into()) < threshold {
                m.sharp_edge[edge] = true;
            }
        }
    }
    let normals = fan_normals(&m, &faces, None);
    mesh.positions = m.positions;
    mesh.normals = normals?;
    mesh.corner_normals = true;
    mesh.tri_flags.fill(1);
    Ok(())
}

// Face normals do not share reductions. Partition only this independent
// phase: vertex sums below must still run in polygon order on every CPU.
pub(super) fn face_normals(m: &BlendMesh, workers: usize) -> Vec<[f32; 3]> {
    let count = m.face_count();
    let mut result = vec![[0.; 3]; count];
    let fill = |first: usize, output: &mut [[f32; 3]]| {
        for (i, normal) in output.iter_mut().enumerate() {
            let face = first + i;
            let start = m.face_offsets[face] as usize;
            let end = m.face_offsets[face + 1] as usize;
            *normal = polygon_normal(&m.positions, &m.corner_verts[start..end]);
        }
    };
    let workers = workers.clamp(1, 8).min(count);
    if workers <= 1 {
        fill(0, &mut result);
    } else {
        let chunk = count.div_ceil(workers);
        std::thread::scope(|scope| {
            let (first, rest) = result.split_at_mut(chunk);
            for (i, output) in rest.chunks_mut(chunk).enumerate() {
                scope.spawn(move || fill((i + 1) * chunk, output));
            }
            fill(0, first);
        });
    }
    result
}

/// Precomputed vertex->incident-face CSR adjacency and base triangulation for
/// topology-preserving dynamic meshes (e.g. shape-key / deform-only animation).
/// Every vertex's incident corners are stored in ascending polygon order so
/// parallel angle-weighted vertex normal accumulation is bit-identical to
/// sequential `compute_vertex_normals`.
pub(super) struct DeformTopologyCache {
    vertex_count: usize,
    face_count: usize,
    /// CSR offsets of length `vertex_count + 1`.
    csr_offsets: Vec<u32>,
    /// `(face_idx, prev_vert, next_vert)` per incident corner in ascending face order.
    csr_entries: Vec<(u32, u32, u32)>,
    /// Starting triangle index in `prev_indices` for each face (length `face_count + 1`).
    /// Present only when every face has 3 or 4 corners and zero degenerate triangles were dropped.
    face_tri_offsets: Option<Vec<u32>>,
    /// Base triangulation indices from the cached snapshot.
    prev_indices: Vec<[u32; 3]>,
    /// True when the mesh uses smooth vertex normals (no flat faces, no sharp edges,
    /// no custom normals) so `normals` is one normal per vertex.
    #[allow(dead_code)]
    pub smooth_vertex_normals: bool,
}

impl DeformTopologyCache {
    pub(super) fn build(m: &BlendMesh, base_indices: Vec<[u32; 3]>) -> Option<Self> {
        let vertex_count = m.positions.len();
        let face_count = m.face_count();
        if vertex_count == 0 || face_count == 0 || vertex_count > u32::MAX as usize {
            return None;
        }
        // Only accelerate pure smooth vertex-normal meshes (no flat faces, no sharp edges, no custom normals).
        let any_flat = (0..face_count).any(|f| !is_smooth(m, f));
        let has_sharp_edges = m.sharp_edge.contains(&true);
        let smooth_vertex_normals = !any_flat && !has_sharp_edges;
        if !smooth_vertex_normals {
            return None;
        }
        // Build exact-order CSR vertex->incident-face table.
        let mut counts = vec![0u32; vertex_count];
        for pair in m.face_offsets.windows(2) {
            let start = usize::try_from(pair[0]).ok()?;
            let end = usize::try_from(pair[1]).ok()?;
            for &v in m.corner_verts.get(start..end)? {
                let vi = usize::try_from(v).ok()?;
                if vi >= vertex_count {
                    return None;
                }
                counts[vi] += 1;
            }
        }
        let mut csr_offsets = Vec::with_capacity(vertex_count + 1);
        let mut total = 0u32;
        for &c in &counts {
            csr_offsets.push(total);
            total = total.checked_add(c)?;
        }
        csr_offsets.push(total);
        let mut write_pos = csr_offsets[..vertex_count].to_vec();
        let mut csr_entries = vec![(0u32, 0u32, 0u32); total as usize];
        for (face, pair) in m.face_offsets.windows(2).enumerate() {
            let start = pair[0] as usize;
            let end = pair[1] as usize;
            let verts = &m.corner_verts[start..end];
            let len = verts.len();
            for (i, &v) in verts.iter().enumerate() {
                let vi = v as usize;
                let prev = verts[(i + len - 1) % len] as u32;
                let next = verts[(i + 1) % len] as u32;
                let pos = write_pos[vi] as usize;
                write_pos[vi] += 1;
                csr_entries[pos] = (face as u32, prev, next);
            }
        }
        // Check if every face is a triangle or quad with non-degenerate vertices so
        // per-face triangulation offsets are exact and 100% parallelizable.
        let mut tri_offsets = Vec::with_capacity(face_count + 1);
        let mut tri_cursor = 0u32;
        let mut all_simple = true;
        for pair in m.face_offsets.windows(2) {
            let start = pair[0] as usize;
            let end = pair[1] as usize;
            let n = end - start;
            tri_offsets.push(tri_cursor);
            if n == 3 {
                let v0 = m.corner_verts[start];
                let v1 = m.corner_verts[start + 1];
                let v2 = m.corner_verts[start + 2];
                if v0 == v1 || v1 == v2 || v0 == v2 {
                    all_simple = false;
                    break;
                }
                tri_cursor = tri_cursor.checked_add(1)?;
            } else if n == 4 {
                let v0 = m.corner_verts[start];
                let v1 = m.corner_verts[start + 1];
                let v2 = m.corner_verts[start + 2];
                let v3 = m.corner_verts[start + 3];
                if v0 == v1 || v0 == v2 || v0 == v3 || v1 == v2 || v1 == v3 || v2 == v3 {
                    all_simple = false;
                    break;
                }
                tri_cursor = tri_cursor.checked_add(2)?;
            } else {
                all_simple = false;
                break;
            }
        }
        tri_offsets.push(tri_cursor);
        let face_tri_offsets =
            (all_simple && tri_cursor as usize == base_indices.len()).then_some(tri_offsets);
        Some(Self {
            vertex_count,
            face_count,
            csr_offsets,
            csr_entries,
            face_tri_offsets,
            prev_indices: base_indices,
            smooth_vertex_normals,
        })
    }

    /// Attempt fast topology-preserving deformation lowering for `positions`.
    /// Returns `Some(vertex_normals)` if every face's Blender-exact triangulation
    /// matches `prev_indices` identically; returns `None` if any quad diagonal
    /// flipped (caller falls back seamlessly to full `geometry::lower`).
    pub(super) fn try_deform_normals(
        &self,
        m: &BlendMesh,
        positions: &[[f32; 3]],
    ) -> Option<Vec<[f32; 3]>> {
        if positions.len() != self.vertex_count || m.face_count() != self.face_count {
            return None;
        }
        let tri_offsets = self.face_tri_offsets.as_ref()?;
        let workers = if self.vertex_count >= 32_768 {
            std::thread::available_parallelism()
                .map_or(1, usize::from)
                .clamp(1, 16)
        } else {
            1
        };

        // 1) Parallel check that triangulation is bit-identical to `prev_indices`
        //    AND compute face normals in the same pass!
        let mut f_normals = vec![[0.0f32; 3]; self.face_count];
        let corner_verts = m.corner_verts.as_slice();
        let face_offsets = m.face_offsets.as_slice();
        let prev_indices = self.prev_indices.as_slice();
        let tri_ok = {
            let run_chunk = |first_face: usize, out: &mut [[f32; 3]]| -> bool {
                let mut tris = Vec::with_capacity(2);
                for (i, fn_slot) in out.iter_mut().enumerate() {
                    let face = first_face + i;
                    let start = face_offsets[face] as usize;
                    let end = face_offsets[face + 1] as usize;
                    let verts = &corner_verts[start..end];
                    *fn_slot = polygon_normal(positions, verts);
                    let t0 = tri_offsets[face] as usize;
                    if verts.len() == 3 {
                        let expected = [verts[0] as u32, verts[1] as u32, verts[2] as u32];
                        if prev_indices[t0] != expected {
                            return false;
                        }
                    } else {
                        tris.clear();
                        if !corner_tris::corner_tris(
                            4,
                            |k| positions[verts[k] as usize],
                            &mut tris,
                        ) || tris.len() != 2
                        {
                            return false;
                        }
                        let e0 = [
                            verts[tris[0][0]] as u32,
                            verts[tris[0][1]] as u32,
                            verts[tris[0][2]] as u32,
                        ];
                        let e1 = [
                            verts[tris[1][0]] as u32,
                            verts[tris[1][1]] as u32,
                            verts[tris[1][2]] as u32,
                        ];
                        if prev_indices[t0] != e0 || prev_indices[t0 + 1] != e1 {
                            return false;
                        }
                    }
                }
                true
            };
            if workers <= 1 {
                run_chunk(0, &mut f_normals)
            } else {
                let chunk = self.face_count.div_ceil(workers);
                std::thread::scope(|scope| {
                    let (first, rest) = f_normals.split_at_mut(chunk);
                    let mut handles = Vec::with_capacity(workers);
                    for (i, slice) in rest.chunks_mut(chunk).enumerate() {
                        let first_face = (i + 1) * chunk;
                        handles.push(scope.spawn(move || run_chunk(first_face, slice)));
                    }
                    let mut ok = run_chunk(0, first);
                    for h in handles {
                        ok &= h.join().unwrap_or(false);
                    }
                    ok
                })
            }
        };
        if !tri_ok {
            return None;
        }

        // 2) Parallel bit-exact angle-weighted vertex normals using CSR in ascending face order!
        let mut v_normals = vec![[0.0f32; 3]; self.vertex_count];
        let csr_offsets = self.csr_offsets.as_slice();
        let csr_entries = self.csr_entries.as_slice();
        let f_normals_ref = f_normals.as_slice();
        let run_verts = |first_v: usize, out: &mut [[f32; 3]]| {
            for (i, dst) in out.iter_mut().enumerate() {
                let v = first_v + i;
                let s = csr_offsets[v] as usize;
                let e = csr_offsets[v + 1] as usize;
                if s == e {
                    let n = normalize(positions[v]);
                    *dst = if dot(n, n) > 0. { n } else { [0., 0., 1.] };
                    continue;
                }
                let p = positions[v];
                let mut sum = [0.0f32; 3];
                for &(face, prev_v, next_v) in &csr_entries[s..e] {
                    let prev = positions[prev_v as usize];
                    let next = positions[next_v as usize];
                    let angle = corner_angle(dot(normalize(sub(prev, p)), normalize(sub(next, p))));
                    let n = f_normals_ref[face as usize];
                    sum[0] += n[0] * angle;
                    sum[1] += n[1] * angle;
                    sum[2] += n[2] * angle;
                }
                let n = normalize(sum);
                *dst = if dot(n, n) > 0. { n } else { [0., 0., 1.] };
            }
        };
        if workers <= 1 {
            run_verts(0, &mut v_normals);
        } else {
            let chunk = self.vertex_count.div_ceil(workers);
            std::thread::scope(|scope| {
                let (first, rest) = v_normals.split_at_mut(chunk);
                for (i, slice) in rest.chunks_mut(chunk).enumerate() {
                    let first_v = (i + 1) * chunk;
                    scope.spawn(move || run_verts(first_v, slice));
                }
                run_verts(0, first);
            });
        }
        Some(v_normals)
    }
}

/// Lower a Blender polygon mesh to a validated BSG1 triangle mesh.
pub(super) fn lower(m: &BlendMesh, slots: Vec<Id>) -> Result<SceneMesh> {
    let mut output = lower_attributes(m, slots)?;
    output.positions.clone_from(&m.positions);
    Ok(output)
}

/// The last modifier owns its evaluated positions. Move that allocation
/// into the scene after all corner and face lookups finish.
pub(super) fn lower_owned(m: BlendMesh, slots: Vec<Id>) -> Result<SceneMesh> {
    let mut output = lower_attributes(&m, slots)?;
    output.positions = m.positions;
    Ok(output)
}

fn lower_attributes(m: &BlendMesh, slots: Vec<Id>) -> Result<SceneMesh> {
    if m.positions.len() > i32::MAX as usize {
        bail!("mesh too large");
    }
    if m.positions
        .iter()
        .any(|position| position.iter().any(|value| !value.is_finite()))
    {
        bail!("non-finite vertex position");
    }

    let face_count = if m.face_offsets.is_empty() {
        if !m.corner_verts.is_empty() {
            bail!("missing face offsets");
        }
        0
    } else {
        if m.face_offsets.iter().any(|&offset| offset < 0) {
            bail!("negative face offset");
        }
        if m.face_offsets[0] != 0 {
            bail!("invalid face offsets");
        }
        let last = *m.face_offsets.last().unwrap();
        if last as usize != m.corner_verts.len() {
            bail!("invalid face offsets");
        }
        for pair in m.face_offsets.windows(2) {
            if pair[1] < pair[0] || pair[1] - pair[0] < 3 {
                bail!("invalid face offset span");
            }
        }
        m.face_offsets.len() - 1
    };
    if face_count > 0 && slots.is_empty() {
        bail!("mesh has faces but no material slots");
    }
    if !m.material_indices.is_empty() && m.material_indices.len() != face_count {
        bail!("material index count does not match faces");
    }
    for &vertex in &m.corner_verts {
        if vertex < 0 || vertex as usize >= m.positions.len() {
            bail!("corner vertex index out of range");
        }
    }

    let has_uvs = !m.uvs.is_empty();
    if has_uvs {
        if m.uvs.len() != m.corner_verts.len() {
            bail!("uv count does not match corner count");
        }
        if m.uvs
            .iter()
            .any(|uv| uv.iter().any(|value| !value.is_finite()))
        {
            bail!("non-finite uv");
        }
    }

    let last_slot = slots.len().saturating_sub(1);
    let workers = if face_count >= 131_072 {
        std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(face_count / 65_536)
    } else {
        1
    };
    let face_normals = face_normals(m, workers);

    let resolved_corner;
    let mut custom_corner = None;
    let mut custom_face = None;
    let mut custom_point = None;
    if let Some(custom) = m.custom_normals.as_ref() {
        match custom {
            CustomNormals::Float(MeshDomain::Corner, values) => {
                if values.len() != m.corner_verts.len() {
                    bail!("custom corner normal count mismatch");
                }
                custom_corner = Some(values.as_slice());
            }
            CustomNormals::Float(MeshDomain::Face, values) => {
                if values.len() != face_count {
                    bail!("custom face normal count mismatch");
                }
                custom_face = Some(values.as_slice());
            }
            CustomNormals::Float(MeshDomain::Point, values) => {
                if values.len() != m.positions.len() {
                    bail!("custom point normal count mismatch");
                }
                custom_point = Some(values.as_slice());
            }
            CustomNormals::Encoded(MeshDomain::Corner, pairs) => {
                if pairs.iter().any(|p| *p != [0, 0]) {
                    resolved_corner = fan_normals(m, &face_normals, Some(pairs))?;
                    custom_corner = Some(resolved_corner.as_slice());
                }
            }
            CustomNormals::Encoded(_, pairs) if pairs.iter().all(|p| *p == [0, 0]) => (),
            _ => bail!("unsupported split-normal encoding"),
        }
    }

    let any_smooth = (0..face_count).any(|i| is_smooth(m, i));
    let any_flat = (0..face_count).any(|face| !is_smooth(m, face));
    let fans = if custom_point.is_none()
        && custom_corner.is_none()
        && custom_face.is_none()
        && (m.sharp_edge.contains(&true) || any_flat)
        && any_smooth
    {
        Some(fan_normals(m, &face_normals, None)?)
    } else {
        None
    };
    let vertex_normals = if let Some(values) =
        custom_point.or_else(|| (!m.normals.is_empty()).then_some(m.normals.as_slice()))
    {
        if values.len() != m.positions.len() {
            bail!("normal count does not match vertices");
        }
        values
            .iter()
            .map(|&normal| checked_normal(normal, "vertex normal"))
            .collect::<Result<Vec<_>>>()?
    } else {
        compute_vertex_normals(
            &m.positions,
            &m.corner_verts,
            &m.face_offsets,
            &face_normals,
        )
    };

    let corner_normals = face_count > 0
        && (any_flat || fans.is_some() || custom_corner.is_some() || custom_face.is_some());

    let triangle_capacity = m.face_offsets.windows(2).fold(0usize, |sum, pair| {
        sum.saturating_add((pair[1] - pair[0]) as usize - 2)
    });
    if triangle_capacity > i32::MAX as usize / 3 {
        bail!("too many triangles");
    }
    let mut indices = Vec::with_capacity(triangle_capacity);
    let mut uvs = Vec::new();
    if has_uvs {
        uvs.try_reserve_exact(triangle_capacity * 3)?;
    }
    let mut tri_material = Vec::with_capacity(triangle_capacity);
    let mut tri_flags = Vec::with_capacity(triangle_capacity);
    let mut triangles = Vec::new();
    let mut corner_normal_values = Vec::new();
    if corner_normals {
        corner_normal_values.try_reserve_exact(triangle_capacity * 3)?;
    }

    let mut exact = true;
    for face in 0..face_count {
        let start = m.face_offsets[face] as usize;
        let end = m.face_offsets[face + 1] as usize;
        let smooth = is_smooth(m, face);
        let flag = u8::from(smooth);
        // Blender permits stale indices after slot removal.
        let material = (m.material_indices.get(face).copied().unwrap_or(0).max(0) as usize)
            .min(last_slot) as u32;
        let flat_normal = face_normals[face];
        triangulate(
            end - start,
            |i| m.positions[m.corner_verts[start + i] as usize],
            &mut triangles,
            &mut exact,
        )?;
        for triangle in &triangles {
            let corners = triangle.map(|i| start + i);
            let verts = [
                m.corner_verts[corners[0]],
                m.corner_verts[corners[1]],
                m.corner_verts[corners[2]],
            ];
            if verts[0] == verts[1] || verts[1] == verts[2] || verts[0] == verts[2] {
                continue;
            }
            indices.push([
                u32::try_from(verts[0]).map_err(|_| anyhow!("mesh too large"))?,
                u32::try_from(verts[1]).map_err(|_| anyhow!("mesh too large"))?,
                u32::try_from(verts[2]).map_err(|_| anyhow!("mesh too large"))?,
            ]);
            tri_material.push(material);
            tri_flags.push(flag);
            if has_uvs {
                for corner in corners {
                    uvs.push(m.uvs[corner]);
                }
            }
            if corner_normals {
                for corner in corners {
                    let normal = if let Some(values) = custom_corner {
                        checked_normal(values[corner], "corner normal")?
                    } else if let Some(values) = custom_face {
                        checked_normal(values[face], "face normal")?
                    } else if custom_point.is_some() {
                        vertex_normals[m.corner_verts[corner] as usize]
                    } else if !smooth {
                        flat_normal
                    } else if let Some(values) = &fans {
                        values[corner]
                    } else {
                        vertex_normals[m.corner_verts[corner] as usize]
                    };
                    corner_normal_values.push(normal);
                }
            }
        }
    }

    let normals = if corner_normals {
        corner_normal_values
    } else {
        vertex_normals
    };
    Ok(SceneMesh {
        positions: Vec::new(),
        indices,
        normals,
        corner_normals,
        uv: uvs,
        tri_material,
        tri_flags,
        attrs: Vec::new(),
        slots,
        author_topology: ba_data_abi::scene_graph::NULL,
        deform: ba_data_abi::scene_graph::NULL,
    })
}

// BSG1 raw float slabs require positive zero, just like Codec::put.
pub(super) fn color_bytes(v: f32) -> [u8; 4] {
    (if v == 0. { 0. } else { v }).to_le_bytes()
}

fn encode_color_stream(
    mesh: &BlendMesh,
    lowered: &SceneMesh,
    color: &ba_data_abi::blend::mesh::ColorAttribute,
    loops: &mut Option<Vec<usize>>,
) -> Result<Option<(u16, Vec<u8>)>> {
    if color.values.is_empty() || !color.values.iter().flatten().all(|v| v.is_finite()) {
        return Ok(None);
    }
    Ok(Some(match color.domain {
        MeshDomain::Point if color.values.len() == lowered.positions.len() => (
            1,
            color
                .values
                .iter()
                .flatten()
                .copied()
                .flat_map(color_bytes)
                .collect(),
        ),
        MeshDomain::Corner if color.values.len() == mesh.corner_verts.len() => {
            if loops.is_none() {
                let mut indices = Vec::with_capacity(lowered.indices.len() * 3);
                let mut triangles = Vec::new();
                let mut exact = true;
                for pair in mesh.face_offsets.windows(2) {
                    let start = pair[0] as usize;
                    triangulate(
                        (pair[1] - pair[0]) as usize,
                        |i| lowered.positions[mesh.corner_verts[start + i] as usize],
                        &mut triangles,
                        &mut exact,
                    )?;
                    indices.extend(triangles.iter().flatten().map(|&i| start + i));
                }
                *loops = Some(indices);
            }
            (
                4,
                loops
                    .as_ref()
                    .unwrap()
                    .iter()
                    .flat_map(|&i| color.values[i])
                    .flat_map(color_bytes)
                    .collect(),
            )
        }
        MeshDomain::Face if color.values.len() == mesh.face_count() => {
            let mut bytes = Vec::with_capacity(lowered.indices.len() * 3 * 16);
            let mut triangles = Vec::new();
            let mut exact = true;
            for (face_idx, pair) in mesh.face_offsets.windows(2).enumerate() {
                let start = pair[0] as usize;
                triangulate(
                    (pair[1] - pair[0]) as usize,
                    |i| lowered.positions[mesh.corner_verts[start + i] as usize],
                    &mut triangles,
                    &mut exact,
                )?;
                let c = color.values[face_idx];
                let cb: [[u8; 4]; 4] = c.map(color_bytes);
                for _ in 0..triangles.len() * 3 {
                    for word in cb {
                        bytes.extend_from_slice(&word);
                    }
                }
            }
            if bytes.len() != lowered.indices.len() * 3 * 16 {
                return Ok(None);
            }
            (4, bytes)
        }
        _ => return Ok(None),
    }))
}

fn push_color_attribute(
    lowered: &mut SceneMesh,
    resources: &mut ba_data_abi::scene_graph::Resources,
    name: &str,
    domain: u16,
    bytes: Vec<u8>,
) -> Result<()> {
    use ba_data_abi::scene_graph::Attribute;
    lowered.attrs.push(Attribute {
        name: resources.string(name)?,
        domain,
        format: 8,
        semantic: 0,
        flags: 0,
        count: if domain == 1 {
            lowered.positions.len() as u64
        } else {
            3 * lowered.indices.len() as u64
        },
        data: resources.raw(8, bytes)?,
    });
    Ok(())
}

/// Color attributes are optional. Gather named corner streams in the
/// same loop order as the final triangles, including split seams.
#[allow(dead_code)]
pub(super) fn colors(
    mesh: &BlendMesh,
    lowered: &mut SceneMesh,
    scene: &mut ba_data_abi::scene_graph::Scene,
) -> Result<()> {
    colors_with_default(mesh, None, lowered, &scene.materials, &mut scene.resources)
}

pub(super) fn colors_with_default(
    mesh: &BlendMesh,
    preferred_default: Option<&str>,
    lowered: &mut SceneMesh,
    materials: &std::collections::BTreeMap<Id, ba_data_abi::scene_graph::MaterialGraph>,
    resources: &mut ba_data_abi::scene_graph::Resources,
) -> Result<()> {
    use ba_data_abi::scene_graph::shader::Value;
    let mut requested = std::collections::HashSet::new();
    for id in &lowered.slots {
        let material = materials.get(id).ok_or_else(|| anyhow!("missing material"))?;
        for node in material.nodes.values() {
            if let Some(Value::Str(name)) = node.params.get("attribute") {
                requested.insert(name.clone());
            }
        }
    }
    let wants_default = requested.remove(".cycles.default_color");
    let default_index = wants_default
        .then(|| {
            preferred_default
                .and_then(|preferred| {
                    mesh.colors
                        .iter()
                        .position(|color| !color.name.starts_with(".ba_") && color.name == preferred)
                })
                .or_else(|| {
                    mesh.colors
                        .iter()
                        .position(|color| !color.name.starts_with(".ba_"))
                })
        })
        .flatten();
    let mut loops = None;
    for (index, color) in mesh.colors.iter().enumerate() {
        let default = default_index == Some(index);
        if requested.is_empty()
            && !default
            && default_index.is_none_or(|di| index > di)
        {
            break;
        }
        let named = requested.remove(color.name.as_str());
        if !named && !default {
            continue;
        }
        if color.name.starts_with(".ba_") || color.values.is_empty() {
            continue;
        }
        let Some((domain, bytes)) = encode_color_stream(mesh, lowered, color, &mut loops)? else {
            continue;
        };
        if named {
            push_color_attribute(lowered, resources, &color.name, domain, bytes.clone())?;
        }
        if default {
            push_color_attribute(
                lowered,
                resources,
                ".cycles.default_color",
                domain,
                bytes,
            )?;
        }
    }
    lowered.attrs.sort_by_key(|a| a.name);
    lowered.attrs.dedup_by_key(|a| a.name);
    Ok(())
}

fn decode_f32_le(bytes: &[u8]) -> f32 {
    f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

/// Convert a BSG1 triangle mesh into geometry for Blender's 5.3 writer.
///
/// `slot_map` maps the mesh's local material slot index to the global material
/// index of the file being written.
pub(super) fn fresh(m: &MeshView<'_>, slot_map: &[i32]) -> Result<Geometry> {
    let vertex_count = m.positions.len();
    let triangle_count = m.indices.len();
    if vertex_count > i32::MAX as usize || triangle_count > (i32::MAX as usize) / 3 {
        bail!("mesh too large");
    }
    if m.tri_material.len() != triangle_count {
        bail!("material index count does not match triangles");
    }

    let mut positions = Vec::new();
    positions.try_reserve_exact(vertex_count)?;
    for index in 0..vertex_count {
        positions.push(
            m.position(index)
                .ok_or_else(|| anyhow!("invalid vertex position"))?,
        );
    }

    let mut face_offsets = Vec::new();
    let mut corner_verts = Vec::new();
    let mut edges = Vec::new();
    let mut edge_lookup = HashMap::new();
    if let Some(raw) = m.uv
        && raw.len() != triangle_count * 3
    {
        bail!("uv count does not match triangle corners");
    }
    let mut material_indices = Vec::with_capacity(triangle_count);
    let mut uvs = Vec::new();
    if m.uv.is_some() {
        uvs.try_reserve_exact(triangle_count * 3)?;
    }
    for triangle_index in 0..triangle_count {
        let triangle = m
            .triangle(triangle_index)
            .ok_or_else(|| anyhow!("invalid triangle indices"))?;
        if triangle[0] == triangle[1] || triangle[1] == triangle[2] || triangle[0] == triangle[2] {
            continue;
        }
        let mut indices = [0i32; 3];
        for (corner, &vertex) in triangle.iter().enumerate() {
            if vertex as usize >= vertex_count {
                bail!("triangle vertex index out of range");
            }
            indices[corner] = i32::try_from(vertex).map_err(|_| anyhow!("mesh too large"))?;
        }
        let row = m.tri_material[triangle_index];
        let local = usize::try_from(u32::from_le_bytes(row))
            .map_err(|_| anyhow!("material slot index out of range"))?;
        let global = *slot_map
            .get(local)
            .ok_or_else(|| anyhow!("local material slot out of range"))?;
        if global < 0 {
            bail!("negative global material index");
        }
        if face_offsets.is_empty() {
            face_offsets.push(0);
        }
        corner_verts.extend_from_slice(&indices);
        for [a, b] in [
            [indices[0], indices[1]],
            [indices[1], indices[2]],
            [indices[2], indices[0]],
        ] {
            let key = if a < b { (a, b) } else { (b, a) };
            if let Entry::Vacant(slot) = edge_lookup.entry(key) {
                let edge_index =
                    i32::try_from(edges.len()).map_err(|_| anyhow!("mesh too large"))?;
                slot.insert(edge_index);
                edges.push([a, b]);
            }
        }
        face_offsets
            .push(i32::try_from(corner_verts.len()).map_err(|_| anyhow!("mesh too large"))?);
        material_indices.push(global);
        if let Some(raw) = m.uv {
            for corner in 0..3 {
                let row = &raw[triangle_index * 3 + corner];
                let uv = [decode_f32_le(&row[..4]), decode_f32_le(&row[4..])];
                if uv.iter().any(|value| !value.is_finite()) {
                    bail!("non-finite uv");
                }
                uvs.push(uv);
            }
        }
    }

    Ok(Geometry {
        positions,
        edges,
        face_offsets,
        corner_verts,
        uvs,
        material_indices,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ba_data_abi::scene_graph::{MeshRecord, NULL};

    fn id(value: u8) -> Id {
        [value; 16]
    }

    fn encode3(values: &[[f32; 3]]) -> Vec<[u8; 12]> {
        values
            .iter()
            .map(|value| {
                let mut bytes = [0u8; 12];
                for (chunk, number) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(value) {
                    chunk.copy_from_slice(&number.to_le_bytes());
                }
                bytes
            })
            .collect()
    }

    fn encode2(values: &[[f32; 2]]) -> Vec<[u8; 8]> {
        values
            .iter()
            .map(|value| {
                let mut bytes = [0u8; 8];
                for (chunk, number) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(value) {
                    chunk.copy_from_slice(&number.to_le_bytes());
                }
                bytes
            })
            .collect()
    }

    fn triangle_indices(values: &[[u32; 3]]) -> Vec<[u8; 12]> {
        values
            .iter()
            .map(|value| {
                let mut bytes = [0u8; 12];
                for (chunk, number) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(value) {
                    chunk.copy_from_slice(&number.to_le_bytes());
                }
                bytes
            })
            .collect()
    }

    fn quad_mesh() -> BlendMesh {
        BlendMesh {
            name: "Quad".into(),
            positions: vec![[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]],
            edges: vec![[0, 1], [1, 2], [2, 3], [3, 0]],
            corner_verts: vec![0, 1, 2, 3],
            corner_edges: vec![0, 1, 2, 3],
            face_offsets: vec![0, 4],
            uvs: vec![[0., 0.], [1., 0.], [1., 1.], [0., 1.]].into(),
            material_indices: vec![1],
            sharp_face: vec![false],
            normals: vec![[0., 0., 1.]; 4],
            ..Default::default()
        }
    }

    #[test]
    fn lower_smooth_quad_triangulates_and_carries_attributes() {
        let m = quad_mesh();
        let slots = vec![id(1), id(2)];
        let out = lower(&m, slots.clone()).unwrap();
        assert_eq!(out.positions, m.positions);
        assert_eq!(out.indices, vec![[0, 1, 2], [0, 2, 3]]);
        assert_eq!(
            out.uv,
            vec![[0., 0.], [1., 0.], [1., 1.], [0., 0.], [1., 1.], [0., 1.]]
        );
        assert_eq!(out.tri_material, vec![1, 1]);
        assert_eq!(out.tri_flags, vec![1, 1]);
        assert!(!out.corner_normals);
        assert_eq!(out.normals, m.normals);
        assert_eq!(out.slots, slots);
        assert!(out.attrs.is_empty());
        assert_eq!(out.author_topology, NULL);
        assert_eq!(out.deform, NULL);
    }

    #[test]
    fn lower_flat_face_uses_corner_face_normals() {
        let m = BlendMesh {
            positions: vec![
                [0., 0., 0.],
                [1., 0., 0.],
                [1., 1., 0.],
                [0., 1., 0.],
                [0., 0., 1.],
            ],
            corner_verts: vec![0, 1, 2, 3, 0, 1, 4],
            face_offsets: vec![0, 4, 7],
            sharp_face: vec![false, true],
            normals: vec![[0., 0., 1.]; 5],
            material_indices: vec![0, 0],
            ..Default::default()
        };
        let out = lower(&m, vec![id(1)]).unwrap();
        assert_eq!(out.indices, vec![[0, 1, 2], [0, 2, 3], [0, 1, 4]]);
        assert_eq!(out.tri_flags, vec![1, 1, 0]);
        assert!(out.corner_normals);
        assert_eq!(out.normals.len(), 9);
        // First quad is smooth and keeps supplied vertex normals.
        for normal in &out.normals[..6] {
            assert_eq!(*normal, [0., 0., 1.]);
        }
        // Flat face normal from (0,0,0),(1,0,0),(0,0,1) points along -Y.
        for normal in &out.normals[6..] {
            assert!((normal[0]).abs() < 1e-6);
            assert!((normal[1] + 1.).abs() < 1e-6);
            assert!((normal[2]).abs() < 1e-6);
        }
    }

    #[test]
    fn lower_missing_sharp_face_is_smooth_in_blender_5_3() {
        let mut m = quad_mesh();
        m.sharp_face.clear();
        let out = lower(&m, vec![id(1), id(2)]).unwrap();
        assert_eq!(out.tri_flags, vec![1, 1]);
        assert!(!out.corner_normals);
    }

    #[test]
    fn lower_defaults_missing_uv_material_and_normals() {
        let m = BlendMesh {
            positions: vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
            corner_verts: vec![0, 1, 2],
            face_offsets: vec![0, 3],
            ..Default::default()
        };
        let out = lower(&m, vec![id(5)]).unwrap();
        assert_eq!(out.indices, vec![[0, 1, 2]]);
        assert!(out.uv.is_empty());
        assert_eq!(out.tri_material, vec![0]);
        assert_eq!(out.tri_flags, vec![1]);
        assert_eq!(out.normals, vec![[0., 0., 1.]; 3]);
    }

    #[test]
    fn lower_empty_mesh_has_no_triangles() {
        let m = BlendMesh::default();
        let out = lower(&m, Vec::new()).unwrap();
        assert!(out.indices.is_empty());
        assert!(out.normals.is_empty());
        assert!(out.uv.is_empty());
        assert!(out.tri_material.is_empty());
        assert!(out.tri_flags.is_empty());
        assert!(!out.corner_normals);
    }

    #[test]
    fn lower_clamps_out_of_range_material_indices() {
        let mut m = quad_mesh();
        m.material_indices[0] = 7;
        let out = lower(&m, vec![id(1), id(2)]).unwrap();
        assert_eq!(out.tri_material, vec![1, 1]);

        m.material_indices[0] = -3;
        let out = lower(&m, vec![id(1), id(2)]).unwrap();
        assert_eq!(out.tri_material, vec![0, 0]);

        m.material_indices[0] = 4;
        let out = lower(&m, vec![id(1)]).unwrap();
        assert_eq!(out.tri_material, vec![0, 0]);
    }

    #[test]
    fn lower_decodes_encoded_corner_normals() {
        let m = BlendMesh {
            positions: vec![[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]],
            edges: vec![[0, 1], [1, 2], [2, 0], [2, 3], [3, 0]],
            corner_verts: vec![0, 1, 2, 0, 2, 3],
            corner_edges: vec![0, 1, 2, 2, 3, 4],
            face_offsets: vec![0, 3, 6],
            custom_normals: Some(CustomNormals::Encoded(
                MeshDomain::Corner,
                vec![
                    [32767, 32767],
                    [0, 0],
                    [0, 0],
                    [32767, 32767],
                    [0, 0],
                    [0, 0],
                ],
            )),
            ..Default::default()
        };
        let out = lower(&m, vec![id(1)]).unwrap();
        assert!(out.corner_normals);
        assert_eq!(out.normals.len(), 6);
        assert_eq!(out.normals[0], out.normals[3]);
        assert!(out.normals[0][1] > 0.99999);
        assert_eq!(out.normals[1], [0., 0., 1.]);
    }

    #[test]
    fn lower_ignores_zero_encoded_corner_normals() {
        let mut m = quad_mesh();
        m.custom_normals = Some(CustomNormals::Encoded(MeshDomain::Corner, vec![[0, 0]; 4]));
        let out = lower(&m, vec![id(1), id(2)]).unwrap();
        assert!(!out.corner_normals);
        assert_eq!(out.normals, m.normals);
    }

    #[test]
    fn lower_uses_custom_corner_normals() {
        let m = BlendMesh {
            positions: vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
            corner_verts: vec![0, 1, 2],
            face_offsets: vec![0, 3],
            normals: vec![[0., 0., 1.]; 3],
            custom_normals: Some(CustomNormals::Float(
                MeshDomain::Corner,
                vec![[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
            )),
            ..Default::default()
        };
        let out = lower(&m, vec![id(1)]).unwrap();
        assert!(out.corner_normals);
        assert_eq!(out.normals, vec![[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]);
    }

    #[test]
    fn sharp_edge_separates_smooth_fans_and_free_normals_override_flat_faces() {
        let mut mesh = BlendMesh {
            positions: vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
            edges: vec![[0, 1], [1, 2], [2, 0], [0, 3], [3, 1]],
            corner_verts: vec![0, 1, 2, 1, 0, 3],
            corner_edges: vec![0, 1, 2, 0, 3, 4],
            face_offsets: vec![0, 3, 6],
            sharp_edge: vec![true, false, false, false, false],
            normals: vec![[1., 0., 0.]; 4],
            ..Default::default()
        };
        let split = lower(&mesh, vec![id(1)]).unwrap();
        assert_eq!(split.normals[0], [0., 0., 1.]);
        assert_eq!(split.normals[4], [0., 1., 0.]);
        mesh.sharp_face = vec![true, true];
        mesh.custom_normals = Some(CustomNormals::Float(
            MeshDomain::Point,
            vec![[-1., 0., 0.]; 4],
        ));
        let override_mesh = lower(&mesh, vec![id(1)]).unwrap();
        assert_eq!(override_mesh.normals, vec![[-1., 0., 0.]; 6]);
    }
    #[test]
    fn lower_rejects_malformed_meshes() {
        let mut m = quad_mesh();
        m.positions[0][0] = f32::NAN;
        assert!(lower(&m, vec![id(1), id(2)]).is_err());

        let mut m = quad_mesh();
        m.corner_verts[1] = 9;
        assert!(lower(&m, vec![id(1), id(2)]).is_err());

        let mut m = quad_mesh();
        m.material_indices.push(0);
        assert!(lower(&m, vec![id(1), id(2)]).is_err());

        let m = quad_mesh();
        assert!(lower(&m, Vec::new()).is_err());

        let mut m = quad_mesh();
        m.uvs = vec![[0., 0.]].into();
        assert!(lower(&m, vec![id(1), id(2)]).is_err());

        let mut m = quad_mesh();
        m.normals.pop();
        assert!(lower(&m, vec![id(1), id(2)]).is_err());

        let mut m = quad_mesh();
        m.corner_verts = vec![0, 0, 2, 3];
        let degenerate = lower(&m, vec![id(1), id(2)]).unwrap();
        assert!(
            degenerate
                .indices
                .iter()
                .all(|tri| tri[0] != tri[1] && tri[1] != tri[2] && tri[0] != tri[2])
        );
    }

    fn fresh_view<'a>(
        positions: &'a [[u8; 12]],
        indices: &'a [[u8; 12]],
        uv: Option<&'a [[u8; 8]]>,
        tri_material: &'a [[u8; 4]],
        tri_flags: &'a [u8],
        slots: &'a [Id],
    ) -> MeshView<'a> {
        MeshView {
            record: MeshRecord {
                subtype: 1,
                flags: 0,
                vertices: positions.len() as u32,
                triangles: indices.len() as u32,
                positions: NULL,
                indices: NULL,
                normals: NULL,
                uv: NULL,
                tri_material: NULL,
                tri_flags: NULL,
                attrs: NULL,
                slots: NULL,
                author_topology: NULL,
                deform: NULL,
            },
            positions,
            indices,
            normals: None,
            uv,
            tri_material,
            tri_flags,
            slots,
        }
    }

    #[test]
    fn fresh_converts_triangles_uv_materials_and_edges() {
        let positions = encode3(&[[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]]);
        let indices = triangle_indices(&[[0, 1, 2], [0, 2, 3]]);
        let uvs = encode2(&[[0., 0.], [1., 0.], [1., 1.], [0., 0.], [1., 1.], [0., 1.]]);
        let materials = [[0u8; 4], 1u32.to_le_bytes()];
        let flags = [1u8, 0];
        let slots = [id(1), id(2)];
        let view = fresh_view(&positions, &indices, Some(&uvs), &materials, &flags, &slots);
        let geometry = fresh(&view, &[10, 20]).unwrap();
        assert_eq!(
            geometry.positions,
            vec![[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]]
        );
        assert_eq!(geometry.face_offsets, vec![0, 3, 6]);
        assert_eq!(geometry.corner_verts, vec![0, 1, 2, 0, 2, 3]);
        assert_eq!(geometry.edges, vec![[0, 1], [1, 2], [2, 0], [2, 3], [3, 0]]);
        assert_eq!(geometry.material_indices, vec![10, 20]);
        assert_eq!(
            geometry.uvs,
            vec![[0., 0.], [1., 0.], [1., 1.], [0., 0.], [1., 1.], [0., 1.]]
        );
    }

    #[test]
    fn fresh_handles_empty_and_optional_uv() {
        let positions = encode3(&[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]);
        let indices = triangle_indices(&[[0, 1, 2]]);
        let materials = [[0u8; 4]];
        let flags = [1u8];
        let view = fresh_view(&positions, &indices, None, &materials, &flags, &[]);
        let geometry = fresh(&view, &[7]).unwrap();
        assert!(geometry.uvs.is_empty());
        assert_eq!(geometry.material_indices, vec![7]);

        let empty_pos: Vec<[u8; 12]> = Vec::new();
        let empty_indices: Vec<[u8; 12]> = Vec::new();
        let empty_materials: Vec<[u8; 4]> = Vec::new();
        let empty_flags: Vec<u8> = Vec::new();
        let view = fresh_view(
            &empty_pos,
            &empty_indices,
            None,
            &empty_materials,
            &empty_flags,
            &[],
        );
        let geometry = fresh(&view, &[]).unwrap();
        assert!(geometry.positions.is_empty());
        assert!(geometry.edges.is_empty());
        assert!(geometry.face_offsets.is_empty());
        assert!(geometry.corner_verts.is_empty());
        assert!(geometry.uvs.is_empty());
        assert!(geometry.material_indices.is_empty());
    }

    #[test]
    fn fresh_rejects_invalid_views() {
        let positions = encode3(&[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]);
        let indices = triangle_indices(&[[0, 1, 2]]);
        let materials = [[0u8; 4]];
        let flags = [1u8];

        let view = fresh_view(&positions, &indices, None, &materials, &flags, &[]);
        assert!(fresh(&view, &[]).is_err());
        assert!(fresh(&view, &[-1]).is_err());

        let bad_indices = triangle_indices(&[[0, 1, 3]]);
        let view = fresh_view(&positions, &bad_indices, None, &materials, &flags, &[]);
        assert!(fresh(&view, &[0]).is_err());

        let bad_uvs = encode2(&[[0., 0.]]);
        let view = fresh_view(
            &positions,
            &indices,
            Some(&bad_uvs),
            &materials,
            &flags,
            &[],
        );
        assert!(fresh(&view, &[0]).is_err());
    }

    #[test]
    fn triangulate_completes_stalled_ring_without_a_work_limit() {
        let pentagon = [
            [0., 0., 0.],
            [2., 0., 0.],
            [3., 2., 0.],
            [1., 3., 0.],
            [-1., 2., 0.],
        ];
        let mut triangles = Vec::new();
        let mut exact = true;
        triangulate(5, |i| pentagon[i], &mut triangles, &mut exact).unwrap();
        assert_eq!(triangles, [[4, 0, 1], [1, 2, 3], [1, 3, 4]]);
        let mut stalled: Vec<[f32; 3]> = Vec::new();
        for i in 0..400 {
            let (high, middle) = (0.255 - i as f32 / 32768., 0.19 - i as f32 / 65536.);
            stalled.extend([[high, high, 0.], [0.125, 0.125, 0.], [middle, middle, 0.]]);
        }
        for _ in 0..1000 {
            stalled.extend([[0., 0., 0.], [0.5, 0.51, 0.], [15., 15., 0.]]);
        }
        for i in 0..3900 {
            let (sin, cos) = (std::f32::consts::TAU * i as f32 / 390.).sin_cos();
            stalled.push([2. + 0.5 * cos, 3.5 + 0.5 * sin, 0.]);
        }
        triangulate(stalled.len(), |i| stalled[i], &mut triangles, &mut exact).unwrap();
        assert!(exact);
        assert_eq!(triangles.len(), stalled.len() - 2);
        triangulate(5, |i| pentagon[i], &mut triangles, &mut exact).unwrap();
        assert_eq!(triangles, [[4, 0, 1], [1, 2, 3], [1, 3, 4]]);
    }
}
