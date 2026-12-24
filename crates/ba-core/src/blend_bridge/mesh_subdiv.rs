//! Port of Blender's simple subdivision (`subdiv_to_mesh` with a bilinear
//! OpenSubdiv scheme, as the Subdivide Mesh node runs it). Vertex, edge,
//! corner and face order follow `subdiv_foreach.cc`; attribute interpolation
//! follows `subdiv_mesh.cc`.

use super::mesh_nodes::{Attr, Data, Domain, Geo, Storage, add, scale};
use anyhow::{Result, ensure};

#[derive(Clone, Copy)]
enum Source {
    Copy(usize),
    /// A quad face and the ptex coordinate inside it.
    Quad(usize, [f32; 2]),
    /// A face, one of its corners, and the coordinate in that corner's ptex face.
    Corner(usize, usize, [f32; 2]),
}

fn quad_weights(uv: [f32; 2]) -> [f32; 4] {
    let [u, v] = uv;
    [(1.0 - u) * (1.0 - v), u * (1.0 - v), u * v, (1.0 - u) * v]
}

trait Mix: Copy {
    fn half(a: Self, b: Self) -> Self;
    fn four(w: [f32; 4], v: [Self; 4]) -> Self;
    fn center(values: &[Self], weight: f32) -> Self;
}

impl Mix for f32 {
    fn half(a: Self, b: Self) -> Self {
        0.5 * a + 0.5 * b
    }
    fn four(w: [f32; 4], v: [Self; 4]) -> Self {
        w[0] * v[0] + w[1] * v[1] + w[2] * v[2] + w[3] * v[3]
    }
    fn center(values: &[Self], weight: f32) -> Self {
        let (mut sum, mut total) = (0.0f32, 0.0f32);
        for &value in values {
            sum += value * weight;
            total += weight;
        }
        sum * if total != 0.0 { 1.0 / total } else { 0.0 }
    }
}

impl Mix for [f32; 3] {
    fn half(a: Self, b: Self) -> Self {
        add(scale(a, 0.5), scale(b, 0.5))
    }
    fn four(w: [f32; 4], v: [Self; 4]) -> Self {
        add(
            add(add(scale(v[0], w[0]), scale(v[1], w[1])), scale(v[2], w[2])),
            scale(v[3], w[3]),
        )
    }
    fn center(values: &[Self], weight: f32) -> Self {
        let (mut sum, mut total) = ([0.0f32; 3], 0.0f32);
        for &value in values {
            sum = add(sum, scale(value, weight));
            total += weight;
        }
        scale(sum, if total != 0.0 { 1.0 / total } else { 0.0 })
    }
}

impl Mix for [f32; 4] {
    fn half(a: Self, b: Self) -> Self {
        std::array::from_fn(|k| 0.5 * a[k] + 0.5 * b[k])
    }
    fn four(w: [f32; 4], v: [Self; 4]) -> Self {
        std::array::from_fn(|k| w[0] * v[0][k] + w[1] * v[1][k] + w[2] * v[2][k] + w[3] * v[3][k])
    }
    fn center(values: &[Self], weight: f32) -> Self {
        let (mut sum, mut total) = ([0.0f32; 4], 0.0f32);
        for &value in values {
            for k in 0..4 {
                sum[k] += value[k] * weight;
            }
            total += weight;
        }
        let inv = if total != 0.0 { 1.0 / total } else { 0.0 };
        std::array::from_fn(|k| sum[k] * inv)
    }
}

impl Mix for i32 {
    fn half(a: Self, b: Self) -> Self {
        (0.5 * a as f32 + 0.5 * b as f32).round() as i32
    }
    fn four(w: [f32; 4], v: [Self; 4]) -> Self {
        (w[0] * v[0] as f32 + w[1] * v[1] as f32 + w[2] * v[2] as f32 + w[3] * v[3] as f32).round()
            as i32
    }
    fn center(values: &[Self], weight: f32) -> Self {
        let (mut sum, mut total) = (0.0f64, 0.0f32);
        for &value in values {
            sum += f64::from(value) * f64::from(weight);
            total += weight;
        }
        (sum * f64::from(if total != 0.0 { 1.0 / total } else { 0.0 })).round() as i32
    }
}

impl Mix for bool {
    fn half(a: Self, b: Self) -> Self {
        a || b
    }
    fn four(w: [f32; 4], v: [Self; 4]) -> Self {
        (0..4).any(|i| v[i] && w[i] > 0.0)
    }
    fn center(values: &[Self], weight: f32) -> Self {
        weight > 0.0 && values.contains(&true)
    }
}

/// `mix_deform_verts`: weights accumulate per group in first-seen order and
/// the result is sorted by group.
fn mix_weights(sources: &[(&[(u32, f32)], f32)]) -> Vec<(u32, f32)> {
    if let [(only, _)] = sources {
        return only.to_vec();
    }
    let mut out: Vec<(u32, f32)> = Vec::new();
    for (list, factor) in sources {
        for &(group, weight) in *list {
            let index = match out.iter().position(|o| o.0 == group) {
                Some(index) => index,
                None => {
                    out.push((group, 0.0));
                    out.len() - 1
                }
            };
            out[index].1 += weight * factor;
        }
    }
    out.sort_by_key(|o| o.0);
    out
}

struct Subdiv<'a> {
    geo: &'a Geo,
    sources: Vec<Source>,
}

impl Subdiv<'_> {
    fn face_verts(&self, face: usize) -> &[i32] {
        &self.geo.corner_verts[self.geo.face(face)]
    }

    /// The four interpolation sources of a corner's ptex face: the corner,
    /// the next edge's midpoint, the face center and the previous edge's
    /// midpoint.
    fn corner_values<T: Mix>(&self, values: &[T], face: usize, corner: usize) -> [T; 4] {
        let verts = self.face_verts(face);
        let n = verts.len();
        let at = |i: usize| values[verts[i % n] as usize];
        let all: Vec<T> = (0..n).map(at).collect();
        [
            at(corner),
            T::half(at(corner), at(corner + 1)),
            T::center(&all, 1.0 / n as f32),
            T::half(at(corner), at(corner + n - 1)),
        ]
    }

    fn mix<T: Mix>(&self, values: &[T]) -> Vec<T> {
        self.sources
            .iter()
            .map(|source| match *source {
                Source::Copy(vert) => values[vert],
                Source::Quad(face, uv) => {
                    let verts = self.face_verts(face);
                    T::four(
                        quad_weights(uv),
                        [0, 1, 2, 3].map(|i| values[verts[i] as usize]),
                    )
                }
                Source::Corner(face, corner, uv) => {
                    T::four(quad_weights(uv), self.corner_values(values, face, corner))
                }
            })
            .collect()
    }

    fn weights(&self) -> Vec<Vec<(u32, f32)>> {
        let src = &self.geo.weights;
        self.sources
            .iter()
            .map(|source| match *source {
                Source::Copy(vert) => src[vert].clone(),
                Source::Quad(face, uv) => {
                    let verts = self.face_verts(face);
                    let w = quad_weights(uv);
                    mix_weights(&[0, 1, 2, 3].map(|i| (src[verts[i] as usize].as_slice(), w[i])))
                }
                Source::Corner(face, corner, uv) => {
                    let verts = self.face_verts(face);
                    let n = verts.len();
                    let at = |i: usize| src[verts[i % n] as usize].as_slice();
                    let all: Vec<_> = (0..n).map(|i| (at(i), 1.0 / n as f32)).collect();
                    let storage = [
                        at(corner).to_vec(),
                        mix_weights(&[(at(corner), 0.5), (at(corner + 1), 0.5)]),
                        mix_weights(&all),
                        mix_weights(&[(at(corner), 0.5), (at(corner + n - 1), 0.5)]),
                    ];
                    let w = quad_weights(uv);
                    mix_weights(&[0, 1, 2, 3].map(|i| (storage[i].as_slice(), w[i])))
                }
            })
            .collect()
    }

    /// The bilinear limit point, evaluated as OpenSubdiv does: level-one
    /// control points from stencils, then the patch weights.
    fn position(&self, source: Source) -> [f32; 3] {
        let positions = &self.geo.positions;
        let patch = |cv: [[f32; 3]; 4], s: f32, t: f32| {
            let (sc, tc) = (1.0 - s, 1.0 - t);
            let w = [sc * tc, s * tc, s * t, sc * t];
            let mut out = [0.0f32; 3];
            for i in 0..4 {
                out = add(out, scale(cv[i], w[i]));
            }
            out
        };
        let mid = |a: [f32; 3], b: [f32; 3]| add(add([0.0; 3], scale(a, 0.5)), scale(b, 0.5));
        let center = |points: &[[f32; 3]]| {
            let weight = 1.0 / points.len() as f32;
            points
                .iter()
                .fold([0.0f32; 3], |sum, &p| add(sum, scale(p, weight)))
        };
        match source {
            Source::Copy(vert) => positions[vert],
            Source::Quad(face, [u, v]) => {
                let verts = self.face_verts(face);
                let p = [0, 1, 2, 3].map(|i| positions[verts[i] as usize]);
                let c = center(&p);
                let m = [
                    mid(p[0], p[1]),
                    mid(p[1], p[2]),
                    mid(p[2], p[3]),
                    mid(p[3], p[0]),
                ];
                match (u >= 0.5, v >= 0.5) {
                    (false, false) => patch([p[0], m[0], c, m[3]], u * 2.0, v * 2.0),
                    (true, false) => patch([m[0], p[1], m[1], c], u * 2.0 - 1.0, v * 2.0),
                    (true, true) => patch([c, m[1], p[2], m[2]], u * 2.0 - 1.0, v * 2.0 - 1.0),
                    (false, true) => patch([m[3], c, m[2], p[3]], u * 2.0, v * 2.0 - 1.0),
                }
            }
            Source::Corner(face, corner, [u, v]) => {
                let verts = self.face_verts(face);
                let n = verts.len();
                let all: Vec<_> = verts.iter().map(|&i| positions[i as usize]).collect();
                let at = |i: usize| all[i % n];
                patch(
                    [
                        at(corner),
                        mid(at(corner), at(corner + 1)),
                        center(&all),
                        mid(at(corner + n - 1), at(corner)),
                    ],
                    u,
                    v,
                )
            }
        }
    }
}

/// Subdivide `geo` by `level` simple subdivisions. Loose edges and corner
/// attributes are declined.
pub(super) fn subdivide(geo: &Geo, level: u32, budget: &mut usize) -> Result<Geo> {
    ensure!((1..=11).contains(&level), "unsupported subdivision level");
    ensure!(
        geo.attrs.iter().all(|a| a.domain != Domain::Corner),
        "unsupported corner attribute subdivision"
    );
    let faces = geo.face_count();
    let coarse_verts = geo.positions.len() as i64;
    let coarse_edges = geo.edges.len() as i64;
    let mut edge_used = vec![false; geo.edges.len()];
    for &e in &geo.corner_edges {
        edge_used[e as usize] = true;
    }
    ensure!(
        !edge_used.contains(&false),
        "unsupported loose edge subdivision"
    );

    let res = (1i64 << level) + 1;
    let ngon_res = (res >> 1) + 1;
    let nve = res - 2;
    let nee = res - 1;
    let edges_per_ptex = |r: i64| 2 * (r - 1) * r;
    let inner_edges_per_ptex = |r: i64| {
        if r < 2 {
            0
        } else {
            (r - 2) * r + (r - 1) * (r - 1)
        }
    };
    let faces_per_ptex = |r: i64| (r - 1) * (r - 1);
    let verts_edge_offset = coarse_verts;
    let verts_inner_offset = verts_edge_offset + coarse_edges * nve;
    let edge_inner_offset = coarse_edges * nee;
    let mut vert_offsets = Vec::with_capacity(faces);
    let mut edge_offsets = Vec::with_capacity(faces);
    let mut face_offsets = Vec::with_capacity(faces + 1);
    let (mut vert_offset, mut edge_offset, mut face_offset) = (0i64, 0i64, 0i64);
    for f in 0..faces {
        let n = geo.face(f).len() as i64;
        vert_offsets.push(vert_offset);
        edge_offsets.push(edge_offset);
        face_offsets.push(face_offset);
        if n == 4 {
            vert_offset += nve * nve;
            edge_offset += edges_per_ptex(res - 2) + 4 * nve;
            face_offset += faces_per_ptex(res);
        } else {
            vert_offset += 1 + n * (ngon_res - 2) * (ngon_res - 1);
            edge_offset += n * (inner_edges_per_ptex(ngon_res - 1) + (ngon_res - 2) + nve);
            if ngon_res >= 3 {
                edge_offset += n;
            }
            face_offset += n * faces_per_ptex(ngon_res);
        }
    }
    face_offsets.push(face_offset);
    let total_verts = (verts_inner_offset + vert_offset) as usize;
    let total_edges = (edge_inner_offset + edge_offset) as usize;
    let total_faces = face_offset as usize;
    super::charge(budget, total_verts.max(total_edges).max(4 * total_faces))?;
    let mut sources = vec![Source::Copy(0); total_verts];
    for (vert, source) in sources.iter_mut().take(coarse_verts as usize).enumerate() {
        *source = Source::Copy(vert);
    }
    let mut visited = vec![false; geo.edges.len()];
    let inv_res_1 = 1.0 / (res - 1) as f32;
    let inv_ngon_res_1 = 1.0 / (ngon_res - 1) as f32;
    for (f, &inner_start) in vert_offsets.iter().enumerate() {
        let range = geo.face(f);
        let n = range.len();
        for corner in 0..n {
            let vert = geo.corner_verts[range.start + corner];
            let edge = geo.corner_edges[range.start + corner] as usize;
            if std::mem::replace(&mut visited[edge], true) {
                continue;
            }
            let flip = geo.edges[edge][1] == vert;
            let first = verts_edge_offset + edge as i64 * nve;
            if n == 4 {
                for i in 0..nve {
                    let mut fac = (i + 1) as f32 * inv_res_1;
                    if flip {
                        fac = 1.0 - fac;
                    }
                    if corner >= 2 {
                        fac = 1.0 - fac;
                    }
                    let uv = if corner & 1 == 0 {
                        [fac, if corner == 2 { 1.0 } else { 0.0 }]
                    } else {
                        [if corner == 1 { 1.0 } else { 0.0 }, fac]
                    };
                    sources[(first + i) as usize] = Source::Quad(f, uv);
                }
            } else {
                let (mut index, delta) = if flip {
                    (first + nve - 1, -1)
                } else {
                    (first, 1)
                };
                for i in 1..ngon_res {
                    sources[index as usize] =
                        Source::Corner(f, corner, [i as f32 * inv_ngon_res_1, 0.0]);
                    index += delta;
                }
                let next = (corner + 1) % n;
                for i in 1..ngon_res - 1 {
                    sources[index as usize] =
                        Source::Corner(f, next, [0.0, 1.0 - i as f32 * inv_ngon_res_1]);
                    index += delta;
                }
            }
        }
        let mut index = (verts_inner_offset + inner_start) as usize;
        if n == 4 {
            for y in 1..res - 1 {
                for x in 1..res - 1 {
                    sources[index] = Source::Quad(f, [x as f32 * inv_res_1, y as f32 * inv_res_1]);
                    index += 1;
                }
            }
        } else {
            sources[index] = Source::Corner(f, 0, [1.0, 1.0]);
            index += 1;
            for corner in 0..n {
                for y in 1..ngon_res - 1 {
                    for x in 1..ngon_res {
                        sources[index] = Source::Corner(
                            f,
                            corner,
                            [x as f32 * inv_ngon_res_1, y as f32 * inv_ngon_res_1],
                        );
                        index += 1;
                    }
                }
            }
        }
    }

    let mut edges = vec![[0i32; 2]; total_edges];
    let mut edge_origin = vec![None; total_edges];
    for (e, pair) in geo.edges.iter().enumerate() {
        let mut index = e as i64 * nee;
        let mut last = i64::from(pair[0]);
        for i in 0..nee - 1 {
            let next = verts_edge_offset + e as i64 * nve + i;
            edges[index as usize] = [last as i32, next as i32];
            edge_origin[index as usize] = Some(e);
            last = next;
            index += 1;
        }
        edges[index as usize] = [last as i32, pair[1]];
        edge_origin[index as usize] = Some(e);
    }
    let mut corner_verts = vec![0i32; total_faces * 4];
    let mut corner_edges = vec![0i32; total_faces * 4];
    let mut face_origin = vec![0usize; total_faces];
    for f in 0..faces {
        let range = geo.face(f);
        let n = range.len() as i64;
        let corner_vert = |c: i64| geo.corner_verts[range.start + c as usize];
        let corner_edge = |c: i64| i64::from(geo.corner_edges[range.start + c as usize]);
        let edge_pair = |e: i64| geo.edges[e as usize];
        let start_vert = verts_inner_offset + vert_offsets[f];
        let start_edge = edge_inner_offset + edge_offsets[f];
        let first_face = face_offsets[f] as usize;
        face_origin[first_face..face_offsets[f + 1] as usize].fill(f);
        let mut edge_index = start_edge;
        let mut put_edge = |a: i64, b: i64| {
            edges[edge_index as usize] = [a as i32, b as i32];
            edge_index += 1;
        };
        let mut loop_index = 4 * first_face;
        let mut put_face = |rotation: usize, v: [i64; 4], e: [i64; 4]| {
            for i in 0..4 {
                let from = (i + 4 - rotation) % 4;
                corner_verts[loop_index + i] = v[from] as i32;
                corner_edges[loop_index + i] = e[from] as i32;
            }
            loop_index += 4;
        };
        // The vertex and edge of the previous coarse edge that touch `corner`.
        let prev_ends = |corner: i64| {
            let prev = (corner + n - 1) % n;
            let edge = corner_edge(prev);
            if corner_vert(prev) == edge_pair(edge)[0] {
                (
                    verts_edge_offset + edge * nve + nve - 1,
                    edge * nee + nee - 1,
                )
            } else {
                (verts_edge_offset + edge * nve, edge * nee)
            }
        };
        if n == 4 {
            let row = |put: &mut dyn FnMut(i64, i64), start: i64, count: i64| {
                for i in 0..count - 1 {
                    put(start + i, start + i + 1);
                }
            };
            let column = |put: &mut dyn FnMut(i64, i64), start: i64, count: i64| {
                for i in 0..count {
                    put(start + i, start + i + count);
                }
            };
            row(&mut put_edge, start_vert, res - 2);
            for r in 0..res - 3 {
                let start_row = start_vert + r * (res - 2);
                column(&mut put_edge, start_row, res - 2);
                row(&mut put_edge, start_row + res - 2, res - 2);
            }
            let side = |corner: i64| match corner {
                0 => (start_vert, 1),
                1 => (start_vert + res - 3, res - 2),
                2 => (start_vert + nve * nve - 1, -1),
                _ => (start_vert + nve * (nve - 1), -(res - 2)),
            };
            for corner in 0..4 {
                let edge = corner_edge(corner);
                let start_edge_vert = verts_edge_offset + edge * nve;
                let flip = edge_pair(edge)[1] == corner_vert(corner);
                let (side_start, side_stride) = side(corner);
                for i in 0..res - 2 {
                    let v1 = if flip {
                        start_edge_vert + (res - i - 3)
                    } else {
                        start_edge_vert + i
                    };
                    put_edge(v1, side_start + side_stride * i);
                }
            }
            let pir = res - 2;
            for y in 1..res - 2 {
                for x in 1..res - 2 {
                    let (inner_y, inner_x) = (y - 1, x - 1);
                    let v0 = start_vert + inner_y * pir + inner_x;
                    let e0 = start_edge + inner_y * (2 * pir - 1) + inner_x;
                    put_face(
                        0,
                        [v0, v0 + 1, v0 + pir + 1, v0 + pir],
                        [e0, e0 + pir, e0 + 2 * pir - 1, e0 + pir - 1],
                    );
                }
            }
            let ptex_edges = edges_per_ptex(res - 2);
            for corner in 0..4 {
                let edge = corner_edge(corner);
                let start_edge_vert = verts_edge_offset + edge * nve;
                let flip = edge_pair(edge)[1] == corner_vert(corner);
                let (side_start, side_stride) = side(corner);
                let mut v0 = i64::from(corner_vert(corner));
                let (mut v3, mut e3) = prev_ends(corner);
                let (e2_offset, e2_stride) = match corner {
                    0 => (0, 1),
                    1 => (2 * nee - 4, 2 * nee - 3),
                    2 => (ptex_edges - 1, -1),
                    _ => (ptex_edges - (2 * nee - 3), -(2 * nee - 3)),
                };
                for i in 0..res - 2 {
                    let v1 = if flip {
                        start_edge_vert + (res - i - 3)
                    } else {
                        start_edge_vert + i
                    };
                    let v2 = side_start + side_stride * i;
                    let e0 = if flip {
                        edge * nee + nee - i - 1
                    } else {
                        edge * nee + i
                    };
                    let e1 = start_edge + ptex_edges + corner * nve + i;
                    let e2 = if i == 0 {
                        start_edge + ptex_edges + ((corner + 3) % 4) * nve + nve - 1
                    } else {
                        start_edge + e2_offset + e2_stride * (i - 1)
                    };
                    put_face(corner as usize, [v0, v1, v2, v3], [e0, e1, e2, e3]);
                    v0 = v1;
                    v3 = v2;
                    e3 = e1;
                }
            }
        } else {
            let pres = ngon_res;
            let pir = pres - 2;
            let nivp = (pres - 1) * (pres - 2);
            let niep = inner_edges_per_ptex(pir + 1);
            let center = start_vert;
            let start_vert = center + 1;
            for corner in 0..n {
                let first = start_vert + corner * nivp;
                for i in 0..pir {
                    put_edge(first + i, first + i + 1);
                }
                for r in 0..pir - 1 {
                    let start_row = first + r * (pir + 1);
                    for i in 0..pir + 1 {
                        put_edge(start_row + i, start_row + i + pir + 1);
                    }
                    for i in 0..pir {
                        put_edge(start_row + pir + 1 + i, start_row + pir + 1 + i + 1);
                    }
                }
            }
            for corner in 0..n {
                let next = (corner + 1) % n;
                let current = start_vert + corner * nivp + pir;
                let other = start_vert + next * nivp + nivp - pres + 1;
                for i in 0..pir {
                    put_edge(current + i * (pir + 1), other + i);
                }
            }
            if pres >= 3 {
                for corner in 0..n {
                    put_edge(center, start_vert + corner * nivp + nivp - 1);
                }
            }
            for corner in 0..n {
                let vert = corner_vert(corner);
                let edge = corner_edge(corner);
                let prev_edge = corner_edge((corner + n - 1) % n);
                let start_edge_vert = verts_edge_offset + edge * nve;
                let flip = edge_pair(edge)[1] == vert;
                let side_start = if pres >= 3 {
                    start_vert + nivp * corner
                } else {
                    center
                };
                for i in 0..pres - 1 {
                    let v1 = if flip {
                        start_edge_vert + (res - i - 3)
                    } else {
                        start_edge_vert + i
                    };
                    put_edge(v1, side_start + i);
                }
                if pres >= 3 {
                    let start_edge_vert = verts_edge_offset + prev_edge * nve;
                    let flip = edge_pair(prev_edge)[1] == vert;
                    let side_start = start_vert + nivp * corner;
                    for i in 0..pres - 2 {
                        let v1 = if flip {
                            start_edge_vert + (res - i - 3)
                        } else {
                            start_edge_vert + i
                        };
                        put_edge(v1, side_start + (pir + 1) * i);
                    }
                }
            }

            for corner in 0..n {
                let corner_vert_index = start_vert + corner * nivp;
                let corner_edge_index = start_edge + corner * niep;
                for y in 1..pir {
                    for x in 1..pir + 1 {
                        let (inner_y, inner_x) = (y - 1, x - 1);
                        let v0 = corner_vert_index + inner_y * (pir + 1) + inner_x;
                        let e0 = corner_edge_index + inner_y * (2 * pir + 1) + inner_x;
                        put_face(
                            0,
                            [v0, v0 + 1, v0 + pir + 2, v0 + pir + 1],
                            [e0, e0 + pir + 1, e0 + 2 * pir + 1, e0 + pir],
                        );
                    }
                }
            }
            for corner in 0..n {
                let next = (corner + 1) % n;
                let corner_edge_index = start_edge + corner * niep;
                let next_corner_edge_index = start_edge + next * niep;
                let mut current = start_vert + corner * nivp + pir;
                let mut other = start_vert + next * nivp + nivp - pres + 1;
                let mut v0 = current;
                let mut v1 = other;
                current += pir + 1;
                other += 1;
                let mut e0 = start_edge + n * niep + corner * (pres - 2);
                let mut e3 = corner_edge_index + 2 * pres - 4;
                for row in 0..pir - 1 {
                    let v2 = other;
                    let v3 = current;
                    let e1 = next_corner_edge_index + niep - pres + 2 + row;
                    let e2 = e0 + 1;
                    put_face(3, [v0, v1, v2, v3], [e0, e1, e2, e3]);
                    current += pir + 1;
                    other += 1;
                    v0 = v3;
                    v1 = v2;
                    e0 = e2;
                    e3 += 2 * pres - 3;
                }
            }
            if pres >= 3 {
                let start_center_edge = start_edge + (niep + pir) * n;
                let start_boundary_edge = start_edge + n * niep + pir - 1;
                for corner in 0..n {
                    let prev = (corner + n - 1) % n;
                    let corner_edge_index = start_edge + corner * niep;
                    let end = start_vert + corner * nivp + nivp - 1;
                    let prev_end = start_vert + prev * nivp + nivp - 1;
                    put_face(
                        2,
                        [center, prev_end, end - 1, end],
                        [
                            start_center_edge + prev,
                            start_boundary_edge + prev * pir,
                            corner_edge_index + niep - 1,
                            start_center_edge + corner,
                        ],
                    );
                }
            }
            for corner in 0..n {
                let prev = (corner + n - 1) % n;
                let vert = corner_vert(corner);
                let edge = corner_edge(corner);
                let prev_edge = corner_edge(prev);
                let flip = edge_pair(edge)[1] == vert;
                let start_edge_vert = verts_edge_offset + edge * nve;
                let corner_vert_index = start_vert + corner * nivp;
                let corner_edge_index = start_edge + corner * niep;
                let side_edges = start_edge + n * (niep + pir + 1);
                let mut v0 = i64::from(vert);
                let (mut v3, mut e3) = prev_ends(corner);
                for i in 0..=pir {
                    let v1 = if flip {
                        start_edge_vert + (res - i - 3)
                    } else {
                        start_edge_vert + i
                    };
                    let v2 = if pir >= 1 {
                        corner_vert_index + i
                    } else {
                        center
                    };
                    let e0 = if flip {
                        edge * nee + nee - i - 1
                    } else {
                        edge * nee + i
                    };
                    let mut e1 = start_edge + corner * (2 * pir + 1);
                    if pres >= 3 {
                        e1 += n * (niep + pir + 1) + i;
                    }
                    let e2 = if i == 0 && pres >= 3 {
                        side_edges + corner * (2 * pir + 1) + pir + 1
                    } else if i == 0 {
                        start_edge + prev * (2 * pir + 1)
                    } else {
                        corner_edge_index + i - 1
                    };
                    put_face(0, [v0, v1, v2, v3], [e0, e1, e2, e3]);
                    v0 = v1;
                    v3 = v2;
                    e3 = e1;
                }
                let flip_prev = edge_pair(prev_edge)[1] == vert;
                v0 = corner_vert_index;
                v3 = prev_ends(corner).0;
                e3 = side_edges + corner * (2 * pir + 1) + pir + 1;
                for i in 0..pir {
                    let (v1, e0, e1) = if i == pir - 1 {
                        (
                            start_vert + prev * nivp + pir,
                            start_edge + n * niep + prev * pir,
                            side_edges + prev * (2 * pir + 1) + pir,
                        )
                    } else {
                        (
                            v0 + pir + 1,
                            corner_edge_index + pir + i * (2 * pir + 1),
                            e3 + 1,
                        )
                    };
                    let v2 = if flip_prev { v3 - 1 } else { v3 + 1 };
                    let e2 = if flip_prev {
                        prev_edge * nee + nee - 2 - i
                    } else {
                        prev_edge * nee + 1 + i
                    };
                    put_face(1, [v0, v1, v2, v3], [e0, e1, e2, e3]);
                    v0 = v1;
                    v3 = v2;
                    e3 = e1;
                }
            }
        }
        debug_assert_eq!(
            edge_index,
            start_edge + edge_offsets.get(f + 1).map_or(edge_offset, |&o| o) - edge_offsets[f]
        );
        debug_assert_eq!(loop_index, 4 * face_offsets[f + 1] as usize);
    }

    let subdiv = Subdiv { geo, sources };
    let mut out = Geo {
        positions: subdiv.sources.iter().map(|&s| subdiv.position(s)).collect(),
        edges,
        corner_verts,
        corner_edges,
        face_offsets: if total_faces == 0 {
            Vec::new()
        } else {
            (0..=total_faces as i32).map(|i| i * 4).collect()
        },
        groups: geo.groups.clone(),
        weights: if geo.weights.is_empty() {
            Vec::new()
        } else {
            subdiv.weights()
        },
        materials: geo.materials.clone(),
        complete: geo.complete,
        unmodeled: geo.unmodeled.clone(),
        active_uv: geo.active_uv.clone(),
        custom_normals: geo.custom_normals,
        ..Geo::default()
    };
    for attr in &geo.attrs {
        let data = match attr.domain {
            Domain::Point => match &attr.data {
                Data::Bool(v) => Data::Bool(subdiv.mix(v)),
                Data::Int(v) => Data::Int(subdiv.mix(v)),
                Data::Float(v) => Data::Float(subdiv.mix(v)),
                Data::Vector(v) => Data::Vector(subdiv.mix(v)),
                Data::Color(v) => Data::Color(subdiv.mix(v)),
            },
            Domain::Edge => {
                let mut data = Data::zeros(attr.data.kind(), total_edges);
                data.fill_from(&attr.data, &edge_origin);
                data
            }
            Domain::Face => attr.data.gather(&face_origin),
            Domain::Corner => unreachable!("corner attributes are declined above"),
            Domain::Curve | Domain::Instance => continue,
        };
        out.attrs.push(Attr {
            name: attr.name.clone(),
            domain: attr.domain,
            data,
            storage: Storage::Unsure,
        });
    }
    out.check()?;
    Ok(out)
}
