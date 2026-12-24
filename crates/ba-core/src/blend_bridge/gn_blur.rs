//! Blur Attribute field evaluation and the mesh neighbor maps of
//! `node_geo_blur_attribute.cc`.

use super::mesh_nodes::{Data, Domain, Geo};
use anyhow::{Result, bail};

fn vert_to_edge_map(geo: &Geo) -> Vec<Vec<usize>> {
    let mut out = vec![Vec::new(); geo.positions.len()];
    for (e, pair) in geo.edges.iter().enumerate() {
        let a = pair[0] as usize;
        let b = pair[1] as usize;
        out[a].push(e);
        out[b].push(e);
    }
    out
}

fn edge_other(edge: [i32; 2], vert: usize) -> usize {
    if edge[0] as usize == vert {
        edge[1] as usize
    } else {
        edge[0] as usize
    }
}

fn point_neighbors(geo: &Geo) -> Vec<Vec<usize>> {
    let vert_edges = vert_to_edge_map(geo);
    let mut out = vec![Vec::new(); geo.positions.len()];
    for vert in 0..geo.positions.len() {
        out[vert] = vert_edges[vert]
            .iter()
            .map(|&e| edge_other(geo.edges[e], vert))
            .collect();
    }
    out
}

fn edge_neighbors(geo: &Geo) -> Vec<Vec<usize>> {
    let vert_edges = vert_to_edge_map(geo);
    let mut out = vec![Vec::new(); geo.edges.len()];
    for (ei, pair) in geo.edges.iter().enumerate() {
        let a = pair[0] as usize;
        let b = pair[1] as usize;
        let mut list = Vec::new();
        for &ne in &vert_edges[a] {
            if ne != ei {
                list.push(ne);
            }
        }
        for &ne in &vert_edges[b] {
            if ne != ei {
                list.push(ne);
            }
        }
        out[ei] = list;
    }
    out
}

fn face_neighbors(geo: &Geo) -> Vec<Vec<usize>> {
    let mut edge_faces: Vec<Vec<usize>> = vec![Vec::new(); geo.edges.len()];
    for f in 0..geo.face_count() {
        for c in geo.face(f) {
            let e = geo.corner_edges[c] as usize;
            edge_faces[e].push(f);
        }
    }
    let mut out = vec![Vec::new(); geo.face_count()];
    for (f, slot) in out.iter_mut().enumerate() {
        let mut list = Vec::new();
        for c in geo.face(f) {
            let e = geo.corner_edges[c] as usize;
            for &neighbor in &edge_faces[e] {
                if neighbor != f {
                    list.push(neighbor);
                }
            }
        }
        *slot = list;
    }
    out
}

fn corner_neighbors(geo: &Geo) -> Vec<Vec<usize>> {
    let mut vert_corners: Vec<Vec<usize>> = vec![Vec::new(); geo.positions.len()];
    for (c, &v) in geo.corner_verts.iter().enumerate() {
        vert_corners[v as usize].push(c);
    }
    let mut out = vec![Vec::new(); geo.corner_verts.len()];
    for f in 0..geo.face_count() {
        let range = geo.face(f);
        for corner in range.clone() {
            let vert = geo.corner_verts[corner] as usize;
            let prev_corner = if corner == range.start {
                range.end - 1
            } else {
                corner - 1
            };
            let next_corner = if corner + 1 == range.end {
                range.start
            } else {
                corner + 1
            };
            let mut neighbors = vert_corners[vert].clone();
            if let Some(pos) = neighbors.iter().position(|&c| c == corner) {
                neighbors[pos] = prev_corner;
            }
            neighbors.push(next_corner);
            out[corner] = neighbors;
        }
    }
    out
}

fn round_i32(x: f64) -> i32 {
    x.round() as i32
}

pub(super) fn blur(
    geo: &Geo,
    domain: Domain,
    kind: super::mesh_nodes::Kind,
    value: &Data,
    weights: &[f32],
    iterations: i32,
) -> Result<Data> {
    let count = geo.domain_size(domain);
    if geo.cloud {
        return Ok(value.clone());
    }
    if count <= 1 || iterations <= 0 {
        return Ok(value.clone());
    }
    let neighbors = match domain {
        Domain::Point => point_neighbors(geo),
        Domain::Edge => edge_neighbors(geo),
        Domain::Face => face_neighbors(geo),
        Domain::Corner => corner_neighbors(geo),
        Domain::Curve | Domain::Instance => bail!("unsupported blur domain"),
    };
    if weights.len() != count {
        bail!("blur weight count mismatch");
    }
    let mut src = value.clone();
    let mut dst = value.clone();
    for _ in 0..iterations {
        std::mem::swap(&mut src, &mut dst);
        match kind {
            super::mesh_nodes::Kind::Float => {
                let (s, d) = match (&src, &mut dst) {
                    (Data::Float(s), Data::Float(d)) => (s, d),
                    _ => bail!("blur type mismatch"),
                };
                for i in 0..count {
                    let w = weights[i];
                    let mut acc = s[i] * 1.0f32;
                    let mut total = 1.0f32;
                    for &n in &neighbors[i] {
                        acc += s[n] * w;
                        total += w;
                    }
                    d[i] = if total > 0.0 {
                        acc * (1.0f32 / total)
                    } else {
                        0.0
                    };
                }
            }
            super::mesh_nodes::Kind::Vector => {
                let (s, d) = match (&src, &mut dst) {
                    (Data::Vector(s), Data::Vector(d)) => (s, d),
                    _ => bail!("blur type mismatch"),
                };
                for i in 0..count {
                    let w = weights[i];
                    let mut acc = [s[i][0] * 1.0, s[i][1] * 1.0, s[i][2] * 1.0];
                    let mut total = 1.0f32;
                    for &n in &neighbors[i] {
                        for k in 0..3 {
                            acc[k] += s[n][k] * w;
                        }
                        total += w;
                    }
                    if total > 0.0 {
                        let inv = 1.0f32 / total;
                        d[i] = [acc[0] * inv, acc[1] * inv, acc[2] * inv];
                    } else {
                        d[i] = [0.0; 3];
                    }
                }
            }
            super::mesh_nodes::Kind::Int => {
                let (s, d) = match (&src, &mut dst) {
                    (Data::Int(s), Data::Int(d)) => (s, d),
                    _ => bail!("blur type mismatch"),
                };
                for i in 0..count {
                    let w = weights[i];
                    let mut acc = s[i] as f64 * 1.0f32 as f64;
                    let mut total = 1.0f32;
                    for &n in &neighbors[i] {
                        acc += s[n] as f64 * w as f64;
                        total += w;
                    }
                    d[i] = if total > 0.0 {
                        let inv = 1.0f32 / total;
                        round_i32(acc * inv as f64)
                    } else {
                        0
                    };
                }
            }
            super::mesh_nodes::Kind::Color => {
                let (s, d) = match (&src, &mut dst) {
                    (Data::Color(s), Data::Color(d)) => (s, d),
                    _ => unreachable!(),
                };
                for i in 0..count {
                    let nb = &neighbors[i];
                    if nb.is_empty() {
                        d[i] = s[i];
                        continue;
                    }
                    let mut sum = [0.0f32; 4];
                    for &j in nb {
                        for k in 0..4 {
                            sum[k] += s[j][k];
                        }
                    }
                    let inv = 1.0 / nb.len() as f32;
                    let w = weights[i].clamp(0.0, 1.0);
                    d[i] = std::array::from_fn(|k| s[i][k] + (sum[k] * inv - s[i][k]) * w);
                }
            }
            super::mesh_nodes::Kind::Bool => bail!("unsupported blur bool"),
        }
    }
    Ok(dst)
}
