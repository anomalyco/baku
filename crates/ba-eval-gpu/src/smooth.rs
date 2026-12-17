//! Blender's Smooth modifier and the SIMPLE mode of Corrective Smooth.

use anyhow::{Result, bail};

use crate::{Mesh, Pass};

const SMOOTH_SHADER: &str = include_str!("smooth.wgsl");
const CORRECTIVE_SHADER: &str = include_str!("smooth_corrective.wgsl");
const RECONSTRUCT_SHADER: &str = include_str!("smooth_reconstruct.wgsl");

pub(crate) fn build(
    mesh: &Mesh,
    factor: f32,
    iterations: u32,
    axes: [bool; 3],
    corrective: bool,
    only_smooth: bool,
) -> Result<Vec<Pass>> {
    if !factor.is_finite() {
        bail!("smooth: factor must be finite");
    }
    if corrective {
        if axes != [true; 3] {
            bail!("smooth: corrective smooth has no Blender axis mask");
        }
    } else if only_smooth {
        bail!("smooth: only_smooth is only supported by corrective smooth");
    }

    if iterations == 0 {
        return Ok(Vec::new());
    }
    if !corrective && (factor == 0.0 || !axes.iter().any(|&enabled| enabled)) {
        return Ok(Vec::new());
    }
    if mesh.positions.is_empty() {
        return Ok(Vec::new());
    }

    if corrective {
        let smooth_pass = build_corrective_smooth_pass(mesh, factor, iterations)?;
        if only_smooth {
            Ok(vec![smooth_pass])
        } else {
            let reconstruct_pass = build_corrective_reconstruct_pass(mesh, factor, iterations)?;
            Ok(vec![smooth_pass, reconstruct_pass])
        }
    } else {
        Ok(vec![build_smooth_pass(mesh, factor, iterations, axes)?])
    }
}

struct EdgeAdjacency {
    offsets: Vec<u32>,
    counts: Vec<u32>,
    neighbors: Vec<u32>,
    roles: Vec<u32>,
}

fn to_u32(value: usize, what: &str) -> Result<u32> {
    u32::try_from(value).map_err(|_| anyhow::anyhow!("smooth: {what} exceeds u32 range"))
}

fn push_slice(data: &mut Vec<u32>, values: &[u32]) -> Result<u32> {
    let base = to_u32(data.len(), "packed data offset")?;
    let end = data
        .len()
        .checked_add(values.len())
        .ok_or_else(|| anyhow::anyhow!("smooth: packed data size overflow"))?;
    to_u32(end, "packed data length")?;
    data.extend_from_slice(values);
    Ok(base)
}

fn edge_adjacency(mesh: &Mesh, vertex_count: usize) -> Result<EdgeAdjacency> {
    let mut lists: Vec<Vec<(u32, u32)>> = vec![Vec::new(); vertex_count];
    for (edge_index, edge) in mesh.edges.iter().enumerate() {
        let a = edge[0] as usize;
        let b = edge[1] as usize;
        if a >= vertex_count || b >= vertex_count {
            bail!("smooth: edge {edge_index} references a vertex out of range");
        }
        lists[a].push((edge[1], 0));
        lists[b].push((edge[0], 1));
    }

    let mut offsets = Vec::with_capacity(vertex_count);
    let mut counts = Vec::with_capacity(vertex_count);
    let mut neighbors = Vec::new();
    let mut roles = Vec::new();
    for list in lists {
        offsets.push(to_u32(neighbors.len(), "neighbor offset")?);
        counts.push(to_u32(list.len(), "neighbor count")?);
        for (neighbor, role) in list {
            neighbors.push(neighbor);
            roles.push(role);
        }
    }
    Ok(EdgeAdjacency {
        offsets,
        counts,
        neighbors,
        roles,
    })
}

fn build_smooth_pass(mesh: &Mesh, factor: f32, iterations: u32, axes: [bool; 3]) -> Result<Pass> {
    let vertex_count = mesh.positions.len();
    let adjacency = edge_adjacency(mesh, vertex_count)?;
    let mut data = vec![0_u32; 7];
    data[0] = factor.to_bits();
    data[1] = (1.0_f32 - factor).to_bits();
    data[2] = (axes[0] as u32) | ((axes[1] as u32) << 1) | ((axes[2] as u32) << 2);

    let offsets_base = push_slice(&mut data, &adjacency.offsets)?;
    let counts_base = push_slice(&mut data, &adjacency.counts)?;
    let inv_counts: Vec<u32> = adjacency
        .counts
        .iter()
        .map(|&count| {
            let inverse = if count > 0 {
                1.0_f32 / (count as f32)
            } else {
                1.0_f32
            };
            inverse.to_bits()
        })
        .collect();
    let inv_counts_base = push_slice(&mut data, &inv_counts)?;
    let neighbors_base = push_slice(&mut data, &adjacency.neighbors)?;

    data[3] = offsets_base;
    data[4] = counts_base;
    data[5] = inv_counts_base;
    data[6] = neighbors_base;
    Ok(Pass {
        shader: SMOOTH_SHADER,
        data,
        count: vertex_count,
        repeats: iterations as usize,
    })
}

fn corrective_divisors(vertex_count: usize, edges: &[[u32; 2]], lambda: f32) -> Result<Vec<f32>> {
    for (edge_index, edge) in edges.iter().enumerate() {
        if edge[0] as usize >= vertex_count || edge[1] as usize >= vertex_count {
            bail!("smooth: edge {edge_index} references a vertex out of range");
        }
    }
    let mut counts = vec![0.0_f32; vertex_count];
    for edge in edges {
        counts[edge[0] as usize] += 1.0_f32;
        counts[edge[1] as usize] += 1.0_f32;
    }
    Ok(counts
        .into_iter()
        .map(|count| {
            lambda
                * if count != 0.0 {
                    1.0_f32 / count
                } else {
                    1.0_f32
                }
        })
        .collect())
}

fn build_corrective_smooth_pass(mesh: &Mesh, factor: f32, iterations: u32) -> Result<Pass> {
    let vertex_count = mesh.positions.len();
    let adjacency = edge_adjacency(mesh, vertex_count)?;
    let divisors = corrective_divisors(vertex_count, &mesh.edges, factor)?;
    let divisor_bits: Vec<u32> = divisors.into_iter().map(f32::to_bits).collect();

    let mut data = vec![0_u32; 5];
    let offsets_base = push_slice(&mut data, &adjacency.offsets)?;
    let counts_base = push_slice(&mut data, &adjacency.counts)?;
    let neighbors_base = push_slice(&mut data, &adjacency.neighbors)?;
    let roles_base = push_slice(&mut data, &adjacency.roles)?;
    let divisors_base = push_slice(&mut data, &divisor_bits)?;

    data[0] = offsets_base;
    data[1] = counts_base;
    data[2] = neighbors_base;
    data[3] = roles_base;
    data[4] = divisors_base;
    Ok(Pass {
        shader: CORRECTIVE_SHADER,
        data,
        count: vertex_count,
        repeats: iterations as usize,
    })
}

type Mat3 = [[f32; 3]; 3];

fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let d = dot3(v, v);
    if d > 1.0e-35_f32 {
        let inv = 1.0_f32 / d.sqrt();
        [v[0] * inv, v[1] * inv, v[2] * inv]
    } else {
        [0.0, 0.0, 0.0]
    }
}

fn identity_m3() -> Mat3 {
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
}

fn compare_v3v3(a: [f32; 3], b: [f32; 3], limit: f32) -> bool {
    (a[0] - b[0]).abs() <= limit && (a[1] - b[1]).abs() <= limit && (a[2] - b[2]).abs() <= limit
}

fn calc_tangent_loop(prev: [f32; 3], next: [f32; 3]) -> (Mat3, bool) {
    if compare_v3v3(prev, next, f32::EPSILON * 10.0) {
        return (identity_m3(), false);
    }
    let r2 = normalize3(cross3(prev, next));
    let r0 = normalize3(add3(prev, next));
    let r1 = cross3(r2, r0);
    ([r0, r1, r2], true)
}

fn transpose_m3(m: &Mat3) -> Mat3 {
    [
        [m[0][0], m[1][0], m[2][0]],
        [m[0][1], m[1][1], m[2][1]],
        [m[0][2], m[1][2], m[2][2]],
    ]
}

fn invert_m3_m3(m: &Mat3) -> Option<Mat3> {
    let m00 = m[0][0];
    let m01 = m[0][1];
    let m02 = m[0][2];
    let m10 = m[1][0];
    let m11 = m[1][1];
    let m12 = m[1][2];
    let m20 = m[2][0];
    let m21 = m[2][1];
    let m22 = m[2][2];

    let mut inverse = [[0.0_f32; 3]; 3];
    inverse[0][0] = m11 * m22 - m12 * m21;
    inverse[0][1] = -m01 * m22 + m02 * m21;
    inverse[0][2] = m01 * m12 - m02 * m11;
    inverse[1][0] = -m10 * m22 + m12 * m20;
    inverse[1][1] = m00 * m22 - m02 * m20;
    inverse[1][2] = -m00 * m12 + m02 * m10;
    inverse[2][0] = m10 * m21 - m11 * m20;
    inverse[2][1] = -m00 * m21 + m01 * m20;
    inverse[2][2] = m00 * m11 - m01 * m10;

    let det = m00 * (m11 * m22 - m12 * m21) - m10 * (m01 * m22 - m02 * m21)
        + m20 * (m01 * m12 - m02 * m11);
    if det != 0.0 {
        let inv_det = 1.0_f32 / det;
        for row in &mut inverse {
            for value in row {
                *value *= inv_det;
            }
        }
        Some(inverse)
    } else {
        None
    }
}

fn mul_v3_m3v3(m: &Mat3, a: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * a[0] + m[1][0] * a[1] + m[2][0] * a[2],
        m[0][1] * a[0] + m[1][1] * a[1] + m[2][1] * a[2],
        m[0][2] * a[0] + m[1][2] * a[1] + m[2][2] * a[2],
    ]
}

fn smooth_corrective_positions(
    positions: &[[f32; 3]],
    edges: &[[u32; 2]],
    lambda: f32,
    iterations: u32,
) -> Result<Vec<[f32; 3]>> {
    let vertex_count = positions.len();
    let divisors = corrective_divisors(vertex_count, edges, lambda)?;
    let mut coordinates = positions.to_vec();
    for _ in 0..iterations {
        let mut deltas = vec![[0.0_f32; 3]; vertex_count];
        for edge in edges {
            let a = edge[0] as usize;
            let b = edge[1] as usize;
            let edge_dir = sub3(coordinates[b], coordinates[a]);
            for axis in 0..3 {
                deltas[a][axis] += edge_dir[axis];
                deltas[b][axis] -= edge_dir[axis];
            }
        }
        for vertex in 0..vertex_count {
            for axis in 0..3 {
                coordinates[vertex][axis] += deltas[vertex][axis] * divisors[vertex];
            }
        }
    }
    Ok(coordinates)
}

#[derive(Clone)]
struct CornerEntry {
    prev: u32,
    next: u32,
    delta: [f32; 3],
}

fn build_corrective_reconstruct_pass(mesh: &Mesh, factor: f32, iterations: u32) -> Result<Pass> {
    let vertex_count = mesh.positions.len();
    let smooth_rest =
        smooth_corrective_positions(&mesh.positions, &mesh.edges, factor, iterations)?;

    let mut per_vertex: Vec<Vec<CornerEntry>> = vec![Vec::new(); vertex_count];
    for (face_index, face) in mesh.faces.iter().enumerate() {
        if face.len() < 3 {
            bail!("smooth: face {face_index} has fewer than three corners");
        }
        for &index in face {
            if index as usize >= vertex_count {
                bail!("smooth: face {face_index} references a vertex out of range");
            }
        }
        let corners = face.len();
        for corner in 0..corners {
            let current = face[corner] as usize;
            let previous = face[(corner + corners - 1) % corners] as usize;
            let next = face[(corner + 1) % corners] as usize;

            let prev_dir = normalize3(sub3(smooth_rest[previous], smooth_rest[current]));
            let next_dir = normalize3(sub3(smooth_rest[current], smooth_rest[next]));
            let (tangent, _) = calc_tangent_loop(prev_dir, next_dir);
            let inverse = match invert_m3_m3(&tangent) {
                Some(inverse) => inverse,
                None => transpose_m3(&tangent),
            };
            let rest_delta = sub3(mesh.positions[current], smooth_rest[current]);
            let delta = mul_v3_m3v3(&inverse, rest_delta);
            per_vertex[current].push(CornerEntry {
                prev: previous as u32,
                next: next as u32,
                delta,
            });
        }
    }

    let mut offsets = Vec::with_capacity(vertex_count);
    let mut counts = Vec::with_capacity(vertex_count);
    let mut prevs = Vec::new();
    let mut nexts = Vec::new();
    let mut deltas = Vec::new();
    for entries in per_vertex {
        offsets.push(to_u32(prevs.len(), "corner offset")?);
        counts.push(to_u32(entries.len(), "corner count")?);
        for entry in entries {
            prevs.push(entry.prev);
            nexts.push(entry.next);
            deltas.push(entry.delta[0].to_bits());
            deltas.push(entry.delta[1].to_bits());
            deltas.push(entry.delta[2].to_bits());
        }
    }

    let mut data = vec![0_u32; 6];
    let offsets_base = push_slice(&mut data, &offsets)?;
    let counts_base = push_slice(&mut data, &counts)?;
    let prev_base = push_slice(&mut data, &prevs)?;
    let next_base = push_slice(&mut data, &nexts)?;
    let delta_base = push_slice(&mut data, &deltas)?;
    data[0] = offsets_base;
    data[1] = counts_base;
    data[2] = prev_base;
    data[3] = next_base;
    data[4] = delta_base;
    data[5] = 1.0_f32.to_bits();

    Ok(Pass {
        shader: RECONSTRUCT_SHADER,
        data,
        count: vertex_count,
        repeats: 1,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tetrahedron() -> Mesh {
        Mesh {
            positions: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            faces: vec![vec![0, 1, 2], vec![0, 1, 3], vec![1, 2, 3], vec![2, 0, 3]],
            edges: vec![[0, 1], [1, 2], [2, 0], [0, 3], [1, 3], [2, 3]],
        }
    }

    fn eval_smooth_data(data: &[u32], input: &[[f32; 3]]) -> Vec<[f32; 3]> {
        let offsets_base = data[3] as usize;
        let counts_base = data[4] as usize;
        let inv_counts_base = data[5] as usize;
        let neighbors_base = data[6] as usize;
        let fac_new = f32::from_bits(data[0]);
        let fac_orig = f32::from_bits(data[1]);
        let mask = data[2];
        input
            .iter()
            .enumerate()
            .map(|(i, &p)| {
                let off = data[offsets_base + i] as usize;
                let cnt = data[counts_base + i];
                let mut accum = [0.0_f32; 3];
                for k in 0..cnt {
                    let j = data[neighbors_base + off + k as usize] as usize;
                    let q = input[j];
                    for axis in 0..3 {
                        accum[axis] += 0.5_f32 * (p[axis] + q[axis]);
                    }
                }
                if cnt > 0 {
                    let inv = f32::from_bits(data[inv_counts_base + i]);
                    for value in &mut accum {
                        *value *= inv;
                    }
                }
                let mut r = p;
                let components = [(mask & 1) == 0, (mask & 2) == 0, (mask & 4) == 0];
                for axis in 0..3 {
                    if !components[axis] {
                        r[axis] = fac_orig * p[axis] + fac_new * accum[axis];
                    }
                }
                r
            })
            .collect()
    }

    fn eval_corrective_data(data: &[u32], input: &[[f32; 3]]) -> Vec<[f32; 3]> {
        let offsets_base = data[0] as usize;
        let counts_base = data[1] as usize;
        let neighbors_base = data[2] as usize;
        let roles_base = data[3] as usize;
        let divs_base = data[4] as usize;
        input
            .iter()
            .enumerate()
            .map(|(i, &p)| {
                let off = data[offsets_base + i] as usize;
                let cnt = data[counts_base + i];
                let mut delta = [0.0_f32; 3];
                for k in 0..cnt {
                    let idx = off + k as usize;
                    let j = data[neighbors_base + idx] as usize;
                    let role = data[roles_base + idx];
                    let q = input[j];
                    if role == 0 {
                        let edge_dir = sub3(q, p);
                        delta = add3(delta, edge_dir);
                    } else {
                        let edge_dir = sub3(p, q);
                        delta = sub3(delta, edge_dir);
                    }
                }
                let div = f32::from_bits(data[divs_base + i]);
                add3(p, [delta[0] * div, delta[1] * div, delta[2] * div])
            })
            .collect()
    }

    fn safe_acos_approx(x: f32) -> f32 {
        let f = x.abs();
        let m = if f < 1.0 {
            1.0_f32 - (1.0_f32 - f)
        } else {
            1.0_f32
        };
        let a = (1.0_f32 - m).sqrt()
            * (std::f32::consts::FRAC_PI_2
                + m * (-0.213_300_99_f32 + m * (0.077_980_48_f32 + m * (-0.02164095_f32))));
        if x < 0.0 { std::f32::consts::PI - a } else { a }
    }

    fn tangent_for(curr: [f32; 3], prev_pos: [f32; 3], next_pos: [f32; 3]) -> (Mat3, f32) {
        let prev_dir = normalize3(sub3(prev_pos, curr));
        let next_dir = normalize3(sub3(curr, next_pos));
        if compare_v3v3(prev_dir, next_dir, f32::EPSILON * 10.0) {
            return (identity_m3(), 0.0);
        }
        let (matrix, _) = calc_tangent_loop(prev_dir, next_dir);
        let weight = safe_acos_approx(dot3(next_dir, prev_dir)).abs();
        (matrix, weight)
    }

    fn eval_reconstruct_data(data: &[u32], input: &[[f32; 3]]) -> Vec<[f32; 3]> {
        let offsets_base = data[0] as usize;
        let counts_base = data[1] as usize;
        let prev_base = data[2] as usize;
        let next_base = data[3] as usize;
        let delta_base = data[4] as usize;
        let scale = f32::from_bits(data[5]);
        let mut result = input.to_vec();
        for vertex in 0..input.len() {
            let off = data[offsets_base + vertex] as usize;
            let cnt = data[counts_base + vertex];
            let mut total = 0.0_f32;
            for k in 0..cnt {
                let idx = off + k as usize;
                let prev = data[prev_base + idx] as usize;
                let next = data[next_base + idx] as usize;
                total += tangent_for(input[vertex], input[prev], input[next]).1;
            }
            let mut pos = input[vertex];
            if total > 0.0 {
                for k in 0..cnt {
                    let idx = off + k as usize;
                    let prev = data[prev_base + idx] as usize;
                    let next = data[next_base + idx] as usize;
                    let (matrix, w) = tangent_for(input[vertex], input[prev], input[next]);
                    let weight = w / total;
                    if weight > 0.0 {
                        let db = delta_base + idx * 3;
                        let delta_src = [
                            f32::from_bits(data[db]),
                            f32::from_bits(data[db + 1]),
                            f32::from_bits(data[db + 2]),
                        ];
                        let delta = mul_v3_m3v3(&matrix, delta_src);
                        let scaled = [
                            delta[0] * weight * scale,
                            delta[1] * weight * scale,
                            delta[2] * weight * scale,
                        ];
                        pos = add3(pos, scaled);
                    }
                }
            }
            result[vertex] = pos;
        }
        result
    }

    fn apply(passes: &[Pass], input: &[[f32; 3]]) -> Vec<[f32; 3]> {
        let mut current = input.to_vec();
        for pass in passes {
            for _ in 0..pass.repeats {
                current = if pass.shader == SMOOTH_SHADER {
                    eval_smooth_data(&pass.data, &current)
                } else if pass.shader == CORRECTIVE_SHADER {
                    eval_corrective_data(&pass.data, &current)
                } else {
                    assert_eq!(pass.shader, RECONSTRUCT_SHADER);
                    eval_reconstruct_data(&pass.data, &current)
                };
                assert_eq!(current.len(), pass.count);
            }
        }
        current
    }

    fn reference_smooth(
        positions: &[[f32; 3]],
        edges: &[[u32; 2]],
        factor: f32,
        iterations: u32,
        axes: [bool; 3],
    ) -> Vec<[f32; 3]> {
        let mut coords = positions.to_vec();
        let fac_new = factor;
        let fac_orig = 1.0_f32 - factor;
        for _ in 0..iterations {
            let mut accum = vec![[0.0_f32; 3]; coords.len()];
            let mut counts = vec![0_u32; coords.len()];
            for edge in edges {
                let a = edge[0] as usize;
                let b = edge[1] as usize;
                let mid = [
                    0.5_f32 * (coords[a][0] + coords[b][0]),
                    0.5_f32 * (coords[a][1] + coords[b][1]),
                    0.5_f32 * (coords[a][2] + coords[b][2]),
                ];
                counts[a] += 1;
                counts[b] += 1;
                for axis in 0..3 {
                    accum[a][axis] += mid[axis];
                    accum[b][axis] += mid[axis];
                }
            }
            for i in 0..coords.len() {
                if counts[i] > 0 {
                    let inv = 1.0_f32 / counts[i] as f32;
                    for a in &mut accum[i] {
                        *a *= inv;
                    }
                }
                for axis in 0..3 {
                    if axes[axis] {
                        coords[i][axis] = fac_orig * coords[i][axis] + fac_new * accum[i][axis];
                    }
                }
            }
        }
        coords
    }

    fn reference_corrective_full(
        mesh: &Mesh,
        input: &[[f32; 3]],
        factor: f32,
        iterations: u32,
    ) -> Vec<[f32; 3]> {
        let smooth_rest =
            smooth_corrective_positions(&mesh.positions, &mesh.edges, factor, iterations).unwrap();
        let mut deltas: Vec<[f32; 3]> = Vec::new();
        let mut corners: Vec<(usize, usize, usize)> = Vec::new();
        for face in &mesh.faces {
            let n = face.len();
            for c in 0..n {
                let curr = face[c] as usize;
                let prev = face[(c + n - 1) % n] as usize;
                let next = face[(c + 1) % n] as usize;
                let prev_dir = normalize3(sub3(smooth_rest[prev], smooth_rest[curr]));
                let next_dir = normalize3(sub3(smooth_rest[curr], smooth_rest[next]));
                let (matrix, _) = calc_tangent_loop(prev_dir, next_dir);
                let inverse = invert_m3_m3(&matrix).unwrap_or_else(|| transpose_m3(&matrix));
                let rest_delta = sub3(mesh.positions[curr], smooth_rest[curr]);
                deltas.push(mul_v3_m3v3(&inverse, rest_delta));
                corners.push((curr, prev, next));
            }
        }

        let mut coords =
            smooth_corrective_positions(input, &mesh.edges, factor, iterations).unwrap();
        let mut totals = vec![0.0_f32; coords.len()];
        let mut tangent_cache = Vec::with_capacity(corners.len());
        for &(curr, prev, next) in &corners {
            let (matrix, weight) = tangent_for(coords[curr], coords[prev], coords[next]);
            totals[curr] += weight;
            tangent_cache.push((matrix, weight));
        }
        for (index, &(curr, _, _)) in corners.iter().enumerate() {
            let (matrix, weight) = tangent_cache[index];
            let weight = weight / totals[curr];
            if weight > 0.0 {
                let delta = mul_v3_m3v3(&matrix, deltas[index]);
                coords[curr] = add3(
                    coords[curr],
                    [delta[0] * weight, delta[1] * weight, delta[2] * weight],
                );
            }
        }
        coords
    }

    #[test]
    fn plain_smooth_matches_blender_and_handles_axes_and_isolates() {
        let mut mesh = tetrahedron();
        mesh.positions.push([2.0, 3.0, 4.0]);
        let axes = [true, false, true];
        let passes = build(&mesh, 0.5, 3, axes, false, false).unwrap();
        assert_eq!(passes.len(), 1);
        assert_eq!(passes[0].repeats, 3);
        let got = apply(&passes, &mesh.positions);
        let expected = reference_smooth(&mesh.positions, &mesh.edges, 0.5, 3, axes);
        for (a, b) in got.iter().zip(&expected) {
            for axis in 0..3 {
                assert!((a[axis] - b[axis]).abs() < 1e-6, "{a:?} != {b:?}");
            }
        }
        // Disabled axis stays bit-exact.
        assert_eq!(got[0][1], mesh.positions[0][1]);
        // Isolated vertex is scaled toward zero by (1 - fac)^iterations, as in
        // SmoothModifierData's zero accumulation branch.
        let scale = (0.5_f32).powi(3);
        assert!((got[4][0] - 2.0 * scale).abs() < 1e-6);
        assert_eq!(got[4][1], 3.0);
        assert!((got[4][2] - 4.0 * scale).abs() < 1e-6);
    }

    #[test]
    fn plain_smooth_supports_negative_factor() {
        let mesh = tetrahedron();
        let passes = build(&mesh, -0.25, 2, [true; 3], false, false).unwrap();
        let got = apply(&passes, &mesh.positions);
        let expected = reference_smooth(&mesh.positions, &mesh.edges, -0.25, 2, [true; 3]);
        for (a, b) in got.iter().zip(&expected) {
            for axis in 0..3 {
                assert!((a[axis] - b[axis]).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn corrective_only_smooth_matches_blender() {
        let mesh = tetrahedron();
        let passes = build(&mesh, 0.4, 4, [true; 3], true, true).unwrap();
        assert_eq!(passes.len(), 1);
        assert_eq!(passes[0].repeats, 4);
        let got = apply(&passes, &mesh.positions);
        let expected = smooth_corrective_positions(&mesh.positions, &mesh.edges, 0.4, 4).unwrap();
        for (a, b) in got.iter().zip(&expected) {
            for axis in 0..3 {
                assert!((a[axis] - b[axis]).abs() < 1e-6, "{a:?} != {b:?}");
            }
        }
    }

    #[test]
    fn corrective_full_matches_blender_on_deformed_input() {
        let mesh = tetrahedron();
        let deformed: Vec<[f32; 3]> = mesh
            .positions
            .iter()
            .map(|p| [p[0] * 1.3 + 0.2, p[1] * 0.7 - 0.1, p[2] * 1.1 + 0.05])
            .collect();
        let passes = build(&mesh, 0.35, 3, [true; 3], true, false).unwrap();
        assert_eq!(passes.len(), 2);
        assert_eq!(passes[0].repeats, 3);
        assert_eq!(passes[1].repeats, 1);
        let got = apply(&passes, &deformed);
        let expected = reference_corrective_full(&mesh, &deformed, 0.35, 3);
        for (a, b) in got.iter().zip(&expected) {
            for axis in 0..3 {
                assert!((a[axis] - b[axis]).abs() < 1e-5, "{a:?} != {b:?}");
            }
        }
    }

    #[test]
    fn corrective_full_restores_rest_pose() {
        let mesh = tetrahedron();
        let passes = build(&mesh, 0.5, 5, [true; 3], true, false).unwrap();
        let got = apply(&passes, &mesh.positions);
        for (a, b) in got.iter().zip(&mesh.positions) {
            for axis in 0..3 {
                assert!((a[axis] - b[axis]).abs() < 1e-5, "{a:?} != {b:?}");
            }
        }
    }

    #[test]
    fn disabled_and_invalid_cases() {
        let mesh = tetrahedron();
        assert!(
            build(&mesh, 0.0, 5, [true; 3], false, false)
                .unwrap()
                .is_empty()
        );
        assert!(
            build(&mesh, 0.5, 5, [false; 3], false, false)
                .unwrap()
                .is_empty()
        );
        assert!(
            build(&mesh, 0.5, 0, [true; 3], true, false)
                .unwrap()
                .is_empty()
        );
        assert!(build(&mesh, f32::NAN, 1, [true; 3], false, false).is_err());
        assert!(build(&mesh, 0.5, 1, [true, false, true], true, false).is_err());
        assert!(build(&mesh, 0.5, 1, [true; 3], false, true).is_err());

        let mut broken = tetrahedron();
        broken.edges.push([0, 9]);
        assert!(build(&broken, 0.5, 1, [true; 3], false, false).is_err());

        let mut with_faces = tetrahedron();
        with_faces.faces.push(vec![0, 1]);
        assert!(build(&with_faces, 0.5, 1, [true; 3], true, false).is_err());
    }

    #[test]
    fn shaders_define_evaluate_and_do_not_declare_bindings() {
        for shader in [SMOOTH_SHADER, CORRECTIVE_SHADER, RECONSTRUCT_SHADER] {
            assert!(shader.contains("fn evaluate("));
            assert!(!shader.contains("@group"));
            assert!(!shader.contains("@compute"));
            assert!(!shader.contains("var<storage"));
        }
    }
}
