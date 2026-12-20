//! CPU evaluation of Solidify's even-thickness mode (MOD_SOLIDIFY_EVEN).
//!
//! Matches Blender's MOD_solidify_extrude.cc even-offset angle weighting while
//! reusing the engine Solidify pass for topology, rim, materials and UVs.

use anyhow::{Result, ensure};
use ba_geonodes_gpu::{Engine, Mesh, Solidify, Topology, Vec3};

const SMALL_NUMBER: f32 = 1e-8;

fn normalize(v: Vec3) -> Vec3 {
    let d = v.dot(v);
    if d > 1e-35 {
        v * (1.0 / d.sqrt())
    } else {
        Vec3::ZERO
    }
}

fn safe_asinf(a: f32) -> f32 {
    a.clamp(-1.0, 1.0).asin()
}

fn safe_acos_approx(x: f32) -> f32 {
    let f = x.abs();
    let m = if f < 1.0 { 1.0 - (1.0 - f) } else { 1.0 };
    let a = (1.0 - m).sqrt()
        * (std::f32::consts::FRAC_PI_2
            + m * (-0.213_300_99 + m * (0.077_980_48 + m * -0.02164095)));
    if x < 0.0 { std::f32::consts::PI - a } else { a }
}

fn angle_normalized(a: Vec3, b: Vec3) -> f32 {
    if a.dot(b) >= 0.0 {
        2.0 * safe_asinf((a - b).length() * 0.5)
    } else {
        std::f32::consts::PI - 2.0 * safe_asinf((a + b).length() * 0.5)
    }
}

fn newell_normal(points: &[Vec3], face: &[u32]) -> Vec3 {
    let mut n = Vec3::ZERO;
    let Some(&last) = face.last() else {
        return Vec3::Z;
    };
    let mut prev = points[last as usize];
    for &index in face {
        let curr = points[index as usize];
        n.x += (prev.y - curr.y) * (prev.z + curr.z);
        n.y += (prev.z - curr.z) * (prev.x + curr.x);
        n.z += (prev.x - curr.x) * (prev.y + curr.y);
        prev = curr;
    }
    let n = normalize(n);
    if n == Vec3::ZERO { Vec3::Z } else { n }
}

fn vertex_normals(points: &[Vec3], topology: &Topology, face_normals: &[Vec3]) -> Vec<Vec3> {
    let mut normals = vec![Vec3::ZERO; points.len()];
    let mut incident = vec![false; points.len()];
    for (face_index, face) in topology.faces().enumerate() {
        let normal = face_normals[face_index];
        let len = face.len();
        for i in 0..len {
            let v = face[i] as usize;
            let prev = face[(i + len - 1) % len] as usize;
            let next = face[(i + 1) % len] as usize;
            let dir_prev = normalize(points[prev] - points[v]);
            let dir_next = normalize(points[next] - points[v]);
            let factor = safe_acos_approx(dir_prev.dot(dir_next));
            normals[v] += normal * factor;
            incident[v] = true;
        }
    }
    for (i, n) in normals.iter_mut().enumerate() {
        *n = if incident[i] {
            normalize(*n)
        } else {
            normalize(points[i])
        };
    }
    normals
}

// Blender's high quality solidify normal sums edge bisectors weighted
// by the fold angle. Coplanar interior edges contribute nothing; an
// open edge contributes its sole face normal. Preserve edge encounter
// order so that cancellation does not depend on the hash seed.
fn quality_normals(topo: &Topology, faces: &[Vec3], normals: &mut [Vec3]) {
    use std::collections::HashMap;
    let mut indices = HashMap::new();
    let mut edges = Vec::new();
    for (face, &normal) in topo.faces().zip(faces) {
        for (&a, &b) in face.iter().zip(face.iter().cycle().skip(1)) {
            let key = (a.min(b), a.max(b));
            let index = *indices.entry(key).or_insert_with(|| {
                edges.push((key, Vec3::ZERO, 0usize));
                edges.len() - 1
            });
            let (_, sum, count) = &mut edges[index];
            *sum += normal;
            *count += 1;
        }
    }
    let mut weighted = vec![Vec3::ZERO; normals.len()];
    for ((a, b), sum, count) in edges {
        let value = match count {
            1 => sum,
            2 => {
                normalize(sum)
                    * (2. * std::f32::consts::FRAC_2_PI * (0.5 * sum.length()).min(1.).acos())
            }
            _ => continue,
        };
        weighted[a as usize] += value;
        weighted[b as usize] += value;
    }
    for (normal, sum) in normals.iter_mut().zip(weighted) {
        if let Some(n) = sum.try_normalize() {
            *normal = n;
        }
    }
}

fn shell_distance(a: Vec3, b: Vec3) -> f32 {
    let angle_cos = a.dot(b).abs();
    if angle_cos < SMALL_NUMBER {
        1.0
    } else {
        1.0 / angle_cos
    }
}

pub(super) fn apply(engine: &Engine, cage: &Mesh, op: &Solidify) -> Result<Mesh> {
    apply_with_flip(engine, cage, op, false)
}

pub(super) fn apply_with_flip(
    engine: &Engine,
    cage: &Mesh,
    op: &Solidify,
    flip: bool,
) -> Result<Mesh> {
    offset_shell(engine, cage, op, flip, true, false)
}

pub(super) fn offset_shell(
    engine: &Engine,
    cage: &Mesh,
    op: &Solidify,
    flip: bool,
    even: bool,
    quality: bool,
) -> Result<Mesh> {
    let base = if flip {
        op.apply_flipped(engine, cage)?
    } else {
        op.apply(engine, cage)?
    };
    let v = cage.vertex_count();
    if v == 0 {
        return Ok(base);
    }
    ensure!(
        v <= usize::MAX / 2 && base.vertex_count() == v * 2,
        "solidify vertex count mismatch"
    );
    let positions = cage.positions.cpu()?;
    ensure!(positions.len() == v, "positions length mismatch");
    let points: Vec<Vec3> = positions.iter().map(|p| p.truncate()).collect();

    let ofs_orig = -(((-op.offset + 1.0) * 0.5) * op.thickness);
    let ofs_new = op.thickness + ofs_orig;
    ensure!(
        ofs_orig.is_finite() && ofs_new.is_finite(),
        "solidify shell offset overflow"
    );

    let topology = cage.topology.as_ref();
    let face_normals: Vec<Vec3> = topology
        .faces()
        .map(|face| newell_normal(&points, face))
        .collect();
    let mut vert_normals = vertex_normals(&points, topology, &face_normals);
    if quality {
        quality_normals(topology, &face_normals, &mut vert_normals);
    }

    let scales = if !even {
        vec![1.; v]
    } else {
        let mut vert_angles = vec![0f32; v];
        let mut vert_accum = vec![0f32; v];
        for (face_index, face) in topology.faces().enumerate() {
            let face_normal = face_normals[face_index];
            let len = face.len();
            ensure!(len >= 3, "invalid solidify face");
            let mut i_curr = len - 1;
            let mut i_next = 0usize;
            let mut nor_prev =
                normalize(points[face[i_curr - 1] as usize] - points[face[i_curr] as usize]);
            while i_next < len {
                let nor_next =
                    normalize(points[face[i_curr] as usize] - points[face[i_next] as usize]);
                let angle = angle_normalized(nor_prev, nor_next).max(f32::EPSILON);
                let vidx = face[i_curr] as usize;
                vert_accum[vidx] += angle;
                vert_angles[vidx] += shell_distance(vert_normals[vidx], face_normal) * angle;
                nor_prev = nor_next;
                i_curr = i_next;
                i_next += 1;
            }
        }

        (0..v)
            .map(|i| {
                if vert_accum[i] != 0.0 {
                    vert_angles[i] / vert_accum[i]
                } else {
                    0.0
                }
            })
            .collect()
    };
    let (high, low) = if ofs_new >= ofs_orig {
        (ofs_new, ofs_orig)
    } else {
        (ofs_orig, ofs_new)
    };
    let (first_offset, second_offset) = if flip { (low, high) } else { (high, low) };
    let mut output = Vec::with_capacity(v * 2);
    for i in 0..v {
        let p = points[i] + vert_normals[i] * (first_offset * scales[i]);
        output.push(p.extend(1.0));
    }
    for i in 0..v {
        let p = points[i] + vert_normals[i] * (second_offset * scales[i]);
        output.push(p.extend(1.0));
    }
    let positions = engine.upload(&output)?;
    Mesh::from_parts(
        engine,
        positions,
        base.uvs,
        base.topology,
        base.materials,
        base.smooth,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use ba_geonodes_gpu::{Vec2, Vec3};

    fn close(a: Vec3, b: Vec3) {
        assert!(
            (a - b).abs().max_element() < 1e-5,
            "{a:?} differs from {b:?}"
        );
    }

    fn cube(engine: &Engine) -> Result<Mesh> {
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
        let mut topology = Topology::default();
        for face in [
            [0, 3, 2, 1],
            [4, 5, 6, 7],
            [0, 1, 5, 4],
            [2, 3, 7, 6],
            [3, 0, 4, 7],
            [1, 2, 6, 5],
        ] {
            topology.push(&face);
        }
        let uvs: Vec<Vec2> = positions
            .iter()
            .enumerate()
            .map(|(i, p)| Vec2::new(p.x + i as f32, p.y - i as f32 * 0.5))
            .collect();
        Mesh::new(engine, &positions, topology, &uvs)
    }

    #[test]
    fn cube_even_offset_keeps_planes_parallel_and_reuses_shell_topology() -> Result<()> {
        let engine = Engine::cpu();
        let cage = cube(&engine)?;
        let op = Solidify {
            thickness: 0.2,
            offset: 0.0,
            rim: true,
        };
        let base = op.apply(&engine, &cage)?;
        let out = apply(&engine, &cage, &op)?;
        assert_eq!(out.topology, base.topology);
        assert_eq!(out.uvs.cpu()?, base.uvs.cpu()?);
        assert_eq!(out.materials.cpu()?, base.materials.cpu()?);
        assert_eq!(out.smooth.cpu()?, base.smooth.cpu()?);

        let p = cage.positions.cpu()?;
        let q = out.positions.cpu()?;
        assert_eq!(q.len(), 16);
        for i in 0..8 {
            let source = p[i].truncate();
            let shift = Vec3::new(source.x.signum(), source.y.signum(), source.z.signum()) * 0.1;
            close(q[i].truncate(), source + shift);
            close(q[i + 8].truncate(), source - shift);
        }
        Ok(())
    }

    #[test]
    fn even_offset_respects_offset_and_leaves_unused_vertices_unshifted() -> Result<()> {
        let engine = Engine::cpu();
        let positions = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(5.0, 5.0, 5.0),
        ];
        let mut topology = Topology::default();
        topology.push(&[0, 1, 2]);
        let uvs = [
            Vec2::new(0.0, 0.0),
            Vec2::new(1.0, 0.0),
            Vec2::new(0.0, 1.0),
            Vec2::new(0.25, 0.75),
        ];
        let cage = Mesh::new(&engine, &positions, topology, &uvs)?;
        let op = Solidify {
            thickness: 0.2,
            offset: 0.5,
            rim: false,
        };
        let base = op.apply(&engine, &cage)?;
        let out = apply(&engine, &cage, &op)?;
        assert_eq!(out.topology, base.topology);
        assert_eq!(out.uvs.cpu()?, base.uvs.cpu()?);
        let q = out.positions.cpu()?;
        for i in 0..3 {
            close(q[i].truncate(), positions[i] + Vec3::new(0.0, 0.0, 0.15));
            close(
                q[i + 4].truncate(),
                positions[i] - Vec3::new(0.0, 0.0, 0.05),
            );
        }
        close(q[3].truncate(), positions[3]);
        close(q[7].truncate(), positions[3]);
        Ok(())
    }
}
