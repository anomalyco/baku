//! Blender corner-normal spaces. A short2 encodes angles relative to the
//! ordered smooth fan at a vertex, not an octahedral world-space vector.
use super::{CustomNormals, Mesh, MeshDomain, corner_angle, dot, face_normal, normalize, sub};
use crate::{Error, Result};
use std::f32::consts::TAU;

type Vec3 = [f32; 3];
const NONE: u32 = u32::MAX;
const SHARP: u32 = NONE - 1;

fn decode(n: Vec3, first: Vec3, last: Vec3, alpha: f32, pair: [i16; 2]) -> Vec3 {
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

pub(super) fn resolve(m: &mut Mesh) -> Result<()> {
    let Some(CustomNormals::Encoded(MeshDomain::Corner, pairs)) = &m.custom_normals else {
        return Ok(());
    };
    if pairs.iter().all(|p| *p == [0, 0]) {
        return Ok(());
    }
    let count = m.corner_verts.len();
    if m.corner_edges.len() != count
        || pairs.len() != count
        || m.face_offsets.len() < 2
        || m.face_offsets.last().copied() != i32::try_from(count).ok()
    {
        return Err(Error::Invalid("missing custom normal topology"));
    }
    let mut faces = Vec::with_capacity(m.face_count());
    let mut owner = vec![0u32; count];
    let mut sides = vec![[NONE; 2]; m.edges.len()];
    for (f, pair) in m.face_offsets.windows(2).enumerate() {
        let start = pair[0] as usize;
        let end = pair[1] as usize;
        faces.push(face_normal(&m.positions, &m.corner_verts[start..end])?);
        owner[start..end].fill(f as u32);
        for c in start..end {
            let edge = m.corner_edges[c] as usize;
            let side = sides
                .get_mut(edge)
                .ok_or(Error::Invalid("invalid custom normal edge"))?;
            if m.sharp_face.get(f) == Some(&true)
                || m.sharp_edge.get(edge) == Some(&true)
                || side[1] != NONE
            {
                *side = [SHARP; 2];
            } else if side[0] == NONE {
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
    let mut link = vec![NONE; count];
    let mut boundary = vec![true; count];
    for [a, b] in sides {
        if b >= SHARP {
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
            if outside != open || link[start] == SHARP {
                continue;
            }
            let center = point(start);
            let direction = |i| normalize(sub(point(i), center));
            fan.clear();
            let mut c = start;
            let mut n = [0.; 3];
            let mut sum = [0i64; 2];
            loop {
                fan.push(c);
                let angle = corner_angle(dot(direction(prev(c)), direction(next(c))));
                let normal = faces[owner[c] as usize];
                for k in 0..3 {
                    n[k] += normal[k] * angle;
                }
                for (s, q) in sum.iter_mut().zip(pairs[c]) {
                    *s += i64::from(q);
                }
                let other = std::mem::replace(&mut link[c], SHARP);
                if other == NONE || other as usize == start {
                    break;
                }
                if other == SHARP || fan.len() > count {
                    return Err(Error::Invalid("invalid corner fan"));
                }
                c = other as usize;
            }
            n = if fan.len() == 1 || dot(n, n) == 0. {
                faces[owner[start] as usize]
            } else {
                normalize(n)
            };
            let first = direction(next(start));
            let last = direction(prev(c));
            let mut alpha = fan
                .iter()
                .map(|&i| corner_angle(dot(n, direction(next(i)))))
                .sum::<f32>();
            // An open fan can wrap back onto the same radial edge at a
            // terminating sharp seam. Its direction already contributed.
            let extra =
                open && (fan.len() == 1 || m.corner_verts[prev(c)] != m.corner_verts[next(start)]);
            if extra {
                alpha += corner_angle(dot(n, last));
            }
            alpha /= (fan.len() + usize::from(extra)) as f32;
            let value = decode(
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
    m.custom_normals = Some(CustomNormals::Float(MeshDomain::Corner, result));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn corners_without_faces_are_invalid() {
        let mut m = Mesh {
            positions: vec![[0.; 3]; 3],
            edges: vec![[0, 1], [1, 2], [2, 0]],
            corner_verts: vec![0, 1, 2],
            corner_edges: vec![0, 1, 2],
            custom_normals: Some(CustomNormals::Encoded(
                MeshDomain::Corner,
                vec![[1000, 0]; 3],
            )),
            ..Default::default()
        };
        assert!(resolve(&mut m).is_err());
    }

    #[test]
    fn terminating_sharp_edge_is_counted_once() {
        let mut m = Mesh {
            positions: vec![
                [0., 0., 0.4],
                [1., 0., 0.4],
                [0., 1., -0.5],
                [-1., 0., -0.5],
                [0., -1., -0.5],
            ],
            face_offsets: vec![0, 3, 6, 9, 12],
            corner_verts: vec![0, 1, 2, 0, 2, 3, 0, 3, 4, 0, 4, 1],
            edges: vec![
                [0, 2],
                [0, 1],
                [1, 2],
                [0, 3],
                [2, 3],
                [0, 4],
                [3, 4],
                [1, 4],
            ],
            corner_edges: vec![1, 2, 0, 0, 4, 3, 3, 6, 5, 5, 7, 1],
            sharp_edge: vec![false, true, false, false, false, false, false, false],
            custom_normals: Some(CustomNormals::Encoded(
                MeshDomain::Corner,
                [[11395, 30757], [0, 0], [0, 0]].repeat(4),
            )),
            ..Default::default()
        };
        resolve(&mut m).unwrap();
        let Some(CustomNormals::Float(_, values)) = m.custom_normals else {
            panic!()
        };
        // Stock Blender 5.3.1 corner_normals at the dart vertex.
        for v in values.iter().step_by(3) {
            for (actual, expected) in v.iter().zip([0.3509629, -0.25058722, 0.9022367]) {
                assert!((actual - expected).abs() < 1e-6, "{v:?}");
            }
        }
    }
    #[test]
    fn right_angle_fan() {
        let mut m = Mesh {
            positions: vec![[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]],
            face_offsets: vec![0, 3, 6],
            corner_verts: vec![0, 1, 2, 0, 2, 3],
            edges: vec![[0, 1], [1, 2], [2, 0], [2, 3], [3, 0]],
            corner_edges: vec![0, 1, 2, 2, 3, 4],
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
        resolve(&mut m).unwrap();
        let Some(CustomNormals::Float(_, values)) = m.custom_normals else {
            panic!()
        };
        assert_eq!(values[0], values[3]);
        assert!(values[0][1] > 0.99999);
        assert_eq!(values[1], [0., 0., 1.]);
    }
}
