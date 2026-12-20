//! Carry face-varying UVs alongside the evaluator's shared vertices. Splitting
//! the cage on attribute seams would introduce open edges in Solidify/Bevel.
use anyhow::{Context, Result, bail, ensure};
use ba_geonodes_gpu::{Bevel, BevelMode, Mesh, Modifier};
use glam::Vec2;
use std::collections::HashMap;

type Uv = [f32; 2];

/// Both topologies have already been checked by the modifier engine.
pub(super) fn remap(op: &Modifier, before: &Mesh, after: &Mesh, uv: &[Uv]) -> Result<Vec<Uv>> {
    let src = &before.topology;
    let dst = &after.topology;
    ensure!(uv.len() == src.indices.len(), "invalid UV domain");
    let mut out = Vec::with_capacity(dst.indices.len());
    let corners = || {
        src.face_offsets
            .windows(2)
            .map(|pair| &uv[pair[0] as usize..pair[1] as usize])
    };
    match op {
        Modifier::Array(_) | Modifier::Mirror(_) => {
            let (copies, mirror, flip) = match op {
                Modifier::Array(a) => (a.count as usize, false, a.object.determinant() < 0.),
                Modifier::Mirror(m) if !m.bisect => {
                    (1usize << m.axes.iter().filter(|&&v| v).count(), true, false)
                }
                _ => bail!("bisected UV domain"),
            };
            ensure!(
                src.indices.len().checked_mul(copies) == Some(dst.indices.len())
                    && dst.indices.starts_with(&src.indices),
                "weld changed face domain"
            );
            for i in 0..copies {
                if (mirror && i.count_ones() % 2 == 1) || (flip && i % 2 == 1) {
                    for face in corners() {
                        out.extend(face.iter().rev().copied());
                    }
                } else {
                    out.extend_from_slice(uv);
                }
            }
        }
        Modifier::Solidify(_) => {
            out.extend_from_slice(uv);
            for face in corners() {
                out.extend(face.iter().rev().copied());
            }
            if out.len() < dst.indices.len() {
                // Each rim quad starts and ends on the outer layer. Look up
                // the oriented edge so the UV comes from its owning face.
                let mut edges = HashMap::new();
                for (face, values) in src.faces().zip(corners()) {
                    for i in 0..face.len() {
                        let j = (i + 1) % face.len();
                        edges.insert((face[i], face[j]), (values[i], values[j]));
                    }
                }
                for face in dst.faces().skip(2 * src.face_count()) {
                    ensure!(face.len() == 4, "invalid solidify rim");
                    let &(a, b) = edges.get(&(face[0], face[3])).context("unmapped rim")?;
                    out.extend([a, a, b, b]);
                }
            }
        }
        Modifier::Subsurf(s) => {
            let mut values = uv.to_vec();
            for level in 0..s.levels {
                let mut next = Vec::with_capacity(values.len() * 4);
                let mut subdivide = |face: &[Uv]| {
                    let center =
                        face.iter().copied().map(Vec2::from).sum::<Vec2>() / face.len() as f32;
                    for (i, &p) in face.iter().enumerate() {
                        let mid = |j: usize| {
                            Vec2::from(p)
                                .lerp(face[j % face.len()].into(), 0.5)
                                .to_array()
                        };
                        next.extend([p, mid(i + 1), center.to_array(), mid(i + face.len() - 1)]);
                    }
                };
                if level == 0 {
                    corners().for_each(subdivide)
                } else {
                    for quad in values.as_chunks::<4>().0 {
                        subdivide(quad);
                    }
                }
                values = next;
            }
            out = values;
        }
        Modifier::Bevel(Bevel {
            mode: BevelMode::Edges,
            segments,
            ..
        }) => {
            // The first vertices are the inset face corners. Each following
            // strip runs from the original face's edge to its twin. Read
            // endpoints from the emitted quads, without rebuilding adjacency.
            let mut vertices = uv.to_vec();
            ensure!(
                vertices.len() <= after.vertex_count() && *segments > 0,
                "invalid inset"
            );
            vertices.resize(after.vertex_count(), [0.; 2]);
            let mut faces = dst.faces().skip(src.face_count());
            let mut strip = Vec::with_capacity(*segments as usize);
            for _ in 0..uv.len() / 2 {
                strip.clear();
                for _ in 0..*segments {
                    let quad = faces.next().context("missing bevel strip")?;
                    ensure!(quad.len() == 4, "invalid bevel strip");
                    strip.push(quad);
                }
                let last = strip.last().context("empty bevel strip")?;
                for (a, b) in [(1, 2), (0, 3)] {
                    let start = Vec2::from(
                        *uv.get(strip[0][a] as usize)
                            .context("missing bevel start")?,
                    );
                    let end = Vec2::from(*uv.get(last[b] as usize).context("missing bevel end")?);
                    for (i, quad) in strip.iter().enumerate().skip(1) {
                        vertices[quad[a] as usize] =
                            start.lerp(end, i as f32 / *segments as f32).to_array();
                    }
                }
            }
            out.extend(dst.indices.iter().map(|&i| vertices[i as usize]));
        }
        Modifier::Displace(_) => out.extend_from_slice(uv),
        _ => bail!("unsupported corner transfer"),
    }
    ensure!(
        out.len() == dst.indices.len() && out.iter().flatten().all(|v| v.is_finite()),
        "invalid evaluated UV domain"
    );
    Ok(out)
}
#[cfg(test)]
mod tests {
    use super::*;
    use ba_geonodes_gpu::{
        Armature, Array, Direction, Displace, Engine, Mat4, Mirror, Solidify, Subsurf, Texture,
        Topology, Vec2, Vec3,
    };

    fn make_mesh(faces: &[&[u32]], positions: &[Vec3]) -> Mesh {
        let engine = Engine::cpu();
        let mut topology = Topology::default();
        for face in faces {
            topology.push(face);
        }
        let uvs = vec![Vec2::ZERO; positions.len()];
        Mesh::new(&engine, positions, topology, &uvs).unwrap()
    }

    #[test]
    fn array_and_mirror_reverse_odd_copies_and_reject_mismatch() -> Result<()> {
        let engine = Engine::cpu();
        let positions = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ];
        let before = make_mesh(&[&[0, 1, 2]], &positions);
        let uv = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        let array = Modifier::Array(Array {
            count: 2,
            constant: Vec3::ZERO,
            relative: Vec3::ZERO,
            object: Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0)),
            merge: None,
        });
        let after = array.apply(&engine, &before)?;
        let out = remap(&array, &before, &after, &uv)?;
        assert_eq!(out, vec![uv[0], uv[1], uv[2], uv[2], uv[1], uv[0]]);

        let mirror = Modifier::Mirror(Mirror {
            axes: [true, false, false],
            bisect: false,
            merge: None,
        });
        let after = mirror.apply(&engine, &before)?;
        let out = remap(&mirror, &before, &after, &uv)?;
        assert_eq!(out, vec![uv[0], uv[1], uv[2], uv[2], uv[1], uv[0]]);

        let other = make_mesh(&[&[0, 2, 1]], &positions);
        let after = array.apply(&engine, &before)?;
        assert!(remap(&array, &other, &after, &uv).is_err());
        Ok(())
    }

    #[test]
    fn solidify_layers_and_rim() -> Result<()> {
        let engine = Engine::cpu();
        let positions = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ];
        let before = make_mesh(&[&[0, 1, 2]], &positions);
        let uv = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        let op = Modifier::Solidify(Solidify {
            thickness: 0.1,
            offset: 0.5,
            rim: true,
        });
        let after = op.apply(&engine, &before)?;
        let out = remap(&op, &before, &after, &uv)?;
        let expected = vec![
            uv[0], uv[1], uv[2], uv[2], uv[1], uv[0], uv[0], uv[0], uv[1], uv[1], uv[1], uv[1],
            uv[2], uv[2], uv[2], uv[2], uv[0], uv[0],
        ];
        assert_eq!(out, expected);
        Ok(())
    }

    #[test]
    fn subsurf_bilinear_facevarying_multiple_levels() -> Result<()> {
        let engine = Engine::cpu();
        let positions = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ];
        let before = make_mesh(&[&[0, 1, 2, 3]], &positions);
        let uv = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let op = Modifier::Subsurf(Subsurf {
            levels: 1,
            simple: true,
        });
        let after = op.apply(&engine, &before)?;
        let out = remap(&op, &before, &after, &uv)?;
        let center = [0.5, 0.5];
        let expected: Vec<[f32; 2]> = [
            [uv[0], [0.5, 0.0], center, [0.0, 0.5]],
            [uv[1], [1.0, 0.5], center, [0.5, 0.0]],
            [uv[2], [0.5, 1.0], center, [1.0, 0.5]],
            [uv[3], [0.0, 0.5], center, [0.5, 1.0]],
        ]
        .into_iter()
        .flatten()
        .collect();
        assert_eq!(out, expected);

        let op = Modifier::Subsurf(Subsurf {
            levels: 2,
            simple: true,
        });
        let after = op.apply(&engine, &before)?;
        let out = remap(&op, &before, &after, &uv)?;
        assert_eq!(out.len(), after.topology.indices.len());
        assert_eq!(out.len(), 64);
        assert_eq!(out[0], uv[0]);
        assert!(out.iter().all(|u| u[0].is_finite() && u[1].is_finite()));
        Ok(())
    }

    #[test]
    fn bevel_edges_uses_corner_seams_and_rejects_vertex_mode() -> Result<()> {
        let engine = Engine::cpu();
        let positions = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        ];
        let before = make_mesh(
            &[&[0, 2, 1], &[0, 1, 3], &[0, 3, 2], &[1, 2, 3]],
            &positions,
        );
        let mut uv = Vec::new();
        for face in before.topology.faces() {
            for (i, &v) in face.iter().enumerate() {
                uv.push([v as f32 * 10.0 + i as f32, -(v as f32) - i as f32 * 0.25]);
            }
        }
        let op = Modifier::Bevel(Bevel::edges(0.1, 2));
        let after = op.apply(&engine, &before)?;
        let out = remap(&op, &before, &after, &uv)?;
        assert_eq!(out.len(), after.topology.indices.len());
        for i in 0..4 {
            let start = i * 3;
            assert_eq!(&out[start..start + 3], &uv[start..start + 3]);
        }
        assert!(out.iter().all(|u| u[0].is_finite() && u[1].is_finite()));

        let op = Modifier::Bevel(Bevel::vertices(0.1, 1));
        let after = op.apply(&engine, &before)?;
        assert!(remap(&op, &before, &after, &uv).is_err());
        Ok(())
    }

    #[test]
    fn displace_is_passthrough_and_armature_is_rejected() -> Result<()> {
        let engine = Engine::cpu();
        let positions = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ];
        let before = make_mesh(&[&[0, 1, 2]], &positions);
        let uv = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        let op = Modifier::Displace(Displace {
            texture: Texture::Voronoi { scale: 1.0 },
            direction: Direction::X,
            strength: 0.25,
            midlevel: 0.5,
        });
        let after = op.apply(&engine, &before)?;
        assert_eq!(remap(&op, &before, &after, &uv)?, uv.to_vec());

        let arm = Modifier::Armature(Armature {
            bones: vec![],
            weights: vec![],
            dual_quaternion: false,
        });
        assert!(remap(&arm, &before, &before, &uv).is_err());
        Ok(())
    }
}
