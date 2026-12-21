//! Native library tests run inside the cage evaluator. Every case builds
//! its own polygon cage and compares the native result with an independent
//! brute-force model of the Blender 5.3 rule it implements.
#![allow(unexpected_cfgs)]
#[cfg(not(feature = "standalone-mbt"))]
#[test]
fn parity_track10a() {
    assert!(
        std::process::Command::new(env!("CARGO"))
            .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/.."))
            .args([
                "test",
                "--locked",
                "--release",
                "-p",
                "ba-core",
                "--lib",
                "pbt_parity_track10a"
            ])
            .status()
            .unwrap()
            .success()
    );
}

#[cfg(feature = "standalone-mbt")]
mod cases {
    // P-PC-52: a skinned cage reaches Cycles with Blender's corner
    // triangles and with the rounding of its pose and linear blend
    // arithmetic. Polygon coordinates are small integers, so every sign
    // the triangulation reads is exact and its model can work in integers.
    mod p_pc_52_skinning {
        use super::super::super::*;
        use ba_anim::armature::{Transform, solve_bone};
        use ba_anim::rig::matrix::{invert_m4_m4, mul_m4_m4m4};
        use ba_blend::rig::{Armature as Skeleton, Bone};
        use ba_geonodes_gpu::{Armature, Engine, Topology};
        use glam::{Mat3, Mat4, Quat, Vec3};
        const TRIALS: usize = 1024;

        fn rng(seed: usize) -> impl FnMut() -> u32 {
            let mut s = (seed as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            move || {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 32) as u32
            }
        }

        fn unit(next: &mut impl FnMut() -> u32) -> f64 {
            f64::from(next() % 4096) / 4096.
        }

        // One face per entry of `sizes`, each on its own vertices.
        fn lowered(points: &[[f32; 3]], sizes: &[usize]) -> Result<Vec<[u32; 3]>> {
            let mut mesh = Mesh {
                positions: points.to_vec(),
                face_offsets: vec![0],
                ..Mesh::default()
            };
            for &n in sizes {
                let start = mesh.corner_verts.len() as i32;
                mesh.corner_verts.extend(start..start + n as i32);
                mesh.face_offsets.push(start + n as i32);
            }
            Ok(crate::blend_bridge::geometry::lower(&mesh, vec![[1; 16]])?.indices)
        }

        fn cross(a: [i64; 3], b: [i64; 3]) -> [i64; 3] {
            [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ]
        }

        // Diagonal 0-2 gives way to 1-3 exactly when the two triangles it
        // would make face opposite ways.
        #[test]
        fn p_pc_52_quad_diagonal_leaves_a_fold() -> Result<()> {
            let mut flips = 0;
            for trial in 0..TRIALS {
                let mut next = rng(trial);
                let mut points = Vec::new();
                let mut expected = Vec::new();
                for quad in 0..8u32 {
                    let flat = next().is_multiple_of(2);
                    let q: [[i64; 3]; 4] = std::array::from_fn(|_| {
                        let mut c = || i64::from(next() % 17) - 8;
                        [c(), c(), if flat { 3 } else { c() }]
                    });
                    let d = |i: usize| [0, 1, 2].map(|k| q[i][k] - q[0][k]);
                    let (a, b) = (cross(d(1), d(2)), cross(d(2), d(3)));
                    let flip = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] < 0;
                    flips += usize::from(flip);
                    let base = quad * 4;
                    expected.extend(if flip {
                        [[base, base + 1, base + 3], [base + 1, base + 2, base + 3]]
                    } else {
                        [[base, base + 1, base + 2], [base, base + 2, base + 3]]
                    });
                    points.extend(q.map(|p| p.map(|x| x as f32)));
                }
                assert_eq!(lowered(&points, &[4; 8])?, expected, "trial {trial}");
            }
            assert!(flips > TRIALS);
            Ok(())
        }

        fn turn(p: &[[i64; 2]], a: usize, b: usize, c: usize) -> i64 {
            (p[b][0] - p[a][0]) * (p[c][1] - p[a][1]) - (p[b][1] - p[a][1]) * (p[c][0] - p[a][0])
        }

        // A counter-clockwise ring that is star shaped about the origin,
        // with no three corners on one line.
        fn ring(next: &mut impl FnMut() -> u32, n: usize, radius: f64) -> Vec<[i64; 2]> {
            loop {
                let p: Vec<[i64; 2]> = (0..n)
                    .map(|k| {
                        let angle =
                            std::f64::consts::TAU * (k as f64 + 0.1 + 0.8 * unit(next)) / n as f64;
                        let r = radius * (0.25 + 0.75 * unit(next));
                        [
                            (r * angle.cos()).round() as i64,
                            (r * angle.sin()).round() as i64,
                        ]
                    })
                    .collect();
                let star = (0..n).all(|k| {
                    let (a, b) = (p[k], p[(k + 1) % n]);
                    a[0] * b[1] - a[1] * b[0] > 0
                });
                let general =
                    (0..n).all(|a| (a + 1..n).all(|b| (b + 1..n).all(|c| turn(&p, a, b, c) != 0)));
                if star && general {
                    return p;
                }
            }
        }

        // `polyfill_2d.cc` without its kd-tree: clip the first convex
        // corner whose triangle holds no reflex corner, restart two
        // corners on, and reverse the sweep whenever that corner is reflex.
        fn ears(p: &[[i64; 2]]) -> (Vec<[usize; 3]>, usize) {
            let n = p.len();
            let mut next: Vec<usize> = (0..n).map(|i| (i + 1) % n).collect();
            let mut prev: Vec<usize> = (0..n).map(|i| (i + n - 1) % n).collect();
            let mut live = vec![true; n];
            let mut convex: Vec<bool> = (0..n).map(|i| turn(p, prev[i], i, next[i]) > 0).collect();
            let mut out = Vec::new();
            let (mut init, mut reverse, mut turns) = (0, false, 0);
            for left in (4..=n).rev() {
                let reflex: Vec<usize> = (0..n).filter(|&i| live[i] && !convex[i]).collect();
                let mut ear = init;
                let mut found = false;
                for _ in 0..left {
                    let (a, c) = (prev[ear], next[ear]);
                    let holds = |&v: &usize| {
                        ![a, ear, c].contains(&v)
                            && turn(p, a, ear, v) >= 0
                            && turn(p, ear, c, v) >= 0
                            && turn(p, c, a, v) >= 0
                    };
                    if reflex.is_empty() || convex[ear] && !reflex.iter().any(holds) {
                        found = true;
                        break;
                    }
                    ear = if reverse { prev[ear] } else { next[ear] };
                }
                assert!(found, "a simple ring always has an ear");
                let (a, c) = (prev[ear], next[ear]);
                out.push([a, ear, c]);
                live[ear] = false;
                next[a] = c;
                prev[c] = a;
                for v in [a, c] {
                    convex[v] = convex[v] || turn(p, prev[v], v, next[v]) > 0;
                }
                init = if reverse { prev[a] } else { next[c] };
                if !convex[init] {
                    init = if reverse { prev[init] } else { next[init] };
                    reverse = !reverse;
                    turns += 1;
                }
            }
            let rest: Vec<usize> = (0..n).filter(|&i| live[i]).collect();
            out.push([rest[0], rest[1], rest[2]]);
            (out, turns)
        }

        #[test]
        fn p_pc_52_ngon_ears_follow_the_polyfill_sweep() -> Result<()> {
            let (mut concave, mut reversed) = (0, 0);
            for trial in 0..TRIALS {
                let mut next = rng(trial);
                // Even trials lie in an axis plane, where single precision
                // is exact. Odd trials are rotated, with every sign at
                // least fifty times above the rounding of the projection.
                let exact = trial.is_multiple_of(2);
                let n = 5 + (next() as usize) % if exact { 36 } else { 8 };
                let p = ring(&mut next, n, if exact { 250. } else { 40. });
                let points: Vec<[f32; 3]> = if exact {
                    let axis = (next() % 3) as usize;
                    let sign = if next().is_multiple_of(2) { 1. } else { -1. };
                    let height = (next() % 9) as f32 - 4.;
                    p.iter()
                        .map(|q| {
                            let mut v = [height; 3];
                            v[(axis + 1) % 3] = q[0] as f32;
                            v[(axis + 2) % 3] = sign * q[1] as f32;
                            v
                        })
                        .collect()
                } else {
                    let mut c = || unit(&mut next) as f32 - 0.5;
                    let rotation = Quat::from_xyzw(c(), c(), c(), c() + 0.75).normalize();
                    let offset = Vec3::new(c(), c(), c()) * 16.;
                    p.iter()
                        .map(|q| {
                            (rotation * Vec3::new(q[0] as f32, q[1] as f32, 0.) + offset).to_array()
                        })
                        .collect()
                };
                let (model, turns) = ears(&p);
                concave +=
                    usize::from((0..n).any(|i| turn(&p, (i + n - 1) % n, i, (i + 1) % n) < 0));
                reversed += usize::from(turns > 1);
                let expected: Vec<[u32; 3]> = model.iter().map(|t| t.map(|i| i as u32)).collect();
                assert_eq!(lowered(&points, &[n])?, expected, "trial {trial}");
            }
            assert!(concave > TRIALS / 2 && reversed > TRIALS / 4);
            Ok(())
        }
        fn signed(next: &mut impl FnMut() -> u32) -> f32 {
            unit(next) as f32 * 2. - 1.
        }

        // Each entry adds its four products as two pairs, the order of
        // Blender's `mul_m4_m4m4`.
        #[test]
        fn p_pc_52_matrix_product_pairs_its_terms() {
            for trial in 0..TRIALS {
                let mut next = rng(trial);
                let mut full = || -> [[f32; 4]; 4] {
                    std::array::from_fn(|_| std::array::from_fn(|_| 3. * signed(&mut next)))
                };
                let (a, b) = (full(), full());
                let product =
                    mul_m4_m4m4(Mat4::from_cols_array_2d(&a), Mat4::from_cols_array_2d(&b))
                        .to_cols_array_2d();
                for (i, column) in product.iter().enumerate() {
                    for (k, value) in column.iter().enumerate() {
                        let expected = (b[i][0] * a[0][k] + b[i][1] * a[1][k])
                            + (b[i][2] * a[2][k] + b[i][3] * a[3][k]);
                        assert_eq!(value.to_bits(), expected.to_bits(), "trial {trial}");
                    }
                }
            }
        }

        fn minor(m: &[[i64; 4]; 4], row: usize, column: usize) -> i64 {
            let rows: Vec<usize> = (0..4).filter(|&r| r != row).collect();
            let c: Vec<usize> = (0..4).filter(|&k| k != column).collect();
            let at = |r: usize, k: usize| m[rows[r]][c[k]];
            at(0, 0) * (at(1, 1) * at(2, 2) - at(1, 2) * at(2, 1))
                - at(0, 1) * (at(1, 0) * at(2, 2) - at(1, 2) * at(2, 0))
                + at(0, 2) * (at(1, 0) * at(2, 1) - at(1, 1) * at(2, 0))
        }

        // Row operations keep the determinant a power of two and every
        // term of the cofactor inverse an exact integer, so the result must
        // equal the adjugate over the determinant to the last bit.
        #[test]
        fn p_pc_52_matrix_inverse_is_the_exact_adjugate() {
            for trial in 0..TRIALS {
                let mut next = rng(trial);
                let mut m = [[0i64; 4]; 4];
                for (i, row) in m.iter_mut().enumerate() {
                    row[i] = 1;
                }
                for _ in 0..6 {
                    let (i, j) = ((next() % 4) as usize, (next() % 4) as usize);
                    match next() % 4 {
                        0 => m.swap(i, j),
                        1 => m[i] = m[i].map(|x| -2 * x),
                        _ if i != j => {
                            let sign = if next().is_multiple_of(2) { 1 } else { -1 };
                            let row = m[j];
                            for (a, b) in m[i].iter_mut().zip(row) {
                                *a += sign * b;
                            }
                        }
                        _ => (),
                    }
                }
                let cofactor = |r: usize, k: usize| {
                    if (r + k).is_multiple_of(2) {
                        minor(&m, r, k)
                    } else {
                        -minor(&m, r, k)
                    }
                };
                let det: i64 = (0..4).map(|k| m[0][k] * cofactor(0, k)).sum();
                // Mathematical rows and columns: `m[row][column]`.
                let matrix =
                    Mat4::from_cols_array_2d(&m.map(|row| row.map(|x| x as f32))).transpose();
                let inverse = invert_m4_m4(matrix).unwrap().transpose().to_cols_array_2d();
                for (r, row) in inverse.iter().enumerate() {
                    for (k, &value) in row.iter().enumerate() {
                        let expected = cofactor(k, r) as f64 / det as f64;
                        assert_eq!(f64::from(value), expected, "trial {trial}");
                    }
                }
                let mut singular = matrix;
                singular.y_axis = singular.x_axis * 2.;
                assert!(invert_m4_m4(singular).is_none());
            }
        }

        // `armature_deform.cc`: a vertex adds the weighted offset of each
        // bone in stored group order, then divides by the summed weight
        // when that exceeds 1e-4. Stored weights are not normalized first.
        #[test]
        fn p_pc_52_linear_blend_divides_the_summed_offsets() -> Result<()> {
            let engine = Engine::cpu();
            let mut moved = 0;
            for trial in 0..TRIALS {
                let mut next = rng(trial);
                let bones: Vec<Mat4> = (0..1 + next() % 6)
                    .map(|_| {
                        let mut c = || signed(&mut next);
                        Mat4::from_scale_rotation_translation(
                            Vec3::new(1. + 0.5 * c(), 1. + 0.5 * c(), 1. + 0.5 * c()),
                            Quat::from_xyzw(c(), c(), c(), c() + 1.25).normalize(),
                            Vec3::new(c(), c(), c()) * 2.,
                        )
                    })
                    .collect();
                let points: Vec<Vec3> = (0..16)
                    .map(|_| {
                        let mut c = || signed(&mut next);
                        Vec3::new(c(), c(), c()) * 3.
                    })
                    .collect();
                let weights: Vec<Vec<(u32, f32)>> = points
                    .iter()
                    .map(|_| {
                        (0..next() % 5)
                            .map(|_| {
                                let weight = match next() % 8 {
                                    0 => 0.,
                                    1 => 4e-5 * unit(&mut next) as f32,
                                    _ => unit(&mut next) as f32,
                                };
                                (next() % bones.len() as u32, weight)
                            })
                            .collect()
                    })
                    .collect();
                let mesh = ba_geonodes_gpu::Mesh::new(&engine, &points, Topology::default(), &[])?;
                let skin = Armature {
                    bones: bones.clone(),
                    weights: weights.clone(),
                    dual_quaternion: false,
                };
                let mut plan = skin.prepare_deform(&engine, &mesh, &[])?;
                let output = plan.run(&engine, &bones, &[])?;
                for ((point, influences), got) in
                    points.iter().zip(&weights).zip(output.positions.cpu()?)
                {
                    let co = point.to_array();
                    let mut delta = [0f32; 3];
                    let mut total = 0f32;
                    for &(bone, weight) in influences.iter().filter(|pair| pair.1 != 0.) {
                        let m = bones[bone as usize].to_cols_array_2d();
                        for r in 0..3 {
                            let posed =
                                0. + co[0] * m[0][r] + co[1] * m[1][r] + co[2] * m[2][r] + m[3][r];
                            delta[r] += weight * (posed - co[r]);
                        }
                        total += weight;
                    }
                    let expected = if total > 1e-4 {
                        moved += 1;
                        let scale = 1. / total;
                        [0, 1, 2].map(|r| co[r] + delta[r] * scale)
                    } else {
                        co
                    };
                    assert_eq!(
                        got.truncate().to_array().map(f32::to_bits),
                        expected.map(f32::to_bits),
                        "trial {trial}"
                    );
                }
            }
            assert!(moved > 8 * TRIALS);
            Ok(())
        }
        // `BKE_pchan_rot_to_mat3` scales a quaternion by the reciprocal of
        // its length, summed from w, ahead of the double precision matrix.
        // A disconnected child reaches armature space through the paired
        // product of its parent's pose and its own rest offset.
        #[test]
        fn p_pc_52_pose_channels_keep_blender_rounding() -> Result<()> {
            for trial in 0..TRIALS {
                let mut next = rng(trial);
                let mut c = || signed(&mut next);
                let [x, y, z, w] = [c(), c(), c(), c() + 1.5].map(|v| v * 1.7);
                let local = Transform {
                    rotation_quaternion: Quat::from_xyzw(x, y, z, w),
                    ..Transform::default()
                };
                let scale = 1. / (w * w + x * x + y * y + z * z).sqrt();
                let [q0, q1, q2, q3] =
                    [w, x, y, z].map(|v| std::f64::consts::SQRT_2 * f64::from(v * scale));
                let rotation = [
                    [
                        1. - q2 * q2 - q3 * q3,
                        q0 * q3 + q1 * q2,
                        -(q0 * q2) + q1 * q3,
                    ],
                    [
                        -(q0 * q3) + q1 * q2,
                        1. - q1 * q1 - q3 * q3,
                        q0 * q1 + q2 * q3,
                    ],
                    [
                        q0 * q2 + q1 * q3,
                        -(q0 * q1) + q2 * q3,
                        1. - q1 * q1 - q2 * q2,
                    ],
                ];
                let channel = local.matrix()?.to_cols_array_2d();
                for (got, expected) in channel.iter().zip(rotation) {
                    assert_eq!(got[..3], expected.map(|v| v as f32), "trial {trial}");
                }

                let mut turn = || Quat::from_xyzw(c(), c(), c(), c() + 1.25).normalize();
                let (parent_turn, bone_mat) = (turn(), Mat3::from_quat(turn()).to_cols_array_2d());
                let parent_pose = Mat4::from_scale_rotation_translation(
                    Vec3::new(1. + 0.5 * c(), 1. + 0.5 * c(), 1. + 0.5 * c()),
                    parent_turn,
                    Vec3::new(c(), c(), c()) * 2.,
                );
                let head = [c(), c(), c()];
                let length = 1.25 + c();
                let bone = |parent| Bone {
                    old: 0,
                    name: String::new(),
                    parent,
                    parent_old: 0,
                    children: Vec::new(),
                    head,
                    tail: [0.; 3],
                    roll: 0.,
                    arm_head: [0.; 3],
                    arm_tail: [0.; 3],
                    arm_roll: 0.,
                    rest: Mat4::IDENTITY.to_cols_array_2d(),
                    bone_mat,
                    length,
                    flag: 0,
                    segments: 1,
                    inherit_scale_mode: 0,
                };
                let skeleton = Skeleton {
                    old: 0,
                    name: String::new(),
                    bones: vec![bone(None), bone(Some(0))],
                    roots: vec![0],
                };
                let pose = solve_bone(&skeleton, 1, Transform::default(), Some(parent_pose))?
                    .to_cols_array_2d();
                let p = parent_pose.to_cols_array_2d();
                let offset: [[f32; 4]; 4] = std::array::from_fn(|i| match i {
                    3 => [head[0], head[1] + length, head[2], 1.],
                    _ => [bone_mat[i][0], bone_mat[i][1], bone_mat[i][2], 0.],
                });
                for i in 0..4 {
                    for r in 0..4 {
                        let expected = (offset[i][0] * p[0][r] + offset[i][1] * p[1][r])
                            + (offset[i][2] * p[2][r] + offset[i][3] * p[3][r]);
                        assert_eq!(pose[i][r], expected, "trial {trial}");
                    }
                }
            }
            Ok(())
        }

        // A thousand ears stacked over 400 collinear corners, in front of
        // ten wound circles: no ear is free and every test walks the whole
        // kd-tree. Blender's polyfill has no work ceiling, so the face is
        // clipped completely and the native mesh path emits the same order.
        #[test]
        fn p_pc_52_stalled_ring_completes_without_a_work_limit() -> Result<()> {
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
            let mut expected = Vec::new();
            crate::triangulate::triangles(stalled.len(), |i| stalled[i], &mut expected)?;
            assert_eq!(expected.len(), stalled.len() - 2);
            let lowered = lowered(&stalled, &[stalled.len()])?;
            assert_eq!(lowered.len(), expected.len());
            assert!(
                lowered
                    .iter()
                    .flatten()
                    .all(|&i| (i as usize) < stalled.len())
            );
            Ok(())
        }

        // Blender ear clips a face of any size. Edge directions of every
        // primitive lattice vector within 64, sorted by angle, close into
        // a strictly convex ring of more than 8,192 corners whose signs
        // are exact: its triangles are the alternating sweep of the model,
        // not a fan from the first corner.
        #[test]
        fn p_pc_52_rings_above_8192_corners_follow_the_polyfill_sweep() -> Result<()> {
            fn gcd(a: i64, b: i64) -> i64 {
                if b == 0 { a.abs() } else { gcd(b, a % b) }
            }
            let mut edges: Vec<[i64; 2]> = (-64..=64)
                .flat_map(|a| (-64..=64).map(move |b| [a, b]))
                .filter(|&[a, b]| gcd(a, b) == 1)
                .collect();
            edges.sort_by(|a, b| {
                let angle = |v: &[i64; 2]| (v[1] as f64).atan2(v[0] as f64);
                angle(a).total_cmp(&angle(b))
            });
            let mut corner = [0i64; 2];
            let ring: Vec<[i64; 2]> = edges
                .iter()
                .map(|edge| {
                    corner = [corner[0] + edge[0], corner[1] + edge[1]];
                    corner
                })
                .collect();
            let n = ring.len();
            assert!(n > 8192 && corner == [0, 0]);
            let points: Vec<[f32; 3]> = ring
                .iter()
                .map(|p| [p[0] as f32, p[1] as f32, 0.])
                .collect();
            let (model, _) = ears(&ring);
            assert_eq!(model[..2], [[n - 1, 0, 1], [1, 2, 3]]);
            let expected: Vec<[u32; 3]> = model.iter().map(|t| t.map(|i| i as u32)).collect();
            assert_eq!(lowered(&points, &[n])?, expected);
            Ok(())
        }
    }

    mod p_pc_52_subsurf_limit {
        use super::super::super::*;
        use std::collections::HashMap;
        const TRIALS: usize = 1024;

        fn rng(seed: usize) -> impl FnMut() -> u32 {
            let mut s = (seed as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            move || {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 32) as u32
            }
        }

        // A grid whose cells stay quads, split into two triangles, merge
        // with their right neighbour into a hexagon, grow a fifth corner
        // or are left out; then optionally a separate polygon or its
        // triangle fan. Faces start at a random corner in random order,
        // and the edge list is shuffled with random directions.
        fn cage(next: &mut impl FnMut() -> u32) -> Mesh {
            let (w, h) = (1 + next() as usize % 3, 1 + next() as usize % 3);
            let mut positions = Vec::new();
            for y in 0..=h {
                for x in 0..=w {
                    let z = (next() % 256) as f32 / 512.;
                    positions.push([x as f32, y as f32, z]);
                }
            }
            let id = |x: usize, y: usize| (y * (w + 1) + x) as i32;
            let mut faces: Vec<Vec<i32>> = Vec::new();
            let mut merged = vec![false; w * h];
            for y in 0..h {
                for x in 0..w {
                    if merged[y * w + x] {
                        continue;
                    }
                    let [a, b, c, d] = [id(x, y), id(x + 1, y), id(x + 1, y + 1), id(x, y + 1)];
                    match next() % 10 {
                        0..=4 => faces.push(vec![a, b, c, d]),
                        5 => faces.extend([vec![a, b, c], vec![a, c, d]]),
                        6 => faces.extend([vec![a, b, d], vec![b, c, d]]),
                        7 => {}
                        8 if x + 1 < w => {
                            merged[y * w + x + 1] = true;
                            faces.push(vec![a, b, id(x + 2, y), id(x + 2, y + 1), c, d]);
                        }
                        _ => {
                            positions.push([x as f32 + 0.5, y as f32 + 1.25, 0.5]);
                            faces.push(vec![a, b, c, positions.len() as i32 - 1, d]);
                        }
                    }
                }
            }
            if next().is_multiple_of(2) || faces.is_empty() {
                let n = 3 + next() as usize % 6;
                let base = positions.len() as i32;
                for k in 0..n {
                    let t = std::f32::consts::TAU * k as f32 / n as f32;
                    positions.push([8. + t.cos(), t.sin(), 0.]);
                }
                if next().is_multiple_of(2) {
                    faces.push((0..n as i32).map(|k| base + k).collect());
                } else {
                    positions.push([8., 0., 1.]);
                    let apex = base + n as i32;
                    for k in 0..n as i32 {
                        faces.push(vec![base + k, base + (k + 1) % n as i32, apex]);
                    }
                }
            }
            for i in (1..faces.len()).rev() {
                faces.swap(i, next() as usize % (i + 1));
            }
            let mut mesh = Mesh {
                positions,
                face_offsets: vec![0],
                ..Mesh::default()
            };
            let mut ids = HashMap::new();
            for face in &mut faces {
                let shift = next() as usize % face.len();
                face.rotate_left(shift);
                for (k, &a) in face.iter().enumerate() {
                    let b = face[(k + 1) % face.len()];
                    let count = ids.len();
                    ids.entry((a.min(b), a.max(b))).or_insert(count);
                }
            }
            let mut order: Vec<usize> = (0..ids.len()).collect();
            for i in (1..order.len()).rev() {
                order.swap(i, next() as usize % (i + 1));
            }
            mesh.edges = vec![[0, 0]; ids.len()];
            for (&(a, b), &k) in &ids {
                mesh.edges[order[k]] = if (a + b + k as i32) % 2 == 0 {
                    [a, b]
                } else {
                    [b, a]
                };
            }
            for face in &faces {
                for (k, &a) in face.iter().enumerate() {
                    let b = face[(k + 1) % face.len()];
                    mesh.corner_verts.push(a);
                    mesh.corner_edges
                        .push(order[ids[&(a.min(b), a.max(b))]] as i32);
                }
                mesh.face_offsets.push(mesh.corner_verts.len() as i32);
            }
            mesh
        }

        // One corner of the subdivided mesh: its vertex, the coarse face,
        // the ptex face inside it and the grid point there.
        struct Corner {
            vert: i32,
            face: usize,
            ptex: usize,
            at: [usize; 2],
        }

        // BKE_subdiv_to_mesh as a grid walk, independent of the index
        // arithmetic of subdiv_foreach.cc. Vertices: the cage, then every
        // edge's interior from its first to its second vertex, then per
        // face the interior grid rows (a quad) or the centre followed by
        // each corner's rows (other polygons, whose corner grids span a
        // half edge and own their far column but not their far row). Faces:
        // every cell of a ptex grid is one quad that starts at the cell's
        // origin and runs towards +u first. A quad's cells are listed
        // interior rows first, then the border ring from corner 0; other
        // polygons list every corner's interior, the rows that touch the
        // next corner's far row, the centre cells, and finally each
        // corner's first row and first column.
        fn model(mesh: &Mesh, levels: u32) -> Vec<Corner> {
            let res = (1usize << levels) + 1;
            let (nv, half) = (res - 2, res / 2);
            let edge_point = |a: i32, b: i32, k: usize| {
                let e = mesh
                    .edges
                    .iter()
                    .position(|&[p, q]| (p, q) == (a, b) || (p, q) == (b, a))
                    .unwrap();
                let slot = if mesh.edges[e][0] == a { k - 1 } else { nv - k };
                (mesh.positions.len() + e * nv + slot) as i32
            };
            let mut start = mesh.positions.len() + mesh.edges.len() * nv;
            let mut out = Vec::new();
            for face in 0..mesh.face_count() {
                let f = mesh.face_verts(face).unwrap();
                let n = f.len();
                if n == 4 {
                    let m = res - 1;
                    let vert = |x: usize, y: usize| match (x, y) {
                        (0, 0) => f[0],
                        (x, 0) if x == m => f[1],
                        (x, y) if x == m && y == m => f[2],
                        (0, y) if y == m => f[3],
                        (x, 0) => edge_point(f[0], f[1], x),
                        (x, y) if x == m => edge_point(f[1], f[2], y),
                        (x, y) if y == m => edge_point(f[3], f[2], x),
                        (0, y) => edge_point(f[0], f[3], y),
                        (x, y) => (start + (y - 1) * nv + x - 1) as i32,
                    };
                    let mut cells = Vec::new();
                    for y in 1..m - 1 {
                        cells.extend((1..m - 1).map(|x| [x, y]));
                    }
                    cells.extend((0..m - 1).map(|i| [i, 0]));
                    cells.extend((0..m - 1).map(|i| [m - 1, i]));
                    cells.extend((0..m - 1).map(|i| [m - 1 - i, m - 1]));
                    cells.extend((0..m - 1).map(|i| [0, m - 1 - i]));
                    for [x, y] in cells {
                        for at in [[x, y], [x + 1, y], [x + 1, y + 1], [x, y + 1]] {
                            out.push(Corner {
                                vert: vert(at[0], at[1]),
                                face,
                                ptex: 0,
                                at,
                            });
                        }
                    }
                    start += nv * nv;
                    continue;
                }
                let inner = half - 1;
                let vert = |mut c: usize, mut x: usize, mut y: usize| {
                    if y == half && x != half {
                        (c, x, y) = ((c + n - 1) % n, half, x);
                    }
                    match (x, y) {
                        (0, 0) => f[c],
                        (x, y) if x == half && y == half => start as i32,
                        (x, 0) => edge_point(f[c], f[(c + 1) % n], x),
                        (0, y) => edge_point(f[c], f[(c + n - 1) % n], y),
                        (x, y) => (start + 1 + c * half * inner + (y - 1) * half + x - 1) as i32,
                    }
                };
                let mut cells = Vec::new();
                for c in 0..n {
                    for y in 1..inner {
                        cells.extend((1..=inner).map(|x| (c, x, y)));
                    }
                }
                for c in 0..n {
                    cells.extend((1..inner).map(|row| ((c + 1) % n, row, half - 1)));
                }
                if half >= 2 {
                    cells.extend((0..n).map(|c| (c, half - 1, half - 1)));
                }
                for c in 0..n {
                    cells.extend((0..=inner).map(|i| (c, i, 0)));
                    cells.extend((0..inner).map(|i| (c, 0, i + 1)));
                }
                for (c, x, y) in cells {
                    for at in [[x, y], [x + 1, y], [x + 1, y + 1], [x, y + 1]] {
                        out.push(Corner {
                            vert: vert(c, at[0], at[1]),
                            face,
                            ptex: c,
                            at,
                        });
                    }
                }
                start += 1 + n * half * inner;
            }
            out
        }

        fn subdivide(mesh: &Mesh, levels: u32) -> Result<Mesh> {
            let op = ba_geonodes_gpu::Subsurf {
                levels,
                simple: false,
            };
            evaluate(
                mesh,
                &[Step::Subdivision(Modifier::Subsurf(op), 3)],
                &mut (1 << 22),
            )
        }

        #[test]
        fn p_pc_52_subsurf_loops_follow_subdiv_foreach() -> Result<()> {
            for i in 0..TRIALS {
                let mut next = rng(i);
                let mesh = cage(&mut next);
                let levels = 1 + (i % 3) as u32;
                let out = subdivide(&mesh, levels)?;
                let want = model(&mesh, levels);
                assert_eq!(out.corner_verts.len(), want.len(), "trial {i}");
                assert!(
                    out.face_offsets
                        .iter()
                        .copied()
                        .eq((0..=want.len() as i32).step_by(4)),
                    "trial {i}"
                );
                for (k, corner) in want.iter().enumerate() {
                    assert_eq!(out.corner_verts[k], corner.vert, "trial {i} corner {k}");
                }
            }
            Ok(())
        }

        // Face-varying values subdivide linearly inside each ptex face,
        // so corners that hold small multiples of the face size keep
        // exact dyadic values at every grid point.
        #[test]
        fn p_pc_52_subsurf_corner_values_follow_loops() -> Result<()> {
            for i in 0..TRIALS {
                let mut next = rng(i + TRIALS);
                let mut mesh = cage(&mut next);
                let levels = 1 + (i % 3) as u32;
                let faces = mesh.face_count();
                mesh.material_indices = (0..faces).map(|_| (next() % 4) as i32).collect();
                mesh.sharp_face = (0..faces).map(|_| next().is_multiple_of(2)).collect();
                let mut uvs = Vec::new();
                for face in 0..faces {
                    let n = mesh.face_verts(face).unwrap().len() as u32;
                    for _ in 0..n {
                        uvs.push([(n * (next() % 16)) as f32, (n * (next() % 16)) as f32]);
                    }
                }
                mesh.uvs = uvs.into();
                let out = subdivide(&mesh, levels)?;
                let want = model(&mesh, levels);
                assert_eq!(out.uvs.len(), want.len(), "trial {i}");
                assert_eq!(out.material_indices.len(), want.len() / 4, "trial {i}");
                assert_eq!(out.sharp_face.len(), want.len() / 4, "trial {i}");
                let span = (1usize << levels) as f64;
                for (k, corner) in want.iter().enumerate() {
                    let start = mesh.face_offsets[corner.face] as usize;
                    let n = mesh.face_verts(corner.face).unwrap().len();
                    let uv = |c: usize| mesh.uvs[start + c % n].map(f64::from);
                    let mix =
                        |a: [f64; 2], b: [f64; 2], t: f64| [0, 1].map(|j| a[j] + (b[j] - a[j]) * t);
                    let (frame, scale) = if n == 4 {
                        ([uv(0), uv(1), uv(2), uv(3)], span)
                    } else {
                        let c = corner.ptex;
                        let mut centre = [0.; 2];
                        for j in 0..n {
                            centre = [centre[0] + uv(j)[0], centre[1] + uv(j)[1]];
                        }
                        (
                            [
                                uv(c),
                                mix(uv(c), uv(c + 1), 0.5),
                                centre.map(|v| v / n as f64),
                                mix(uv(c), uv(c + n - 1), 0.5),
                            ],
                            span / 2.,
                        )
                    };
                    let (u, v) = (corner.at[0] as f64 / scale, corner.at[1] as f64 / scale);
                    let expected = mix(mix(frame[0], frame[1], u), mix(frame[3], frame[2], u), v);
                    assert_eq!(out.uvs[k].map(f64::from), expected, "trial {i} corner {k}");
                    assert_eq!(
                        out.material_indices[k / 4],
                        mesh.material_indices[corner.face]
                    );
                    assert_eq!(out.sharp_face[k / 4], mesh.sharp_face[corner.face]);
                }
            }
            Ok(())
        }

        // The loop order is only claimed for a mesh whose vertices follow
        // Blender's layout and whose corner values it can carry.
        #[test]
        fn p_pc_52_subsurf_loop_order_is_stable_and_fail_closed() -> Result<()> {
            for i in 0..TRIALS {
                let mut next = rng(i + 2 * TRIALS);
                let mesh = cage(&mut next);
                let levels = 1 + (i % 3) as u32;
                let out = subdivide(&mesh, levels)?;
                let mut again = out.clone();
                subdivision::restore_loop_order(&mesh, levels, &mut again);
                assert_eq!(again.corner_verts, out.corner_verts, "trial {i}");
                // A rotated face stream is put back.
                let mut turned = out.clone();
                let quads = turned.corner_verts.len() / 4;
                let pick = next() as usize % quads;
                turned.corner_verts[4 * pick..4 * pick + 4].rotate_left(1 + next() as usize % 3);
                turned
                    .corner_verts
                    .rotate_left(4 * (next() as usize % quads));
                subdivision::restore_loop_order(&mesh, levels, &mut turned);
                assert_eq!(turned.corner_verts, out.corner_verts, "trial {i}");
                // Another vertex layout, a flipped quad or corner data
                // without a carrier leaves the mesh as it was.
                let mut foreign = out.clone();
                match i % 3 {
                    0 => foreign.positions.push([0.; 3]),
                    1 => foreign.corner_verts.swap(4 * pick + 1, 4 * pick + 3),
                    _ => {
                        foreign.custom_normals = Some(ba_blend::mesh::CustomNormals::Float(
                            ba_blend::mesh::MeshDomain::Corner,
                            vec![[0., 0., 1.]; foreign.corner_verts.len()],
                        ))
                    }
                }
                let before = foreign.corner_verts.clone();
                subdivision::restore_loop_order(&mesh, levels, &mut foreign);
                assert_eq!(foreign.corner_verts, before, "trial {i}");
            }
            Ok(())
        }

        // What Blender 5.3 holds after loading a Noise Texture node, written
        // from the file-reading side: `MAIN_VERSION_FILE_ATLEAST`, then
        // versioning_400.cc (below 400.16 a missing storage is created as 3D
        // fBM and every node is normalized) and versioning_401.cc (below
        // 401.4 a node without storage becomes undefined; the others turn
        // fBM, a constant Roughness is clamped to [0, 1] and a link into it,
        // muted or not, is replaced by fresh links through a Clamp node).
        struct StoredNoise {
            version: (u16, i64),
            storage: bool,
            ty: u8,
            normalize: u8,
            dimensions: u8,
        }

        fn at_least(file: (u16, i64), ver: u16, sub: i64) -> bool {
            file.0 > ver || (file.0 == ver && file.1 >= sub)
        }

        // Overwrite one little-endian SDNA field of a parsed file's bytes.
        fn patch(
            file: &Blend<'_>,
            bytes: &mut [u8],
            field: Option<ba_blend::Value<'_>>,
            value: u64,
        ) {
            let field = field.expect("fixture field").bytes();
            let at = field.as_ptr() as usize - file.as_bytes().as_ptr() as usize;
            bytes[at..at + field.len()].copy_from_slice(&value.to_le_bytes()[..field.len()]);
        }

        fn noise_file(base: &[u8], stored: &StoredNoise) -> Result<Vec<u8>> {
            let file = Blend::parse(base)?;
            let mut bytes = file.as_bytes().to_vec();
            ensure!(bytes.starts_with(b"BLENDER17-01v"), "writer header");
            bytes[13..17].copy_from_slice(format!("{:04}", stored.version.0).as_bytes());
            let global = file.ids("GLOB").next().context("file global")?;
            patch(
                &file,
                &mut bytes,
                global.field("subversion"),
                stored.version.1 as u64,
            );
            let tree = file.materials().find_map(|m| m.node_tree().cloned());
            let tree = tree.context("writer material")?;
            let noise = tree.nodes.iter().find(|n| n.idname == "ShaderNodeTexNoise");
            let node = file.get(noise.context("noise node")?.old).context("node")?;
            if stored.storage {
                let storage = node.follow("storage").context("noise storage")?;
                for (name, value) in [
                    ("type", stored.ty),
                    ("normalize", stored.normalize),
                    ("dimensions", stored.dimensions),
                ] {
                    patch(&file, &mut bytes, storage.field(name), value.into());
                }
            } else {
                patch(&file, &mut bytes, node.field("storage"), 0);
            }
            Ok(bytes)
        }

        // Value of a lowered scalar input: a constant, or Math nodes that add.
        fn lowered(graph: &ba_scene_graph::shader::MaterialGraph, node: u32, inlet: &str) -> f32 {
            use ba_scene_graph::shader::Value;
            let Some(link) = graph
                .links
                .iter()
                .find(|l| l.dst == node && l.inlet == inlet)
            else {
                let Some(Value::F32(value)) = graph.nodes[&node].params.get(inlet) else {
                    panic!("no constant {inlet}")
                };
                return *value;
            };
            let source = &graph.nodes[&link.src];
            assert_eq!(source.ty, "math");
            assert!(matches!(&source.params["math_type"], Value::Enum(op) if op == "add"));
            let sum = lowered(graph, link.src, "value1") + lowered(graph, link.src, "value2");
            if matches!(source.params["use_clamp"], Value::Bool(true)) {
                sum.clamp(0., 1.)
            } else {
                sum
            }
        }

        #[test]
        fn p_pc_52_legacy_noise_follows_file_versioning() -> Result<()> {
            use ba_blend::material::{Link, Node, Socket, SocketValue};
            use ba_scene_graph::shader::Value;
            // Noise -> Color Ramp -> Bump -> Principled, as the 5.3 writer saves it.
            let base = ba_blend::writer::Scene {
                materials: vec![ba_blend::writer::Shader::default()],
                ..Default::default()
            }
            .encode(ba_blend::Compression::Raw)?;
            let dir = std::path::Path::new(".");
            let mut seen = [0usize; 9];
            for i in 0..2 * TRIALS {
                let mut next = rng(i + 3 * TRIALS);
                let version = match next() % 6 {
                    0 => (400, 15 + (next() % 2) as i64),
                    1 => (401, 3 + (next() % 2) as i64),
                    2 => (400 + (next() % 2) as u16, (next() % 40) as i64),
                    _ => (276 + (next() % 228) as u16, (next() % 60) as i64),
                };
                let stored = StoredNoise {
                    version,
                    storage: !next().is_multiple_of(8),
                    ty: (next() % 5) as u8,
                    normalize: (next() % 2) as u8,
                    dimensions: 1 + (next() % 4) as u8,
                };
                let bytes = noise_file(&base, &stored)?;
                let file = Blend::parse(&bytes)?;
                let tree = file.materials().find_map(|m| m.node_tree().cloned());
                let mut tree = tree.context("material tree")?;
                let noise = tree
                    .nodes
                    .iter()
                    .position(|n| n.idname == "ShaderNodeTexNoise")
                    .context("noise node")?;
                let slot = tree.nodes[noise]
                    .inputs
                    .iter()
                    .position(|s| s.identifier == "Roughness")
                    .context("roughness socket")?;
                let mut eighth = || (next() % 41) as f32 / 8. - 2.;
                let (constant, a, b) = (eighth(), eighth(), eighth());
                let scenario = next() % 4;
                tree.nodes[noise].inputs[slot].default = SocketValue::Float(constant);
                tree.nodes[noise].inputs[slot].linked = scenario != 0;
                let target = tree.nodes[noise].clone();
                let fresh = 0x4000_0000_0001u64;
                let float = |k: u64, name: &str, input: bool, value: f32| Socket {
                    old: fresh + 2 * k,
                    identifier: name.into(),
                    name: name.into(),
                    in_out: if input { 1 } else { 2 },
                    is_input: input,
                    is_output: !input,
                    linked: !input,
                    default: SocketValue::Float(value),
                    ..target.inputs[slot].clone()
                };
                // Unlinked, a Value node, a Value node behind a muted link,
                // or a Math node Cycles has to evaluate.
                let source = (scenario != 0).then(|| Node {
                    old: fresh,
                    name: "Source".into(),
                    idname: if scenario == 3 {
                        "ShaderNodeMath"
                    } else {
                        "ShaderNodeValue"
                    }
                    .into(),
                    custom1: 0,
                    custom2: 0,
                    id: 0,
                    noise: None,
                    inputs: if scenario == 3 {
                        vec![
                            float(1, "Value", true, a),
                            float(2, "Value_001", true, b),
                            float(3, "Value_002", true, 0.),
                        ]
                    } else {
                        Vec::new()
                    },
                    outputs: vec![float(4, "Value", false, a)],
                    ..target.clone()
                });
                let muted = scenario == 2;
                if let Some(source) = source {
                    tree.links.push(Link {
                        old: fresh + 10,
                        from_node: source.old,
                        to_node: target.old,
                        from_socket: source.outputs[0].old,
                        to_socket: target.inputs[slot].old,
                        from_node_name: source.name.clone(),
                        to_node_name: target.name.clone(),
                        from_socket_name: "Value".into(),
                        to_socket_name: "Roughness".into(),
                        from_socket_identifier: "Value".into(),
                        to_socket_identifier: "Roughness".into(),
                        flag: if muted { 1 << 4 } else { 0 },
                        multi_input_index: 0,
                        muted,
                    });
                    tree.nodes.push(source);
                }
                let mut scene = ba_scene_graph::Scene::default();
                let graph = crate::blend_bridge::surface::graph(
                    &file,
                    &tree,
                    &mut scene,
                    dir,
                    "ShaderNodeOutputMaterial",
                )?
                .context("writer material lowers")?;
                let found = graph.nodes.iter().find(|(_, n)| n.ty == "noise_texture");
                if !stored.storage && at_least(version, 400, 16) {
                    // Undefined below 401.4, not a loadable node above.
                    assert!(found.is_none(), "trial {i} {version:?}");
                    seen[8] += 1;
                    continue;
                }
                let (&id, node) = found.with_context(|| format!("trial {i} {version:?}"))?;
                let (mut ty, mut normalize, dimensions) = if stored.storage {
                    (stored.ty, stored.normalize != 0, stored.dimensions)
                } else {
                    (1, true, 3)
                };
                let legacy = !at_least(version, 401, 4);
                if !at_least(version, 400, 16) {
                    normalize = true;
                }
                if legacy {
                    ty = 1;
                }
                let names = [
                    "multifractal",
                    "fBM",
                    "hybrid_multifractal",
                    "ridged_multifractal",
                    "hetero_terrain",
                ];
                let context = format!("trial {i} {version:?} scenario {scenario}");
                assert!(
                    matches!(&node.params["type"], Value::Enum(t) if t == names[usize::from(ty)]),
                    "{context}"
                );
                assert!(
                    matches!(node.params["use_normalize"], Value::Bool(n) if n == normalize),
                    "{context}"
                );
                assert!(
                    matches!(&node.params["dimensions"], Value::Enum(d) if *d == format!("{dimensions}D")),
                    "{context}"
                );
                let linked = if scenario == 3 { a + b } else { a };
                let expected = match (scenario, legacy) {
                    (0, true) => constant.clamp(0., 1.),
                    (0, false) | (2, false) => constant,
                    (_, true) => linked.clamp(0., 1.),
                    (_, false) => linked,
                };
                assert_eq!(lowered(&graph, id, "roughness"), expected, "{context}");
                // The Clamp node reaches Cycles as a clamping Math node.
                let clamp = graph
                    .links
                    .iter()
                    .find(|l| l.dst == id && l.inlet == "roughness")
                    .map(|l| &graph.nodes[&l.src]);
                assert_eq!(
                    clamp.is_some_and(|n| matches!(n.params["use_clamp"], Value::Bool(true))
                        && matches!(n.params.get("value2"), Some(Value::F32(v)) if *v == 0.)),
                    legacy && scenario != 0,
                    "{context}"
                );
                seen[scenario as usize + 4 * usize::from(legacy)] += 1;
            }
            assert!(seen.iter().all(|&n| n >= TRIALS / 32), "{seen:?}");
            Ok(())
        }
    }

    mod p_pc_51_materials_render_stacks {
        use super::super::super::*;
        use crate::blend_bridge::groups::legacy_nodes::{LegacyMapping, upgrade_tree};
        use ba_blend::material::{Link, Node, NodeTree, Socket, SocketValue};

        const TRIALS: usize = 1024;
        const VERSIONS: [(u16, i64); 16] = [
            (276, 0),
            (279, 3),
            (279, 4),
            (280, 0),
            (280, 4),
            (280, 5),
            (281, 7),
            (281, 8),
            (282, 3),
            (282, 4),
            (300, 0),
            (400, 5),
            (400, 6),
            (404, 26),
            (404, 27),
            (503, 0),
        ];

        fn rng(seed: usize) -> impl FnMut() -> u32 {
            let mut s = (seed as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            move || {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 32) as u32
            }
        }

        fn real(next: &mut impl FnMut() -> u32) -> f32 {
            (next() % 8192) as f32 / 1024. - 2.
        }

        fn triple(next: &mut impl FnMut() -> u32) -> [f32; 3] {
            std::array::from_fn(|_| real(next))
        }

        fn socket(old: u64, identifier: &str, input: bool, default: SocketValue) -> Socket {
            Socket {
                old,
                identifier: identifier.into(),
                name: identifier.into(),
                idname: String::new(),
                type_code: 0,
                flag: 0,
                in_out: 0,
                is_input: input,
                is_output: !input,
                linked: false,
                default,
            }
        }

        fn node(old: u64, idname: &str, mode: i16, inputs: Vec<Socket>, out: Socket) -> Node {
            Node {
                old,
                name: format!("node{old}"),
                idname: idname.into(),
                label: String::new(),
                node_type: 0,
                identifier: 0,
                flag: 0,
                location: [0.; 2],
                width: 0.,
                height: 0.,
                custom1: mode,
                custom2: 0,
                custom3: 0.,
                custom4: 0.,
                id: 0,
                inputs,
                outputs: vec![out],
                principled: None,
                noise: None,
                wave: None,
                image: None,
                color_ramp: None,
                bump: None,
                mix: None,
                mapping: None,
                tex_coord: None,
            }
        }

        fn link(old: u64, from: (u64, u64), to: (u64, u64)) -> Link {
            Link {
                old,
                from_node: from.0,
                to_node: to.0,
                from_socket: from.1,
                to_socket: to.1,
                from_node_name: String::new(),
                to_node_name: String::new(),
                from_socket_name: String::new(),
                to_socket_name: String::new(),
                from_socket_identifier: String::new(),
                to_socket_identifier: String::new(),
                flag: 0,
                multi_input_index: 0,
                muted: false,
            }
        }

        fn tree(nodes: Vec<Node>, links: Vec<Link>) -> NodeTree {
            NodeTree {
                old: 8,
                name: String::new(),
                idname: "ShaderNodeTree".into(),
                description: String::new(),
                tree_type: 0,
                owner_id: 0,
                nodes,
                links,
            }
        }

        // Reference evaluation of the graph feeding one input socket.
        fn scalar(tree: &NodeTree, owner: u64, input: &Socket) -> f32 {
            let Some(link) = tree
                .links
                .iter()
                .find(|l| !l.muted && l.to_node == owner && l.to_socket == input.old)
            else {
                return input.float();
            };
            let source = tree.nodes.iter().find(|n| n.old == link.from_node).unwrap();
            if source.idname != "ShaderNodeMath" {
                return source.outputs[0].float();
            }
            let a = scalar(tree, source.old, &source.inputs[0]);
            let b = scalar(tree, source.old, &source.inputs[1]);
            match source.custom1 {
                2 => a * b,
                10 => a.powf(b),
                other => panic!("unexpected math operation {other}"),
            }
        }

        fn vector(tree: &NodeTree, owner: u64, input: &Socket) -> [f32; 3] {
            let Some(link) = tree
                .links
                .iter()
                .find(|l| !l.muted && l.to_node == owner && l.to_socket == input.old)
            else {
                return input.vector();
            };
            let source = tree.nodes.iter().find(|n| n.old == link.from_node).unwrap();
            if source.idname != "ShaderNodeVectorMath" {
                return source.outputs[0].vector();
            }
            let a = vector(tree, source.old, &source.inputs[0]);
            let b = vector(tree, source.old, &source.inputs[1]);
            std::array::from_fn(|i| match source.custom1 {
                18 => a[i].min(b[i]),
                19 => a[i].max(b[i]),
                other => panic!("unexpected vector operation {other}"),
            })
        }

        fn find<'a>(tree: &'a NodeTree, old: u64, identifier: &str) -> Option<&'a Socket> {
            let node = tree.nodes.iter().find(|n| n.old == old).unwrap();
            node.inputs.iter().find(|s| s.identifier == identifier)
        }

        #[test]
        fn p_pc_51_untyped_socket_values_follow_the_socket_type() -> Result<()> {
            use crate::blend_bridge::groups::legacy_nodes::upgrade;
            const TREE: u64 = 0x7600_0000;
            const MIX: u64 = TREE + 0x1000;
            const SHADER: u64 = TREE + 0x2000;
            const VALUE: u64 = TREE + 0x3000;
            // Owner, eNodeSocketDatatype and the size of its 2.79 value record.
            const SOCKETS: [(u64, i64, usize); 10] = [
                (MIX, 0, 16),
                (MIX, 2, 16),
                (MIX, 2, 16),
                (SHADER, 0, 16),
                (SHADER, 1, 24),
                (SHADER, 2, 16),
                (SHADER, 3, 16),
                (SHADER, 4, 4),
                (SHADER, 6, 16),
                (VALUE, 0, 16),
            ];
            let socket = |i: usize| TREE + 0x4000 + 0x100 * i as u64;
            let record =
                |i: usize, sized: bool| TREE + 0x8000 + 0x100 * i as u64 + u64::from(sized);
            let wire = |i: usize| TREE + 0xc000 + 0x100 * i as u64;
            let mut fixture = Legacy::new()?;
            fixture.block(b"NT\0\0", TREE, "bNodeTree")?;
            for node in [MIX, SHADER, VALUE] {
                fixture.block(b"DATA", node, "bNode")?;
            }
            for (i, &(_, _, size)) in SOCKETS.iter().enumerate() {
                fixture.block(b"DATA", socket(i), "bNodeSocket")?;
                fixture.block(b"DATA", wire(i), "bNodeLink")?;
                // write_node_socket (2.79): raw bytes, no DNA struct.
                fixture.raw(record(i, true), size)?;
                fixture.raw(record(i, false), size + 4)?;
            }
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let version = pick(
                    &mut next,
                    &[
                        (276, 0),
                        (279, 4),
                        (282, 7),
                        (293, 0),
                        (299, 9),
                        (300, 0),
                        (503, 0),
                    ],
                );
                let mut file = fixture.open(version)?;
                num(&mut file, TREE, "nodes.first", MIX as i64)?;
                num(&mut file, MIX, "next", SHADER as i64)?;
                num(&mut file, SHADER, "next", VALUE as i64)?;
                set(&mut file, MIX, "idname", b"ShaderNodeMixRGB")?;
                set(&mut file, SHADER, "idname", b"ShaderNodeBsdfDiffuse")?;
                set(&mut file, VALUE, "idname", b"ShaderNodeValue")?;
                let mut want = Vec::new();
                let mut wires: Vec<u64> = Vec::new();
                for (i, &(owner, kind, size)) in SOCKETS.iter().enumerate() {
                    let input = owner != VALUE;
                    let first = i == 0 || SOCKETS[i - 1].0 != owner;
                    let list = if input {
                        "inputs.first"
                    } else {
                        "outputs.first"
                    };
                    if first {
                        num(&mut file, owner, list, socket(i) as i64)?;
                    } else {
                        num(&mut file, socket(i - 1), "next", socket(i) as i64)?;
                    }
                    num(&mut file, socket(i), "type", kind)?;
                    num(&mut file, socket(i), "in_out", if input { 1 } else { 2 })?;
                    // SOCK_IN_USE can be stale; only a live link counts.
                    num(&mut file, socket(i), "flag", pick(&mut next, &[0, 0, 4]))?;
                    let stored = pick(&mut next, &[0, 1, 1, 1, 2]);
                    let block = match stored {
                        0 => 0,
                        1 => record(i, true),
                        _ => record(i, false),
                    };
                    num(&mut file, socket(i), "default_value", block as i64)?;
                    let values: [f32; 4] = std::array::from_fn(|_| real(&mut next));
                    let whole = next() as i32;
                    let pad = next().to_le_bytes();
                    let word = |v: f32| v.to_le_bytes();
                    let mut bytes = Vec::new();
                    let decoded = match kind {
                        0 => {
                            bytes.extend([pad, word(values[0]), pad, pad].concat());
                            SocketValue::Float(values[0])
                        }
                        1 => {
                            bytes.extend(pad);
                            bytes.extend(values[..3].iter().flat_map(|v| word(*v)));
                            bytes.extend([pad, pad].concat());
                            SocketValue::Vector([values[0], values[1], values[2], 0.])
                        }
                        2 => {
                            bytes.extend(values.iter().flat_map(|v| word(*v)));
                            SocketValue::Color(values)
                        }
                        4 => {
                            bytes.extend([u8::from(whole & 1 != 0), 0, 0, 0]);
                            SocketValue::Bool(whole & 1 != 0)
                        }
                        6 => {
                            bytes.extend([pad, whole.to_le_bytes(), pad, pad].concat());
                            SocketValue::Int(whole)
                        }
                        // A shader socket has no value.
                        _ => {
                            bytes.extend([pad; 4].concat());
                            SocketValue::None
                        }
                    };
                    assert_eq!(bytes.len(), size);
                    if block != 0 {
                        file.data_mut(block)?[..size].copy_from_slice(&bytes);
                    }
                    let link = if input { next() % 4 } else { 0 };
                    if link != 0 {
                        num(&mut file, wire(i), "fromnode", VALUE as i64)?;
                        num(&mut file, wire(i), "fromsock", socket(9) as i64)?;
                        num(&mut file, wire(i), "tonode", owner as i64)?;
                        num(&mut file, wire(i), "tosock", socket(i) as i64)?;
                        // NODE_LINK_MUTED: Blender reads the socket value.
                        num(&mut file, wire(i), "flag", if link == 3 { 16 } else { 0 })?;
                        match wires.last() {
                            None => num(&mut file, TREE, "links.first", wire(i) as i64)?,
                            Some(&last) => num(&mut file, last, "next", wire(i) as i64)?,
                        }
                        wires.push(wire(i));
                    }
                    let live = matches!(link, 1 | 2);
                    // node.cc reads raw records below file version 300 only.
                    want.push(if version < (300, 0) && stored == 1 && !live {
                        decoded
                    } else {
                        SocketValue::None
                    });
                }
                let tree = NodeTree::from_value(file.get(TREE).context("tree")?);
                assert_eq!(tree.nodes.len(), 3, "seed {seed}");
                assert_eq!(tree.links.len(), wires.len(), "seed {seed}");
                let before: Vec<&Socket> = tree
                    .nodes
                    .iter()
                    .flat_map(|n| n.inputs.iter().chain(&n.outputs))
                    .collect();
                assert_eq!(before.len(), SOCKETS.len(), "seed {seed}");
                assert!(before.iter().all(|s| s.default == SocketValue::None));
                let upgraded = upgrade(&file, &tree);
                let restored = want.iter().any(|v| *v != SocketValue::None);
                assert_eq!(upgraded.is_some(), restored, "seed {seed} {version:?}");
                let after = upgraded.as_ref().unwrap_or(&tree);
                let got: Vec<&Socket> = after
                    .nodes
                    .iter()
                    .flat_map(|n| n.inputs.iter().chain(&n.outputs))
                    .collect();
                for (i, (socket, want)) in got.iter().zip(&want).enumerate() {
                    assert_eq!(socket.default, *want, "seed {seed} {version:?} socket {i}");
                }
                // The typed Mix record follows its restored sockets.
                let mix = after.nodes[0].mix.as_deref().context("mix")?;
                if want[..3].iter().any(|v| *v != SocketValue::None) {
                    assert_eq!(mix.factor, got[0].float(), "seed {seed}");
                    if let SocketValue::Float(factor) = want[0] {
                        assert_eq!(mix.factor, factor, "seed {seed}");
                    }
                    for (color, stored) in [(mix.a_color, &want[1]), (mix.b_color, &want[2])] {
                        if let SocketValue::Color(value) = stored {
                            assert_eq!(color, *value, "seed {seed}");
                        }
                    }
                }
            }
            Ok(())
        }
        #[test]
        fn p_pc_51_legacy_closure_inputs_match_the_versioned_graph() {
            const KINDS: [&str; 8] = [
                "ShaderNodeBsdfGlossy",
                "ShaderNodeBsdfAnisotropic",
                "ShaderNodeBsdfGlass",
                "ShaderNodeBsdfRefraction",
                "ShaderNodeBsdfDiffuse",
                "ShaderNodeTexNoise",
                "ShaderNodeTexWave",
                "ShaderNodeBump",
            ];
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let version = VERSIONS[next() as usize % VERSIONS.len()];
                let mut nodes = Vec::new();
                let mut links = Vec::new();
                let mut cases = Vec::new();
                for i in 0..1 + next() as u64 % 6 {
                    let base = 1000 * (i + 1);
                    let kind = KINDS[next() as usize % KINDS.len()];
                    let identifier = match kind {
                        "ShaderNodeTexNoise" | "ShaderNodeTexWave" => "Distortion",
                        "ShaderNodeBump" => "Filter Width",
                        _ => "Roughness",
                    };
                    let value = if next().is_multiple_of(4) {
                        0.
                    } else {
                        real(&mut next)
                    };
                    let mode = (next() % 3) as i16;
                    // The Filter Width socket is newer than any link to it.
                    let bump = kind == "ShaderNodeBump";
                    let present = !bump || next().is_multiple_of(2);
                    let driver = (next().is_multiple_of(2) && !bump).then(|| real(&mut next).abs());
                    let mut muted = false;
                    let mut inputs = vec![socket(base + 8, "Color", true, SocketValue::None)];
                    if present {
                        inputs.push(socket(
                            base + 16,
                            identifier,
                            true,
                            SocketValue::Float(value),
                        ));
                    }
                    nodes.push(node(
                        base,
                        kind,
                        mode,
                        inputs,
                        socket(base + 24, "Out", false, SocketValue::None),
                    ));
                    if let Some(driver) = driver {
                        nodes.push(node(
                            base + 32,
                            "ShaderNodeValue",
                            0,
                            Vec::new(),
                            socket(base + 40, "Value", false, SocketValue::Float(driver)),
                        ));
                        let mut wire = link(base + 48, (base + 32, base + 40), (base, base + 16));
                        // NODE_LINK_MUTED: the lowering ignores such a link.
                        wire.muted = next().is_multiple_of(3);
                        wire.flag = if wire.muted { 16 } else { 0 };
                        muted = wire.muted;
                        links.push(wire);
                    }
                    cases.push((base, kind, identifier, value, mode, present, driver, muted));
                }
                // A block address at the top of the range leaves no fresh ids.
                let full = next().is_multiple_of(8);
                if full {
                    nodes.push(node(
                        u64::MAX - u64::from(next() % 2),
                        "ShaderNodeValue",
                        0,
                        Vec::new(),
                        socket(9, "Value", false, SocketValue::Float(0.)),
                    ));
                }
                let squared = version < (279, 4) || ((280, 0)..(280, 5)).contains(&version);
                let inserts =
                    cases
                        .iter()
                        .any(|&(_, kind, identifier, _, _, present, driver, _)| {
                            let microfacet =
                                identifier == "Roughness" && kind != "ShaderNodeBsdfDiffuse";
                            driver.is_some()
                                && (microfacet && squared
                                    || identifier == "Distortion" && version < (282, 4))
                                || kind == "ShaderNodeBump" && !present && version < (404, 27)
                        });
                let mut upgraded = tree(nodes, links);
                let outcome = upgrade_tree(version, &mut upgraded, |_| None);
                assert_eq!(
                    outcome.is_none(),
                    full && inserts,
                    "seed {seed} {version:?}"
                );
                if outcome.is_none() {
                    continue;
                }
                for (base, kind, identifier, value, mode, present, driver, muted) in cases {
                    let after = upgraded.nodes.iter().find(|n| n.old == base).unwrap();
                    let got = find(&upgraded, base, identifier).map(|s| scalar(&upgraded, base, s));
                    let microfacet = !matches!(
                        kind,
                        "ShaderNodeBsdfDiffuse"
                            | "ShaderNodeTexNoise"
                            | "ShaderNodeTexWave"
                            | "ShaderNodeBump"
                    );
                    let (want, want_mode) = if microfacet {
                        let rough = match (squared, driver) {
                            (true, Some(d)) => d.powf(std::hint::black_box(0.5)),
                            (true, None) => value.max(0.).sqrt(),
                            (false, d) => d.filter(|_| !muted).unwrap_or(value),
                        };
                        if mode == 1 && version < (400, 6) {
                            (Some(0.), 2)
                        } else {
                            (Some(rough), mode)
                        }
                    } else if identifier == "Distortion" {
                        let halved = version < (282, 4);
                        let want = match driver {
                            Some(d) if halved => d * 0.5,
                            Some(d) if !muted => d,
                            None if halved && value != 0. => value * 0.5,
                            _ => value,
                        };
                        (Some(want), mode)
                    } else if kind == "ShaderNodeBump" {
                        let want = if version < (404, 27) {
                            Some(1.)
                        } else {
                            present.then_some(driver.unwrap_or(value))
                        };
                        (want, mode)
                    } else {
                        (Some(driver.filter(|_| !muted).unwrap_or(value)), mode)
                    };
                    assert_eq!(
                        got.map(f32::to_bits),
                        want.map(f32::to_bits),
                        "seed {seed} {kind} {version:?}"
                    );
                    assert_eq!(after.custom1, want_mode, "seed {seed} {kind}");
                    if microfacet && mode == 1 && version < (400, 6) {
                        assert!(!upgraded.links.iter().any(|l| l.to_socket == base + 16));
                    }
                }
            }
        }

        #[test]
        fn p_pc_51_legacy_mapping_moves_to_sockets_and_clip_nodes() {
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let version = VERSIONS[next() as usize % VERSIONS.len()];
                let marker = triple(&mut next);
                let stored = LegacyMapping {
                    kind: (next() % 4) as i16,
                    location: triple(&mut next),
                    rotation: triple(&mut next),
                    scale: triple(&mut next),
                    min: (next().is_multiple_of(2)).then(|| triple(&mut next)),
                    max: (next().is_multiple_of(2)).then(|| triple(&mut next)),
                };
                let (min, max) = (stored.min, stored.max);
                let (kind, location) = (stored.kind, stored.location);
                let (rotation, scale) = (stored.rotation, stored.scale);
                let wide = |v: [f32; 3]| SocketValue::Vector([v[0], v[1], v[2], 0.]);
                let mut nodes = vec![node(
                    1000,
                    "ShaderNodeMapping",
                    0,
                    vec![socket(1008, "Vector", true, wide([0.; 3]))],
                    socket(1016, "Vector", false, wide(marker)),
                )];
                let mut links = Vec::new();
                let mut silent = Vec::new();
                let users = 1 + next() as u64 % 4;
                for i in 0..users {
                    let base = 2000 + 100 * i;
                    nodes.push(node(
                        base,
                        "ShaderNodeTexImage",
                        0,
                        vec![socket(base + 8, "Vector", true, wide([0.; 3]))],
                        socket(base + 16, "Color", false, SocketValue::None),
                    ));
                    let mut wire = link(base + 24, (1000, 1016), (base, base + 8));
                    wire.muted = next().is_multiple_of(3);
                    wire.flag = if wire.muted { 16 } else { 0 };
                    silent.push(wire.muted);
                    links.push(wire);
                }
                let mut upgraded = tree(nodes, links);
                let stored = std::cell::Cell::new(Some(stored));
                upgrade_tree(version, &mut upgraded, |n| {
                    assert_eq!(n.old, 1000);
                    stored.take()
                });
                let legacy = version < (281, 8);
                // TEXMAP_CLIP_MAX first, then TEXMAP_CLIP_MIN on its result.
                let want: [f32; 3] = std::array::from_fn(|i| {
                    let mut v = marker[i];
                    if legacy {
                        if let Some(max) = max {
                            v = v.min(max[i]);
                        }
                        if let Some(min) = min {
                            v = v.max(min[i]);
                        }
                    }
                    v
                });
                let clipped = legacy && (min.is_some() || max.is_some());
                for (i, &muted) in silent.iter().enumerate() {
                    let base = 2000 + 100 * i as u64;
                    let input = find(&upgraded, base, "Vector").unwrap();
                    // Only a link Blender re-adds through a clip node is live again.
                    let want = if muted && !clipped { [0.; 3] } else { want };
                    assert_eq!(vector(&upgraded, base, input), want, "seed {seed}");
                }
                let mapping = &upgraded.nodes[0];
                assert_eq!(stored.take().is_none(), legacy, "seed {seed}");
                assert_eq!(find(&upgraded, 1000, "Location").is_some(), legacy);
                if legacy {
                    assert_eq!(mapping.custom1, kind, "seed {seed}");
                    for (name, value) in [
                        ("Location", location),
                        ("Rotation", rotation),
                        ("Scale", scale),
                    ] {
                        assert_eq!(find(&upgraded, 1000, name).unwrap().vector(), value);
                    }
                    let clips = usize::from(min.is_some()) + usize::from(max.is_some());
                    assert_eq!(upgraded.nodes.len(), 1 + users as usize + clips);
                    let mut ids: Vec<u64> = upgraded
                        .nodes
                        .iter()
                        .flat_map(|n| {
                            n.inputs
                                .iter()
                                .chain(&n.outputs)
                                .map(|s| s.old)
                                .chain([n.old])
                        })
                        .collect();
                    ids.sort_unstable();
                    assert!(ids.windows(2).all(|w| w[0] != w[1]), "seed {seed}");
                } else {
                    assert_eq!(mapping.custom1, 0);
                    assert_eq!(upgraded.nodes.len(), 1 + users as usize);
                }
            }
        }

        const SOURCE: &[u8] = include_bytes!("../../crates/ba-core/tests/fixtures/eval/eval.blend");

        // Whole BHeads appended before ENDB keep the fixture's 5.3 DNA. DATA
        // follows the ID that owns its pointer namespace.
        struct Legacy {
            dna: Blend<'static>,
            bytes: Vec<u8>,
        }
        impl Legacy {
            fn new() -> Result<Self> {
                let dna = Blend::parse(SOURCE)?;
                let end = dna.as_bytes().len() - dna.header().block_size();
                let bytes = dna.as_bytes()[..end].to_vec();
                Ok(Self { dna, bytes })
            }
            fn block(&mut self, code: &[u8; 4], old: u64, ty: &str) -> Result<()> {
                let (sdna, len) = if ty.is_empty() {
                    (0, 16)
                } else {
                    let sdna = self.dna.dna().find(ty).context("type")?;
                    (sdna, self.dna.dna().structure(sdna).unwrap().size)
                };
                let head = ba_blend::Block {
                    code: *code,
                    old,
                    sdna,
                    count: 1,
                    len,
                    start: 0,
                };
                self.bytes.extend(head.encode(self.dna.header())?);
                self.bytes.resize(self.bytes.len() + len, 0);
                Ok(())
            }
            fn raw(&mut self, old: u64, len: usize) -> Result<()> {
                let head = ba_blend::Block {
                    code: *b"DATA",
                    old,
                    sdna: 0,
                    count: 1,
                    len,
                    start: 0,
                };
                self.bytes.extend(head.encode(self.dna.header())?);
                self.bytes.resize(self.bytes.len() + len, 0);
                Ok(())
            }
            // The saved version selects the conversions Blender runs on load.
            fn open(&self, version: (u16, i64)) -> Result<Blend<'static>> {
                let mut bytes = self.bytes.clone();
                let source = self.dna.as_bytes();
                bytes.extend(&source[source.len() - self.dna.header().block_size()..]);
                let digits = if bytes[7].is_ascii_digit() {
                    13..17
                } else {
                    9..12
                };
                let width = digits.len();
                bytes[digits].copy_from_slice(format!("{:0width$}", version.0).as_bytes());
                let mut file = Blend::from_reader(bytes.as_slice(), 16 << 20)?;
                let glob = file.ids("GLOB").next().context("GLOB")?.old();
                num(&mut file, glob, "subversion", version.1)?;
                Ok(file)
            }
        }

        fn set(file: &mut Blend<'_>, old: u64, name: &str, bytes: &[u8]) -> Result<()> {
            let f = file
                .get(old)
                .context("block")?
                .field(name)
                .with_context(|| name.to_string())?;
            let (at, n) = (f.offset(), f.bytes().len());
            let dst = &mut file.data_mut(old)?[at..at + n];
            dst.fill(0);
            dst[..bytes.len().min(n)].copy_from_slice(&bytes[..bytes.len().min(n)]);
            Ok(())
        }
        fn num(file: &mut Blend<'_>, old: u64, name: &str, value: i64) -> Result<()> {
            set(file, old, name, &value.to_le_bytes())
        }
        fn flt(file: &mut Blend<'_>, old: u64, name: &str, value: f32) -> Result<()> {
            set(file, old, name, &value.to_le_bytes())
        }
        fn pick<T: Copy>(next: &mut impl FnMut() -> u32, items: &[T]) -> T {
            items[next() as usize % items.len()]
        }

        const CAMERA: u64 = 0x7100_0000;
        const CAMERA_OBJECT: u64 = 0x7200_0000;
        const ENGINES: [&str; 3] = ["CYCLES", "BLENDER_EEVEE", "BLENDER_RENDER"];

        #[test]
        fn p_pc_51_legacy_camera_dof_follows_the_cycles_aperture() -> Result<()> {
            const NAMES: [&str; 6] = [
                "aperture_type",
                "aperture_fstop",
                "aperture_blades",
                "aperture_rotation",
                "aperture_ratio",
                "aperture_size",
            ];
            let mut fixture = Legacy::new()?;
            fixture.block(b"CA\0\0", CAMERA, "Camera")?;
            for i in 1..=8 {
                fixture.block(b"DATA", CAMERA + 0x100 * i, "IDProperty")?;
            }
            fixture.block(b"OB\0\0", CAMERA_OBJECT, "Object")?;
            let property = |i: u64| CAMERA + 0x100 * (i + 1);
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let version = pick(
                    &mut next,
                    &[
                        (276, 0),
                        (280, 0),
                        (280, 1),
                        (280, 39),
                        (280, 40),
                        (280, 68),
                        (280, 69),
                        (503, 0),
                    ],
                );
                let mut file = fixture.open(version)?;
                let scenes: Vec<u64> = file.ids("SC").map(|v| v.old()).collect();
                assert_eq!(scenes.len(), 1);
                let engine = pick(&mut next, &ENGINES);
                set(&mut file, scenes[0], "r.engine", engine.as_bytes())?;
                let eevee_flag = i64::from(next() % 512);
                num(&mut file, scenes[0], "eevee.flag", eevee_flag)?;
                let scene_camera = !next().is_multiple_of(4);
                let target = if scene_camera { CAMERA_OBJECT } else { 0 };
                num(&mut file, scenes[0], "camera", target as i64)?;
                let object_type = pick(&mut next, &[11, 11, 11, 1]);
                num(&mut file, CAMERA_OBJECT, "type", object_type)?;
                num(&mut file, CAMERA_OBJECT, "data", CAMERA as i64)?;

                let ortho = next().is_multiple_of(2);
                let lens = 10. + (next() % 200) as f32;
                num(&mut file, CAMERA, "type", i64::from(ortho))?;
                flt(&mut file, CAMERA, "lens", lens)?;
                let gpu = triple(&mut next);
                let gpu_blades = i64::from(next() % 9);
                flt(&mut file, CAMERA, "gpu_dof.fstop", gpu[0])?;
                flt(&mut file, CAMERA, "gpu_dof.rotation", gpu[1])?;
                flt(&mut file, CAMERA, "gpu_dof.ratio", gpu[2])?;
                num(&mut file, CAMERA, "gpu_dof.num_blades", gpu_blades)?;
                let modern = triple(&mut next);
                let modern_flag = i64::from(next() % 4);
                let modern_blades = i64::from(next() % 9);
                num(&mut file, CAMERA, "dof.flag", modern_flag)?;
                flt(&mut file, CAMERA, "dof.aperture_fstop", modern[0])?;
                flt(&mut file, CAMERA, "dof.aperture_rotation", modern[1])?;
                flt(&mut file, CAMERA, "dof.aperture_ratio", modern[2])?;
                num(&mut file, CAMERA, "dof.aperture_blades", modern_blades)?;

                // ID properties: root group -> "cycles" group -> typed leaves.
                let rooted = !next().is_multiple_of(5);
                let group_name = pick(&mut next, &["cycles", "cycles", "cycles", "other"]);
                let group_type = pick(&mut next, &[6, 6, 6, 1]);
                num(
                    &mut file,
                    CAMERA,
                    "id.properties",
                    if rooted { property(0) as i64 } else { 0 },
                )?;
                num(&mut file, property(0), "type", 6)?;
                num(
                    &mut file,
                    property(0),
                    "data.group.first",
                    property(1) as i64,
                )?;
                set(&mut file, property(1), "name", group_name.as_bytes())?;
                num(&mut file, property(1), "type", group_type)?;
                let mut ints = [None; 6];
                let mut floats = [None; 6];
                let mut previous = None;
                for (i, name) in NAMES.iter().enumerate() {
                    if next().is_multiple_of(4) {
                        continue;
                    }
                    let old = property(2 + i as u64);
                    match previous {
                        None => num(&mut file, property(1), "data.group.first", old as i64)?,
                        Some(p) => num(&mut file, p, "next", old as i64)?,
                    }
                    previous = Some(old);
                    set(&mut file, old, "name", name.as_bytes())?;
                    let value = (next() % 64) as f32 / 16. - 1.;
                    // IDP_INT, IDP_FLOAT and IDP_DOUBLE storage.
                    let kind = pick(&mut next, &[1, 2, 2, 8]);
                    num(&mut file, old, "type", kind)?;
                    match kind {
                        1 => {
                            num(&mut file, old, "data.val", value as i64)?;
                            ints[i] = Some(value as i32);
                        }
                        2 => {
                            flt(&mut file, old, "data.val", value)?;
                            floats[i] = Some(value);
                        }
                        _ => {
                            let bits = f64::from(value).to_bits();
                            num(&mut file, old, "data.val", (bits & 0xffff_ffff) as i64)?;
                            num(&mut file, old, "data.val2", (bits >> 32) as i64)?;
                        }
                    }
                }
                let group = rooted && group_name == "cycles" && group_type == 6;

                // versioning_280.cc in file order.
                let mut ratio = gpu[2];
                if version < (280, 40) {
                    ratio = ratio.max(0.01);
                }
                let mut want = (
                    modern_flag & 1 != 0,
                    modern[0],
                    modern[1],
                    modern[2],
                    modern_blades as i32,
                );
                if version < (280, 69) {
                    let eevee = engine == "BLENDER_EEVEE"
                        && eevee_flag & 128 != 0
                        && scene_camera
                        && object_type == 11;
                    want = (eevee, gpu[0], gpu[1], ratio, gpu_blades as i32);
                    if engine == "CYCLES" {
                        let mut keep = false;
                        if group {
                            want = (
                                true,
                                floats[1].unwrap_or(5.6),
                                floats[3].unwrap_or(0.),
                                floats[4].unwrap_or(1.),
                                ints[2].unwrap_or(0),
                            );
                            let size = floats[5].unwrap_or(0.);
                            if ints[0].unwrap_or(0) == 1 {
                                keep = true;
                            } else if size > 0. {
                                want.1 = if ortho {
                                    1. / (2. * size)
                                } else {
                                    (lens * 1e-3) / (2. * size)
                                };
                                keep = true;
                            }
                        }
                        if !keep {
                            want = (false, 2.8, 0., 1., 0);
                        }
                    }
                }
                let camera = file.cameras().find(|c| c.old == CAMERA).context("camera")?;
                let got = (
                    camera.use_dof,
                    camera.aperture_fstop,
                    camera.aperture_rotation,
                    camera.aperture_ratio,
                    camera.aperture_blades,
                );
                assert_eq!(got, want, "seed {seed} {version:?} {engine}");
                assert_eq!(camera.dof.enabled, want.0, "seed {seed}");
            }
            Ok(())
        }

        #[test]
        fn p_pc_51_legacy_light_energy_and_emitter_visibility() -> Result<()> {
            const LIGHT: u64 = 0x7300_0000;
            const EMITTER: u64 = 0x7400_0000;
            const SETTINGS: u64 = 0x7500_0000;
            let mut fixture = Legacy::new()?;
            // Two lights: socket values saved as DNA structs and as raw data.
            for (light, value) in [(LIGHT, true), (LIGHT + 0x10000, false)] {
                // The saved DNA still calls the struct by its old name.
                fixture.block(b"LA\0\0", light, "Lamp")?;
                fixture.block(b"DATA", light + 0x100, "bNodeTree")?;
                fixture.block(b"DATA", light + 0x200, "bNode")?;
                fixture.block(b"DATA", light + 0x300, "bNode")?;
                fixture.block(b"DATA", light + 0x400, "bNodeSocket")?;
                fixture.block(b"DATA", light + 0x500, "bNodeSocket")?;
                fixture.block(b"DATA", light + 0x600, "bNodeLink")?;
                let float = if value { "bNodeSocketValueFloat" } else { "" };
                let color = if value { "bNodeSocketValueRGBA" } else { "" };
                fixture.block(b"DATA", light + 0x700, float)?;
                fixture.block(b"DATA", light + 0x800, color)?;
            }
            fixture.block(b"OB\0\0", EMITTER, "Object")?;
            for i in 1..=3 {
                fixture.block(b"DATA", EMITTER + 0x100 * i, "ParticleSystem")?;
            }
            for i in 1..=3 {
                fixture.block(b"PA\0\0", SETTINGS + 0x100 * i, "ParticleSettings")?;
            }
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let version = pick(
                    &mut next,
                    &[(276, 0), (280, 3), (280, 63), (280, 64), (503, 0)],
                );
                let mut file = fixture.open(version)?;
                let scene = file.ids("SC").next().context("scene")?.old();
                let engine = pick(&mut next, &ENGINES);
                set(&mut file, scene, "r.engine", engine.as_bytes())?;

                let typed = next().is_multiple_of(2);
                let light = if typed { LIGHT } else { LIGHT + 0x10000 };
                let (tree, output, emission) = (light + 0x100, light + 0x200, light + 0x300);
                let (strength, color, link) = (light + 0x400, light + 0x500, light + 0x600);
                let sun = next().is_multiple_of(2);
                let use_nodes = next().is_multiple_of(2);
                let energy = real(&mut next);
                let rgb = triple(&mut next);
                num(&mut file, light, "type", i64::from(sun))?;
                num(&mut file, light, "use_nodes", i64::from(use_nodes))?;
                flt(&mut file, light, "energy_new", energy)?;
                for (name, value) in ["r", "g", "b"].into_iter().zip(rgb) {
                    flt(&mut file, light, name, value)?;
                }
                let has_tree = !next().is_multiple_of(5);
                let animated = next().is_multiple_of(5);
                let output_name = pick(
                    &mut next,
                    &[
                        "ShaderNodeOutputLamp",
                        "ShaderNodeOutputLight",
                        "ShaderNodeOutputMaterial",
                        "ShaderNodeEmission",
                    ],
                );
                let target = pick(&mut next, &[0, 0, 2, 2, 1]);
                let source_name = pick(
                    &mut next,
                    &[
                        "ShaderNodeEmission",
                        "ShaderNodeEmission",
                        "ShaderNodeBackground",
                    ],
                );
                let linked = !next().is_multiple_of(5);
                let strength_flag = pick(&mut next, &[0, 0, 0, 4, 8]);
                let color_flag = pick(&mut next, &[0, 0, 0, 4, 64]);
                let node_strength = real(&mut next);
                let node_color = triple(&mut next);
                num(
                    &mut file,
                    light,
                    "nodetree",
                    if has_tree { tree as i64 } else { 0 },
                )?;
                num(&mut file, tree, "adt", i64::from(animated))?;
                num(&mut file, tree, "nodes.first", output as i64)?;
                num(&mut file, output, "next", emission as i64)?;
                set(&mut file, output, "idname", output_name.as_bytes())?;
                num(&mut file, output, "custom1", target)?;
                set(&mut file, emission, "idname", source_name.as_bytes())?;
                num(&mut file, emission, "inputs.first", strength as i64)?;
                num(&mut file, strength, "next", color as i64)?;
                set(&mut file, strength, "identifier", b"Strength")?;
                set(&mut file, color, "identifier", b"Color")?;
                num(&mut file, strength, "flag", strength_flag)?;
                num(&mut file, color, "flag", color_flag)?;
                num(&mut file, strength, "default_value", (light + 0x700) as i64)?;
                num(&mut file, color, "default_value", (light + 0x800) as i64)?;
                num(&mut file, tree, "links.first", link as i64)?;
                num(&mut file, link, "fromnode", emission as i64)?;
                num(
                    &mut file,
                    link,
                    "tonode",
                    if linked { output as i64 } else { 0 },
                )?;
                // bNodeSocketValueFloat: subtype, value, min, max. RGBA: four floats.
                let mut record = [0u8; 16];
                record[4..8].copy_from_slice(&node_strength.to_le_bytes());
                file.data_mut(light + 0x700)?[..16].copy_from_slice(&record);
                for (i, c) in node_color.into_iter().enumerate() {
                    record[4 * i..4 * i + 4].copy_from_slice(&c.to_le_bytes());
                }
                file.data_mut(light + 0x800)?[..16].copy_from_slice(&record);

                // light_emission_node_to_energy, then light_emission_unify.
                let is_output = output_name.starts_with("ShaderNodeOutput") && target != 1;
                let constant = has_tree
                    && !animated
                    && is_output
                    && linked
                    && source_name == "ShaderNodeEmission"
                    && strength_flag & 4 == 0
                    && color_flag & 4 == 0;
                let mut want = (energy, rgb, use_nodes);
                if version < (280, 64) {
                    if !sun {
                        want.0 *= 100.;
                    }
                    if engine == "CYCLES" {
                        if use_nodes {
                            want.0 = if constant { node_strength } else { 1. };
                            want.1 = if constant { node_color } else { [1.; 3] };
                        } else {
                            want.0 = if sun { 1. } else { 100. };
                        }
                        want.2 = use_nodes && !constant;
                    } else {
                        want.2 = false;
                    }
                }
                let got = file.lights().find(|l| l.old == light).context("light")?;
                assert_eq!(
                    (got.energy, got.color, got.use_nodes),
                    want,
                    "seed {seed} {version:?} {engine} typed {typed}"
                );

                // Emitter visibility of an object with 0..3 particle systems.
                let systems = u64::from(next() % 4);
                let mut draws = Vec::new();
                for i in 1..=3u64 {
                    let system = EMITTER + 0x100 * i;
                    let draw = i64::from(next() % 32);
                    let chained = if i < systems { system + 0x100 } else { 0 };
                    num(&mut file, system, "next", chained as i64)?;
                    num(&mut file, system, "part", (SETTINGS + 0x100 * i) as i64)?;
                    num(&mut file, SETTINGS + 0x100 * i, "draw", draw)?;
                    if i <= systems {
                        draws.push(draw);
                    }
                }
                let first = if systems > 0 { EMITTER + 0x100 } else { 0 };
                num(&mut file, EMITTER, "particlesystem.first", first as i64)?;
                let transflag = i64::from(next() % 4096);
                let saved = i64::from(next() % 4);
                num(&mut file, EMITTER, "transflag", transflag)?;
                num(&mut file, EMITTER, "duplicator_visibility_flag", saved)?;
                let mut flag = saved;
                if version < (280, 4) {
                    flag = 1 | 2;
                    if systems > 0 {
                        flag = 1;
                        if draws.iter().any(|d| d & 8 != 0) {
                            flag |= 2;
                        }
                    } else if transflag & 0b1011_0001_0000 != 0 {
                        flag = 1;
                    }
                }
                let object = file.object(EMITTER).context("emitter")?;
                assert_eq!(
                    i64::from(object.duplicator_visibility_flag),
                    flag,
                    "seed {seed} {version:?}"
                );
            }
            Ok(())
        }
        #[test]
        fn p_pc_51_unmerged_mirror_keeps_the_first_corner() -> Result<()> {
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let (w, h) = (1 + next() as usize % 4, 1 + next() as usize % 4);
                let mut mesh = Mesh {
                    face_offsets: vec![0],
                    ..Mesh::default()
                };
                for y in 0..=h {
                    for x in 0..=w {
                        mesh.positions
                            .push([0.5 + x as f32, y as f32, real(&mut next)]);
                    }
                }
                for y in 0..h {
                    for x in 0..w {
                        let a = (y * (w + 1) + x) as i32;
                        let up = w as i32 + 1;
                        let quad = [a, a + 1, a + up + 1, a + up];
                        let turn = next() as usize % 4;
                        if next().is_multiple_of(5) {
                            mesh.corner_verts.extend([quad[0], quad[1], quad[2]]);
                            mesh.face_offsets.push(mesh.corner_verts.len() as i32);
                            mesh.corner_verts.extend([quad[0], quad[2], quad[3]]);
                        } else {
                            mesh.corner_verts
                                .extend((0..4).map(|i| quad[(i + turn) % 4]));
                        }
                        mesh.face_offsets.push(mesh.corner_verts.len() as i32);
                    }
                }
                stack_geometry::edges(&mut mesh)?;
                let axis = next() as usize % 3;
                let mut scale = glam::Vec3::ONE;
                scale[axis] = -1.;
                let step = Step::Reflection(glam::Mat4::from_scale(scale), None, false);
                let out = evaluate(&mesh, std::slice::from_ref(&step), &mut 1_000_000)?;
                let n = mesh.positions.len();
                let faces = mesh.face_count();
                assert_eq!(out.positions.len(), 2 * n, "seed {seed}");
                assert_eq!(out.face_count(), 2 * faces, "seed {seed}");
                for (i, p) in mesh.positions.iter().enumerate() {
                    let mut q = *p;
                    q[axis] = -q[axis];
                    assert_eq!(out.positions[i], *p);
                    assert_eq!(out.positions[n + i], q);
                }
                for f in 0..faces {
                    let source = mesh.face_verts(f).unwrap();
                    assert_eq!(out.face_verts(f).unwrap(), source);
                    // MOD_mirror: the copy reverses the loop but starts at
                    // the same corner.
                    let mut copy = vec![source[0] + n as i32];
                    copy.extend(source[1..].iter().rev().map(|v| v + n as i32));
                    assert_eq!(out.face_verts(faces + f).unwrap(), copy, "seed {seed}");
                }
            }
            Ok(())
        }
    }

    mod p_pc_53_modifiers {
        use super::super::super::*;
        use bm_bevel::{Limit, Miter, OffsetType, Params};
        use std::f32::consts::PI;

        const TRIALS: usize = 1024;

        fn rng(seed: usize) -> impl FnMut() -> u32 {
            let mut s = (seed as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            move || {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 32) as u32
            }
        }

        fn unit(next: &mut impl FnMut() -> u32) -> f32 {
            (next() % 4096) as f32 / 4096.
        }

        fn polygons(positions: Vec<[f32; 3]>, faces: &[Vec<i32>]) -> Result<Mesh> {
            let mut mesh = Mesh {
                positions,
                face_offsets: vec![0],
                ..Mesh::default()
            };
            for face in faces {
                mesh.corner_verts.extend(face);
                mesh.face_offsets.push(mesh.corner_verts.len() as i32);
            }
            mesh.material_indices = vec![0; faces.len()];
            mesh.sharp_face = vec![true; faces.len()];
            stack_geometry::edges(&mut mesh)?;
            Ok(mesh)
        }

        // The scene's modifier budget (`blend_bridge.rs`).
        const BUDGET: usize = 8_000_000;

        // The bevel on a full budget, with nothing charged beforehand.
        fn bevel(mesh: &Mesh, params: &Params, weights: Option<&[f32]>) -> Option<Mesh> {
            bm_bevel::apply(mesh, params, weights, None, 0, &mut { BUDGET })
        }

        fn params(offset: f32, seg: usize, limit: Limit, clamp: bool) -> Params {
            Params {
                offset,
                offset_type: OffsetType::Offset,
                seg,
                profile: 0.5,
                limit,
                limit_offset: clamp,
                loop_slide: true,
                mat_nr: -1,
                miter_outer: Miter::Sharp,
                miter_inner: Miter::Sharp,
                spread: 0.1,
            }
        }

        // Every edge between exactly two faces, and V - E + F.
        fn closed_euler(mesh: &Mesh) -> i64 {
            let mut uses = std::collections::HashMap::new();
            for w in mesh.face_offsets.windows(2) {
                let face = &mesh.corner_verts[w[0] as usize..w[1] as usize];
                for (&a, &b) in face.iter().zip(face.iter().cycle().skip(1)) {
                    *uses.entry((a.min(b), a.max(b))).or_insert(0) += 1;
                }
            }
            assert!(uses.values().all(|&n| n == 2), "open or non-manifold edge");
            assert_eq!(uses.len(), mesh.edges.len());
            mesh.positions.len() as i64 - uses.len() as i64 + mesh.face_count() as i64
        }

        // Beveling all twelve edges of a cuboid with the circular profile
        // gives points on the surface at distance `width` from the cuboid
        // shrunk by `width`: flat insets, quarter cylinders and sphere octants.
        #[test]
        fn p_pc_53_cuboid_bevel_is_the_offset_of_the_shrunk_box() -> Result<()> {
            for i in 0..TRIALS {
                let mut next = rng(i);
                let half = [
                    0.3 + unit(&mut next),
                    0.3 + unit(&mut next),
                    0.3 + unit(&mut next),
                ];
                let center = [
                    unit(&mut next) - 0.5,
                    unit(&mut next) - 0.5,
                    unit(&mut next) - 0.5,
                ];
                let least = half[0].min(half[1]).min(half[2]);
                let width = least * (0.05 + 0.6 * unit(&mut next));
                // Segment counts run to Blender's own 1000; a few trials go
                // past the 64 of the older kernels.
                let seg = if i % 64 == 63 {
                    65 + (next() % 32) as usize
                } else {
                    1 + (next() % 6) as usize
                };
                let limit = if next().is_multiple_of(2) {
                    Limit::None
                } else {
                    Limit::Angle(PI / 6.)
                };
                let positions = (0..8)
                    .map(|v| {
                        [0, 1, 2]
                            .map(|a| center[a] + if v >> a & 1 == 1 { half[a] } else { -half[a] })
                    })
                    .collect();
                let faces = [
                    vec![0, 4, 6, 2],
                    vec![1, 3, 7, 5],
                    vec![0, 1, 5, 4],
                    vec![2, 6, 7, 3],
                    vec![0, 2, 3, 1],
                    vec![4, 5, 7, 6],
                ];
                let mut cage = polygons(positions, &faces)?;
                // A generated cage has the active UV map and no named layer;
                // a constant map must stay constant on every new corner.
                if i % 2 == 1 {
                    cage.uvs = vec![[0.25, 0.75]; 24].into();
                }
                // Vertex groups are not interpolated onto the new vertices, so
                // none are handed on for a later modifier to misread.
                cage.vertex_groups = vec!["Group".to_string()];
                cage.weights = (0..8).map(|v| vec![(0, (v % 2) as f32)]).collect();
                let out = bevel(
                    &cage,
                    &params(width, seg, limit, next().is_multiple_of(2)),
                    None,
                )
                .context("declined cuboid")?;
                assert_eq!(closed_euler(&out), 2, "trial {i}");
                assert!(
                    out.weights.is_empty() && out.vertex_groups.is_empty(),
                    "trial {i}: vertex groups"
                );
                if i % 2 == 1 {
                    assert_eq!(out.uvs.len(), out.corner_verts.len(), "trial {i}");
                    assert!(
                        out.uvs
                            .iter()
                            .all(|uv| (uv[0] - 0.25).abs() < 1e-6 && (uv[1] - 0.75).abs() < 1e-6),
                        "trial {i}: constant UV map"
                    );
                }
                let h = seg / 2;
                let corner = if seg.is_multiple_of(2) {
                    3 * h * h
                } else {
                    3 * h * (h + 1) + 1
                };
                assert_eq!(out.face_count(), 6 + 12 * seg + 8 * corner, "trial {i}");
                for p in &out.positions {
                    let mut outside = 0f64;
                    for a in 0..3 {
                        let q = f64::from((p[a] - center[a]).abs()) - f64::from(half[a] - width);
                        assert!(q > -1e-5, "trial {i}: inside the shrunk box");
                        outside += q.max(0.).powi(2);
                    }
                    assert!(
                        (outside.sqrt() - f64::from(width)).abs() < 2e-5,
                        "trial {i}: {p:?} off the offset surface"
                    );
                }
            }
            Ok(())
        }

        // With an angle limit between the side dihedral and the cap's right
        // angle only the two cap rims of a prism are beveled. The cap is inset
        // by width / cos(pi / n), the side vertex slides down its edge by the
        // width, and the welded profile between them is the fillet circle
        // seen in the plane through the axis and the side edge.
        #[test]
        fn p_pc_53_prism_rim_bevel_matches_the_fillet_closed_form() -> Result<()> {
            for i in 0..TRIALS {
                let mut next = rng(i);
                // Every eighth cage has a long rim cycle to even out.
                let n = if i.is_multiple_of(8) {
                    40 + (next() % 160) as usize
                } else {
                    5 + (next() % 12) as usize
                };
                let radius = 0.5 + unit(&mut next);
                let height = 0.5 + 1.5 * unit(&mut next);
                let seg = 1 + (next() % 4) as usize;
                let step = 2. * std::f64::consts::PI / n as f64;
                let side = 2. * f64::from(radius) * (step / 2.).sin();
                let width = (0.04 + 0.2 * f64::from(unit(&mut next))) * side.min(f64::from(height));
                let mut positions = Vec::new();
                for z in [-0.5 * height, 0.5 * height] {
                    for k in 0..n {
                        let a = step * k as f64;
                        positions.push([radius * a.cos() as f32, radius * a.sin() as f32, z]);
                    }
                }
                let n32 = n as i32;
                let mut faces = vec![(0..n32).rev().collect::<Vec<_>>(), (n32..2 * n32).collect()];
                for k in 0..n32 {
                    let k1 = (k + 1) % n32;
                    faces.push(vec![k, k1, k1 + n32, k + n32]);
                }
                let cage = polygons(positions, &faces)?;
                let limit = Limit::Angle((step as f32 + PI / 2.) / 2.);
                let out = bevel(&cage, &params(width as f32, seg, limit, false), None)
                    .context("declined prism")?;
                assert_eq!(out.positions.len(), 2 * n * (seg + 1), "trial {i}");
                assert_eq!(out.face_count(), 2 + n + 2 * n * seg, "trial {i}");
                assert_eq!(closed_euler(&out), 2, "trial {i}");
                let mut found = vec![false; out.positions.len()];
                for sign in [-1f64, 1.] {
                    for k in 0..n {
                        let a = step * k as f64;
                        for j in 0..=seg {
                            let t = std::f64::consts::FRAC_PI_2 * j as f64 / seg as f64;
                            let r = f64::from(radius) - width * (1. - t.cos()) / (step / 2.).cos();
                            let z = sign * (0.5 * f64::from(height) - width + width * t.sin());
                            let expected = [r * a.cos(), r * a.sin(), z];
                            let hit = out.positions.iter().position(|p| {
                                (0..3).all(|c| (f64::from(p[c]) - expected[c]).abs() < 2e-5)
                            });
                            let hit =
                                hit.with_context(|| format!("trial {i}: missing {expected:?}"))?;
                            assert!(!std::mem::replace(&mut found[hit], true), "trial {i}");
                        }
                    }
                }
            }
            Ok(())
        }

        // When no edge qualifies the BMesh round trip must return the mesh
        // unchanged: same vertex, edge, face and corner order.
        #[test]
        fn p_pc_53_unselected_bevel_keeps_every_element_in_order() -> Result<()> {
            for i in 0..TRIALS {
                let mut next = rng(i);
                let (w, h) = (1 + (next() % 4) as i32, 1 + (next() % 4) as i32);
                let mut positions = Vec::new();
                for y in 0..=h {
                    for x in 0..=w {
                        positions.push([x as f32, y as f32, 0.2 * unit(&mut next)]);
                    }
                }
                let mut faces = Vec::new();
                for y in 0..h {
                    for x in 0..w {
                        let a = y * (w + 1) + x;
                        let mut face = vec![a, a + 1, a + w + 2, a + w + 1];
                        face.rotate_left((next() % 4) as usize);
                        faces.push(face);
                    }
                }
                let mut cage = polygons(positions, &faces)?;
                for (f, m) in cage.material_indices.iter_mut().enumerate() {
                    *m = (f % 3) as i32;
                    cage.sharp_face[f] = next().is_multiple_of(2);
                }
                // A grid this flat never reaches 80 degrees; zero weights
                // select nothing either.
                let weights = vec![0.; cage.edges.len()];
                let corners = cage.corner_verts.len();
                cage.uvs = (0..corners)
                    .map(|_| [unit(&mut next), unit(&mut next)])
                    .collect();
                let (limit, weights) = if next().is_multiple_of(2) {
                    (Limit::Angle(80f32.to_radians()), None)
                } else {
                    (Limit::Weight, Some(weights.as_slice()))
                };
                let seg = 1 + (next() % 4) as usize;
                let out = bevel(
                    &cage,
                    &params(0.1, seg, limit, next().is_multiple_of(2)),
                    weights,
                )
                .context("declined grid")?;
                assert_eq!(out.positions, cage.positions, "trial {i}");
                assert_eq!(out.edges, cage.edges, "trial {i}");
                assert_eq!(out.corner_verts, cage.corner_verts, "trial {i}");
                assert_eq!(out.corner_edges, cage.corner_edges, "trial {i}");
                assert_eq!(out.face_offsets, cage.face_offsets, "trial {i}");
                assert_eq!(out.material_indices, cage.material_indices, "trial {i}");
                assert_eq!(out.sharp_face, cage.sharp_face, "trial {i}");
                assert_eq!(out.uvs, cage.uvs, "trial {i}");
            }
            Ok(())
        }

        // Array without merging repeats the cage's edge list once per copy,
        // offset by the copy's first vertex, and corner edges follow.
        #[test]
        fn p_pc_53_array_repeats_the_edge_list_per_copy() -> Result<()> {
            for i in 0..TRIALS {
                let mut next = rng(i);
                let (w, h) = (1 + (next() % 3) as i32, 1 + (next() % 3) as i32);
                let mut positions = Vec::new();
                for y in 0..=h {
                    for x in 0..=w {
                        positions.push([x as f32, y as f32, unit(&mut next)]);
                    }
                }
                let mut faces = Vec::new();
                for y in 0..h {
                    for x in 0..w {
                        let a = y * (w + 1) + x;
                        faces.push(vec![a, a + 1, a + w + 2, a + w + 1]);
                    }
                }
                let mut cage = polygons(positions, &faces)?;
                // Any authored edge order and direction must survive.
                shuffle_edges(&mut cage, &mut next);
                let count = cage.edges.len();
                let copies = 2 + next() % 4;
                let array = ba_geonodes_gpu::Array {
                    count: copies,
                    constant: Vec3::new(w as f32 + 0.5 + unit(&mut next), unit(&mut next), 0.),
                    relative: Vec3::ZERO,
                    object: glam::Mat4::IDENTITY,
                    merge: None,
                };
                let mut remaining = 1 << 20;
                let out = polygon_mesh(
                    &cage,
                    &[Step::Geometry(Modifier::Array(array), None)],
                    &mut remaining,
                )?;
                let n = cage.positions.len() as i32;
                assert_eq!(out.edges.len(), count * copies as usize, "trial {i}");
                for copy in 0..copies as usize {
                    for e in 0..count {
                        let expected = cage.edges[e].map(|v| v + copy as i32 * n);
                        assert_eq!(out.edges[copy * count + e], expected, "trial {i}");
                    }
                    for c in 0..cage.corner_edges.len() {
                        assert_eq!(
                            out.corner_edges[copy * cage.corner_edges.len() + c],
                            cage.corner_edges[c] + (copy * count) as i32,
                            "trial {i}"
                        );
                    }
                }
            }
            Ok(())
        }

        // Reorder and redirect the cage's edges, keeping corner edges valid.
        fn shuffle_edges(cage: &mut Mesh, next: &mut impl FnMut() -> u32) {
            let count = cage.edges.len();
            for e in 0..count {
                let other = (next() as usize) % count;
                cage.edges.swap(e, other);
                if next().is_multiple_of(2) {
                    cage.edges[e].reverse();
                }
            }
            let slot: std::collections::HashMap<_, _> = cage
                .edges
                .iter()
                .enumerate()
                .map(|(e, &[a, b])| ((a.min(b), a.max(b)), e as i32))
                .collect();
            for w in cage.face_offsets.clone().windows(2) {
                let (start, end) = (w[0] as usize, w[1] as usize);
                for c in start..end {
                    let a = cage.corner_verts[c];
                    let b = cage.corner_verts[if c + 1 == end { start } else { c + 1 }];
                    cage.corner_edges[c] = slot[&(a.min(b), a.max(b))];
                }
            }
        }

        // One level of subdivision in Blender's layout: coarse vertices, one
        // point per coarse edge, one per face. Edge e becomes the chain
        // 2e, 2e + 1 from its first vertex, each face adds the four spokes
        // from its corner edges' points, and child c of a face is the quad
        // around its corner c with that coarse vertex at loop index c.
        #[test]
        fn p_pc_53_subdivided_quads_take_blender_edge_and_corner_order() -> Result<()> {
            for i in 0..TRIALS {
                let mut next = rng(i);
                let (w, h) = (1 + (next() % 4) as i32, 1 + (next() % 4) as i32);
                let mut positions = Vec::new();
                for y in 0..=h {
                    for x in 0..=w {
                        positions.push([x as f32, y as f32, unit(&mut next)]);
                    }
                }
                let mut faces = Vec::new();
                for y in 0..h {
                    for x in 0..w {
                        let a = y * (w + 1) + x;
                        let mut face = vec![a, a + 1, a + w + 2, a + w + 1];
                        face.rotate_left((next() % 4) as usize);
                        faces.push(face);
                    }
                }
                let mut cage = polygons(positions, &faces)?;
                shuffle_edges(&mut cage, &mut next);
                let (nv, ne) = (cage.positions.len() as i32, cage.edges.len() as i32);
                let children = |f: usize| -> Vec<[i32; 4]> {
                    (0..4)
                        .map(|c| {
                            [
                                cage.corner_verts[4 * f + c],
                                nv + cage.corner_edges[4 * f + c],
                                nv + ne + f as i32,
                                nv + cage.corner_edges[4 * f + (c + 3) % 4],
                            ]
                        })
                        .collect()
                };
                // The same quads in another face order with other first corners.
                let mut scrambled = Vec::new();
                let mut owner = Vec::new();
                for f in (0..faces.len()).rev() {
                    for mut child in children(f) {
                        child.rotate_left((next() % 4) as usize);
                        scrambled.push(child.to_vec());
                        owner.push((f % 3) as i32);
                    }
                }
                let total = (nv + ne) as usize + faces.len();
                let mut mesh = polygons(vec![[0.; 3]; total], &scrambled)?;
                mesh.edges.clear();
                mesh.corner_edges.clear();
                mesh.material_indices = owner;
                cage.sharp_edge = (0..cage.edges.len())
                    .map(|_| next().is_multiple_of(3))
                    .collect();
                // Only the level the refined mesh was made with fits it;
                // any other is declined before anything is laid out.
                let other = [0, 2, 3, 7, 31, 63, 64, 200][i % 8];
                assert!(
                    subdiv_order::restore(&cage, other, &mut mesh.clone()).is_none(),
                    "trial {i}: level {other}"
                );
                subdiv_order::restore(&cage, 1, &mut mesh).context("declined quad cage")?;
                // A coarse edge's two halves inherit its sharp flag; the
                // spokes inside a face are new and smooth.
                let sharp = |e: usize| mesh.sharp_edge.get(e).copied().unwrap_or(false);
                for (e, &[a, b]) in cage.edges.iter().enumerate() {
                    let point = nv + e as i32;
                    assert_eq!(mesh.edges[2 * e], [a, point], "trial {i}");
                    assert_eq!(mesh.edges[2 * e + 1], [point, b], "trial {i}");
                    assert_eq!(sharp(2 * e), cage.sharp_edge[e], "trial {i}");
                    assert_eq!(sharp(2 * e + 1), cage.sharp_edge[e], "trial {i}");
                }
                assert!((2 * cage.edges.len()..mesh.edges.len()).all(|e| !sharp(e)));
                for f in 0..faces.len() {
                    for (c, child) in children(f).into_iter().enumerate() {
                        let face = 4 * f + c;
                        assert_eq!(mesh.material_indices[face], (f % 3) as i32, "trial {i}");
                        let spoke = mesh.edges[2 * ne as usize + face];
                        assert_eq!(spoke, [child[1], child[2]], "trial {i}");
                        for k in 0..4 {
                            let at = 4 * face + (k + c) % 4;
                            assert_eq!(mesh.corner_verts[at], child[k], "trial {i}");
                            let edge = mesh.edges[mesh.corner_edges[at] as usize];
                            let pair = [child[k], child[(k + 1) % 4]];
                            assert!(
                                edge == pair || edge == [pair[1], pair[0]],
                                "trial {i}: corner edge"
                            );
                        }
                    }
                }
            }
            Ok(())
        }

        // On a convex face the exact solver's polyfill cuts every second
        // corner of the remaining ring, starting at corner 0, and the merge
        // back dissolves every diagonal: one face, the same corner cycle,
        // whether or not the corners are coplanar. An untouched quad comes
        // back with its own first corner.
        #[test]
        fn p_pc_53_boolean_triangulation_and_merge_follow_the_exact_solver() -> Result<()> {
            for i in 0..TRIALS {
                let mut next = rng(i);
                let n = 4 + (next() % 9) as usize;
                let mut angles: Vec<f32> = (0..n)
                    .map(|k| (k as f32 + 0.1 + 0.8 * unit(&mut next)) / n as f32)
                    .collect();
                angles.sort_by(f32::total_cmp);
                // Odd trials are flat stars with a reflex corner at every
                // second vertex.
                let star = i % 2 == 1 && n > 4;
                let (tilt, lift) = if star {
                    (0., 0.)
                } else {
                    (unit(&mut next) - 0.5, 0.05 * unit(&mut next))
                };
                let points: Vec<[f32; 3]> = angles
                    .iter()
                    .enumerate()
                    .map(|(k, a)| {
                        let (s, c) = (a * 2. * PI).sin_cos();
                        // Warped off the plane on every other corner.
                        let r = if star && k % 2 == 1 {
                            0.35 + 0.2 * unit(&mut next)
                        } else {
                            1.
                        };
                        [r * c, r * s, tilt * c + if k % 2 == 0 { lift } else { 0. }]
                    })
                    .collect();
                let mut tris = Vec::new();
                boolean::solver_triangles(&points, &mut tris)?;
                assert_eq!(tris.len(), n - 2, "trial {i}");
                if star {
                    // Any ear order is a partition of the star into
                    // counter-clockwise triangles of the same total area.
                    let area = |a: usize, b: usize, c: usize| {
                        let p = |k: usize| [f64::from(points[k][0]), f64::from(points[k][1])];
                        let (a, b, c) = (p(a), p(b), p(c));
                        0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]))
                    };
                    let whole: f64 = (1..n - 1).map(|k| area(0, k, k + 1)).sum();
                    let mut sum = 0.;
                    for tri in &tris {
                        let part = area(tri[0], tri[1], tri[2]);
                        assert!(part > 0., "trial {i}: clockwise ear {tri:?}");
                        sum += part;
                    }
                    assert!((sum - whole).abs() < 1e-6, "trial {i}: star area");
                } else if n > 4 {
                    let mut ring: std::collections::VecDeque<usize> = (0..n).collect();
                    let mut expected = Vec::new();
                    // The ring is kept with the next ear at its front.
                    ring.rotate_right(1);
                    while ring.len() > 3 {
                        expected.push([ring[0], ring[1], ring[2]]);
                        ring.remove(1);
                        ring.rotate_left(1);
                    }
                    for (t, tri) in expected.iter().enumerate() {
                        assert_eq!(&tris[t], tri, "trial {i}: ear {t} of {n}");
                    }
                } else {
                    let d = |k: usize| glam::DVec3::from_array(points[k].map(f64::from));
                    let (d12, d13, d14) = (d(1) - d(0), d(2) - d(0), d(3) - d(0));
                    let flip = d12.cross(d13).dot(d14.cross(d13)) > 0.;
                    assert_eq!(
                        tris[0],
                        if flip { [0, 1, 3] } else { [0, 1, 2] },
                        "trial {i}"
                    );
                }
                let list: Vec<[u32; 3]> = tris.iter().map(|t| t.map(|v| v as u32)).collect();
                let ids: Vec<u32> = (0..n as u32).collect();
                let rank = |v: u32| (0, 0, v as usize);
                let mut faces = Vec::new();
                boolean::merge_tris_for_face(
                    &list,
                    (n == 4).then_some(ids.as_slice()),
                    &points,
                    &rank,
                    &mut faces,
                );
                assert_eq!(faces.len(), 1, "trial {i}: {n} corners");
                let face = &faces[0];
                assert_eq!(face.len(), n, "trial {i}");
                let start = face.iter().position(|&v| v == 0).context("corner 0")?;
                for k in 0..n {
                    assert_eq!(face[(start + k) % n], k as u32, "trial {i}: cycle");
                }
                if n == 4 {
                    assert_eq!(start, 0, "trial {i}: quad keeps its first corner");
                }
                // A quad folded by a right angle: neither triangle may vanish.
                let a = 0.5 + unit(&mut next);
                let folded = [[0., 0., 0.], [a, 0., 0.], [a, a, 0.], [0., 0., a]];
                faces.clear();
                boolean::merge_tris_for_face(
                    &[[0, 1, 2], [0, 2, 3]],
                    None,
                    &folded,
                    &rank,
                    &mut faces,
                );
                assert_eq!(
                    faces.iter().map(|f| f.len() - 2).sum::<usize>(),
                    2,
                    "trial {i}"
                );
            }
            Ok(())
        }

        // A mesh whose corner edges, edge list or faces are inconsistent is
        // declined. Around a vertex fan bridged by extra faces Blender
        // searches for the edge order; that work and the vertex meshes are
        // charged to what the caller paid for the bevel and then to the
        // modifier budget, never to a limit of the bevel's own. Model: with
        // `work` the charge of an unpaid run, a run that was paid `p` takes
        // max(0, work - p) from the budget and gives the same mesh; with
        // less than that it declines and keeps what it charged.
        #[test]
        fn p_pc_53_bevel_declines_broken_or_bridged_topology() -> Result<()> {
            for i in 0..TRIALS {
                let mut next = rng(i);
                let positions: Vec<[f32; 3]> = (0..8)
                    .map(|v| [0, 1, 2].map(|a| if v >> a & 1 == 1 { 0.5 } else { -0.5 }))
                    .collect();
                let faces = [
                    vec![0, 4, 6, 2],
                    vec![1, 3, 7, 5],
                    vec![0, 1, 5, 4],
                    vec![2, 6, 7, 3],
                    vec![0, 2, 3, 1],
                    vec![4, 5, 7, 6],
                ];
                let mut cage = polygons(positions, &faces)?;
                let corner = (next() % 24) as usize;
                match next() % 4 {
                    0 => {
                        cage.corner_edges[corner] =
                            (cage.corner_edges[corner] + 1 + (next() % 11) as i32) % 12
                    }
                    1 => cage.edges.push(cage.edges[(next() % 12) as usize]),
                    2 => {
                        cage.corner_verts[corner] =
                            cage.corner_verts[corner / 4 * 4 + (corner + 1) % 4]
                    }
                    _ => cage.corner_verts[corner] = 8 + (next() % 3) as i32,
                }
                let settings = params(0.1, 1 + (next() % 3) as usize, Limit::None, false);
                assert!(bevel(&cage, &settings, None).is_none(), "trial {i}");

                // A face folded onto a line under the bevel: Blender's result
                // there hangs on rounding, so the cage is declined.
                let mut folded = polygons(
                    (0..8)
                        .map(|v| [0, 1, 2].map(|a| if v >> a & 1 == 1 { 0.5 } else { -0.5 }))
                        .collect(),
                    &faces,
                )?;
                let t = 0.1 + 0.8 * unit(&mut next);
                folded.positions[6] = [-0.5, -0.5, 0.5 - t];
                assert!(
                    bevel(&folded, &settings, None).is_none(),
                    "trial {i}: folded face"
                );

                // A cone whose apex also carries triangles bridging its rim.
                let k = 6 + (next() % 9) as i32;
                let mut positions = vec![[0., 0., 1.]];
                for r in 0..k {
                    let a = 2. * PI * r as f32 / k as f32;
                    positions.push([a.cos(), a.sin(), 0.]);
                }
                let mut faces: Vec<Vec<i32>> =
                    (0..k).map(|r| vec![0, 1 + r, 1 + (r + 1) % k]).collect();
                faces.push((1..=k).rev().collect());
                for _ in 0..2 + next() % 6 {
                    let a = (next() % k as u32) as i32;
                    let b = (a + 2 + (next() % (k as u32 - 3)) as i32) % k;
                    faces.push(vec![0, 1 + a, 1 + b]);
                }
                let fan = polygons(positions, &faces)?;
                let mut left = BUDGET;
                let out = bm_bevel::apply(&fan, &settings, None, None, 0, &mut left)
                    .context("declined fan")?;
                let work = BUDGET - left;
                assert!(work > 0, "trial {i}");
                assert_eq!(out.corner_edges.len(), out.corner_verts.len(), "trial {i}");
                assert!(
                    out.positions.iter().flatten().all(|x| x.is_finite()),
                    "trial {i}"
                );
                let paid = next() as usize % (2 * work);
                let due = work.saturating_sub(paid);
                let spare = next() as usize % 64;
                let mut left = due + spare;
                let again = bm_bevel::apply(&fan, &settings, None, None, paid, &mut left)
                    .context("declined paid fan")?;
                assert_eq!(left, spare, "trial {i}: charge");
                assert_eq!(again.positions, out.positions, "trial {i}");
                assert_eq!(again.corner_verts, out.corner_verts, "trial {i}");
                assert_eq!(again.edges, out.edges, "trial {i}");
                assert_eq!(again.face_offsets, out.face_offsets, "trial {i}");
                if due > 0 {
                    let short = next() as usize % due;
                    let mut left = short;
                    assert!(
                        bm_bevel::apply(&fan, &settings, None, None, paid, &mut left).is_none(),
                        "trial {i}: short budget"
                    );
                    assert!(left <= short, "trial {i}");
                }
            }
            Ok(())
        }

        // Blender picks the face that an odd strip along a UV seam copies
        // its material from (`choose_rep_face`) by, in order: UV component,
        // selected before unselected, lower material, then the z, x, y of
        // the face centre. Model: a cuboid unwrapped as a cross (four sides
        // in a row, top and bottom on the first side) is one UV component
        // with seven seams. Beveled with one segment every new vertex lies
        // in one original face, so a face with vertices in two of them is
        // the strip of their edge; on a seam its material is that of the
        // smaller of the two keys (unselected, material, z, x, y).
        #[test]
        fn p_pc_53_strip_faces_take_the_selected_representative() -> Result<()> {
            for i in 0..TRIALS {
                let mut next = rng(i);
                let half = [
                    0.3 + unit(&mut next),
                    0.3 + unit(&mut next),
                    0.3 + unit(&mut next),
                ];
                let width = 0.25 * half[0].min(half[1]).min(half[2]) * (0.2 + unit(&mut next));
                let positions = (0..8)
                    .map(|v| [0, 1, 2].map(|a| if v >> a & 1 == 1 { half[a] } else { -half[a] }))
                    .collect();
                let faces = [
                    vec![0, 4, 6, 2],
                    vec![1, 3, 7, 5],
                    vec![0, 1, 5, 4],
                    vec![2, 6, 7, 3],
                    vec![0, 2, 3, 1],
                    vec![4, 5, 7, 6],
                ];
                let mut cage = polygons(positions, &faces)?;
                cage.material_indices = (0..6).map(|_| (next() % 3) as i32).collect();
                let selected: Vec<bool> = (0..6).map(|_| next().is_multiple_of(2)).collect();
                let [hx, hy, hz] = half;
                let (third, fourth) = (2. * hx + 2. * hy, 2. * hx + 2. * hy + 2. * hx);
                cage.uvs = faces
                    .iter()
                    .enumerate()
                    .flat_map(|(f, face)| {
                        face.iter().map(move |&v| {
                            let [x, y, z] =
                                [0, 1, 2].map(|a| if v >> a & 1 == 1 { half[a] } else { -half[a] });
                            match f {
                                2 => [x + hx, z],
                                1 => [2. * hx + (y + hy), z],
                                3 => [third + (hx - x), z],
                                0 => [fourth + (hy - y), z],
                                5 => [x + hx, hz + (y + hy)],
                                _ => [x + hx, -hz - (y + hy)],
                            }
                        })
                    })
                    .collect();
                let joined = [[1, 2], [1, 3], [0, 3], [2, 5], [2, 4]];
                let out = bm_bevel::apply(
                    &cage,
                    &params(width, 1, Limit::None, false),
                    None,
                    Some(&selected),
                    0,
                    &mut { BUDGET },
                )
                .context("declined cuboid")?;
                // Face f is the side `f % 2` of axis `f / 2`.
                let key = |f: usize| {
                    let centre = if f % 2 == 1 {
                        half[f / 2]
                    } else {
                        -half[f / 2]
                    };
                    let at = |axis: usize| if f / 2 == axis { centre } else { 0. };
                    (
                        !selected[f],
                        cage.material_indices[f],
                        [at(2), at(0), at(1)].map(f32::to_bits).map(|b| {
                            // Order the bits as the floats.
                            if b >> 31 == 1 { !b } else { b | 1 << 31 }
                        }),
                    )
                };
                let mut strips = 0;
                for (face, w) in out.face_offsets.windows(2).enumerate() {
                    let mut sides: Vec<usize> = out.corner_verts[w[0] as usize..w[1] as usize]
                        .iter()
                        .flat_map(|&v| {
                            let p = out.positions[v as usize];
                            (0..6).filter(move |&f| {
                                let plane = if f % 2 == 1 {
                                    half[f / 2]
                                } else {
                                    -half[f / 2]
                                };
                                (p[f / 2] - plane).abs() < 1e-5
                            })
                        })
                        .collect();
                    sides.sort_unstable();
                    sides.dedup();
                    let expected = match sides[..] {
                        [own] => own,
                        [a, b] if !joined.contains(&[a, b]) => {
                            strips += 1;
                            if key(a) < key(b) { a } else { b }
                        }
                        _ => continue,
                    };
                    assert_eq!(
                        out.material_indices[face], cage.material_indices[expected],
                        "trial {i}: face {face} between {sides:?}"
                    );
                }
                assert_eq!(strips, 7, "trial {i}");
            }
            Ok(())
        }

        // `Mesh::vert_normals`, which the bevel reads, mixes the corner
        // normals back to the vertices when the mesh has custom normals on
        // its corners. Model, in double precision: the apex of a smooth
        // pyramid whose two opposite ridges are sharp has two fans of two
        // faces; each fan normal is the angle-weighted sum of its face
        // normals, normalized, and the vertex normal is the angle-weighted
        // sum of the fan normals. Without the layer it is the angle-weighted
        // sum of the face normals, and with float corner normals that of
        // those.
        #[test]
        fn p_pc_53_vertex_normals_mix_custom_corner_normals() -> Result<()> {
            use glam::DVec3;
            for i in 0..TRIALS {
                let mut next = rng(i);
                let mut positions = vec![[
                    0.6 * (unit(&mut next) - 0.5),
                    0.6 * (unit(&mut next) - 0.5),
                    0.3 + unit(&mut next),
                ]];
                for k in 0..4 {
                    let a = PI / 2. * (k as f32 + 0.6 * (unit(&mut next) - 0.5));
                    let r = 0.6 + unit(&mut next);
                    positions.push([r * a.cos(), r * a.sin(), 0.2 * (unit(&mut next) - 0.5)]);
                }
                let mut faces: Vec<Vec<i32>> =
                    (0..4).map(|k| vec![0, 1 + k, 1 + (k + 1) % 4]).collect();
                faces.push(vec![4, 3, 2, 1]);
                let mut cage = polygons(positions.clone(), &faces)?;
                cage.sharp_face = vec![false; 5];
                cage.sharp_edge = cage
                    .edges
                    .iter()
                    .map(|e| e.contains(&0) && (e.contains(&1) || e.contains(&3)))
                    .collect();
                let p = |v: usize| DVec3::from_array(positions[v].map(f64::from));
                let side = |k: usize| {
                    let (a, b) = (p(1 + k) - p(0), p(1 + (k + 1) % 4) - p(0));
                    (a.angle_between(b), a.cross(b).normalize())
                };
                let fan = |k: usize| {
                    let ((a0, n0), (a1, n1)) = (side(k), side(k + 1));
                    (a0 + a1) * (a0 * n0 + a1 * n1).normalize()
                };
                let near = |got: [f32; 3], want: DVec3, what: &str| {
                    let got = DVec3::from_array(got.map(f64::from));
                    assert!(
                        (got - want.normalize()).length() < 1e-3,
                        "trial {i}: {what} {got} vs {}",
                        want.normalize()
                    );
                };

                let plain = weighted_geometry::vertex_normals(&cage).context("plain")?;
                near(
                    plain[0],
                    (0..4).map(|k| side(k).0 * side(k).1).sum(),
                    "plain",
                );

                cage.custom_normals = Some(ba_blend::mesh::CustomNormals::Encoded(
                    ba_blend::mesh::MeshDomain::Corner,
                    vec![[0, 0]; 16],
                ));
                let mixed = weighted_geometry::vertex_normals(&cage).context("short pairs")?;
                near(mixed[0], fan(0) + fan(2), "fans");

                let free: Vec<[f32; 3]> = (0..16)
                    .map(|_| {
                        let v = glam::Vec3::new(
                            unit(&mut next) - 0.5,
                            unit(&mut next) - 0.5,
                            0.2 + unit(&mut next),
                        );
                        v.normalize().to_array()
                    })
                    .collect();
                cage.custom_normals = Some(ba_blend::mesh::CustomNormals::Float(
                    ba_blend::mesh::MeshDomain::Corner,
                    free.clone(),
                ));
                let float = weighted_geometry::vertex_normals(&cage).context("float")?;
                // The apex is the first corner of each side.
                near(
                    float[0],
                    (0..4)
                        .map(|k| side(k).0 * DVec3::from_array(free[3 * k].map(f64::from)))
                        .sum(),
                    "float corners",
                );

                // A float layer on another domain is not carried.
                cage.custom_normals = Some(ba_blend::mesh::CustomNormals::Float(
                    ba_blend::mesh::MeshDomain::Point,
                    vec![[0., 0., 1.]; 5],
                ));
                assert!(
                    weighted_geometry::vertex_normals(&cage).is_none(),
                    "trial {i}"
                );
            }
            Ok(())
        }

        // A consumer of Blender's element order gets, through an array or a
        // solidify, the authored edges with their sharp flags (and through
        // the solidify the face selection), or a decline: never edges
        // numbered by face traversal. Model: the array repeats the edge
        // list and its flags per copy, loose edges included, and can do so
        // only while the edges do not outnumber the corners; the shell has
        // the edges and flags twice, then unflagged rim edges, and the
        // faces twice, then per boundary edge a rim face that takes the
        // flag of the one face on that edge.
        #[test]
        fn p_pc_53_ordered_steps_keep_edge_flags_or_decline() -> Result<()> {
            for i in 0..TRIALS {
                let mut next = rng(i);
                let (w, h) = (1 + (next() % 3) as i32, 1 + (next() % 3) as i32);
                let mut positions = Vec::new();
                for y in 0..=h {
                    for x in 0..=w {
                        positions.push([x as f32, y as f32, 0.2 * unit(&mut next)]);
                    }
                }
                let mut faces = Vec::new();
                for y in 0..h {
                    for x in 0..w {
                        let a = y * (w + 1) + x;
                        faces.push(vec![a, a + 1, a + w + 2, a + w + 1]);
                    }
                }
                let mut cage = polygons(positions, &faces)?;
                shuffle_edges(&mut cage, &mut next);
                let flag = |next: &mut dyn FnMut() -> u32, n: usize| -> Vec<bool> {
                    (0..n).map(|_| next().is_multiple_of(3)).collect()
                };
                let n = cage.positions.len() as i32;
                let sharp = |m: &Mesh, e: usize| m.sharp_edge.get(e).copied().unwrap_or(false);

                // Solidify, on the grid without loose edges.
                let mut shell = cage.clone();
                shell.sharp_edge = flag(&mut next, shell.edges.len());
                let chosen = flag(&mut next, faces.len());
                let mut carried = chosen.clone();
                let step = Step::Shell {
                    op: Solidify {
                        thickness: 0.05 + 0.1 * unit(&mut next),
                        offset: 0.,
                        rim: true,
                    },
                    even: false,
                    flip: false,
                };
                let out = evaluate_ordered(&shell, &[step], &mut { BUDGET }, Some(&mut carried))?;
                let count = shell.edges.len();
                for e in 0..count {
                    assert_eq!(out.edges[e], shell.edges[e], "trial {i}");
                    assert_eq!(
                        out.edges[count + e],
                        shell.edges[e].map(|v| v + n),
                        "trial {i}"
                    );
                    assert_eq!(sharp(&out, e), shell.sharp_edge[e], "trial {i}");
                    assert_eq!(sharp(&out, count + e), shell.sharp_edge[e], "trial {i}");
                }
                assert!(
                    (2 * count..out.edges.len()).all(|e| !sharp(&out, e)),
                    "trial {i}"
                );
                assert_eq!(carried.len(), out.face_count(), "trial {i}");
                assert!(out.face_count() > 2 * faces.len(), "trial {i}: no rim");
                for (f, &on) in carried.iter().enumerate() {
                    let expected = if f < 2 * faces.len() {
                        chosen[f % faces.len()]
                    } else {
                        let rim = out.face_verts(f).context("rim face")?;
                        let outer: Vec<i32> = rim.iter().copied().filter(|&v| v < n).collect();
                        let owner = faces
                            .iter()
                            .position(|face| outer.iter().all(|v| face.contains(v)))
                            .context("rim face without a source face")?;
                        chosen[owner]
                    };
                    assert_eq!(on, expected, "trial {i}: face {f}");
                }

                // Array, with loose diagonals that may outnumber the corners.
                for (q, face) in faces.iter().enumerate() {
                    if (i + q).is_multiple_of(2) {
                        cage.edges.push([face[0], face[2]]);
                    }
                }
                if !i.is_multiple_of(4) {
                    cage.sharp_edge = flag(&mut next, cage.edges.len());
                }
                let count = cage.edges.len();
                let loose = count > cage.corner_verts.len();
                let copies = 2 + next() % 3;
                let array = ba_geonodes_gpu::Array {
                    count: copies,
                    constant: Vec3::new(w as f32 + 0.5 + unit(&mut next), unit(&mut next), 0.),
                    relative: Vec3::ZERO,
                    object: glam::Mat4::IDENTITY,
                    merge: None,
                };
                let step = Step::Geometry(Modifier::Array(array), None);
                match evaluate_ordered(&cage, &[step], &mut { BUDGET }, None) {
                    Err(_) => assert!(loose, "trial {i}: declined a replayable edge list"),
                    Ok(out) => {
                        assert!(!loose, "trial {i}: edges numbered by face traversal");
                        assert_eq!(out.edges.len(), count * copies as usize, "trial {i}");
                        for (e, edge) in out.edges.iter().enumerate() {
                            let copy = (e / count) as i32;
                            assert_eq!(*edge, cage.edges[e % count].map(|v| v + copy * n));
                            assert_eq!(sharp(&out, e), sharp(&cage, e % count), "trial {i}");
                        }
                    }
                }
            }
            Ok(())
        }
        // Blender's glTF exporter runs np.round(normals, 4) on float32 and
        // divides by the float32 length, so corners whose normals agree to
        // four decimals become one vertex. Model: float32 multiply, rint to
        // even and divide carried out exactly in f64, then the f32 length.
        #[test]
        fn p_pc_53_export_normals_round_like_the_gltf_exporter() {
            for i in 0..TRIALS {
                let mut next = rng(i);
                let mut normals = Vec::new();
                for _ in 0..32 {
                    let v = Vec3::new(
                        unit(&mut next) - 0.5,
                        unit(&mut next) - 0.5,
                        unit(&mut next) - 0.5,
                    );
                    let n = v.normalize_or_zero();
                    normals.push(n.to_array());
                    // A neighbour a few float steps away, as two faces that
                    // are coplanar up to roundoff have.
                    normals.push((n + Vec3::splat(3e-7 * unit(&mut next))).to_array());
                }
                normals.push([0.; 3]);
                let mut scene = ba_scene_graph::Scene::default();
                scene.meshes.insert(
                    [1; 16],
                    RenderMesh {
                        normals: normals.clone(),
                        ..RenderMesh::default()
                    },
                );
                viewport_export::round_normals(&mut scene);
                let rounded = &scene.meshes[&[1; 16]].normals;
                let digit = |x: f32| ((f64::from(x) * 1e4) as f32).round_ties_even();
                for (k, (source, out)) in normals.iter().zip(rounded).enumerate() {
                    let r = source.map(|x| (f64::from(digit(x)) / 1e4) as f32);
                    let length = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
                    let expected = if length == 0. {
                        [0., 0., 1.]
                    } else {
                        r.map(|x| x / length)
                    };
                    assert_eq!(
                        out.map(f32::to_bits),
                        expected.map(f32::to_bits),
                        "trial {i}"
                    );
                    if k % 2 == 1 && source.map(digit) == normals[k - 1].map(digit) {
                        let twin = rounded[k - 1];
                        assert_eq!(out.map(f32::to_bits), twin.map(f32::to_bits), "trial {i}");
                    }
                }
            }
        }
    }

    mod p_pc_55_nodes_mask {
        use super::super::super::*;
        use ba_blend::material::{Link, Node, NodeTree, Socket, SocketValue};
        use mesh_nodes::{Attr, Data, Domain, Geo, Storage};
        use nodes_mesh::{Field, Scalar};
        use std::collections::{BTreeMap, BTreeSet};
        use std::rc::Rc;

        const TRIALS: usize = 1024;

        fn rng(seed: usize) -> impl FnMut() -> u32 {
            let mut s = (seed as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            move || {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 32) as u32
            }
        }

        fn unit(next: &mut impl FnMut() -> u32) -> f32 {
            (next() % 4096) as f32 / 4096.
        }

        fn affine(p: [f32; 3]) -> f32 {
            0.25 + 0.5 * p[0] - 0.125 * p[1] + 2.0 * p[2]
        }

        fn faces(geo: &Geo) -> Vec<Vec<i32>> {
            (0..geo.face_count())
                .map(|f| geo.corner_verts[geo.face(f)].to_vec())
                .collect()
        }

        // A jittered grid whose cells become quads, triangle pairs or
        // hexagons, with edges in a shuffled order and direction.
        fn mesh(next: &mut impl FnMut() -> u32) -> Geo {
            let (w, h) = (1 + (next() % 4) as usize, 1 + (next() % 3) as usize);
            let mut geo = Geo {
                complete: true,
                ..Geo::default()
            };
            for y in 0..=h {
                for x in 0..=w {
                    geo.positions.push([
                        x as f32 + 0.25 * unit(next),
                        y as f32 + 0.25 * unit(next),
                        0.5 * unit(next),
                    ]);
                }
            }
            let at = |x: usize, y: usize| (y * (w + 1) + x) as i32;
            let mut list: Vec<Vec<i32>> = Vec::new();
            for y in 0..h {
                let mut x = 0;
                while x < w {
                    let quad = vec![at(x, y), at(x + 1, y), at(x + 1, y + 1), at(x, y + 1)];
                    match next() % 6 {
                        0 if x + 1 < w => {
                            list.push(vec![
                                at(x, y),
                                at(x + 1, y),
                                at(x + 2, y),
                                at(x + 2, y + 1),
                                at(x + 1, y + 1),
                                at(x, y + 1),
                            ]);
                            x += 1;
                        }
                        1 => {
                            list.push(vec![quad[0], quad[1], quad[2]]);
                            list.push(vec![quad[0], quad[2], quad[3]]);
                        }
                        _ => list.push(quad),
                    }
                    x += 1;
                }
            }
            let mut edges = BTreeSet::new();
            for face in &mut list {
                let turn = next() as usize % face.len();
                face.rotate_left(turn);
                for i in 0..face.len() {
                    let (a, b) = (face[i], face[(i + 1) % face.len()]);
                    edges.insert((a.min(b), a.max(b)));
                }
            }
            let mut edges: Vec<[i32; 2]> = edges.into_iter().map(|(a, b)| [a, b]).collect();
            for i in (1..edges.len()).rev() {
                edges.swap(i, next() as usize % (i + 1));
            }
            for edge in &mut edges {
                if next().is_multiple_of(2) {
                    edge.swap(0, 1);
                }
            }
            let index: BTreeMap<(i32, i32), i32> = edges
                .iter()
                .enumerate()
                .map(|(i, e)| ((e[0].min(e[1]), e[0].max(e[1])), i as i32))
                .collect();
            geo.edges = edges;
            geo.face_offsets.push(0);
            for face in &list {
                for i in 0..face.len() {
                    let (a, b) = (face[i], face[(i + 1) % face.len()]);
                    geo.corner_verts.push(a);
                    geo.corner_edges.push(index[&(a.min(b), a.max(b))]);
                }
                geo.face_offsets.push(geo.corner_verts.len() as i32);
            }
            let verts = geo.positions.len();
            geo.attrs = vec![
                Attr {
                    name: "f".into(),
                    domain: Domain::Point,
                    data: Data::Float(geo.positions.iter().map(|&p| affine(p)).collect()),
                    storage: Storage::Array,
                },
                Attr {
                    name: "i".into(),
                    domain: Domain::Point,
                    data: Data::Int((0..verts).map(|_| (next() % 5) as i32).collect()),
                    storage: Storage::Array,
                },
                Attr {
                    name: "b".into(),
                    domain: Domain::Face,
                    data: Data::Bool((0..list.len()).map(|_| next().is_multiple_of(2)).collect()),
                    storage: Storage::Array,
                },
                Attr {
                    name: "e".into(),
                    domain: Domain::Edge,
                    data: Data::Float((0..geo.edges.len()).map(|_| unit(next)).collect()),
                    storage: Storage::Array,
                },
            ];
            geo.groups = vec!["g".into()];
            geo.weights = geo
                .positions
                .iter()
                .map(|&p| vec![(0, affine(p) + 2.0)])
                .collect();
            geo
        }

        fn column<'a>(geo: &'a Geo, name: &str) -> &'a Data {
            &geo.attr(name).unwrap().data
        }

        fn close(a: [f32; 3], b: [f64; 3], tolerance: f64) -> bool {
            (0..3).all(|k| (f64::from(a[k]) - b[k]).abs() <= tolerance)
        }

        fn wide(p: [f32; 3]) -> [f64; 3] {
            p.map(f64::from)
        }

        // Each corner's edge joins the corner's vertex to the next one.
        fn check_topology(geo: &Geo) {
            for f in 0..geo.face_count() {
                let range = geo.face(f);
                let n = range.len();
                for i in 0..n {
                    let a = geo.corner_verts[range.start + i];
                    let b = geo.corner_verts[range.start + (i + 1) % n];
                    let edge = geo.edges[geo.corner_edges[range.start + i] as usize];
                    assert!(edge == [a, b] || edge == [b, a]);
                }
            }
        }

        fn area_vector(positions: &[[f32; 3]], verts: &[i32]) -> [f64; 3] {
            let mut sum = [0.0f64; 3];
            for i in 0..verts.len() {
                let a = wide(positions[verts[i] as usize]);
                let b = wide(positions[verts[(i + 1) % verts.len()] as usize]);
                sum[0] += a[1] * b[2] - a[2] * b[1];
                sum[1] += a[2] * b[0] - a[0] * b[2];
                sum[2] += a[0] * b[1] - a[1] * b[0];
            }
            sum
        }

        // Subdivide Mesh: coarse vertices first, then the points along each
        // coarse edge from its first to its second vertex, then each face's
        // interior (a quad's rows of its bilinear grid, an n-gon's center
        // first). Sub-faces tile their coarse face with its orientation, and
        // linear point data stays linear.
        #[test]
        fn p_pc_55_simple_subdivision_order_and_interpolation() -> Result<()> {
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let geo = mesh(&mut next);
                let level = 1 + next() % 3;
                let out = mesh_subdiv::subdivide(&geo, level, &mut { usize::MAX })?;
                let res = (1usize << level) + 1;
                let ngon = (res >> 1) + 1;
                let coarse = faces(&geo);
                let (v, e) = (geo.positions.len(), geo.edges.len());
                let inner = |n: usize| {
                    if n == 4 {
                        (res - 2) * (res - 2)
                    } else {
                        1 + n * (ngon - 2) * (ngon - 1)
                    }
                };
                let pieces = |n: usize| {
                    if n == 4 {
                        (res - 1) * (res - 1)
                    } else {
                        n * (ngon - 1) * (ngon - 1)
                    }
                };
                let verts =
                    v + e * (res - 2) + coarse.iter().map(|f| inner(f.len())).sum::<usize>();
                let count = coarse.iter().map(|f| pieces(f.len())).sum::<usize>();
                assert_eq!(out.positions.len(), verts, "seed {seed}");
                assert_eq!(out.face_count(), count, "seed {seed}");
                assert_eq!(
                    out.edges.len() + v + coarse.len(),
                    verts + count + e,
                    "seed {seed}"
                );
                check_topology(&out);
                assert_eq!(&out.positions[..v], &geo.positions[..], "seed {seed}");
                for (i, edge) in geo.edges.iter().enumerate() {
                    let (a, b) = (
                        wide(geo.positions[edge[0] as usize]),
                        wide(geo.positions[edge[1] as usize]),
                    );
                    for k in 0..res - 2 {
                        let t = (k + 1) as f64 / (res - 1) as f64;
                        let expected = [0, 1, 2].map(|c| a[c] * (1.0 - t) + b[c] * t);
                        assert!(
                            close(out.positions[v + i * (res - 2) + k], expected, 1e-5),
                            "seed {seed} edge {i}"
                        );
                    }
                }
                let (mut vertex, mut face) = (v + e * (res - 2), 0);
                for corners in &coarse {
                    let p: Vec<[f64; 3]> = corners
                        .iter()
                        .map(|&i| wide(geo.positions[i as usize]))
                        .collect();
                    if corners.len() == 4 {
                        for y in 1..res - 1 {
                            for x in 1..res - 1 {
                                let (s, t) =
                                    (x as f64 / (res - 1) as f64, y as f64 / (res - 1) as f64);
                                let expected = [0, 1, 2].map(|c| {
                                    p[0][c] * (1.0 - s) * (1.0 - t)
                                        + p[1][c] * s * (1.0 - t)
                                        + p[2][c] * s * t
                                        + p[3][c] * (1.0 - s) * t
                                });
                                let index = vertex + (y - 1) * (res - 2) + (x - 1);
                                assert!(close(out.positions[index], expected, 1e-5), "seed {seed}");
                            }
                        }
                    } else {
                        let n = p.len() as f64;
                        let center = [0, 1, 2].map(|c| p.iter().map(|q| q[c]).sum::<f64>() / n);
                        assert!(close(out.positions[vertex], center, 1e-5), "seed {seed}");
                    }
                    let mut sum = [0.0f64; 3];
                    for f in face..face + pieces(corners.len()) {
                        assert_eq!(out.face(f).len(), 4);
                        let part = area_vector(&out.positions, &out.corner_verts[out.face(f)]);
                        sum = [0, 1, 2].map(|c| sum[c] + part[c]);
                    }
                    let whole = area_vector(&geo.positions, corners);
                    assert!(
                        (0..3).all(|c| (sum[c] - whole[c]).abs() <= 1e-4),
                        "seed {seed}"
                    );
                    vertex += inner(corners.len());
                    face += pieces(corners.len());
                }
                let Data::Float(values) = column(&out, "f") else {
                    panic!("float attribute");
                };
                for (i, &p) in out.positions.iter().enumerate() {
                    assert!((values[i] - affine(p)).abs() <= 1e-4, "seed {seed}");
                    let [(0, weight)] = out.weights[i][..] else {
                        panic!("one vertex group");
                    };
                    assert!((weight - affine(p) - 2.0).abs() <= 1e-4, "seed {seed}");
                }
                let (Data::Int(parts), Data::Int(source)) = (column(&out, "i"), column(&geo, "i"))
                else {
                    panic!("integer attribute");
                };
                assert_eq!(&parts[..v], &source[..], "seed {seed}");
                let (Data::Bool(flags), Data::Bool(source)) =
                    (column(&out, "b"), column(&geo, "b"))
                else {
                    panic!("boolean attribute");
                };
                let mut face = 0;
                for (f, corners) in coarse.iter().enumerate() {
                    for _ in 0..pieces(corners.len()) {
                        assert_eq!(flags[face], source[f], "seed {seed}");
                        face += 1;
                    }
                }
            }
            Ok(())
        }

        // Delete/Separate Geometry: kept elements stay in their order, a face
        // selection keeps exactly the vertices and edges its faces use, and a
        // point selection keeps the edges and faces whose vertices all remain.
        #[test]
        fn p_pc_55_selection_copies_keep_order_and_attributes() -> Result<()> {
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let geo = mesh(&mut next);
                let by_face = next().is_multiple_of(2);
                let domain = if by_face { Domain::Face } else { Domain::Point };
                let selection: Vec<bool> = (0..geo.domain_size(domain))
                    .map(|_| !next().is_multiple_of(3))
                    .collect();
                let all = faces(&geo);
                let keep_face: Vec<usize> = (0..all.len())
                    .filter(|&f| {
                        if by_face {
                            selection[f]
                        } else {
                            all[f].iter().all(|&v| selection[v as usize])
                        }
                    })
                    .collect();
                let keep_vert: Vec<usize> = (0..geo.positions.len())
                    .filter(|&v| {
                        if by_face {
                            keep_face.iter().any(|&f| all[f].contains(&(v as i32)))
                        } else {
                            selection[v]
                        }
                    })
                    .collect();
                let keep_edge: Vec<usize> = (0..geo.edges.len())
                    .filter(|&e| {
                        if by_face {
                            keep_face
                                .iter()
                                .any(|&f| geo.corner_edges[geo.face(f)].contains(&(e as i32)))
                        } else {
                            geo.edges[e].iter().all(|&v| selection[v as usize])
                        }
                    })
                    .collect();
                let out = match geo.copy_selection(&selection, domain, &mut { usize::MAX })? {
                    mesh_nodes::Kept::Nothing => None,
                    mesh_nodes::Kept::Everything => Some(geo.clone()),
                    mesh_nodes::Kept::Part(part) => Some(*part),
                };
                if keep_vert.is_empty() {
                    assert!(out.is_none(), "seed {seed}");
                    continue;
                }
                let out = out.unwrap();
                check_topology(&out);
                let new = |v: i32| keep_vert.iter().position(|&k| k == v as usize).unwrap() as i32;
                assert_eq!(
                    out.positions,
                    keep_vert
                        .iter()
                        .map(|&v| geo.positions[v])
                        .collect::<Vec<_>>(),
                    "seed {seed}"
                );
                assert_eq!(
                    out.edges,
                    keep_edge
                        .iter()
                        .map(|&e| geo.edges[e].map(new))
                        .collect::<Vec<_>>(),
                    "seed {seed}"
                );
                assert_eq!(
                    faces(&out),
                    keep_face
                        .iter()
                        .map(|&f| all[f].iter().map(|&v| new(v)).collect::<Vec<_>>())
                        .collect::<Vec<_>>(),
                    "seed {seed}"
                );
                assert_eq!(column(&out, "f"), &column(&geo, "f").gather(&keep_vert));
                assert_eq!(column(&out, "e"), &column(&geo, "e").gather(&keep_edge));
                assert_eq!(column(&out, "b"), &column(&geo, "b").gather(&keep_face));
                assert_eq!(
                    out.weights,
                    keep_vert
                        .iter()
                        .map(|&v| geo.weights[v].clone())
                        .collect::<Vec<_>>()
                );
            }
            Ok(())
        }

        // Extrude Mesh (faces, not individual): vertices on an edge with one
        // selected face are duplicated in boundary-edge order, then those on
        // edges between selected faces that also touch an unselected one.
        // Selected faces move to the copies, every boundary edge gets one
        // side quad wound against its selected face, and each moved vertex
        // is offset by the mean offset of its selected faces.
        #[test]
        fn p_pc_55_face_region_extrusion_order_and_offsets() -> Result<()> {
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let geo = mesh(&mut next);
                let all = faces(&geo);
                let selection: Vec<bool> =
                    (0..all.len()).map(|_| !next().is_multiple_of(3)).collect();
                let offsets: Vec<[f32; 3]> = (0..all.len())
                    .map(|_| {
                        [
                            unit(&mut next) - 0.5,
                            unit(&mut next) - 0.5,
                            unit(&mut next),
                        ]
                    })
                    .collect();
                let mut geo = geo;
                let sharp: Vec<bool> = (0..geo.edges.len())
                    .map(|_| next().is_multiple_of(3))
                    .collect();
                geo.set_attr("s", Domain::Edge, Data::Bool(sharp.clone()), Storage::Array);
                let mut out = geo.clone();
                out.extrude_face_regions(
                    &selection,
                    &offsets,
                    false,
                    Some("top"),
                    Some("side"),
                    &mut { usize::MAX },
                )?;
                if !selection.contains(&true) {
                    assert_eq!(out, geo, "seed {seed}");
                    continue;
                }
                check_topology(&out);
                let users = |e: usize, wanted: bool| {
                    (0..all.len())
                        .filter(|&f| {
                            selection[f] == wanted
                                && geo.corner_edges[geo.face(f)].contains(&(e as i32))
                        })
                        .count()
                };
                let mut copies: Vec<i32> = Vec::new();
                let mut boundary = Vec::new();
                for (e, edge) in geo.edges.iter().enumerate() {
                    if users(e, true) == 1 {
                        boundary.push(e);
                        for v in edge {
                            if !copies.contains(v) {
                                copies.push(*v);
                            }
                        }
                    }
                }
                let connected = copies.len();
                for (e, edge) in geo.edges.iter().enumerate() {
                    if users(e, true) > 1 && users(e, false) > 0 {
                        for v in edge {
                            if !copies.contains(v) {
                                copies.push(*v);
                            }
                        }
                    }
                }
                let v = geo.positions.len();
                let copy = |vert: i32| {
                    copies
                        .iter()
                        .position(|&c| c == vert)
                        .map_or(vert, |i| (v + i) as i32)
                };
                assert_eq!(out.positions.len(), v + copies.len(), "seed {seed}");
                assert_eq!(out.face_count(), all.len() + boundary.len(), "seed {seed}");
                let new_faces = faces(&out);
                for (f, face) in all.iter().enumerate() {
                    let expected: Vec<i32> = if selection[f] {
                        face.iter().map(|&vert| copy(vert)).collect()
                    } else {
                        face.clone()
                    };
                    assert_eq!(new_faces[f], expected, "seed {seed}");
                }
                for vert in 0..v {
                    let touching: Vec<usize> = (0..all.len())
                        .filter(|&f| selection[f] && all[f].contains(&(vert as i32)))
                        .collect();
                    let target = copy(vert as i32) as usize;
                    if target != vert || touching.is_empty() {
                        assert_eq!(out.positions[vert], geo.positions[vert], "seed {seed}");
                    }
                    if touching.is_empty() {
                        continue;
                    }
                    let base = wide(geo.positions[vert]);
                    let expected = [0, 1, 2].map(|c| {
                        base[c]
                            + touching
                                .iter()
                                .map(|&f| f64::from(offsets[f][c]))
                                .sum::<f64>()
                                / touching.len() as f64
                    });
                    assert!(close(out.positions[target], expected, 1e-5), "seed {seed}");
                }
                for (i, &e) in boundary.iter().enumerate() {
                    let side = &new_faces[all.len() + i];
                    let [a, b] = geo.edges[e];
                    let mut sorted = side.clone();
                    sorted.sort_unstable();
                    let mut expected = vec![a, b, copy(a), copy(b)];
                    expected.sort_unstable();
                    assert_eq!(sorted, expected, "seed {seed}");
                    let owner = (0..all.len())
                        .find(|&f| {
                            selection[f] && geo.corner_edges[geo.face(f)].contains(&(e as i32))
                        })
                        .unwrap();
                    let top = &new_faces[owner];
                    let directed = |face: &[i32], from: i32, to: i32| {
                        (0..face.len()).any(|k| face[k] == from && face[(k + 1) % face.len()] == to)
                    };
                    let forward = directed(top, copy(a), copy(b));
                    assert!(forward || directed(top, copy(b), copy(a)), "seed {seed}");
                    assert_eq!(directed(side, copy(b), copy(a)), forward, "seed {seed}");
                }
                assert_eq!(
                    out.edges.len(),
                    geo.edges.len()
                        + connected
                        + boundary.len()
                        + (0..geo.edges.len())
                            .filter(|&e| users(e, true) > 1 && users(e, false) > 0)
                            .count(),
                    "seed {seed}"
                );
                let Data::Bool(flags) = column(&out, "s") else {
                    panic!("boolean edge attribute");
                };
                for (i, &copy) in copies.iter().enumerate().take(connected) {
                    assert_eq!(
                        out.edges[geo.edges.len() + i],
                        [copy, (v + i) as i32],
                        "seed {seed}"
                    );
                    // A connecting edge is set when any boundary edge at
                    // its vertex is.
                    assert_eq!(
                        flags[geo.edges.len() + i],
                        boundary
                            .iter()
                            .any(|&e| sharp[e] && geo.edges[e].contains(&copy)),
                        "seed {seed}"
                    );
                }
                let (Data::Bool(top), Data::Bool(side)) =
                    (column(&out, "top"), column(&out, "side"))
                else {
                    panic!("boolean outputs");
                };
                for f in 0..out.face_count() {
                    assert_eq!(top[f], f < all.len() && selection[f], "seed {seed}");
                    assert_eq!(side[f], f >= all.len(), "seed {seed}");
                }
                let Data::Float(values) = column(&out, "f") else {
                    panic!("float attribute");
                };
                for (i, &source) in copies.iter().enumerate() {
                    assert_eq!(values[v + i], values[source as usize], "seed {seed}");
                    assert_eq!(
                        out.weights[v + i],
                        geo.weights[source as usize],
                        "seed {seed}"
                    );
                }
            }
            Ok(())
        }

        // Fields: Math comparisons and safe operations, Map Range modes, and
        // point data read on faces (mean; integers round half away from
        // zero; booleans need every vertex).
        #[test]
        fn p_pc_55_fields_follow_blender_math_and_domain_rules() -> Result<()> {
            let float = |v: f32| Rc::new(Field::Const(Scalar::Float(v)));
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let mut geo = mesh(&mut next);
                let flags: Vec<bool> = (0..geo.positions.len())
                    .map(|_| !next().is_multiple_of(4))
                    .collect();
                geo.set_attr(
                    "p",
                    Domain::Point,
                    Data::Bool(flags.clone()),
                    Storage::Array,
                );
                let all = faces(&geo);
                let named = |name: &str, kind| Rc::new(Field::Attribute(name.into(), kind));
                let value = named("f", mesh_nodes::Kind::Float);
                let (a, b, c) = (
                    4.0 * unit(&mut next) - 2.0,
                    4.0 * unit(&mut next) - 2.0,
                    0.5 * unit(&mut next),
                );
                let mean = |f: usize| {
                    all[f]
                        .iter()
                        .map(|&v| f64::from(affine(geo.positions[v as usize])))
                        .sum::<f64>()
                        / all[f].len() as f64
                };
                let eval = |field: Field| -> Result<Vec<f32>> {
                    match &*nodes_mesh::evaluate_field(&geo, Domain::Face, &Rc::new(field), &mut {
                        usize::MAX
                    })? {
                        Data::Float(v) => Ok(v.clone()),
                        _ => anyhow::bail!("float field"),
                    }
                };
                let on_faces = eval(Field::Math(0, false, vec![value.clone(), float(0.0)]))?;
                for (f, &value) in on_faces.iter().enumerate() {
                    assert!((f64::from(value) - mean(f)).abs() <= 1e-5, "seed {seed}");
                }
                let math = |op: i32, args: &[f32]| -> Result<f32> {
                    let fields = args.iter().map(|&v| float(v)).collect();
                    Ok(eval(Field::Math(op, false, fields))?[0])
                };
                assert_eq!(
                    math(35, &[a, b, c])?,
                    f32::from(u8::from((a - b).abs() <= c.max(f32::EPSILON)))
                );
                assert_eq!(math(15, &[a, b])?, f32::from(u8::from(a < b)));
                assert_eq!(math(16, &[a, b])?, f32::from(u8::from(a > b)));
                assert_eq!(math(3, &[a, 0.0])?, 0.0);
                assert_eq!(math(23, &[a])?, if a > 0.0 { a.sqrt() } else { 0.0 });
                assert_eq!(math(10, &[-a.abs() - 0.5, 0.5])?, 0.0);
                assert_eq!(math(36, &[a, b, c])?, a * b + c);
                let range = |interpolation: i32, clamp: bool, steps: f32| -> Result<f32> {
                    Ok(eval(Field::MapRange {
                        interpolation,
                        clamp,
                        args: [a, -1.0, 1.0, b, b + 3.0, steps].map(float),
                    })?[0])
                };
                let t = f64::from((a + 1.0) / 2.0);
                let lerp = |t: f64| f64::from(b) + t * 3.0;
                assert!((f64::from(range(0, false, 4.0)?) - lerp(t)).abs() <= 1e-5);
                assert!((f64::from(range(0, true, 4.0)?) - lerp(t.clamp(0.0, 1.0))).abs() <= 1e-5);
                assert!(
                    (f64::from(range(1, false, 4.0)?)
                        - lerp(f64::from(((a + 1.0) / 2.0 * 5.0).floor()) / 4.0))
                    .abs()
                        <= 1e-5
                );
                let s = t.clamp(0.0, 1.0);
                assert!(
                    (f64::from(range(2, true, 4.0)?) - lerp(s * s * (3.0 - 2.0 * s))).abs() <= 1e-5
                );
                assert!(
                    (f64::from(range(3, true, 4.0)?)
                        - lerp(s * s * s * (s * (s * 6.0 - 15.0) + 10.0)))
                    .abs()
                        <= 1e-5
                );
                let Data::Int(parts) = column(&geo, "i") else {
                    panic!("point attribute");
                };
                let ints = nodes_mesh::evaluate_field(
                    &geo,
                    Domain::Face,
                    &named("i", mesh_nodes::Kind::Int),
                    &mut { usize::MAX },
                )?;
                let every = nodes_mesh::evaluate_field(
                    &geo,
                    Domain::Face,
                    &named("p", mesh_nodes::Kind::Bool),
                    &mut { usize::MAX },
                )?;
                let (Data::Int(ints), Data::Bool(every)) = (&*ints, &*every) else {
                    panic!("field kinds");
                };
                for (f, face) in all.iter().enumerate() {
                    let sum: i32 = face.iter().map(|&v| parts[v as usize]).sum();
                    let n = face.len() as i32;
                    // Round half away from zero, in integers.
                    assert_eq!(ints[f], (2 * sum + n) / (2 * n), "seed {seed}");
                    assert_eq!(
                        every[f],
                        face.iter().all(|&v| flags[v as usize]),
                        "seed {seed}"
                    );
                }
            }
            Ok(())
        }

        // Sample Index: an index inside the source reads that element; one
        // outside reads zero, or the nearest end when clamping.
        #[test]
        fn p_pc_55_sample_index_reads_or_defaults() -> Result<()> {
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let geo = mesh(&mut next);
                let values: Vec<f32> = (0..1 + next() % 3).map(|_| 1.0 + unit(&mut next)).collect();
                let clamp = next().is_multiple_of(2);
                let shifted = Field::Math(
                    1,
                    false,
                    vec![
                        Rc::new(Field::Attribute("i".into(), mesh_nodes::Kind::Float)),
                        Rc::new(Field::Const(Scalar::Float(2.0))),
                    ],
                );
                let field = Rc::new(Field::SampleIndex {
                    values: Rc::new(Data::Float(values.clone())),
                    index: Rc::new(Field::Convert(mesh_nodes::Kind::Int, Rc::new(shifted))),
                    clamp,
                });
                let sampled =
                    nodes_mesh::evaluate_field(&geo, Domain::Point, &field, &mut { usize::MAX })?;
                let (Data::Float(sampled), Data::Int(parts)) = (&*sampled, column(&geo, "i"))
                else {
                    panic!("field kinds");
                };
                for (vert, &part) in parts.iter().enumerate() {
                    let index = part - 2;
                    let last = values.len() as i32 - 1;
                    let expected = if (0..=last).contains(&index) {
                        values[index as usize]
                    } else if clamp {
                        values[index.clamp(0, last) as usize]
                    } else {
                        0.0
                    };
                    assert_eq!(sampled[vert], expected, "seed {seed}");
                }
            }
            Ok(())
        }

        // The Normal field: Newell face normals, and vertex normals weighted
        // by the corner angle.
        #[test]
        fn p_pc_55_normal_field_matches_newell_and_angle_weights() -> Result<()> {
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let geo = mesh(&mut next);
                let all = faces(&geo);
                let unit_vector = |v: [f64; 3]| {
                    let length = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                    v.map(|c| c / length)
                };
                let face_normals: Vec<[f64; 3]> = all
                    .iter()
                    .map(|face| unit_vector(area_vector(&geo.positions, face)))
                    .collect();
                for (native, expected) in geo.face_normals().iter().zip(&face_normals) {
                    assert!(close(*native, *expected, 1e-5), "seed {seed}");
                }
                let native = geo.vert_normals();
                for (vert, &normal) in native.iter().enumerate() {
                    let p = wide(geo.positions[vert]);
                    let mut sum = [0.0f64; 3];
                    for (f, face) in all.iter().enumerate() {
                        let Some(i) = face.iter().position(|&v| v as usize == vert) else {
                            continue;
                        };
                        let n = face.len();
                        let direction = |other: i32| {
                            let q = wide(geo.positions[other as usize]);
                            unit_vector([q[0] - p[0], q[1] - p[1], q[2] - p[2]])
                        };
                        let (a, b) = (
                            direction(face[(i + n - 1) % n]),
                            direction(face[(i + 1) % n]),
                        );
                        let angle = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2])
                            .clamp(-1.0, 1.0)
                            .acos();
                        sum = [0, 1, 2].map(|c| sum[c] + face_normals[f][c] * angle);
                    }
                    assert!(close(normal, unit_vector(sum), 2e-4), "seed {seed}");
                }
            }
            Ok(())
        }

        fn socket(old: u64, id: &str, code: i32, default: SocketValue, input: bool) -> Socket {
            Socket {
                old,
                identifier: id.into(),
                name: id.into(),
                idname: String::new(),
                type_code: code,
                flag: 0,
                in_out: if input { 1 } else { 2 },
                is_input: input,
                is_output: !input,
                linked: false,
                default,
            }
        }

        // A synthetic node tree under construction; sockets are addressed by
        // node index and identifier.
        #[derive(Default)]
        struct Graph {
            next: u64,
            nodes: Vec<Node>,
            links: Vec<Link>,
        }

        impl Graph {
            fn id(&mut self) -> u64 {
                self.next += 1;
                self.next
            }

            fn node(
                &mut self,
                idname: &str,
                inputs: &[(&str, i32, SocketValue)],
                outputs: &[(&str, i32)],
            ) -> usize {
                let old = self.id();
                let inputs = inputs
                    .iter()
                    .map(|(id, code, default)| socket(self.id(), id, *code, default.clone(), true))
                    .collect();
                let outputs = outputs
                    .iter()
                    .map(|(id, code)| socket(self.id(), id, *code, SocketValue::None, false))
                    .collect();
                self.nodes.push(Node {
                    old,
                    name: format!("node_{old}"),
                    idname: idname.into(),
                    label: String::new(),
                    node_type: 0,
                    identifier: old as i32,
                    flag: 0,
                    location: [0.0; 2],
                    width: 0.0,
                    height: 0.0,
                    custom1: 0,
                    custom2: 0,
                    custom3: 0.0,
                    custom4: 0.0,
                    id: 0,
                    inputs,
                    outputs,
                    principled: None,
                    noise: None,
                    wave: None,
                    image: None,
                    color_ramp: None,
                    bump: None,
                    mix: None,
                    mapping: None,
                    tex_coord: None,
                });
                self.nodes.len() - 1
            }

            fn link(&mut self, from: (usize, &str), to: (usize, &str)) {
                let find = |sockets: &[Socket], id: &str| {
                    sockets.iter().find(|s| s.identifier == id).unwrap().old
                };
                let old = self.id();
                self.links.push(Link {
                    old,
                    from_node: self.nodes[from.0].old,
                    to_node: self.nodes[to.0].old,
                    from_socket: find(&self.nodes[from.0].outputs, from.1),
                    to_socket: find(&self.nodes[to.0].inputs, to.1),
                    from_node_name: String::new(),
                    to_node_name: String::new(),
                    from_socket_name: String::new(),
                    to_socket_name: String::new(),
                    from_socket_identifier: String::new(),
                    to_socket_identifier: String::new(),
                    flag: 0,
                    multi_input_index: self.links.len() as i32,
                    muted: false,
                });
            }

            fn tree(self, old: u64) -> NodeTree {
                NodeTree {
                    old,
                    name: format!("tree_{old}"),
                    idname: "GeometryNodeTree".into(),
                    description: String::new(),
                    tree_type: 3,
                    owner_id: 0,
                    nodes: self.nodes,
                    links: self.links,
                }
            }
        }

        const GEOMETRY: (&str, i32, SocketValue) = ("Geometry", 10, SocketValue::None);

        fn run(synthetic: &nodes_mesh::Synthetic, geo: &Geo, mut remaining: usize) -> Result<Geo> {
            let bytes = ba_blend::writer::Scene::default().encode(ba_blend::Compression::Raw)?;
            let file = Blend::parse(&bytes)?;
            nodes_mesh::evaluate_group(&file, Some(synthetic), 10, geo.clone(), &mut remaining)
        }

        // The interpreter itself, on synthetic trees: a root group calls a
        // child group (optionally through a pass-through group) whose float
        // input comes from the Group node's socket. The child offsets every
        // position by `position * scale` and stores `x * factor` as a point
        // attribute; the root deletes the faces whose mean attribute exceeds
        // a threshold. The model applies those three rules by brute force.
        #[test]
        fn p_pc_55_interpreter_evaluates_nested_groups_fields_and_attributes() -> Result<()> {
            let float = |v: f32| SocketValue::Float(v);
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let geo = mesh(&mut next);
                let scale = unit(&mut next) - 0.5;
                let factor = 1.0 + unit(&mut next);
                let moved: Vec<[f32; 3]> = geo
                    .positions
                    .iter()
                    .map(|p| p.map(|c| c + c * scale))
                    .collect();
                let stored: Vec<f32> = moved.iter().map(|p| p[0] * factor).collect();
                let all = faces(&geo);
                let mean = |f: usize| {
                    all[f]
                        .iter()
                        .map(|&v| f64::from(stored[v as usize]))
                        .sum::<f64>()
                        / all[f].len() as f64
                };
                let mut threshold = (4.0 * unit(&mut next)) as f64;
                while (0..all.len()).any(|f| (mean(f) - threshold).abs() < 1e-4) {
                    threshold += 0.013;
                }
                let mut synthetic = nodes_mesh::Synthetic::default();

                let mut child = Graph {
                    next: 2000,
                    ..Graph::default()
                };
                let input = child.node("NodeGroupInput", &[], &[("g", 10), ("s", 0)]);
                let position = child.node("GeometryNodeInputPosition", &[], &[("Position", 1)]);
                let scaled = child.node(
                    "ShaderNodeVectorMath",
                    &[
                        ("Vector", 1, SocketValue::Vector([0.0; 4])),
                        ("Vector_001", 1, SocketValue::Vector([0.0; 4])),
                        ("Scale", 0, float(1.0)),
                    ],
                    &[("Vector", 1), ("Value", 0)],
                );
                child.nodes[scaled].custom1 = 10;
                let set = child.node(
                    "GeometryNodeSetPosition",
                    &[
                        GEOMETRY,
                        ("Selection", 4, SocketValue::Bool(true)),
                        ("Position", 1, SocketValue::Vector([0.0; 4])),
                        ("Offset", 1, SocketValue::Vector([0.0; 4])),
                    ],
                    &[("Geometry", 10)],
                );
                let separate = child.node(
                    "ShaderNodeSeparateXYZ",
                    &[("Vector", 1, SocketValue::Vector([0.0; 4]))],
                    &[("X", 0), ("Y", 0), ("Z", 0)],
                );
                let multiply = child.node(
                    "ShaderNodeMath",
                    &[("Value", 0, float(0.0)), ("Value_001", 0, float(factor))],
                    &[("Value", 0)],
                );
                child.nodes[multiply].custom1 = 2;
                let store = child.node(
                    "GeometryNodeStoreNamedAttribute",
                    &[
                        GEOMETRY,
                        ("Selection", 4, SocketValue::Bool(true)),
                        ("Name", 7, SocketValue::String("t".into())),
                        ("Value", 0, float(0.0)),
                    ],
                    &[("Geometry", 10)],
                );
                synthetic
                    .storage
                    .insert((child.nodes[store].old, "data_type"), 10);
                synthetic
                    .storage
                    .insert((child.nodes[store].old, "domain"), 0);
                let output = child.node("NodeGroupOutput", &[("g", 10, SocketValue::None)], &[]);
                child.link((input, "g"), (set, "Geometry"));
                child.link((position, "Position"), (scaled, "Vector"));
                child.link((input, "s"), (scaled, "Scale"));
                child.link((scaled, "Vector"), (set, "Offset"));
                child.link((set, "Geometry"), (store, "Geometry"));
                child.link((position, "Position"), (separate, "Vector"));
                child.link((separate, "X"), (multiply, "Value"));
                child.link((multiply, "Value"), (store, "Value"));
                child.link((store, "Geometry"), (output, "g"));
                synthetic.trees.insert(20, child.tree(20));

                // Optionally reach the child through a group that only
                // forwards its interface.
                let nested = next().is_multiple_of(2);
                if nested {
                    let mut middle = Graph {
                        next: 3000,
                        ..Graph::default()
                    };
                    let input = middle.node("NodeGroupInput", &[], &[("g", 10), ("s", 0)]);
                    let group = middle.node(
                        "GeometryNodeGroup",
                        &[("g", 10, SocketValue::None), ("s", 0, float(0.0))],
                        &[("g", 10)],
                    );
                    middle.nodes[group].id = 20;
                    let output =
                        middle.node("NodeGroupOutput", &[("g", 10, SocketValue::None)], &[]);
                    middle.link((input, "g"), (group, "g"));
                    middle.link((input, "s"), (group, "s"));
                    middle.link((group, "g"), (output, "g"));
                    synthetic.trees.insert(15, middle.tree(15));
                }

                let mut root = Graph {
                    next: 1000,
                    ..Graph::default()
                };
                let input = root.node("NodeGroupInput", &[], &[("Geometry", 10)]);
                let group = root.node(
                    "GeometryNodeGroup",
                    &[("g", 10, SocketValue::None), ("s", 0, float(scale))],
                    &[("g", 10)],
                );
                root.nodes[group].id = if nested { 15 } else { 20 };
                let named = root.node(
                    "GeometryNodeInputNamedAttribute",
                    &[("Name", 7, SocketValue::String("t".into()))],
                    &[("Attribute", 0), ("Exists", 4)],
                );
                synthetic
                    .storage
                    .insert((root.nodes[named].old, "data_type"), 10);
                let greater = root.node(
                    "ShaderNodeMath",
                    &[
                        ("Value", 0, float(0.0)),
                        ("Value_001", 0, float(threshold as f32)),
                    ],
                    &[("Value", 0)],
                );
                root.nodes[greater].custom1 = 16;
                let delete = root.node(
                    "GeometryNodeDeleteGeometry",
                    &[GEOMETRY, ("Selection", 4, SocketValue::Bool(true))],
                    &[("Geometry", 10)],
                );
                synthetic
                    .storage
                    .insert((root.nodes[delete].old, "domain"), 2);
                synthetic
                    .storage
                    .insert((root.nodes[delete].old, "mode"), 0);
                let output = root.node("NodeGroupOutput", &[GEOMETRY], &[]);
                root.link((input, "Geometry"), (group, "g"));
                root.link((group, "g"), (delete, "Geometry"));
                root.link((named, "Attribute"), (greater, "Value"));
                root.link((greater, "Value"), (delete, "Selection"));
                root.link((delete, "Geometry"), (output, "Geometry"));
                synthetic.trees.insert(10, root.tree(10));

                let out = run(&synthetic, &geo, 1_000_000)?;
                let kept: Vec<usize> = (0..all.len()).filter(|&f| mean(f) <= threshold).collect();
                let verts: Vec<usize> = (0..moved.len())
                    .filter(|&v| kept.iter().any(|&f| all[f].contains(&(v as i32))))
                    .collect();
                let new = |v: i32| verts.iter().position(|&k| k == v as usize).unwrap() as i32;
                assert_eq!(
                    out.positions,
                    verts.iter().map(|&v| moved[v]).collect::<Vec<_>>(),
                    "seed {seed}"
                );
                assert_eq!(
                    faces(&out),
                    kept.iter()
                        .map(|&f| all[f].iter().map(|&v| new(v)).collect::<Vec<_>>())
                        .collect::<Vec<_>>(),
                    "seed {seed}"
                );
                if !verts.is_empty() {
                    assert_eq!(
                        column(&out, "t"),
                        &Data::Float(verts.iter().map(|&v| stored[v]).collect()),
                        "seed {seed}"
                    );
                }
            }
            Ok(())
        }

        // Untrusted graphs: work the modifier stack's budget cannot pay for,
        // cycles, and wiring Blender treats differently from a plain value
        // must be declined.
        #[test]
        fn p_pc_55_interpreter_declines_unbounded_or_unmodelled_graphs() -> Result<()> {
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let geo = mesh(&mut next);
                let mut synthetic = nodes_mesh::Synthetic::default();
                let mut root = Graph {
                    next: 1000,
                    ..Graph::default()
                };
                let input = root.node("NodeGroupInput", &[], &[("Geometry", 10)]);
                let output = root.node("NodeGroupOutput", &[GEOMETRY], &[]);
                let set = root.node(
                    "GeometryNodeSetPosition",
                    &[
                        GEOMETRY,
                        ("Selection", 4, SocketValue::Bool(true)),
                        ("Position", 1, SocketValue::Vector([0.0; 4])),
                        ("Offset", 1, SocketValue::Vector([0.0; 4])),
                    ],
                    &[("Geometry", 10)],
                );
                let mut remaining = 1_000_000;
                match seed % 6 {
                    // Each level calls the next four times: 4^11 frames.
                    0 if seed % 48 == 0 => {
                        for level in 0..12u64 {
                            let mut tree = Graph {
                                next: 10_000 * (level + 1),
                                ..Graph::default()
                            };
                            let input = tree.node("NodeGroupInput", &[], &[("Geometry", 10)]);
                            let output = tree.node("NodeGroupOutput", &[GEOMETRY], &[]);
                            if level < 11 {
                                let join = tree.node(
                                    "GeometryNodeJoinGeometry",
                                    &[GEOMETRY],
                                    &[("Geometry", 10)],
                                );
                                for _ in 0..4 {
                                    let group = tree.node(
                                        "GeometryNodeGroup",
                                        &[GEOMETRY],
                                        &[("Geometry", 10)],
                                    );
                                    tree.nodes[group].id = 101 + level;
                                    tree.link((input, "Geometry"), (group, "Geometry"));
                                    tree.link((group, "Geometry"), (join, "Geometry"));
                                }
                                tree.link((join, "Geometry"), (output, "Geometry"));
                            }
                            synthetic.trees.insert(100 + level, tree.tree(100 + level));
                        }
                        let group =
                            root.node("GeometryNodeGroup", &[GEOMETRY], &[("Geometry", 10)]);
                        root.nodes[group].id = 100;
                        root.link((input, "Geometry"), (group, "Geometry"));
                        root.link((group, "Geometry"), (output, "Geometry"));
                        remaining = 30_000;
                    }
                    // A group that contains itself.
                    0 if seed % 48 == 6 => {
                        let mut tree = Graph {
                            next: 10_000,
                            ..Graph::default()
                        };
                        let enter = tree.node("NodeGroupInput", &[], &[("Geometry", 10)]);
                        let inner =
                            tree.node("GeometryNodeGroup", &[GEOMETRY], &[("Geometry", 10)]);
                        tree.nodes[inner].id = 100;
                        let leave = tree.node("NodeGroupOutput", &[GEOMETRY], &[]);
                        tree.link((enter, "Geometry"), (inner, "Geometry"));
                        tree.link((inner, "Geometry"), (leave, "Geometry"));
                        synthetic.trees.insert(100, tree.tree(100));
                        let group =
                            root.node("GeometryNodeGroup", &[GEOMETRY], &[("Geometry", 10)]);
                        root.nodes[group].id = 100;
                        root.link((input, "Geometry"), (group, "Geometry"));
                        root.link((group, "Geometry"), (output, "Geometry"));
                    }
                    // The input joined with itself more often than the
                    // budget holds.
                    0 | 1 => {
                        let join =
                            root.node("GeometryNodeJoinGeometry", &[GEOMETRY], &[("Geometry", 10)]);
                        for _ in 0..3 + next() % 6 {
                            root.link((input, "Geometry"), (join, "Geometry"));
                        }
                        root.link((join, "Geometry"), (output, "Geometry"));
                        remaining = 2 * geo.size();
                    }
                    // A reroute nothing enters, wired into Position.
                    2 => {
                        let reroute = root.node(
                            "NodeReroute",
                            &[("Input", 1, SocketValue::Vector([0.0; 4]))],
                            &[("Output", 1)],
                        );
                        root.link((input, "Geometry"), (set, "Geometry"));
                        root.link((reroute, "Output"), (set, "Position"));
                        root.link((set, "Geometry"), (output, "Geometry"));
                    }
                    // A muted group output.
                    3 => {
                        root.nodes[output].flag = 512;
                        root.link((input, "Geometry"), (output, "Geometry"));
                    }
                    // Nodes that read each other in a ring. Blender refuses
                    // the tree for a ring anywhere: one the output reads,
                    // one nothing reads, and one a muted link closes.
                    4 => {
                        let mut ring = Vec::new();
                        for _ in 0..2 + next() % 5 {
                            ring.push(root.node(
                                "ShaderNodeVectorMath",
                                &[
                                    ("Vector", 1, SocketValue::Vector([0.0; 4])),
                                    ("Vector_001", 1, SocketValue::Vector([0.0; 4])),
                                    ("Scale", 0, SocketValue::Float(1.0)),
                                ],
                                &[("Vector", 1), ("Value", 0)],
                            ));
                        }
                        for (i, &node) in ring.iter().enumerate() {
                            root.link((ring[(i + 1) % ring.len()], "Vector"), (node, "Vector"));
                        }
                        let kind = next() % 3;
                        if kind == 2 {
                            root.links.last_mut().unwrap().muted = true;
                        }
                        root.link((input, "Geometry"), (set, "Geometry"));
                        if kind == 0 {
                            root.link((ring[0], "Vector"), (set, "Offset"));
                        }
                        root.link((set, "Geometry"), (output, "Geometry"));
                    }
                    // A second modifier output, which would store an attribute.
                    _ => {
                        root.nodes[output].inputs.push(socket(
                            999,
                            "Extra",
                            0,
                            SocketValue::Float(0.0),
                            true,
                        ));
                        root.link((input, "Geometry"), (output, "Geometry"));
                    }
                }
                synthetic.trees.insert(10, root.tree(10));
                assert!(run(&synthetic, &geo, remaining).is_err(), "seed {seed}");
                // Corner edges that do not join their corners are refused
                // before any node reads them.
                let mut broken = geo.clone();
                let wrong = (broken.corner_edges[0] + 1) % broken.edges.len() as i32;
                let [a, b] = [broken.corner_verts[0], broken.corner_verts[1]];
                let edge = broken.edges[wrong as usize];
                if edge != [a, b] && edge != [b, a] {
                    broken.corner_edges[0] = wrong;
                    assert!(
                        mesh_subdiv::subdivide(&broken, 1, &mut { usize::MAX }).is_err(),
                        "seed {seed}"
                    );
                }
            }
            Ok(())
        }
        // Depth is not a limit: a chain of Math nodes and a tower of nested
        // groups far deeper than any native stack could recurse evaluate on
        // a 256 KiB thread and match the model. The same graphs are declined
        // only when the modifier stack's work budget cannot pay for them.
        #[test]
        fn p_pc_55_interpreter_depth_is_limited_by_budgets_not_the_stack() -> Result<()> {
            let trials = move || -> Result<()> {
                for seed in 0..TRIALS {
                    let mut next = rng(seed);
                    let geo = mesh(&mut next);
                    // Most trials are a few hundred deep; some go to the
                    // budgets and one step past them.
                    let (chain, levels, budget) = match seed % 128 {
                        0 => (10_000, 2, 1_000_000),
                        1 => (40, 3_000, 1_000_000),
                        2 => (10_000, 2, 5_000),
                        3 => (40, 3_000, 5_000),
                        _ => (
                            50 + next() as usize % 400,
                            1 + next() as usize % 40,
                            1_000_000,
                        ),
                    };
                    // Every node run and group frame costs a unit.
                    let accepted = budget > 2 * chain + 4 * levels + 1_000;
                    let mut synthetic = nodes_mesh::Synthetic::default();
                    let mut root = Graph {
                        next: 1000,
                        ..Graph::default()
                    };
                    let input = root.node("NodeGroupInput", &[], &[("Geometry", 10)]);
                    let group = root.node("GeometryNodeGroup", &[GEOMETRY], &[("Geometry", 10)]);
                    root.nodes[group].id = 100;
                    let output = root.node("NodeGroupOutput", &[GEOMETRY], &[]);
                    root.link((input, "Geometry"), (group, "Geometry"));
                    root.link((group, "Geometry"), (output, "Geometry"));
                    synthetic.trees.insert(10, root.tree(10));
                    for level in 0..levels as u64 {
                        let mut tree = Graph {
                            next: 100_000 + 100 * level,
                            ..Graph::default()
                        };
                        let input = tree.node("NodeGroupInput", &[], &[("Geometry", 10)]);
                        let group =
                            tree.node("GeometryNodeGroup", &[GEOMETRY], &[("Geometry", 10)]);
                        tree.nodes[group].id = 101 + level;
                        let output = tree.node("NodeGroupOutput", &[GEOMETRY], &[]);
                        tree.link((input, "Geometry"), (group, "Geometry"));
                        tree.link((group, "Geometry"), (output, "Geometry"));
                        synthetic.trees.insert(100 + level, tree.tree(100 + level));
                    }
                    let mut leaf = Graph {
                        next: 10_000_000,
                        ..Graph::default()
                    };
                    let input = leaf.node("NodeGroupInput", &[], &[("Geometry", 10)]);
                    let position = leaf.node("GeometryNodeInputPosition", &[], &[("Position", 1)]);
                    let separate = leaf.node(
                        "ShaderNodeSeparateXYZ",
                        &[("Vector", 1, SocketValue::Vector([0.0; 4]))],
                        &[("X", 0), ("Y", 0), ("Z", 0)],
                    );
                    leaf.link((position, "Position"), (separate, "Vector"));
                    let mut last = (separate, "X");
                    let mut constants = Vec::with_capacity(chain);
                    for _ in 0..chain {
                        let constant = (unit(&mut next) - 0.5) / 64.0;
                        constants.push(constant);
                        let add = leaf.node(
                            "ShaderNodeMath",
                            &[
                                ("Value", 0, SocketValue::Float(0.0)),
                                ("Value_001", 0, SocketValue::Float(constant)),
                            ],
                            &[("Value", 0)],
                        );
                        leaf.link(last, (add, "Value"));
                        last = (add, "Value");
                    }
                    let combine = leaf.node(
                        "ShaderNodeCombineXYZ",
                        &[
                            ("X", 0, SocketValue::Float(0.0)),
                            ("Y", 0, SocketValue::Float(0.0)),
                            ("Z", 0, SocketValue::Float(0.0)),
                        ],
                        &[("Vector", 1)],
                    );
                    leaf.link(last, (combine, "X"));
                    let set = leaf.node(
                        "GeometryNodeSetPosition",
                        &[
                            GEOMETRY,
                            ("Selection", 4, SocketValue::Bool(true)),
                            ("Position", 1, SocketValue::Vector([0.0; 4])),
                            ("Offset", 1, SocketValue::Vector([0.0; 4])),
                        ],
                        &[("Geometry", 10)],
                    );
                    let output = leaf.node("NodeGroupOutput", &[GEOMETRY], &[]);
                    leaf.link((input, "Geometry"), (set, "Geometry"));
                    leaf.link((combine, "Vector"), (set, "Offset"));
                    leaf.link((set, "Geometry"), (output, "Geometry"));
                    let innermost = 100 + levels as u64;
                    synthetic.trees.insert(innermost, leaf.tree(innermost));

                    let result = run(&synthetic, &geo, budget);
                    if !accepted {
                        assert!(result.is_err(), "seed {seed}");
                        continue;
                    }
                    let expected: Vec<[f32; 3]> = geo
                        .positions
                        .iter()
                        .map(|p| {
                            let offset = constants.iter().fold(p[0], |sum, c| sum + c);
                            [p[0] + offset, p[1] + 0.0, p[2] + 0.0]
                        })
                        .collect();
                    assert_eq!(result?.positions, expected, "seed {seed}");
                }
                Ok(())
            };
            std::thread::Builder::new()
                .stack_size(256 << 10)
                .spawn(trials)?
                .join()
                .expect("interpreter thread")
        }

        // Separate Geometry with a named boolean attribute as its selection.
        // Blender hands a value stored once for the whole domain to
        // `mesh_copy_selection` as one value, negated for the Inverted
        // output, when no element of the selection domain is away from the
        // attribute's (`can_simple_adapt_for_single`): the output is then
        // the untouched mesh, or nothing. Any other storage is interpolated
        // and selects element by element, which drops loose vertices and
        // edges. Only a result
        // made of the input's own elements keeps vouching for the layers the
        // lowered mesh alone carries.
        #[test]
        fn p_pc_55_single_value_selections_keep_or_drop_the_whole_mesh() -> Result<()> {
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let mut geo = mesh(&mut next);
                geo.attrs.clear();
                geo.source = true;
                if next().is_multiple_of(2) {
                    geo.positions.push([9.0, unit(&mut next), 0.0]);
                    geo.weights.push(Vec::new());
                }
                if next().is_multiple_of(2) {
                    let v = geo.positions.len() as i32;
                    geo.positions.extend([[8.0, 0.0, 1.0], [8.0, 1.0, 1.0]]);
                    geo.weights.extend([Vec::new(), Vec::new()]);
                    geo.edges.push([v, v + 1]);
                }
                let all = faces(&geo);
                let points = geo.positions.len();
                let (from, to) = [
                    (Domain::Point, Domain::Point),
                    (Domain::Edge, Domain::Edge),
                    (Domain::Face, Domain::Face),
                    (Domain::Point, Domain::Edge),
                    (Domain::Point, Domain::Face),
                    (Domain::Face, Domain::Point),
                    (Domain::Edge, Domain::Point),
                ][next() as usize % 7];
                let storage =
                    [Storage::Single, Storage::Array, Storage::Unsure][next() as usize % 3];
                let uniform = storage == Storage::Single || next().is_multiple_of(2);
                let first = next().is_multiple_of(2);
                let values: Vec<bool> = (0..geo.domain_size(from))
                    .map(|i| {
                        if uniform || i == 0 {
                            first
                        } else {
                            next().is_multiple_of(2)
                        }
                    })
                    .collect();
                let uniform = values.iter().all(|&v| v == first);
                geo.set_attr("k", from, Data::Bool(values.clone()), storage);
                let inverted = next().is_multiple_of(4);
                // A Not between the attribute and the selection: a field
                // of one value stays one value through an operation.
                let negated = next().is_multiple_of(3);

                let mut synthetic = nodes_mesh::Synthetic::default();
                let mut root = Graph {
                    next: 1000,
                    ..Graph::default()
                };
                let input = root.node("NodeGroupInput", &[], &[("Geometry", 10)]);
                let named = root.node(
                    "GeometryNodeInputNamedAttribute",
                    &[("Name", 7, SocketValue::String("k".into()))],
                    &[("Attribute", 4), ("Exists", 4)],
                );
                synthetic
                    .storage
                    .insert((root.nodes[named].old, "data_type"), 50);
                let separate = root.node(
                    "GeometryNodeSeparateGeometry",
                    &[GEOMETRY, ("Selection", 4, SocketValue::Bool(true))],
                    &[("Selection", 10), ("Inverted", 10)],
                );
                let code = match to {
                    Domain::Point => 0,
                    Domain::Edge => 1,
                    _ => 2,
                };
                synthetic
                    .storage
                    .insert((root.nodes[separate].old, "domain"), code);
                let output = root.node("NodeGroupOutput", &[GEOMETRY], &[]);
                root.link((input, "Geometry"), (separate, "Geometry"));
                if negated {
                    let not = root.node(
                        "FunctionNodeBooleanMath",
                        &[
                            ("Boolean", 4, SocketValue::Bool(false)),
                            ("Boolean_001", 4, SocketValue::Bool(false)),
                        ],
                        &[("Boolean", 4)],
                    );
                    root.nodes[not].custom1 = 2;
                    root.link((named, "Attribute"), (not, "Boolean"));
                    root.link((not, "Boolean"), (separate, "Selection"));
                } else {
                    root.link((named, "Attribute"), (separate, "Selection"));
                }
                let side = if inverted { "Inverted" } else { "Selection" };
                root.link((separate, side), (output, "Geometry"));
                synthetic.trees.insert(10, root.tree(10));
                let result = run(&synthetic, &geo, 1_000_000);

                // The attribute element by element on the selection domain.
                let on = |v: usize, verts: &[i32]| verts.contains(&(v as i32));
                let adapted: Vec<bool> = match (from, to) {
                    _ if from == to => values.clone(),
                    (Domain::Point, Domain::Edge) => geo
                        .edges
                        .iter()
                        .map(|e| e.iter().all(|&v| values[v as usize]))
                        .collect(),
                    (Domain::Point, _) => all
                        .iter()
                        .map(|f| f.iter().all(|&v| values[v as usize]))
                        .collect(),
                    (Domain::Face, _) => (0..points)
                        .map(|v| (0..all.len()).any(|f| values[f] && on(v, &all[f])))
                        .collect(),
                    _ => (0..points)
                        .map(|v| (0..geo.edges.len()).any(|e| values[e] && on(v, &geo.edges[e])))
                        .collect(),
                };
                // Whether one stored value reaches every selection element.
                let reaches = match (from, to) {
                    (Domain::Face, Domain::Point) => {
                        (0..points).all(|v| all.iter().any(|f| on(v, f)))
                    }
                    (Domain::Edge, Domain::Point) => {
                        (0..points).all(|v| geo.edges.iter().any(|e| on(v, e)))
                    }
                    _ => true,
                };
                let flipped = negated != inverted;
                let selected: Vec<bool> = adapted.iter().map(|&s| s != flipped).collect();
                let face_edges =
                    |f: usize| geo.corner_edges[geo.face(f)].iter().map(|&e| e as usize);
                let keep_face: Vec<usize> = (0..all.len())
                    .filter(|&f| match to {
                        Domain::Point => all[f].iter().all(|&v| selected[v as usize]),
                        Domain::Edge => face_edges(f).all(|e| selected[e]),
                        _ => selected[f],
                    })
                    .collect();
                let keep_edge: Vec<usize> = (0..geo.edges.len())
                    .filter(|&e| match to {
                        Domain::Point => geo.edges[e].iter().all(|&v| selected[v as usize]),
                        Domain::Edge => selected[e],
                        _ => keep_face
                            .iter()
                            .any(|&f| face_edges(f).any(|used| used == e)),
                    })
                    .collect();
                let keep_vert: Vec<usize> = (0..points)
                    .filter(|&v| match to {
                        Domain::Point => selected[v],
                        Domain::Edge => keep_edge.iter().any(|&e| on(v, &geo.edges[e])),
                        _ => keep_face.iter().any(|&f| on(v, &all[f])),
                    })
                    .collect();
                let everything = keep_vert.len() == points
                    && keep_edge.len() == geo.edges.len()
                    && keep_face.len() == all.len();

                let one_value = uniform && reaches;
                if one_value && storage == Storage::Single {
                    let out = result?;
                    if first != flipped {
                        assert_eq!(out, geo, "seed {seed}");
                    } else {
                        assert_eq!(out, Geo::default(), "seed {seed}");
                    }
                    continue;
                }
                if one_value && storage == Storage::Unsure && first != flipped && !everything {
                    assert!(result.is_err(), "seed {seed}");
                    continue;
                }
                let out = result?;
                if keep_vert.is_empty() {
                    assert_eq!(out, Geo::default(), "seed {seed}");
                    continue;
                }
                check_topology(&out);
                assert_eq!(out.source, everything, "seed {seed}");
                let new = |v: i32| keep_vert.iter().position(|&k| k == v as usize).unwrap() as i32;
                assert_eq!(
                    out.positions,
                    keep_vert
                        .iter()
                        .map(|&v| geo.positions[v])
                        .collect::<Vec<_>>(),
                    "seed {seed}"
                );
                assert_eq!(
                    out.edges,
                    keep_edge
                        .iter()
                        .map(|&e| geo.edges[e].map(new))
                        .collect::<Vec<_>>(),
                    "seed {seed}"
                );
                assert_eq!(
                    faces(&out),
                    keep_face
                        .iter()
                        .map(|&f| all[f].iter().map(|&v| new(v)).collect::<Vec<_>>())
                        .collect::<Vec<_>>(),
                    "seed {seed}"
                );
            }
            Ok(())
        }

        // Join Geometry reads the links of its socket by descending sort
        // index, whatever order the tree lists them in.
        #[test]
        fn p_pc_55_join_reads_links_by_descending_sort_index() -> Result<()> {
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let geo = mesh(&mut next);
                let count = 2 + next() as usize % 4;
                let mut order: Vec<i32> = (0..count as i32).collect();
                for i in (1..count).rev() {
                    order.swap(i, next() as usize % (i + 1));
                }
                let mut synthetic = nodes_mesh::Synthetic::default();
                let mut root = Graph {
                    next: 1000,
                    ..Graph::default()
                };
                let input = root.node("NodeGroupInput", &[], &[("Geometry", 10)]);
                let join = root.node("GeometryNodeJoinGeometry", &[GEOMETRY], &[("Geometry", 10)]);
                let output = root.node("NodeGroupOutput", &[GEOMETRY], &[]);
                for (i, &sort) in order.iter().enumerate() {
                    let set = root.node(
                        "GeometryNodeSetPosition",
                        &[
                            GEOMETRY,
                            ("Selection", 4, SocketValue::Bool(true)),
                            ("Position", 1, SocketValue::Vector([0.0; 4])),
                            (
                                "Offset",
                                1,
                                SocketValue::Vector([i as f32 + 1.0, 0.0, 0.0, 0.0]),
                            ),
                        ],
                        &[("Geometry", 10)],
                    );
                    root.link((input, "Geometry"), (set, "Geometry"));
                    root.link((set, "Geometry"), (join, "Geometry"));
                    root.links.last_mut().unwrap().multi_input_index = sort;
                }
                root.link((join, "Geometry"), (output, "Geometry"));
                synthetic.trees.insert(10, root.tree(10));
                let out = run(&synthetic, &geo, 1_000_000)?;
                let expected: Vec<[f32; 3]> = (0..count as i32)
                    .rev()
                    .flat_map(|sort| {
                        let part = order.iter().position(|&o| o == sort).unwrap();
                        geo.positions
                            .iter()
                            .map(move |p| [p[0] + (part as f32 + 1.0), p[1] + 0.0, p[2] + 0.0])
                    })
                    .collect();
                assert_eq!(out.positions, expected, "seed {seed}");
                assert!(!out.source, "seed {seed}");
            }
            Ok(())
        }

        // The material a lowered face shows: its slot, clamped to the
        // evaluated slot count (the larger of the object's and the data's),
        // holds the object's material when it is linked to the object and
        // filled, and the data's otherwise (`BKE_object_material_get_eval`).
        #[test]
        fn p_pc_55_lowered_faces_show_the_evaluated_slot_material() -> Result<()> {
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let mut geo = mesh(&mut next);
                let data: Vec<u64> = (0..next() % 4)
                    .map(|_| [0, 100, 101, 102][next() as usize % 4])
                    .collect();
                let object: Vec<(bool, u64)> = (0..next() % 4)
                    .map(|_| (next().is_multiple_of(2), [0, 200, 201][next() as usize % 3]))
                    .collect();
                geo.materials = data.clone();
                let faces = geo.face_count();
                let mut indices = vec![0i32; faces];
                if !next().is_multiple_of(4) {
                    indices = (0..faces).map(|_| (next() % 6) as i32 - 1).collect();
                    geo.set_attr(
                        "material_index",
                        Domain::Face,
                        Data::Int(indices.clone()),
                        Storage::Array,
                    );
                }
                // The object's slot table binds every material in some
                // order, with one that no face uses.
                let mut slots = vec![0, 100, 101, 102, 200, 201, 999];
                for i in (1..slots.len()).rev() {
                    slots.swap(i, next() as usize % (i + 1));
                }
                let shown = nodes_mesh::slot_materials(&data, &object);
                let mesh = geo.to_mesh(&shown, &slots)?;
                let count = data.len().max(object.len());
                assert_eq!(shown.len(), count, "seed {seed}");
                assert!(mesh.material_indices.len() >= faces && indices.len() >= faces);
                for (&bound, &index) in mesh.material_indices.iter().zip(&indices).take(faces) {
                    let bound = bound as usize;
                    if count == 0 {
                        assert_eq!(bound, 0, "seed {seed}");
                        continue;
                    }
                    let slot = index.clamp(0, count as i32 - 1) as usize;
                    let linked = slot < object.len() && object[slot].0 && object[slot].1 != 0;
                    let expected = if linked {
                        object[slot].1
                    } else if slot < data.len() {
                        data[slot]
                    } else {
                        0
                    };
                    assert_eq!(slots[bound], expected, "seed {seed}");
                }
            }
            Ok(())
        }

        // A field evaluation is charged for what it reads and builds, the
        // values on its domain and the index lists that carry them across
        // domains, for as long as it lasts: a unit less is refused, and the
        // budget is whole again afterwards. With a custom normal layer the
        // Normal field follows corner fans and is declined.
        #[test]
        fn p_pc_55_field_work_is_charged_while_it_lasts() -> Result<()> {
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let geo = mesh(&mut next);
                let points = geo.positions.len();
                let edges = geo.edges.len();
                let faces = geo.face_count();
                let corners = geo.corner_verts.len();
                let named = |name: &str, kind| Rc::new(Field::Attribute(name.into(), kind));
                let (field, domain, work) = match next() % 6 {
                    0 => (Rc::new(Field::Position), Domain::Face, faces + corners),
                    1 => (Rc::new(Field::Position), Domain::Edge, edges + edges),
                    2 => (
                        Rc::new(Field::Normal),
                        Domain::Point,
                        points + points + faces + corners,
                    ),
                    3 => (Rc::new(Field::Normal), Domain::Face, faces + corners),
                    4 => (
                        named("b", mesh_nodes::Kind::Bool),
                        Domain::Point,
                        points + points + corners,
                    ),
                    _ => (
                        named("f", mesh_nodes::Kind::Float),
                        Domain::Corner,
                        corners + corners,
                    ),
                };
                let mut budget = work;
                nodes_mesh::evaluate_field(&geo, domain, &field, &mut budget)?;
                assert_eq!(budget, work, "seed {seed}");
                budget -= 1;
                assert!(
                    nodes_mesh::evaluate_field(&geo, domain, &field, &mut budget).is_err(),
                    "seed {seed}"
                );
                assert_eq!(budget, work - 1, "seed {seed}");
                let mut flagged = geo.clone();
                flagged.custom_normals = true;
                let declined =
                    nodes_mesh::evaluate_field(&flagged, domain, &field, &mut { usize::MAX })
                        .is_err();
                assert_eq!(declined, matches!(*field, Field::Normal), "seed {seed}");
            }
            Ok(())
        }
        // Clamp in Min Max mode is `min(max(value, min), max)`, so the upper
        // bound wins when the bounds are crossed. Cross Product multiplies
        // in double precision and rounds once.
        #[test]
        fn p_pc_55_clamp_and_cross_follow_blender_arithmetic() -> Result<()> {
            let geo = Geo {
                positions: vec![[0.0; 3]],
                complete: true,
                ..Geo::default()
            };
            let float = |v: f32| Rc::new(Field::Const(Scalar::Float(v)));
            let vector = |v: [i64; 3]| Rc::new(Field::Const(Scalar::Vector(v.map(|c| c as f32))));
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let [value, min, max] = [0; 3].map(|_| 8.0 * unit(&mut next) - 4.0);
                let field = Rc::new(Field::Clamp(false, [float(value), float(min), float(max)]));
                let out =
                    nodes_mesh::evaluate_field(&geo, Domain::Point, &field, &mut { usize::MAX })?;
                assert_eq!(
                    *out,
                    Data::Float(vec![value.max(min).min(max)]),
                    "seed {seed}"
                );
                // Whole numbers below 2^23, whose products a float rounds
                // and a double holds exactly.
                let mut whole = || i64::from(next() % (1 << 24)) - (1 << 23);
                let a = [whole(), whole(), whole()];
                let b = [whole(), whole(), whole()];
                let field = Rc::new(Field::VectorMath(4, vec![vector(a), vector(b), float(1.0)]));
                let out =
                    nodes_mesh::evaluate_field(&geo, Domain::Point, &field, &mut { usize::MAX })?;
                let exact = [
                    a[1] * b[2] - a[2] * b[1],
                    a[2] * b[0] - a[0] * b[2],
                    a[0] * b[1] - a[1] * b[0],
                ];
                assert_eq!(
                    *out,
                    Data::Vector(vec![exact.map(|c| c as f32)]),
                    "seed {seed}"
                );
            }
            Ok(())
        }

        // A mesh without vertices is not realized by a join: it gives the
        // result no material slot and no vertex group, wherever it stands
        // among the inputs.
        #[test]
        fn p_pc_55_join_leaves_out_meshes_without_vertices() -> Result<()> {
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let mut a = mesh(&mut next);
                let mut b = mesh(&mut next);
                a.materials = vec![11 + u64::from(next() % 2)];
                b.materials = if next().is_multiple_of(2) {
                    Vec::new()
                } else {
                    vec![12, 13]
                };
                let empty = Geo {
                    materials: vec![20, 11],
                    groups: vec!["unused".into()],
                    complete: true,
                    ..Geo::default()
                };
                let mut parts = vec![&a, &b];
                parts.insert(next() as usize % 3, &empty);
                let with = Geo::join(&parts, &mut { usize::MAX })?;
                let without = Geo::join(&[&a, &b], &mut { usize::MAX })?;
                assert_eq!(with, without, "seed {seed}");
            }
            Ok(())
        }
        // Join Geometry: elements are appended in input order with shifted
        // indices, materials are merged by first appearance, and data
        // missing on one input reads as zero.
        #[test]
        fn p_pc_55_join_appends_and_fills_defaults() -> Result<()> {
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let mut a = mesh(&mut next);
                let mut b = mesh(&mut next);
                a.materials = vec![7, 9];
                b.materials = vec![9, 5];
                a.set_attr(
                    "material_index",
                    Domain::Face,
                    Data::Int((0..a.face_count()).map(|_| (next() % 2) as i32).collect()),
                    Storage::Array,
                );
                b.set_attr(
                    "material_index",
                    Domain::Face,
                    Data::Int((0..b.face_count()).map(|_| (next() % 2) as i32).collect()),
                    Storage::Array,
                );
                b.attrs.retain(|attr| attr.name != "e");
                let out = Geo::join(&[&a, &b], &mut { usize::MAX })?;
                check_topology(&out);
                assert_eq!(out.materials, vec![7, 9, 5], "seed {seed}");
                let (va, ea) = (a.positions.len(), a.edges.len());
                assert_eq!(
                    out.positions,
                    [a.positions.clone(), b.positions.clone()].concat()
                );
                assert_eq!(&out.edges[..ea], &a.edges[..]);
                assert_eq!(
                    out.edges[ea..],
                    b.edges
                        .iter()
                        .map(|e| e.map(|v| v + va as i32))
                        .collect::<Vec<_>>()[..]
                );
                let mut expected = faces(&a);
                expected.extend(
                    faces(&b)
                        .into_iter()
                        .map(|f| f.into_iter().map(|v| v + va as i32).collect::<Vec<_>>()),
                );
                assert_eq!(faces(&out), expected, "seed {seed}");
                let (Data::Float(joined), Data::Float(first)) =
                    (column(&out, "e"), column(&a, "e"))
                else {
                    panic!("edge attribute");
                };
                assert_eq!(&joined[..ea], &first[..]);
                assert!(joined[ea..].iter().all(|&v| v == 0.0), "seed {seed}");
                let (Data::Int(index), Data::Int(ia), Data::Int(ib)) = (
                    column(&out, "material_index"),
                    column(&a, "material_index"),
                    column(&b, "material_index"),
                ) else {
                    panic!("material indices");
                };
                for (f, &i) in index.iter().enumerate() {
                    let expected = if f < ia.len() {
                        a.materials[ia[f] as usize]
                    } else {
                        b.materials[ib[f - ia.len()] as usize]
                    };
                    assert_eq!(out.materials[i as usize], expected, "seed {seed}");
                }
            }
            Ok(())
        }

        // Joined material indices (`join_mesh_material_indices`): none for
        // a result with a single slot. Otherwise each mesh's index goes
        // through its slot map, and one outside its slots becomes the
        // mesh's first slot when the indices are stored as one value and
        // slot zero of the result when they are an array. Where the storage
        // is not known and the two differ, the join is declined.
        #[test]
        fn p_pc_55_join_maps_stray_material_indices_by_storage() -> Result<()> {
            let pool = [3u64, 5, 7];
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let a = {
                    let mut a = mesh(&mut next);
                    a.materials = (0..next() as usize % 3).map(|i| pool[i]).collect();
                    a
                };
                let mut b = mesh(&mut next);
                let base = if next().is_multiple_of(2) { 0 } else { 2 };
                b.materials = (0..next() as usize % 3)
                    .map(|i| pool[(base + i) % 3])
                    .collect();
                let storage =
                    [Storage::Single, Storage::Array, Storage::Unsure][next() as usize % 3];
                let stored = (next() % 4) as i32 - 1;
                let indices: Vec<i32> = (0..b.face_count())
                    .map(|_| match storage {
                        Storage::Single => stored,
                        _ => (next() % 4) as i32 - 1,
                    })
                    .collect();
                b.set_attr(
                    "material_index",
                    Domain::Face,
                    Data::Int(indices.clone()),
                    storage,
                );
                let result = Geo::join(&[&a, &b], &mut { usize::MAX });

                // The slots of the result: each mesh's own, or the empty
                // one for a mesh without any.
                let mut slots: Vec<u64> = Vec::new();
                for part in [&a, &b] {
                    let own: &[u64] = if part.materials.is_empty() {
                        &[0]
                    } else {
                        &part.materials
                    };
                    for &material in own {
                        if !slots.contains(&material) {
                            slots.push(material);
                        }
                    }
                }
                if slots.len() <= 1 {
                    assert!(result?.attr("material_index").is_none(), "seed {seed}");
                    continue;
                }
                let slot =
                    |material: u64| slots.iter().position(|&s| s == material).unwrap() as i32;
                let first = |part: &Geo| slot(part.materials.first().copied().unwrap_or(0));
                let mut expected = vec![first(&a); a.face_count()];
                let mut ambiguous = false;
                for &index in &indices {
                    let own = usize::try_from(index)
                        .ok()
                        .and_then(|i| b.materials.get(i).copied());
                    expected.push(match (own, storage) {
                        (Some(material), _) => slot(material),
                        (None, _) if b.materials.is_empty() => first(&b),
                        (None, Storage::Single) => first(&b),
                        (None, Storage::Array) => 0,
                        (None, Storage::Unsure) => {
                            ambiguous |= first(&b) != 0;
                            0
                        }
                    });
                }
                if ambiguous {
                    assert!(result.is_err(), "seed {seed}");
                    continue;
                }
                let out = result?;
                assert_eq!(out.materials, slots, "seed {seed}");
                assert_eq!(
                    column(&out, "material_index"),
                    &Data::Int(expected),
                    "seed {seed}"
                );
            }
            Ok(())
        }
    }

    // P-PC-51: scene-level evaluation around the meshes. Noise F-Modifiers    // on object channels follow Blender's value modifier stack, a material
    // whose output has no shader link is a surface without closures, and a
    // collection Empty draws one copy of every scene prototype it contains.
    mod p_pc_51_world_instances {
        use super::super::super::*;
        use crate::blend_bridge::surface;
        use ba_anim::{
            action, fcurve,
            fmodifier::{self, Noise},
        };
        use ba_blend::rig::{Action, AnimData, FCurve, Keyframe};
        use ba_scene_graph::{Entity, Scene, shader::Value};
        const TRIALS: usize = 1024;
        const RANGE: i32 = 1 << 4;
        const INFLUENCE: i32 = 1 << 5;

        fn rng(seed: usize) -> impl FnMut() -> u32 {
            let mut s = (seed as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            move || {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 32) as u32
            }
        }

        fn unit(next: &mut impl FnMut() -> u32) -> f32 {
            (next() % 4096) as f32 / 4096.
        }

        // One draw in four moves a coordinate next to Perlin's 1e5 period or
        // its 1e6 precision correction, on either side of zero.
        fn far(near: f32, next: &mut impl FnMut() -> u32) -> f32 {
            let sign = if next() & 1 == 0 { 1. } else { -1. };
            match next() % 8 {
                0 => sign * (99_990. + 20. * unit(next)),
                1 => sign * (999_990. + 20. * unit(next)),
                _ => near,
            }
        }

        // Blender 5.3.1 `FCurve.evaluate()` results: frame, keyframe value,
        // modified value, then per modifier flag, influence, sfra, efra,
        // blendin, blendout, size, strength, phase, offset, roughness,
        // lacunarity, depth and modification. Floats are stored as bits.
        type Oracle = (u32, u32, u32, &'static [[u32; 14]]);
        #[rustfmt::skip]
        const BLENDER: &[Oracle] = &[
        (0x41adcd96, 0x3ededf64, 0x3eea3941, &[[0, 0x3f20e1e7, 0x405caeb7, 0x42577310, 0x00000000, 0x00000000, 0x3f800000, 0x3d7a1a35, 0x3f800000, 0x00000000, 0x00000000, 0x3f6014c7, 0, 1]]),
        (0x41900000, 0x3f133333, 0x3e058c50, &[[48, 0x3f526dad, 0x422b8d65, 0x426e114f, 0x41659f35, 0x00000000, 0x00000000, 0xc0584e33, 0xc5c4f5b8, 0x00000000, 0x3f5c9247, 0x40000000, 8, 1], [16, 0x3e435f05, 0xc187233b, 0x41c472fe, 0x415c6cfe, 0x41291e78, 0x3f800000, 0xbfcb1726, 0x00000000, 0xc2fee83f, 0x00000000, 0x00000000, 1, 1]]),
        (0x42d74c8a, 0xc0200000, 0xc04a2753, &[[0, 0x3f6a9b37, 0xc1126463, 0x428d3e32, 0x414dda64, 0x00000000, 0x411d71ba, 0xbf92508e, 0x49be2cc8, 0x00000000, 0x3ed33d94, 0x407975c4, 0, 1]]),
        (0x42540000, 0xbf3ccccc, 0xbfee7ebb, &[[48, 0x3f6d9724, 0x41765695, 0x42b37964, 0x41b61b6c, 0x41642399, 0x3f800000, 0xc05d0293, 0x3f800000, 0x00000000, 0x3f000000, 0x00000000, 0, 1]]),
        (0x42848867, 0xbf9e142a, 0x401dcc29, &[[8, 0x3f5914ba, 0x40b7f082, 0x42835535, 0x411e36cb, 0x00000000, 0x00000000, 0xc0568dcd, 0x00000000, 0x418c2631, 0x3eacb077, 0x40135789, 0, 3], [16, 0x3ef6e117, 0xc095cf7f, 0x425e8446, 0x00000000, 0x41c18772, 0x42461209, 0x3f1cbe43, 0x498e0e33, 0x00000000, 0x3f000000, 0x40000000, 3, 1], [0, 0x3e514c58, 0x422fbed5, 0x42b2c8f2, 0x00000000, 0x3e4d53f7, 0x3f800000, 0xc08052df, 0x00000000, 0x416ea5d3, 0x3f000000, 0x402ee1c7, 8, 3]]),
        (0xc23104be, 0x3fa00000, 0x3f9df619, &[[32, 0x3f5edf27, 0x421e537f, 0x42cfbab7, 0x00000000, 0x41d20de0, 0x00000000, 0x3ab8ab3d, 0xc32ae14c, 0x00000000, 0x00000000, 0x40000000, 3, 0], [0, 0x3f015afe, 0xc0d15a17, 0xc087caed, 0x40131e54, 0x40131e54, 0x00000000, 0x4001f935, 0xc417eddf, 0x00000000, 0x3f000000, 0x00000000, 5, 3], [16, 0x3f78199e, 0x423aa309, 0x42afd1e1, 0x00000000, 0x00000000, 0x407bf2df, 0x4039d544, 0x4a010237, 0xc3429e05, 0x3f000000, 0x40000000, 8, 0]]),
        (0x42d0c3a4, 0xc0200000, 0xc01f7fa2, &[[32, 0x3e7fa700, 0x418991fc, 0x41a53c9b, 0x00000000, 0x00000000, 0x41fe232f, 0xc06264f0, 0x493edf6a, 0x4249f0e1, 0x3f000000, 0x40000000, 0, 0], [0, 0x3f01ec8d, 0x40032db8, 0x422e63e6, 0x416dfb68, 0x00000000, 0x423a03f6, 0x3f2764bb, 0xc92ea41b, 0x00000000, 0x00000000, 0x40000000, 8, 1]]),
        (0x40a00000, 0x3f880000, 0x3f51cf40, &[[32, 0x3ebd9f2f, 0x4117d996, 0x41ac4507, 0x410207ca, 0x4140b078, 0x4001baa1, 0x3f2fc017, 0x00000000, 0x00000000, 0x3efdc1f5, 0x40000000, 0, 3], [8, 0x3f2e8e5a, 0x408e9ec7, 0x4291d825, 0x41e714e5, 0x419b3ebd, 0x40c0a04e, 0x3f97f08a, 0x3f800000, 0x00000000, 0x00000000, 0x3f925b63, 8, 2]]),
        (0xc1ebcf46, 0x3fa00000, 0x405d5303, &[[16, 0x3da6a9c0, 0x423e4f79, 0x42e53235, 0x00000000, 0x41369134, 0x00000000, 0x409c0693, 0x3f800000, 0x00000000, 0x00000000, 0x3ee9b048, 5, 0], [0, 0x3ebe28ed, 0x42043373, 0x42ce7127, 0x41a69b60, 0x00000000, 0x42026f83, 0xc06bab4b, 0x446deec3, 0xc30dc56d, 0x00000000, 0x4001ef3b, 5, 2]]),
        (0xc173c9ee, 0x3fa00000, 0x4029e569, &[[16, 0x3e966efa, 0xc1294d4f, 0x42897a96, 0x00000000, 0x00000000, 0x00000000, 0x3f12068b, 0xc337b181, 0x42bfb256, 0x3f000000, 0x40000000, 8, 0], [48, 0x3deb7cdc, 0x41a08aa7, 0x4294edec, 0x4144541b, 0x404135e3, 0x3f800000, 0x401ee464, 0xc44fea70, 0x00000000, 0x00000000, 0x00000000, 8, 1], [0, 0x3f546eea, 0x425a1d0f, 0x430102ae, 0x00000000, 0x4138c18d, 0x00000000, 0x407fee5b, 0x00000000, 0xc28274f6, 0x00000000, 0x404918a5, 2, 1]]),
        (0x42500000, 0xbf333334, 0xbefcaee4, &[[0, 0x3f3d8d71, 0x42282d31, 0x42b6561c, 0x00000000, 0x416740b8, 0x00000000, 0x3f125aa0, 0x00000000, 0x00000000, 0x00000000, 0x40000000, 8, 1], [32, 0x3c1378de, 0x41bcfca1, 0x42957461, 0x00000000, 0x00000000, 0x00000000, 0x3fe3ae50, 0x4a319a29, 0x00000000, 0x3efc6f92, 0x40000000, 2, 1], [24, 0x3e8cae86, 0x41fc2da5, 0x42a91c1a, 0x00000000, 0x00000000, 0x40d0940a, 0x409bf617, 0x00000000, 0x00000000, 0x3f3d579e, 0x403256c1, 5, 2]]),
        (0x3ff430e5, 0x3f96d7c4, 0x40034b7c, &[[48, 0x3f1a224b, 0xc13829db, 0x42808fb6, 0x00000000, 0x40c637c0, 0x00000000, 0xc0678445, 0x00000000, 0xc2589927, 0x3f000000, 0x00000000, 1, 2], [16, 0x3f5c5a00, 0x4251be92, 0x42c99ca3, 0x00000000, 0x00000000, 0x3f800000, 0xbffab7d6, 0x3f800000, 0x00000000, 0x00000000, 0x4041daeb, 3, 1]]),
        (0x42c40000, 0xc01b3333, 0x40a415df, &[[0, 0x3e0ec7c7, 0xc1837847, 0x4226fc1d, 0x41da0ee3, 0x00000000, 0x00000000, 0xc09f6af4, 0x00000000, 0xc2a94bb2, 0x3f000000, 0x00000000, 5, 3]]),
        (0x42a2c2bb, 0xbfe6a026, 0xbff8e146, &[[32, 0x3e7b01ae, 0x426c6082, 0x42fbf908, 0x00000000, 0x00000000, 0x41153797, 0x4024fe6b, 0x3f800000, 0x00000000, 0x3f000000, 0x3f723d7f, 0, 2]]),
        (0x428e5337, 0xbfb59486, 0xc0229ad1, &[[16, 0x3edf107a, 0x4230631b, 0x42da352e, 0x00000000, 0x00000000, 0x411eb2b4, 0x3f98170d, 0x3f800000, 0x00000000, 0x3f000000, 0x3fff48c2, 0, 2], [32, 0x3eaad98d, 0x41b2b08a, 0x42788d59, 0x40a54f7c, 0x00000000, 0x416405d7, 0x3f1fa640, 0x49fc7508, 0xc268c094, 0x00000000, 0x00000000, 3, 2], [32, 0x3e837fd0, 0x4221c42a, 0x42882f32, 0x415e69cf, 0x00000000, 0x4056762e, 0x4040072a, 0xc9388030, 0xc334e476, 0x3f502ceb, 0x400ce51a, 1, 2]]),
        (0x42c82d32, 0xc0200000, 0xc02cfbf0, &[[16, 0x3f34f736, 0x4191665e, 0x428926b2, 0x4192238d, 0x41bb2008, 0x00000000, 0xc03ecb02, 0x00000000, 0x41675f44, 0x3f2d11e6, 0x40000000, 8, 1], [0, 0x3f6fbe23, 0x420fb290, 0x4273e3bb, 0x00000000, 0x00000000, 0x42173266, 0x4080b53f, 0x4a08d300, 0x00000000, 0x3e93cd06, 0x3f879b3c, 1, 0]]),
        (0xc0c00000, 0x3fa00000, 0xc00f92c0, &[[32, 0x3f68a770, 0x41063e01, 0x4268db29, 0x00000000, 0x41976a11, 0x4200a78b, 0xc092d12d, 0xc4069992, 0x00000000, 0x3eb00a51, 0x00000000, 3, 3]]),
        (0x41ad9491, 0x3edf683e, 0x3ecc49dc, &[[16, 0x3ca6b98b, 0x42189dd0, 0x428be255, 0x41045d50, 0x00000000, 0x00000000, 0x402a0b61, 0x49bbe865, 0x00000000, 0x00000000, 0x3ec1fe8e, 1, 2], [48, 0x3f11d698, 0x4227bd1c, 0x423d2d06, 0x3fe04368, 0x00000000, 0x4215f1e0, 0x402ad9cb, 0x00000000, 0x00000000, 0x3f000000, 0x00000000, 8, 3], [32, 0x3f6d6a5b, 0x40cb5200, 0x41f1276e, 0x41be52ee, 0x00000000, 0x00000000, 0xbf4fd06c, 0x3f800000, 0xc3340583, 0x3f67511f, 0x400a70eb, 1, 0]]),
        (0x42240000, 0xbe933334, 0xbee3a841, &[[0, 0x3ec6a89b, 0x40af78ec, 0x41134e67, 0x00000000, 0x00000000, 0x00000000, 0x3f8ac8e6, 0x48ea28d4, 0x00000000, 0x00000000, 0x3f8321ac, 1, 0]]),
        (0x40a00000, 0x3f880000, 0xbf9b1068, &[[0, 0x3f08f8bf, 0x4225d201, 0x42df5f09, 0x00000000, 0x00000000, 0x00000000, 0xc03b3257, 0x492575b5, 0x00000000, 0x3dc981fb, 0x00000000, 8, 1], [16, 0x3f247fc6, 0xc14c9ca6, 0xc024d0e0, 0x4123686e, 0x00000000, 0x00000000, 0xc06dbada, 0x00000000, 0x00000000, 0x3f619d0d, 0x4074698e, 2, 1], [8, 0x3d21b0d4, 0x419b8362, 0x42bf807b, 0x00000000, 0x4080f2da, 0x40a679d0, 0x3fce997f, 0x00000000, 0x00000000, 0x3f000000, 0x00000000, 2, 2]]),
        (0x41f00000, 0x3e000000, 0x3de64937, &[[16, 0x3f6a5264, 0x3f78453a, 0x4272ad2f, 0x41deb681, 0x41c2bc74, 0x00000000, 0x408c1290, 0xc4783689, 0x00000000, 0x00000000, 0x3fb2dd09, 2, 3]]),
        (0x428aae34, 0xbfacd54a, 0xbfa05834, &[[0, 0x3f204605, 0x42641dce, 0x42d4bbce, 0x40e17bc5, 0x00000000, 0x00000000, 0xbf2390cf, 0x43dbff3c, 0x00000000, 0x00000000, 0x40000000, 0, 0], [48, 0x3f52cf20, 0x41134d70, 0x41d8bd23, 0x00000000, 0x00000000, 0x3fb630b7, 0x409321a1, 0x3f800000, 0x42dee305, 0x3f000000, 0x40000000, 2, 3], [48, 0x3d997bf0, 0xc0e22f3c, 0x42576987, 0x4189bbd1, 0x00000000, 0x4237bb16, 0xbfe329aa, 0xc41d39bd, 0x00000000, 0x3f000000, 0x40000000, 0, 1]]),
        (0x42b20000, 0xc005999a, 0xbfad475e, &[[16, 0x3f44d1f5, 0x42609c0d, 0x43045e90, 0x00000000, 0x00000000, 0x4115b743, 0xbf9e0b9f, 0x3f800000, 0x00000000, 0x00000000, 0x00000000, 8, 2], [48, 0x3f123de4, 0x415c66a2, 0x4242ee17, 0x00000000, 0x408edca3, 0x00000000, 0x404c714a, 0x3f800000, 0x00000000, 0x3f000000, 0x404d602a, 3, 2], [16, 0x3f041a1d, 0x41d0ed69, 0x42a8b370, 0x00000000, 0x00000000, 0x3f48b4cc, 0x406d7659, 0x491a4fab, 0xc2abe790, 0x00000000, 0x402876fa, 2, 1]]),
        (0x4207d122, 0xbcbebd80, 0xbf70483a, &[[16, 0x3f6ba125, 0x415e89cf, 0x42461ab4, 0x41b81bbb, 0x00000000, 0x3f800000, 0x402d7f0c, 0x43e5fef1, 0x00000000, 0x3f000000, 0x00000000, 5, 2], [32, 0x3efdcfd0, 0xc0253c90, 0x410b0283, 0x00000000, 0x00000000, 0x417ef43d, 0x3e758cb6, 0x43af5ccf, 0x00000000, 0x3de7b960, 0x00000000, 8, 0]]),
        (0xc23cc702, 0x3fa00000, 0x3f667aee, &[[0, 0x3ee301d1, 0x3edb3936, 0x423638e6, 0x00000000, 0x4117b421, 0x3f800000, 0x3f81d950, 0x43f6ae51, 0x00000000, 0x3ef247c4, 0x40000000, 0, 3]]),
        (0x42b9f0a2, 0xc00f20c3, 0xc014dcec, &[[16, 0x3d8b2a85, 0x4240e6ca, 0x42e157e4, 0x00000000, 0x00000000, 0x40ed2b96, 0xbdf52ab8, 0x00000000, 0x00000000, 0x3f000000, 0x40000000, 3, 1], [0, 0x3ecf3bc8, 0x41bc461d, 0x428a6913, 0x00000000, 0x3ec5551d, 0x3f800000, 0xbe8eb8e1, 0x3f800000, 0x42946d9f, 0x3f000000, 0x3c22cc7b, 5, 0], [8, 0x3f160f4c, 0x420783da, 0x42a9b2e2, 0x41dee262, 0x41758f8a, 0x410bbf7e, 0x3fc24bfc, 0x3f800000, 0x42d3f4d7, 0x3e75fe38, 0x00000000, 8, 1]]),
        (0x42b00000, 0xc0033333, 0xc01f4e66, &[[24, 0x3f516947, 0x4266fbad, 0x42cbdd11, 0x41c8b4c2, 0x00000000, 0x408b115e, 0x409901bf, 0x42cfb42a, 0x432bfad7, 0x3f000000, 0x00000000, 0, 0], [0, 0x3e4f3cbc, 0xc138bbef, 0x424a1632, 0x00000000, 0x3c91c947, 0x3f7a1df7, 0xc05a2297, 0x4a09896b, 0x00000000, 0x3f000000, 0x00000000, 3, 0], [48, 0x3f31b5cb, 0x40a94fee, 0x429e2f9b, 0x41aa0dec, 0x00000000, 0x4046fae9, 0xc07ea187, 0x3f800000, 0x00000000, 0x3f4d22ef, 0x00000000, 2, 3]]),
        (0x41900000, 0x3f133333, 0xbb8aecea, &[[16, 0x3f338b26, 0x4034ed77, 0x42052514, 0x00000000, 0x40918a4b, 0x00000000, 0x3f91c6a8, 0x49dfcefb, 0x00000000, 0x3f000000, 0x3fb025c9, 8, 0], [0, 0x3f654038, 0x406df4b9, 0x41d99ad0, 0x00000000, 0x41574088, 0x41198111, 0xbd26bf1d, 0xc3ffcb0e, 0xc31c58df, 0x3e1bec77, 0x00000000, 3, 3]]),
        (0x42e1c98a, 0xc0200000, 0xc0137410, &[[0, 0x3ec41015, 0xc11b2848, 0x426dd88d, 0x00000000, 0x41216993, 0x00000000, 0xbfa8b221, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0, 0], [56, 0x3eac6439, 0xc125df55, 0x41976d5c, 0x00000000, 0x00000000, 0x00000000, 0xc09a662f, 0x3f800000, 0x00000000, 0x3f000000, 0x4064129d, 1, 3]]),
        (0x40400000, 0x3f91999a, 0x3f900eb6, &[[56, 0x3ebc8997, 0xc0f394b1, 0x41e2ef65, 0x410a1f32, 0x00000000, 0x3f800000, 0x4093ada8, 0x3f800000, 0x00000000, 0x00000000, 0x3f8f4629, 3, 3], [32, 0x3f0d714b, 0x411d1997, 0x42492c2f, 0x00000000, 0x41d6bff2, 0x3f800000, 0x3e1626e5, 0x3f800000, 0x00000000, 0x00000000, 0x406e5af0, 0, 0]]),
        (0x40c00000, 0x3f833333, 0x3f9c940a, &[[48, 0x3eb6037d, 0xc1029bbb, 0x42079175, 0x40baada4, 0x419f5f6f, 0x41012162, 0x3f8f2680, 0x00000000, 0xc2568a1c, 0x3f4fe9c1, 0x00000000, 1, 1]]),
        (0x42e6e866, 0xc0200000, 0xc05b2c9f, &[[0, 0x3f3378fc, 0x4252bd4b, 0x42ad0bae, 0x00000000, 0x3fb8d61b, 0x417576fe, 0xc00698e2, 0x43b07c45, 0x00000000, 0x00000000, 0x405f9b7f, 3, 0], [32, 0x3f4d4676, 0xc1140c6b, 0xc0e76ba9, 0x40015a5a, 0x00000000, 0x00000000, 0x40094d94, 0xc41e3fb3, 0x00000000, 0x00000000, 0x40000000, 2, 3]]),
        (0x42b20000, 0xc005999a, 0xbfa6186c, &[[0, 0x3f091adc, 0x423f4611, 0x42923e70, 0x00000000, 0x401ee9c6, 0x40b9d6fc, 0x3f938967, 0x00000000, 0x00000000, 0x00000000, 0x406f5b63, 5, 0], [0, 0x3d76cb54, 0x425a787e, 0x4305da1a, 0x41a98d27, 0x4113f923, 0x3f800000, 0xc09d65ab, 0x00000000, 0xc2ed0751, 0x3f000000, 0x00000000, 1, 2], [0, 0x3ed8122b, 0x41393851, 0x420ed8e9, 0x40e97982, 0x411f5a49, 0x40d2a369, 0x40427c48, 0x49ebe16a, 0xc2bb5cc7, 0x3f000000, 0x00000000, 3, 2]]),
        (0x42ac6006, 0xbffdb342, 0x3ec13950, &[[0, 0x3f533568, 0x42126fd3, 0x42dc3228, 0x4062ae40, 0x00000000, 0x00000000, 0xc082e573, 0x49a4f28d, 0x00000000, 0x3e1167b9, 0x3f5c098b, 1, 2]]),
        (0x40400000, 0x3f91999a, 0xbf199b4d, &[[0, 0x3ea63a00, 0x4225482d, 0x42e621b4, 0x00000000, 0x41d6d796, 0x421e1449, 0xc043f3ce, 0x42b20b2a, 0xc2e08d6c, 0x3f000000, 0x40131bef, 8, 1], [16, 0x3f2d5dd3, 0xc0190fbb, 0x40ad5ab8, 0x40a88b09, 0x00000000, 0x3f800000, 0x3d9fbdfa, 0x00000000, 0xc264fd30, 0x00000000, 0x40000000, 8, 1]]),
        (0x421d41ba, 0xbe65aa28, 0x3f943780, &[[16, 0x3f047e2c, 0xbf94c432, 0x42900f36, 0x00000000, 0x3fe78e12, 0x3f800000, 0x40406b4b, 0x4922606b, 0x00000000, 0x3f5dcd99, 0x00000000, 1, 1]]),
        (0x42ba0000, 0xc00f3333, 0xbfd03542, &[[48, 0x3f353fb2, 0x41e29c0b, 0x423fe66c, 0x4170c791, 0x00000000, 0x40a54886, 0x3f6ecf37, 0x00000000, 0xc311934f, 0x00000000, 0x00000000, 2, 3], [0, 0x3e0704b7, 0xc143eb84, 0x40afe357, 0x40e22a66, 0x00000000, 0x00000000, 0x3f8248c2, 0x49d0388d, 0xc2416f36, 0x3f63fea2, 0x40000000, 1, 1], [48, 0x3ecb3f6a, 0x426a8c5b, 0x42f00f6e, 0x3f60b954, 0x411142b3, 0x00000000, 0xbee73d5e, 0x00000000, 0x00000000, 0x3f000000, 0x3f642c3d, 8, 0]]),
        (0x42400000, 0xbf0ccccc, 0xc0114d0e, &[[16, 0x3f455cf7, 0x423d6204, 0x42cb4e30, 0x40248b7a, 0x404d6a32, 0x00000000, 0x3fdc6148, 0xc3cb3ae5, 0x00000000, 0x00000000, 0x403be88b, 1, 0], [0, 0x3d022dc6, 0xc14067cc, 0x41a46837, 0x00000000, 0x41cec6a0, 0x00000000, 0xc045625b, 0x445f72b6, 0x00000000, 0x3f000000, 0x3e75e081, 5, 1]]),
        (0x4300a044, 0xc0200000, 0xc0877a08, &[[0, 0x3d2b717a, 0xc144e9dd, 0xc1317f76, 0x00000000, 0x3f9b5338, 0x00000000, 0xc0827260, 0x4a156426, 0x427056e3, 0x3f427e79, 0x00000000, 3, 1], [16, 0x3f6c4d75, 0x3fc15d32, 0x4201f663, 0x00000000, 0x00000000, 0x4235dadb, 0xc00012b2, 0x3f800000, 0xc2dcff22, 0x3f4dfbf1, 0x40000000, 1, 0]]),
        (0x41a80000, 0x3eeccccc, 0x3f1e92b2, &[[32, 0x3eef6c96, 0x41dcde83, 0x4292c73b, 0x00000000, 0x00000000, 0x00000000, 0x3fa519bf, 0xc4574025, 0x00000000, 0x00000000, 0x00000000, 2, 1]]),
        // Stored values RNA would not accept: depth -1, an infinite size
        // and the largest depth, patched into the file Blender then read.
        (0x40e00000, 0x3fa00000, 0xffc00000, &[[0, 0x3f800000, 0, 0, 0, 0, 0x40800000, 0x3f400000, 0x40500000, 0x3fc00000, 0x3f000000, 0x3f800000, 0xffffffff, 0]]),
        (0x41580000, 0x3fa00000, 0xffc00000, &[[0, 0x3f800000, 0, 0, 0, 0, 0x40800000, 0x3f400000, 0x40500000, 0x3fc00000, 0x3f000000, 0x3f800000, 0xffffffff, 0]]),
        (0x40e00000, 0x3fa00000, 0x3f91a565, &[[0, 0x3f800000, 0, 0, 0, 0, 0x7f800000, 0x3f400000, 0x40500000, 0x3fc00000, 0x3f000000, 0x3f800000, 2, 0]]),
        (0x41580000, 0x3fa00000, 0x3f91a565, &[[0, 0x3f800000, 0, 0, 0, 0, 0x7f800000, 0x3f400000, 0x40500000, 0x3fc00000, 0x3f000000, 0x3f800000, 2, 0]]),
        (0x40e00000, 0x3fa00000, 0x3fa435a4, &[[0, 0x3f800000, 0, 0, 0, 0, 0x40800000, 0x3f400000, 0x40500000, 0x3fc00000, 0x3f000000, 0x3f800000, 32767, 0]]),
        (0x41580000, 0x3fa00000, 0x3f9e314a, &[[0, 0x3f800000, 0, 0, 0, 0, 0x40800000, 0x3f400000, 0x40500000, 0x3fc00000, 0x3f000000, 0x3f800000, 32767, 0]]),
        ];

        fn stack(rows: &[[u32; 14]]) -> Vec<Noise> {
            rows.iter()
                .map(|r| Noise {
                    flag: r[0] as i32,
                    influence: f32::from_bits(r[1]),
                    sfra: f32::from_bits(r[2]),
                    efra: f32::from_bits(r[3]),
                    blendin: f32::from_bits(r[4]),
                    blendout: f32::from_bits(r[5]),
                    size: f32::from_bits(r[6]),
                    strength: f32::from_bits(r[7]),
                    phase: f32::from_bits(r[8]),
                    offset: f32::from_bits(r[9]),
                    roughness: f32::from_bits(r[10]),
                    lacunarity: f32::from_bits(r[11]),
                    depth: r[12] as i16,
                    modification: r[13] as i16,
                })
                .collect()
        }

        fn constant(value: f32, flag: i32) -> FCurve {
            FCurve {
                old: 0x5100,
                rna_path: "location".into(),
                flag,
                keyframes: vec![Keyframe {
                    frame: 1.,
                    value,
                    co: [1., value],
                    handle_left: [0., value],
                    handle_right: [2., value],
                    ..Keyframe::default()
                }],
                ..FCurve::default()
            }
        }

        // Jenkins lookup3 final mix of two keys, as `noise::hash(kx, ky)`.
        fn lattice(x: i64, y: i64) -> u32 {
            let init = 0xdead_beef_u32.wrapping_add(8 + 13);
            let (mut a, mut b, mut c) = (
                init.wrapping_add(x as u32),
                init.wrapping_add(y as u32),
                init,
            );
            c ^= b;
            c = c.wrapping_sub(b.rotate_left(14));
            a ^= c;
            a = a.wrapping_sub(c.rotate_left(11));
            b ^= a;
            b = b.wrapping_sub(a.rotate_left(25));
            c ^= b;
            c = c.wrapping_sub(b.rotate_left(16));
            a ^= c;
            a = a.wrapping_sub(c.rotate_left(4));
            b ^= a;
            b = b.wrapping_sub(a.rotate_left(14));
            c ^= b;
            c.wrapping_sub(b.rotate_left(24))
        }

        // Textbook improved Perlin noise in double precision with the
        // eight 2D gradients (+-1, +-2) and (+-2, +-1) Blender selects.
        fn perlin(x: f64, y: f64) -> f64 {
            let (x0, y0) = (x.floor(), y.floor());
            let fade = |t: f64| t.powi(3) * (10. + t * (6. * t - 15.));
            let dot = |ix: f64, iy: f64| {
                let h = lattice((x0 + ix) as i64, (y0 + iy) as i64) & 7;
                let (dx, dy) = (x - x0 - ix, y - y0 - iy);
                let sign = |on: u32| if on != 0 { -1. } else { 1. };
                if h < 4 {
                    sign(h & 1) * dx + sign(h & 2) * 2. * dy
                } else {
                    sign(h & 1) * dy + sign(h & 2) * 2. * dx
                }
            };
            let (u, v) = (fade(x - x0), fade(y - y0));
            let lerp = |a: f64, b: f64, t: f64| a + (b - a) * t;
            0.6616
                * lerp(
                    lerp(dot(0., 0.), dot(1., 0.), u),
                    lerp(dot(0., 1.), dot(1., 1.), u),
                    v,
                )
        }

        // `fcm_noise_evaluate` and `evaluate_value_fmodifiers` in doubles.
        // Octave positions use Blender's single-precision products so the
        // lattice cell is the same; everything else is exact arithmetic.
        fn model(stack: &[Noise], value: f32, time: f32) -> f64 {
            let mut value = f64::from(value);
            for m in stack {
                let restricted = m.flag & RANGE != 0;
                if m.flag & 9 != 0 || restricted && !(m.sfra <= time && m.efra >= time) {
                    continue;
                }
                let scale = if m.size == 0. { 0. } else { 1. / m.size };
                let p = [(time - m.offset) * scale + 0.618_034, m.phase];
                let (mut fscale, mut amp, mut total, mut sum) = (1f32, 1., 0., 0.);
                // `perlin_signed` repeats every 1e5 and moves half a cell
                // from 1e6 on, both in single precision.
                let wrap = |v: f32| v % 100_000. + if v.abs() >= 1e6 { 0.5 } else { 0. };
                for _ in 0..=m.depth {
                    let [x, y] = p.map(|v| f64::from(wrap(fscale * v)));
                    sum += amp * perlin(x, y);
                    total += amp;
                    amp *= f64::from(m.roughness);
                    fscale *= m.lacunarity;
                }
                let noise = 0.5 * sum / total + 0.5;
                let strength = f64::from(m.strength);
                let modified = match m.modification {
                    1 => value + noise * strength,
                    2 => value - noise * strength,
                    3 => value * noise * strength,
                    _ => value + (noise - 0.5) * strength,
                };
                let mut influence = if m.flag & INFLUENCE != 0 {
                    f64::from(m.influence)
                } else {
                    1.
                };
                let t = f64::from(time);
                let (start, end) = (f64::from(m.sfra), f64::from(m.efra));
                if restricted && m.blendin != 0. && t <= f64::from(m.sfra + m.blendin) {
                    influence *= (t - start) / f64::from(m.blendin);
                } else if restricted && m.blendout != 0. && t >= f64::from(m.efra - m.blendout) {
                    influence *= (end - t) / f64::from(m.blendout);
                }
                value = influence * modified + (1. - influence) * value;
            }
            value
        }

        #[test]
        fn p_pc_51_noise_modifier_stacks_follow_the_value_rule() -> Result<()> {
            // Blender's own results pin the float widths, bit for bit.
            for &(frame, base, expected, rows) in BLENDER {
                let (frame, base) = (f32::from_bits(frame), f32::from_bits(base));
                let stack = stack(rows);
                let direct = fmodifier::evaluate_value(&stack, base, frame);
                let curve = fcurve::evaluate_with(&constant(base, 0), frame, &stack);
                if f32::from_bits(expected).is_nan() {
                    assert!(direct.is_nan() && curve.is_err(), "{rows:?}");
                    continue;
                }
                assert_eq!(direct.to_bits(), expected, "{rows:?}");
                assert_eq!(curve?.to_bits(), expected);
            }
            let mut wrapped = 0;
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let stack: Vec<_> = (0..1 + next() % 3)
                    .map(|_| {
                        let sfra = (next() % 64) as f32 - 16.;
                        Noise {
                            flag: [0, 0, 8, 1, RANGE, RANGE | INFLUENCE, INFLUENCE]
                                [next() as usize % 7],
                            influence: unit(&mut next),
                            sfra,
                            efra: sfra + (1 + next() % 64) as f32,
                            blendin: [0., 8., 20.][next() as usize % 3],
                            blendout: [0., 4., 24.][next() as usize % 3],
                            size: [1., 8., 0.25, 0., 37.5][next() as usize % 5],
                            strength: 4. * unit(&mut next) - 2.,
                            phase: far(64. * unit(&mut next) - 32., &mut next),
                            offset: far((next() % 128) as f32 * 0.5 - 20., &mut next),
                            roughness: [0.5, 0., unit(&mut next)][next() as usize % 3],
                            lacunarity: [2., 0., 3. * unit(&mut next)][next() as usize % 3],
                            depth: (next() % 5) as i16,
                            modification: (next() % 4) as i16,
                        }
                    })
                    .collect();
                let base = 6. * unit(&mut next) - 3.;
                let time = (next() % 512) as f32 * 0.25 - 24.;
                wrapped += usize::from(stack.iter().any(|m| {
                    m.size != 0. && ((time - m.offset) / m.size).abs().max(m.phase.abs()) >= 1e5
                }));
                let curve = constant(base, 0);
                let native = fcurve::evaluate_with(&curve, time, &stack)?;
                let expected = model(&stack, base, time);
                assert!(
                    (f64::from(native) - expected).abs() <= 2e-5 * expected.abs().max(1.),
                    "seed {seed}: {native} vs {expected} for {stack:?}"
                );
                // Modifiers that are muted, disabled or outside their range
                // leave the keyframe value untouched, bit for bit.
                if stack.iter().all(|m| {
                    m.flag & 9 != 0 || m.flag & RANGE != 0 && (time < m.sfra || time > m.efra)
                }) {
                    assert_eq!(native, base);
                }
                // FCURVE_MOD_OFF skips the stack; integer curves round after it.
                assert_eq!(
                    fcurve::evaluate_with(&constant(base, 1 << 6), time, &stack)?,
                    base
                );
                let rounded = fcurve::evaluate_with(&constant(base, 1 << 11), time, &stack)?;
                assert_eq!(rounded, (native + 0.5).floor());
                assert_eq!(fcurve::evaluate(&curve, time)?, base);
                // The action evaluator finds the stack by F-Curve address.
                let animated = Action {
                    old: 0x51,
                    name: String::new(),
                    frame_start: 0.,
                    frame_end: 0.,
                    idroot: 0,
                    fcurves: vec![curve.clone()],
                    slots: Vec::new(),
                    layers: Vec::new(),
                };
                let data = AnimData {
                    action: animated.old,
                    influence: 1.,
                    ..AnimData::default()
                };
                let key = ("location".to_owned(), 0);
                let none = action::Values::new();
                let stacks = fmodifier::Stacks::from([(curve.old, stack.clone())]);
                let actions = [animated];
                let with = action::evaluate_with(&data, &actions, time, &none, &stacks)?;
                assert_eq!(with[&key], native);
                let other = fmodifier::Stacks::from([(curve.old + 1, stack)]);
                let without = action::evaluate_with(&data, &actions, time, &none, &other)?;
                assert_eq!(without[&key], base);
                assert_eq!(action::evaluate(&data, &actions, time, &none)?[&key], base);
            }
            assert!(wrapped >= TRIALS / 4, "{wrapped}");
            Ok(())
        }

        fn raw(m: &Noise) -> ([u32; 11], i32, i16, i16) {
            let floats = [
                m.influence,
                m.sfra,
                m.efra,
                m.blendin,
                m.blendout,
                m.size,
                m.strength,
                m.phase,
                m.offset,
                m.roughness,
                m.lacunarity,
            ];
            (floats.map(f32::to_bits), m.flag, m.depth, m.modification)
        }

        // A stack is read from the file's `FCurve`, `FModifier` and
        // `FMod_Noise` blocks, however long the list: every entry a
        // non-legacy Noise, or no stack at all. `fcm_noise_evaluate` then
        // runs `0..=depth` octaves for whatever the short holds and never
        // checks its floats: a negative depth divides zero by zero, an
        // infinite size freezes the coordinate. A value that is not finite
        // fails the curve, as any other F-Curve result.
        #[test]
        fn p_pc_51_noise_stacks_decode_and_evaluate_every_stored_value() -> Result<()> {
            const SOURCE: &[u8] =
                include_bytes!("../../crates/ba-core/tests/fixtures/eval/eval.blend");
            const CURVE: u64 = 0x5151_0000_0000;
            let modifier = |i: usize| CURVE + 0x20 * (1 + i as u64);
            let owner = Blend::parse(SOURCE)?.objects().next().context("object")?;
            let (mut finite, mut invalid, mut deep, mut refused, mut long) = (0, 0, 0, 0, 0);
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                // Deep stacks keep their frequency and decay fast enough for
                // single precision sums to stay comparable with the model.
                let depth = match next() % 64 {
                    0 => [20_000, i16::MAX][next() as usize % 2],
                    1..=8 => -1 - (next() % 0x8000) as i32 as i16,
                    9..=16 => 9 + (next() % 1_500) as i16,
                    _ => (next() % 9) as i16,
                };
                let count = match next() % 64 {
                    0 => 1_025 + next() as usize % 64,
                    1 | 2 => 0,
                    _ => 1 + next() as usize % 3,
                };
                let mut spec: Vec<_> = (0..count)
                    .map(|i| Noise {
                        flag: [0, RANGE, INFLUENCE, RANGE | INFLUENCE][next() as usize % 4],
                        influence: unit(&mut next),
                        sfra: -8.,
                        efra: 40.,
                        blendin: [0., 6.][next() as usize % 2],
                        blendout: [0., 6.][next() as usize % 2],
                        size: 1. + 7. * unit(&mut next),
                        strength: 4. * unit(&mut next) - 2.,
                        phase: 64. * unit(&mut next) - 32.,
                        offset: 16. * unit(&mut next),
                        roughness: [0.5, 0.9, 0.][next() as usize % 3],
                        lacunarity: [1., 0.5, 0.][next() as usize % 3],
                        depth: if i == 0 { depth } else { (next() % 3) as i16 },
                        modification: (next() % 4) as i16,
                    })
                    .collect();
                if count > 0 && next() & 3 == 0 {
                    let bad = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY][next() as usize % 3];
                    let m = &mut spec[0];
                    let fields = [
                        &mut m.influence,
                        &mut m.sfra,
                        &mut m.efra,
                        &mut m.blendin,
                        &mut m.blendout,
                        &mut m.size,
                        &mut m.strength,
                        &mut m.phase,
                        &mut m.offset,
                        &mut m.roughness,
                        &mut m.lacunarity,
                    ];
                    let pick = next() as usize % fields.len();
                    for (i, field) in fields.into_iter().enumerate() {
                        if i == pick {
                            *field = bad;
                        }
                    }
                }
                // One stack in four holds something that is not a Noise of
                // the current kind, or is not reached from this curve.
                let poison = if count > 0 && next() & 3 == 0 {
                    1 + next() % 6
                } else {
                    0
                };
                let at = next() as usize % count.max(1);
                let mut layout = vec![(CURVE, "FCurve")];
                for i in 0..count {
                    let settings = if poison == 1 && i == at {
                        "FMod_Limits"
                    } else {
                        "FMod_Noise"
                    };
                    layout.extend([(modifier(i), "FModifier"), (modifier(i) + 8, settings)]);
                }
                let mut file = with_blocks(SOURCE, owner.old, &layout)?;
                let index = (next() % 4) as i32;
                set(&mut file, CURVE, "array_index", &index.to_le_bytes())?;
                if count > 0 {
                    for (end, i) in [("modifiers.first", 0), ("modifiers.last", count - 1)] {
                        set(&mut file, CURVE, end, &modifier(i).to_le_bytes())?;
                    }
                }
                for (i, m) in spec.iter().enumerate() {
                    let (block, settings) = (modifier(i), modifier(i) + 8);
                    let hit = |kind| poison == kind && i == at;
                    let following = if i + 1 < count { modifier(i + 1) } else { 0 };
                    set(&mut file, block, "next", &following.to_le_bytes())?;
                    let data = if hit(2) { 0 } else { settings };
                    set(&mut file, block, "data", &data.to_le_bytes())?;
                    let ty: i16 = if hit(3) {
                        [0, 1, 2, 3, 4, 6, 7, 8, 9][next() as usize % 9]
                    } else {
                        5
                    };
                    set(&mut file, block, "type", &ty.to_le_bytes())?;
                    set(&mut file, block, "flag", &(m.flag as i16).to_le_bytes())?;
                    for (name, value) in [
                        ("influence", m.influence),
                        ("sfra", m.sfra),
                        ("efra", m.efra),
                        ("blendin", m.blendin),
                        ("blendout", m.blendout),
                    ] {
                        set(&mut file, block, name, &value.to_le_bytes())?;
                    }
                    if hit(1) {
                        continue;
                    }
                    for (name, value) in [
                        ("size", m.size),
                        ("strength", m.strength),
                        ("phase", m.phase),
                        ("offset", m.offset),
                        ("roughness", m.roughness),
                        ("lacunarity", m.lacunarity),
                    ] {
                        set(&mut file, settings, name, &value.to_le_bytes())?;
                    }
                    set(&mut file, settings, "depth", &m.depth.to_le_bytes())?;
                    set(
                        &mut file,
                        settings,
                        "modification",
                        &m.modification.to_le_bytes(),
                    )?;
                    let legacy = if hit(4) { 1 + (next() % 255) as u8 } else { 0 };
                    set(&mut file, settings, "legacy_noise", &[legacy])?;
                }
                let base = 6. * unit(&mut next) - 3.;
                let time = (next() % 256) as f32 * 0.25 - 12.;
                let mut curve = constant(base, 0);
                curve.old = if poison == 5 { modifier(at) } else { CURVE };
                curve.array_index = if poison == 6 { index + 1 } else { index };
                let wanted = (count > 0 && poison == 0).then(|| spec.iter().map(raw).collect());
                let decoded = fmodifier::noise_stack(&file, &curve);
                let read = |s: &Vec<Noise>| s.iter().map(raw).collect::<Vec<_>>();
                assert_eq!(
                    decoded.as_ref().map(read),
                    wanted,
                    "seed {seed} poison {poison}"
                );
                let action = Action {
                    old: 0x51,
                    name: String::new(),
                    frame_start: 0.,
                    frame_end: 0.,
                    idroot: 0,
                    fcurves: vec![curve.clone()],
                    slots: Vec::new(),
                    layers: Vec::new(),
                };
                let found = fmodifier::stacks(&file, [&action]);
                assert_eq!(found.len(), usize::from(wanted.is_some()), "seed {seed}");
                assert_eq!(found.get(&curve.old).map(read), wanted, "seed {seed}");
                let Some(stack) = decoded else {
                    refused += 1;
                    continue;
                };
                let native = fmodifier::evaluate_value(&stack, base, time);
                let expected = model(&spec, base, time);
                assert_eq!(
                    native.is_finite(),
                    expected.is_finite(),
                    "seed {seed}: {:?}",
                    spec[0]
                );
                let value = fcurve::evaluate_with(&curve, time, &stack);
                if native.is_finite() {
                    assert!(
                        (f64::from(native) - expected).abs() <= 2e-5 * expected.abs().max(1.),
                        "seed {seed}: {native} vs {expected} for {count} from {:?}",
                        spec[0]
                    );
                    assert_eq!(value?, native);
                    finite += 1;
                    deep += usize::from(depth > 8);
                    long += usize::from(count > 1_024);
                } else {
                    assert!(value.is_err(), "seed {seed}");
                    invalid += 1;
                }
                // No octave at all leaves nothing to normalize.
                if spec.iter().any(|m| {
                    m.depth < 0 && !(m.flag & RANGE != 0 && !(m.sfra <= time && m.efra >= time))
                }) {
                    assert!(native.is_nan(), "seed {seed}");
                }
            }
            assert!(
                finite >= TRIALS / 3
                    && invalid >= TRIALS / 16
                    && deep >= TRIALS / 32
                    && refused >= TRIALS / 8
                    && long >= 4,
                "{finite} {invalid} {deep} {refused} {long}"
            );
            Ok(())
        } // Cycles gives a material output without a Surface or Volume link
        // no closure at all: `EmissionNode::constant_fold` discards a zero
        // emission, which is how the portable graph spells that shader.
        fn closures(graph: &ba_scene_graph::MaterialGraph) -> usize {
            graph
                .links
                .iter()
                .filter(|l| l.dst == 0)
                .filter(|l| {
                    let node = &graph.nodes[&l.src];
                    let folded = node.ty == "emission"
                        && !graph.links.iter().any(|i| i.dst == l.src)
                        && (node.params.get("color") == Some(&Value::F3([0.; 3]))
                            || node.params.get("strength") == Some(&Value::F32(0.)));
                    !folded
                })
                .count()
        }

        #[test]
        fn p_pc_51_unlinked_material_output_has_no_closure() -> Result<()> {
            let file = Blend::parse(include_bytes!(
                "../../crates/ba-core/tests/fixtures/eval/eval.blend"
            ))?;
            let trees: Vec<_> = file
                .materials()
                .filter_map(|m| m.node_tree().cloned())
                .filter(|t| {
                    t.nodes
                        .iter()
                        .filter(|n| n.idname == "ShaderNodeOutputMaterial")
                        .count()
                        == 1
                })
                .collect();
            assert!(trees.len() >= 2);
            let dir = std::path::Path::new(".");
            let (mut empty, mut shaded) = (0, 0);
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let mut tree = trees[next() as usize % trees.len()].clone();
                let output = tree
                    .nodes
                    .iter()
                    .find(|n| n.idname == "ShaderNodeOutputMaterial")
                    .unwrap()
                    .old;
                // Cut each link with probability one half, or only the ones
                // that enter the output.
                let mode = next() % 3;
                tree.links.retain(|l| match mode {
                    0 => next() & 1 == 0,
                    1 => l.to_node != output,
                    _ => true,
                });
                let linked = |name: &str| {
                    tree.links
                        .iter()
                        .any(|l| !l.muted && l.to_node == output && l.to_socket_identifier == name)
                };
                let unlinked = !linked("Surface") && !linked("Volume");
                let mut scene = Scene::default();
                let graph =
                    surface::graph(&file, &tree, &mut scene, dir, "ShaderNodeOutputMaterial")?;
                if unlinked {
                    let graph = graph.expect("an empty surface is a complete material");
                    graph.encode()?;
                    assert_eq!(closures(&graph), 0, "seed {seed}");
                    assert_eq!(graph.links.len(), 1);
                    empty += 1;
                } else if let Some(graph) = graph {
                    assert!(closures(&graph) > 0, "seed {seed}");
                    shaded += 1;
                }
            }
            assert!(
                empty >= TRIALS / 4 && shaded >= TRIALS / 8,
                "{empty} {shaded}"
            );
            Ok(())
        }

        // `do_version_material_remove_use_nodes`: before 5.0.81 a material
        // with Use Nodes off is its legacy colour, whatever its tree says.
        #[test]
        fn p_pc_51_use_nodes_off_keeps_the_legacy_material() -> Result<()> {
            let new = Blend::parse(include_bytes!(
                "../../crates/ba-core/tests/fixtures/eval/eval.blend"
            ))?;
            let old = Blend::parse(include_bytes!("../../crates/ba-blend/tests/cube293.blend"))?;
            let version = |f: &Blend<'_>| {
                (
                    f.header().version,
                    f.ids("GLOB").next().map_or(0, |v| v.int("subversion")),
                )
            };
            assert!(version(&old) < (500, 81) && version(&new) >= (500, 81));
            let mut bare = new.materials().find(|m| m.name == "BumpMat").unwrap();
            let tree = bare.node_tree.as_mut().unwrap();
            let output = tree
                .nodes
                .iter()
                .find(|n| n.idname == "ShaderNodeOutputMaterial")
                .unwrap()
                .old;
            tree.links.retain(|l| l.to_node != output);
            let dir = std::path::Path::new(".");
            let (mut legacy, mut empty) = (0, 0);
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let mut m = bare.clone();
                m.use_nodes = next() & 1 == 0;
                m.base_color = std::array::from_fn(|_| unit(&mut next));
                m.metallic = unit(&mut next);
                m.roughness = unit(&mut next);
                let file = if next() & 1 == 0 { &old } else { &new };
                let mut scene = Scene::default();
                let graph = surface::lower(file, &m, &mut scene, dir)?;
                if m.use_nodes || version(file) >= (500, 81) {
                    assert_eq!(closures(&graph), 0, "seed {seed}");
                    empty += 1;
                } else {
                    let root = graph.links.iter().find(|l| l.dst == 0).unwrap();
                    let shader = &graph.nodes[&root.src];
                    let [r, g, b, _] = m.base_color;
                    assert_eq!(shader.ty, "principled_bsdf");
                    assert_eq!(shader.params["base_color"], Value::F3([r, g, b]));
                    assert_eq!(shader.params["metallic"], Value::F32(m.metallic));
                    assert_eq!(shader.params["roughness"], Value::F32(m.roughness));
                    legacy += 1;
                }
            }
            assert!(
                legacy >= TRIALS / 8 && empty >= TRIALS / 2,
                "{legacy} {empty}"
            );
            Ok(())
        }

        // `object_duplilist` for a collection: copy = Empty * translate(-offset)
        // * member, in doubles and column vectors.
        fn product(a: &[[f64; 4]; 4], b: &[[f64; 4]; 4]) -> [[f64; 4]; 4] {
            std::array::from_fn(|r| {
                std::array::from_fn(|c| (0..4).map(|k| a[r][k] * b[k][c]).sum())
            })
        }

        fn rows(t: &[f32; 12]) -> [[f64; 4]; 4] {
            std::array::from_fn(|r| {
                std::array::from_fn(|c| {
                    if r < 3 {
                        f64::from(t[r * 4 + c])
                    } else {
                        f64::from(u8::from(c == 3))
                    }
                })
            })
        }

        // A random affine pose whose linear part is far from singular.
        fn pose(next: &mut impl FnMut() -> u32) -> [f32; 12] {
            let mut t: [f32; 12] = std::array::from_fn(|_| 4. * unit(next) - 2.);
            for i in 0..3 {
                t[i * 5] += if t[i * 5] < 0. { -4. } else { 4. };
            }
            t
        }

        fn set(file: &mut Blend<'_>, old: u64, name: &str, bytes: &[u8]) -> Result<()> {
            let field = file
                .get(old)
                .and_then(|v| v.field(name))
                .with_context(|| name.to_owned())?;
            let (at, n) = (field.offset(), field.bytes().len());
            ensure!(n >= bytes.len(), "field too small");
            file.data_mut(old)?[at..at + bytes.len()].copy_from_slice(bytes);
            Ok(())
        }

        // The fixture with zeroed DATA blocks of the given structs inserted
        // behind `owner`, where a block belongs to that ID's pointers.
        fn with_blocks(
            source: &[u8],
            owner: u64,
            blocks: &[(u64, &str)],
        ) -> Result<Blend<'static>> {
            let file = Blend::parse(source)?;
            let raw = file.as_bytes();
            let id = file.block(owner).context("owner")?;
            let end = id.start + id.len;
            let mut bytes = raw[..end].to_vec();
            for &(old, ty) in blocks {
                let sdna = file.dna().find(ty).context("type")?;
                let len = file.dna().structure(sdna).context("layout")?.size;
                bytes.extend(
                    ba_blend::Block {
                        code: *b"DATA",
                        old,
                        sdna,
                        count: 1,
                        len,
                        start: 0,
                    }
                    .encode(file.header())?,
                );
                bytes.resize(bytes.len() + len, 0);
            }
            bytes.extend(&raw[end..]);
            Ok(Blend::from_reader(bytes.as_slice(), 16 << 20)?)
        }

        // The fixture with one Subsurf modifier on `owner`.
        fn with_modifier(source: &[u8], owner: u64) -> Result<Blend<'static>> {
            const MODIFIER: u64 = 0x5151_0000;
            let mut file = with_blocks(source, owner, &[(MODIFIER, "SubsurfModifierData")])?;
            set(&mut file, MODIFIER, "modifier.type", &1i32.to_le_bytes())?;
            set(&mut file, MODIFIER, "modifier.mode", &3i32.to_le_bytes())?;
            for end in ["modifiers.first", "modifiers.last"] {
                set(&mut file, owner, end, &MODIFIER.to_le_bytes())?;
            }
            Ok(file)
        }

        const KEYS: [&str; 8] = [
            "camera",
            "diffuse",
            "glossy",
            "transmission",
            "scatter",
            "shadow",
            "is_holdout",
            "is_shadow_catcher",
        ];

        // Address of the n-th IDProperty block of an object: its root group,
        // the `cycles_visibility` and `cycles` groups, then one per key.
        fn property(object: usize, n: usize) -> u64 {
            0x5152_0000 + 0x1000 * object as u64 + 0x10 * n as u64
        }

        // The file with that property tree behind `owner`, all integers.
        fn with_properties(source: &[u8], owner: u64, object: usize) -> Result<Blend<'static>> {
            let at = |n| property(object, n);
            let blocks: Vec<_> = (0..11).map(|n| (at(n), "IDProperty")).collect();
            let mut file = with_blocks(source, owner, &blocks)?;
            set(&mut file, owner, "id.properties", &at(0).to_le_bytes())?;
            for (group, name, children) in [
                (0, "", 1..3),
                (1, "cycles_visibility", 3..9),
                (2, "cycles", 9..11),
            ] {
                set(&mut file, at(group), "type", &[6])?;
                set(&mut file, at(group), "name", name.as_bytes())?;
                for (end, n) in [("first", children.start), ("last", children.end - 1)] {
                    let end = format!("data.group.{end}");
                    set(&mut file, at(group), &end, &at(n).to_le_bytes())?;
                }
                for n in children.start..children.end - 1 {
                    set(&mut file, at(n), "next", &at(n + 1).to_le_bytes())?;
                }
            }
            Ok(file)
        }

        // Cycles draws a copy with the holdout and Indirect Only of its top
        // Empty and the rays both objects allow (`BlenderSync::sync_object`).
        // Before 3.0.17 those object flags are Cycles ID properties and the
        // stored bits above Hide Render mean nothing (`blo_do_versions_300`).
        // A metaball is never copied (`make_dupli`).
        #[test]
        fn p_pc_51_collection_copies_share_the_scene_prototype() -> Result<()> {
            const SOURCE: &[u8] = include_bytes!("../../crates/ba-blend/tests/instances.blend");
            let file = Blend::parse(SOURCE)?;
            let objects: Vec<_> = file.objects().collect();
            let empty = objects.iter().find(|o| o.name == "Instance").unwrap();
            let member = objects.iter().find(|o| o.name == "Local").unwrap();
            let curve = objects.iter().find(|o| o.name == "Tube").unwrap();
            let offset = file
                .collections()
                .find(|c| c.old == empty.instance_collection)
                .unwrap()
                .instance_offset;
            assert_ne!(offset, [0.; 3]);
            let id = |old: u64| -> Id { u128::from(old).to_le_bytes() };
            let file = with_properties(SOURCE, empty.old, 0)?;
            let file = with_properties(file.as_bytes(), member.old, 1)?;
            const EMITTER: u64 = 0x5153_0000;
            let file = with_blocks(file.as_bytes(), member.old, &[(EMITTER, "ParticleSystem")])?;
            ensure!(file.as_bytes().starts_with(b"BLENDER17-01v"), "header");
            let subversion = file.ids("GLOB").next().context("global")?;
            let subversion = subversion.field("subversion").context("subversion")?;
            let subversion = (
                subversion.bytes().as_ptr() as usize - file.as_bytes().as_ptr() as usize,
                subversion.bytes().len(),
            );
            let stacked = with_modifier(file.as_bytes(), member.old)?;
            assert!(
                stacked
                    .objects()
                    .any(|o| o.old == member.old && o.modifiers.iter().any(|m| m.show_render))
            );
            let (mut copies, mut flagged, mut versioned, mut odd, mut unseen) = (0, 0, 0, 0, 0);
            let mut relieved = 0;
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let version: (u16, u16) = match next() % 8 {
                    0 => (300, 16),
                    1 => (300, 17),
                    2 => (293, 0),
                    3 => (280 + (next() % 20) as u16, (next() % 80) as u16),
                    4 => (280, 3 + (next() % 2) as u16),
                    5 => (300, 38 + (next() % 2) as u16),
                    _ => (503, 31),
                };
                let legacy = version < (300, 17);
                let mut bytes = file.as_bytes().to_vec();
                bytes[13..17].copy_from_slice(format!("{:04}", version.0).as_bytes());
                bytes[subversion.0..subversion.0 + subversion.1]
                    .copy_from_slice(&u64::from(version.1).to_le_bytes()[..subversion.1]);
                let mut file = Blend::from_reader(bytes.as_slice(), 16 << 20)?;
                // Object flags of the Empty and the member: ray visibility in
                // bits 3..=8, holdout in 9, shadow catcher in 10. Each object
                // carries one set in its flag and one in its properties.
                let mut choose = || -> [u16; 2] {
                    std::array::from_fn(|_| match next() % 4 {
                        0 => (next() as u16 & 0xff) << 3,
                        1 => 1 << (9 + next() % 2),
                        _ => 0,
                    })
                };
                let (stored, mut owned) = (choose(), choose());
                let mut unreadable = false;
                for (object, old) in [empty.old, member.old].into_iter().enumerate() {
                    // The fixture stores the flag under its pre-rename name.
                    let noise = if legacy { next() as u16 & !7 } else { 0 };
                    let bits = stored[object] ^ noise;
                    set(&mut file, old, "restrictflag", &bits.to_le_bytes())?;
                    // A group under another name leaves its keys at their
                    // defaults, and so does a key that is not there.
                    let mut gone = [false; 2];
                    for (group, mask) in [(1, 0x3f << 3), (2, 3 << 9)] {
                        if next() & 7 == 0 {
                            set(&mut file, property(object, group), "name", b"other\0")?;
                            owned[object] &= !mask;
                            gone[group - 1] = true;
                        }
                    }
                    for (key, name) in KEYS.iter().enumerate() {
                        let at = property(object, 3 + key);
                        let on = owned[object] >> (3 + key) & 1 != 0;
                        // A hidden ray is stored as 0, a set flag as 1.
                        let value = i32::from(on == (key >= 6));
                        let absent = value == 1 - i32::from(key >= 6) && next() & 1 == 0;
                        let name = if absent { "unused" } else { name };
                        set(&mut file, at, "name", name.as_bytes())?;
                        // Anything but the integers 0 and 1 is left alone.
                        let (ty, value) = match next() % 64 {
                            0 => ([2, 8, 10][next() as usize % 3], value),
                            1 => (1, [2, -1, 7][next() as usize % 3]),
                            _ => (1, value),
                        };
                        unreadable |= !gone[usize::from(key >= 6)]
                            && !absent
                            && (ty != 1 || !(0..=1).contains(&value));
                        set(&mut file, at, "type", &[ty])?;
                        set(&mut file, at, "data.val", &value.to_le_bytes())?;
                    }
                }
                let flags = if legacy { owned } else { stored };
                let tint = if next() & 7 == 0 { 0.5f32 } else { 1. };
                set(&mut file, empty.old, "col", &tint.to_le_bytes())?;
                let rays = 63 & !u32::from((flags[0] | flags[1]) >> 3);
                let named = (flags[0] >> 9 & 1) == (flags[1] >> 9 & 1)
                    && (flags[0] >> 10 & 1) <= (flags[1] >> 10 & 1);
                // A render hides an object whose parent instances on
                // vertices (bit 4) or faces (bit 9), as a copy and as an
                // instancer (`deg_object_hide_original`).
                let spread = [0i16, 1 << 4, 1 << 9, 1 << 8, 1 << 11, 1 << 5][next() as usize % 6];
                set(&mut file, curve.old, "transflag", &spread.to_le_bytes())?;
                let mut hung = false;
                for old in [empty.old, member.old] {
                    if next() & 7 == 0 {
                        set(&mut file, old, "parent", &curve.old.to_le_bytes())?;
                        hung = true;
                    }
                }
                // An emitter or instancer is drawn itself only with Show
                // Instancer set for renders (`BKE_object_visibility`), which
                // a file older than 2.80.4 never has (`versioning_280.cc`).
                let own = match next() % 16 {
                    0 => 1i16 << 4,
                    1 | 5 | 6 | 7 => 1 << 8,
                    2 => 1 << 9,
                    3 => 1 << 11,
                    4 => 1 << 5,
                    8 => 1 << 8 | 1 << 4,
                    _ => 0,
                };
                set(&mut file, member.old, "transflag", &own.to_le_bytes())?;
                // Before 3.0.39 loading takes the collection, and its flag
                // (bit 8), from a mesh that points at one. The 2.80.4 rule
                // above has run by then and saw the flag.
                let group = [
                    0,
                    empty.instance_collection,
                    empty.instance_collection,
                    0x5154_0000,
                ][next() as usize % 4];
                // The fixture stores the pointer under its pre-rename name.
                set(&mut file, member.old, "dup_group", &group.to_le_bytes())?;
                let dropped = version < (300, 39) && group == empty.instance_collection;
                let kept = if dropped { own & !(1 << 8) } else { own };
                let emits = next() & 7 == 0;
                if emits {
                    for end in ["particlesystem.first", "particlesystem.last"] {
                        set(&mut file, member.old, end, &EMITTER.to_le_bytes())?;
                    }
                }
                let shown = (next() % 4) as u8;
                set(
                    &mut file,
                    member.old,
                    "duplicator_visibility_flag",
                    &[shown],
                )?;
                let shown = match (version < (280, 4), emits || own & 0xb10 != 0) {
                    (true, true) => 1,
                    (true, false) => 3,
                    _ => shown,
                };
                let source = emits || kept & 0xb10 != 0;
                let hidden = hung && spread & (1 << 4 | 1 << 9) != 0 || source && shown & 2 == 0;
                let drawn = named && tint == 1. && rays != 0 && !(legacy && unreadable) && !hidden;
                let mut scene = Scene::default();
                let mut root = Entity::new(id(empty.old));
                root.transform = pose(&mut next);
                let mut source = Entity::new(id(member.old));
                source.transform = pose(&mut next);
                source.geometry = [7; 16];
                source.name = scene.resources.string("Local")?;
                // One trial in four breaks a single precondition.
                let broken = next() % 28;
                match broken {
                    0 => root.visibility = 0,
                    1 => source.geometry = [0; 16],
                    2 => scene.render.shutter = [-0.25, 0.25],
                    6 => set(&mut file, member.old, "type", &5i16.to_le_bytes())?,
                    _ => {}
                }
                let unposed = match broken {
                    3 => empty.old,
                    4 => member.old,
                    _ => 0,
                };
                let (root_pose, member_pose) = (root.transform, source.transform);
                scene.entities.insert(root.id, root);
                scene.entities.insert(source.id, source.clone());
                // A member whose stack can still fall back keeps no copy.
                let file = if broken == 5 { &stacked } else { &file };
                nonmesh::instances(file, &mut scene, &id, |old| old != unposed);
                if broken < 7 || !drawn {
                    assert_eq!(
                        scene.entities.len(),
                        2,
                        "seed {seed}: {version:?} {hung} {spread} {own} {emits} {shown} {broken}"
                    );
                    odd += usize::from(broken >= 7 && legacy && unreadable);
                    unseen += usize::from(broken >= 7 && hidden);
                    continue;
                }
                assert_eq!(
                    scene.entities.len(),
                    3,
                    "seed {seed}: {version:?} {hung} {spread} {own} {emits} {shown}"
                );
                flagged += usize::from(flags != [0; 2]);
                versioned += usize::from(legacy && flags != [0; 2]);
                let copy = scene
                    .entities
                    .values()
                    .find(|e| e.id != id(empty.old) && e.id != id(member.old))
                    .unwrap();
                assert_eq!(
                    (copy.geometry, copy.name, copy.visibility, copy.attrs),
                    (source.geometry, source.name, rays, ba_scene_graph::NULL),
                    "seed {seed}"
                );
                let mut shift = rows(&[1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0.]);
                for (row, o) in shift.iter_mut().zip(offset) {
                    row[3] = -f64::from(o);
                }
                let expected = product(&product(&rows(&root_pose), &shift), &rows(&member_pose));
                for (i, &actual) in copy.transform.iter().enumerate() {
                    let wanted = expected[i / 4][i % 4];
                    assert!(
                        (f64::from(actual) - wanted).abs() <= 1e-4 * wanted.abs().max(1.),
                        "seed {seed} entry {i}: {actual} vs {wanted}"
                    );
                }
                copies += 1;
                relieved += usize::from(kept == 0 && own != 0 && !emits && shown & 2 == 0);
            }
            assert!(
                copies >= TRIALS / 8
                    && flagged >= TRIALS / 32
                    && versioned >= TRIALS / 64
                    && odd >= TRIALS / 128
                    && unseen >= TRIALS / 16
                    && relieved >= TRIALS / 256,
                "{copies} {flagged} {versioned} {odd} {unseen} {relieved}"
            );
            Ok(())
        }

        // Blender gives every copy its own Object Info Random and its own
        // Generated coordinate "from instancer" (`make_dupli`,
        // `BlenderSync::sync_object`); the worker derives both from the name
        // a copy shares with its prototype. A member keeps no copy when a
        // tree of one of its materials links either output.
        #[test]
        fn p_pc_51_copies_need_materials_that_shade_alike() -> Result<()> {
            const SOURCE: &[u8] =
                include_bytes!("../../crates/ba-core/tests/fixtures/eval/eval.blend");
            let file = Blend::parse(SOURCE)?;
            let objects: Vec<_> = file.objects().collect();
            let empty = objects.iter().find(|o| o.name == "Tip").unwrap();
            let member = objects.iter().find(|o| o.name == "Original").unwrap();
            let scene = file.ids("SC").next().context("scene")?;
            let members = scene.ptr("master_collection");
            let slots = file.get(member.data).context("mesh")?.ptr("mat");
            let object = file.get(member.old).context("member")?;
            let (own, bits) = (object.ptr("mat"), object.ptr("matbits"));
            ensure!(
                members != 0 && slots != 0 && own != 0 && bits != 0,
                "fixture"
            );
            let stacked = with_modifier(SOURCE, member.old)?;
            // Every node output of the three materials with the material
            // that reaches it: BumpMat, Grouped and the group it holds,
            // ImplicitEmission.
            let materials: Vec<_> = file.materials().collect();
            let material = |name: &str| materials.iter().position(|m| m.name == name);
            let grouped = material("Grouped").context("material")?;
            let mut trees = Vec::new();
            for (user, m) in materials.iter().enumerate() {
                trees.push((user, m.node_tree().context("tree")?.clone()));
            }
            let group = trees[grouped].1.nodes.iter().find_map(|n| {
                file.get(n.id)
                    .filter(|v| n.idname == "ShaderNodeGroup" && v.ty() == "bNodeTree")
            });
            let group = group.context("group")?;
            trees.push((grouped, ba_blend::material::NodeTree::from_value(group)));
            let mut outputs = Vec::new();
            for (user, tree) in &trees {
                for node in tree.nodes.iter().filter(|n| n.idname != "ShaderNodeGroup") {
                    for socket in &node.outputs {
                        let linked = tree.links.iter().any(|l| l.from_socket == socket.old);
                        outputs.push((*user, node.old, socket.old, linked));
                    }
                }
            }
            ensure!(
                outputs.len() >= 12 && outputs.iter().filter(|o| o.3).count() >= 9,
                "fixture outputs"
            );
            let id = |old: u64| -> Id { u128::from(old).to_le_bytes() };
            let (mut copies, mut varying, mut stacks) = (0, [0; 2], [0; 2]);
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let mut pick = |n: usize| next() as usize % n;
                // One member in eight has a render modifier. Whether its
                // stack evaluates is not known when copies are made, so it
                // keeps none, with or without a slot bound to the object.
                let stack = pick(8) == 0;
                let mut file = Blend::parse(if stack { stacked.as_bytes() } else { SOURCE })?;
                // Tip becomes an Empty that instances the scene's objects.
                set(&mut file, empty.old, "type", &0i16.to_le_bytes())?;
                set(&mut file, empty.old, "data", &0u64.to_le_bytes())?;
                let transflag = empty.transflag | 1 << 8;
                set(&mut file, empty.old, "transflag", &transflag.to_le_bytes())?;
                // The fixture stores the pointer under its pre-rename name.
                set(&mut file, empty.old, "dup_group", &members.to_le_bytes())?;
                // The member's slot holds one of the materials, or nothing,
                // on the mesh or on the object; the other place holds another.
                let used = pick(materials.len() + 1);
                let slot = materials.get(used).map_or(0, |m| m.old);
                let other = materials[(used + 1) % materials.len()].old;
                let bound = pick(2) == 0;
                let (mesh, object) = if bound { (other, slot) } else { (slot, other) };
                file.data_mut(slots)?[..8].copy_from_slice(&mesh.to_le_bytes());
                file.data_mut(own)?[..8].copy_from_slice(&object.to_le_bytes());
                file.data_mut(bits)?[0] = u8::from(bound);
                // One output of one node turns into a named output of an
                // Object Info, Texture Coordinate or Geometry node.
                let (user, node, socket, linked) = outputs[pick(outputs.len())];
                let kind = pick(3);
                let idname = [
                    "ShaderNodeObjectInfo",
                    "ShaderNodeTexCoord",
                    "ShaderNodeNewGeometry",
                ][kind];
                let instancer = [0i16, 0, 1, 1, -1, 2][pick(6)];
                let names = [
                    "Random",
                    "Generated",
                    "Location",
                    "Color",
                    "Object Index",
                    "Normal",
                    "UV",
                    "Object",
                ];
                // A socket is found by its identifier, or else by its name.
                let (identifier, name) = match pick(4) {
                    0 => (names[pick(2)], names[pick(8)]),
                    1 => (names[2 + pick(6)], names[pick(2)]),
                    _ => (names[pick(8)], names[pick(8)]),
                };
                set(&mut file, node, "idname", format!("{idname}\0").as_bytes())?;
                set(&mut file, node, "custom1", &instancer.to_le_bytes())?;
                set(
                    &mut file,
                    socket,
                    "identifier",
                    format!("{identifier}\0").as_bytes(),
                )?;
                set(&mut file, socket, "name", format!("{name}\0").as_bytes())?;
                let wanted = ["Random", "Generated"].get(kind);
                let reads = wanted.is_some_and(|w| identifier == *w || name == *w)
                    && (kind == 0 || instancer != 0);
                let varies = reads && linked && user == used;
                let mut scene = Scene::default();
                let mut root = Entity::new(id(empty.old));
                root.transform = pose(&mut next);
                let mut source = Entity::new(id(member.old));
                source.transform = pose(&mut next);
                source.geometry = [7; 16];
                source.name = scene.resources.string("Original")?;
                scene.entities.insert(root.id, root);
                scene.entities.insert(source.id, source);
                nonmesh::instances(&file, &mut scene, &id, |_| true);
                assert_eq!(
                    scene.entities.len(),
                    if varies || stack { 2 } else { 3 },
                    "seed {seed}: {idname} {identifier:?} {name:?} {instancer} {linked} {user} {used} {bound} {stack}"
                );
                copies += usize::from(!varies && !stack);
                if varies {
                    varying[kind] += 1;
                }
                stacks[usize::from(bound)] += usize::from(stack && !varies);
            }
            assert!(
                copies >= TRIALS / 2
                    && varying.iter().all(|&n| n >= TRIALS / 128)
                    && stacks.iter().all(|&n| n >= TRIALS / 64),
                "{copies} {varying:?} {stacks:?}"
            );
            Ok(())
        }
    }
    mod p_pc_54_blenrig {
        use super::super::super::*;
        use ba_anim::constraints::rig_constraints::{ActionData, Data, Owner};
        use ba_blend::rig::{
            Action, ActionChannelBag, ActionGroup, ActionLayer, ActionSlot, ActionStrip, FCurve,
            Keyframe,
        };
        use glam::{DMat3, DMat4, DQuat, DVec3, EulerRot, Mat3, Mat4, Quat, Vec3};
        use std::collections::HashMap;
        const TRIALS: usize = 1024;

        fn rng(seed: usize) -> impl FnMut() -> u32 {
            let mut s = (seed as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            move || {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 32) as u32
            }
        }

        fn unit(next: &mut impl FnMut() -> u32) -> f32 {
            (next() % 4096) as f32 / 4096.
        }

        fn range(next: &mut impl FnMut() -> u32, lo: f32, hi: f32) -> f32 {
            lo + (hi - lo) * unit(next)
        }

        fn pick<T: Copy>(next: &mut impl FnMut() -> u32, items: &[T]) -> T {
            items[next() as usize % items.len()]
        }

        // A matrix with rotation, positive scale and no shear.
        fn transform(next: &mut impl FnMut() -> u32, scaled: bool) -> Mat4 {
            let rotation = Quat::from_euler(
                EulerRot::ZYX,
                range(next, -3., 3.),
                range(next, -1.4, 1.4),
                range(next, -3., 3.),
            );
            let scale = if scaled {
                Vec3::new(
                    range(next, 0.5, 2.),
                    range(next, 0.5, 2.),
                    range(next, 0.5, 2.),
                )
            } else {
                Vec3::ONE
            };
            let location = Vec3::new(
                range(next, -2., 2.),
                range(next, -2., 2.),
                range(next, -2., 2.),
            );
            Mat4::from_scale_rotation_translation(scale, rotation, location)
        }

        fn close(a: Mat4, b: DMat4, tolerance: f64) -> bool {
            a.to_cols_array()
                .iter()
                .zip(b.to_cols_array())
                .all(|(x, y)| (f64::from(*x) - y).abs() <= tolerance * y.abs().max(1.))
        }

        fn bone() -> Owner<'static> {
            Owner {
                name: "bone",
                rotation_mode: 0,
                connected: false,
            }
        }

        // Bones that reach themselves through parents and constraint
        // targets, and whether a parent relation lies on such a cycle.
        fn cycles(parents: &[Option<usize>], targets: &[Vec<usize>]) -> (Vec<bool>, bool) {
            // Bit `b` of `reach[a]`: bone `b` depends on bone `a`.
            let mut reach = vec![0u32; parents.len()];
            for (bone, (parent, targets)) in parents.iter().zip(targets).enumerate() {
                for &source in parent.iter().chain(targets) {
                    reach[source] |= 1 << bone;
                }
            }
            for _ in 0..parents.len() {
                let before = reach.clone();
                for mask in &mut reach {
                    for (bone, next) in before.iter().enumerate() {
                        if *mask >> bone & 1 == 1 {
                            *mask |= next;
                        }
                    }
                }
            }
            let cyclic = reach
                .iter()
                .enumerate()
                .map(|(bone, mask)| mask >> bone & 1 == 1)
                .collect();
            let through_parent = parents
                .iter()
                .zip(&reach)
                .any(|(parent, mask)| parent.is_some_and(|p| mask >> p & 1 == 1));
            (cyclic, through_parent)
        }

        // Unconnected bones with full inheritance and Copy Location
        // constraints in pose space, in double precision.
        struct CycleRig {
            parents: Vec<Option<usize>>,
            // Rest matrix of a root, offset from the parent of a child.
            offsets: Vec<DMat4>,
            locations: Vec<DVec3>,
            // Targets of the constraints that are not muted.
            targets: Vec<Vec<usize>>,
        }

        impl CycleRig {
            // BKE_pose_where_is_bone: the channel on the parent, then the
            // constraints in list order. Returns both stages.
            fn stages(&self, bone: usize, pose: &[DMat4]) -> (DMat4, DMat4) {
                let base = match self.parents[bone] {
                    Some(parent) => pose[parent] * self.offsets[bone],
                    None => self.offsets[bone],
                };
                let unconstrained = base * DMat4::from_translation(self.locations[bone]);
                let mut constrained = unconstrained;
                for &target in &self.targets[bone] {
                    constrained.w_axis = pose[target].w_axis;
                }
                (unconstrained, constrained)
            }
        }

        fn matches(a: DMat4, b: DMat4, tolerance: f64) -> bool {
            a.to_cols_array()
                .iter()
                .zip(b.to_cols_array())
                .all(|(x, y)| (x - y).abs() <= tolerance * y.abs().max(1.))
        }

        // The evaluator this track started from declines a pose whose
        // enabled constraints form a cycle and one with an active Floor
        // constraint. Such a pose follows Blender's relations, which include
        // muted constraints, and is only defined where every bone on a
        // cycle of them keeps its saved matrix. Every other pose keeps the
        // earlier evaluation, whatever is saved.
        #[test]
        fn p_pc_54_cyclic_poses_evaluate_only_where_settled() {
            use ba_anim::pose::PosePlan;
            use ba_anim::pose_order::{Link, Saved};
            use ba_blend::pose::{COPY_LOCATION, Constraint, Pose, PoseChannel};
            use ba_blend::rig::{Armature, Bone};
            const OBJECT: u64 = 7;
            const FLOOR: i32 = 16;
            const MUTED: i32 = 1 << 9;
            let (mut settled, mut declined, mut earlier, mut gated, mut muted_cycles) =
                (0, 0, 0, 0, 0);
            for seed in 0..8 * TRIALS {
                let mut next = rng(seed);
                // The last bone is a root nothing depends on.
                let count = 3 + next() as usize % 5;
                let far = count - 1;
                let mut parents = vec![None; count];
                // (target, muted) per constraint.
                let mut links = vec![Vec::new(); count];
                for bone in 0..far {
                    if bone > 0 && next().is_multiple_of(3) {
                        parents[bone] = Some(next() as usize % bone);
                    }
                    for _ in 0..next() % 3 {
                        let target = next() as usize % far;
                        if target != bone {
                            links[bone].push((target, next().is_multiple_of(3)));
                        }
                    }
                }
                // 1: an active Floor constraint without a target on the
                // last bone, 2: the same without influence.
                let gate = next() % 3;
                let select = |muted: bool| -> Vec<Vec<usize>> {
                    let pick = |row: &Vec<(usize, bool)>| {
                        let kept = row.iter().filter(|link| muted || !link.1);
                        kept.map(|link| link.0).collect()
                    };
                    links.iter().map(pick).collect()
                };
                let mut enabled = select(false);
                let (cyclic, through_parent) = cycles(&parents, &select(true));
                let ported = cycles(&parents, &enabled).0.contains(&true) || gate == 1;
                let any_cycle = cyclic.contains(&true);
                let checked = ported && any_cycle;
                // 0 keeps the pose settled. 1 saves another matrix for a
                // cyclic bone, 2 moves its channel and 3 lets a constraint
                // move it.
                let variant = if checked { next() % 4 } else { 0 };
                let victim = {
                    let on_cycle: Vec<usize> = (0..far).filter(|&bone| cyclic[bone]).collect();
                    (!on_cycle.is_empty()).then(|| on_cycle[next() as usize % on_cycle.len()])
                };
                // Every bone on a cycle and every target sits at one point,
                // so that no constraint moves a bone on a cycle.
                let point = Vec3::new(
                    range(&mut next, -2., 2.),
                    range(&mut next, -2., 2.),
                    range(&mut next, -2., 2.),
                );
                let placed: Vec<bool> = (0..count)
                    .map(|bone| {
                        let target = links.iter().flatten().any(|link| link.0 == bone);
                        any_cycle && (cyclic[bone] || target)
                    })
                    .collect();
                let mut rig = CycleRig {
                    parents: parents.clone(),
                    offsets: Vec::new(),
                    locations: Vec::new(),
                    targets: Vec::new(),
                };
                let mut bones = Vec::<Bone>::new();
                let mut channels = Vec::new();
                let mut pose = Vec::<DMat4>::new();
                for bone in 0..count {
                    let offset = transform(&mut next, false);
                    let mut head = offset.w_axis.truncate();
                    let rest = match parents[bone] {
                        Some(parent) => {
                            // Stored relative to the parent's tail.
                            head.y -= 1.0;
                            Mat4::from_cols_array_2d(&bones[parent].rest) * offset
                        }
                        None => offset,
                    };
                    let mut effective = offset;
                    if parents[bone].is_some() {
                        effective.w_axis.y = head.y + 1.0;
                    }
                    rig.offsets.push(effective.as_dmat4());
                    let base = match parents[bone] {
                        Some(parent) => pose[parent] * effective.as_dmat4(),
                        None => effective.as_dmat4(),
                    };
                    let mut location = if placed[bone] {
                        base.inverse().transform_point3(point.as_dvec3()).as_vec3()
                    } else {
                        Vec3::new(
                            range(&mut next, -1., 1.),
                            range(&mut next, -1., 1.),
                            range(&mut next, -1., 1.),
                        )
                    };
                    let mut matrix = base * DMat4::from_translation(location.as_dvec3());
                    if any_cycle && !enabled[bone].is_empty() {
                        matrix.w_axis = point.as_dvec3().extend(1.);
                    }
                    pose.push(matrix);
                    if variant == 2 && victim == Some(bone) {
                        location.x += range(&mut next, 0.05, 0.5);
                    }
                    rig.locations.push(location.as_dvec3());
                    let name = format!("b{bone}");
                    bones.push(Bone {
                        old: 0,
                        name: name.clone(),
                        parent: parents[bone],
                        parent_old: 0,
                        children: Vec::new(),
                        head: head.to_array(),
                        tail: (head + Vec3::Y).to_array(),
                        roll: 0.0,
                        arm_head: rest.w_axis.truncate().to_array(),
                        arm_tail: (rest.w_axis + rest.y_axis).truncate().to_array(),
                        arm_roll: 0.0,
                        rest: rest.to_cols_array_2d(),
                        bone_mat: Mat3::from_mat4(offset).to_cols_array_2d(),
                        length: 1.0,
                        flag: 0,
                        segments: 1,
                        inherit_scale_mode: 0,
                    });
                    channels.push(PoseChannel {
                        name,
                        location: location.to_array(),
                        ..PoseChannel::default()
                    });
                }
                if variant == 3
                    && let Some(victim) = victim
                {
                    links[victim].push((far, false));
                    enabled[victim].push(far);
                }
                rig.targets = enabled;
                let mut extras = Vec::new();
                for (bone, (channel, links)) in channels.iter_mut().zip(&links).enumerate() {
                    let copy = |&(target, muted): &(usize, bool)| Constraint {
                        kind: COPY_LOCATION,
                        flags: if muted { MUTED } else { 0 },
                        owner_space: 2,
                        target_space: 2,
                        target: OBJECT,
                        subtarget: format!("b{target}"),
                        data_flags: 7,
                        ..Constraint::default()
                    };
                    channel.constraints = links.iter().map(copy).collect();
                    let mut row = vec![None; links.len()];
                    if bone == far && gate != 0 {
                        channel.constraints.push(Constraint {
                            kind: FLOOR,
                            influence: if gate == 1 { 1.0 } else { 0.0 },
                            ..Constraint::default()
                        });
                        row.push(Some(Data::Floor {
                            axis: 2,
                            offset: 0.0,
                            flag: 0,
                        }));
                    }
                    extras.push(row);
                }
                // Only bones on a cycle are read from the saved pose.
                let mut saved = Saved::default();
                for (bone, channel) in channels.iter().enumerate() {
                    let mut matrix = if cyclic[bone] {
                        pose[bone].as_mat4()
                    } else {
                        transform(&mut next, true)
                    };
                    if variant == 1 && victim == Some(bone) {
                        matrix.w_axis.x += range(&mut next, 0.05, 0.5);
                    }
                    saved.matrices.push(matrix);
                    let link = |c: &Constraint| Link {
                        bone: (!c.subtarget.is_empty()).then(|| c.subtarget.clone()),
                    };
                    saved
                        .links
                        .push(channel.constraints.iter().map(link).collect());
                }
                let armature = Armature {
                    old: 0,
                    name: "rig".into(),
                    roots: (0..count).filter(|&bone| parents[bone].is_none()).collect(),
                    bones,
                };
                let pose_data = Pose { channels };
                let evaluate = |plan: PosePlan| {
                    plan.evaluate(
                        plan.channels(),
                        Mat4::IDENTITY,
                        &Default::default(),
                        &Default::default(),
                    )
                };
                let result = PosePlan::new_with_saved(
                    armature.clone(),
                    OBJECT,
                    &pose_data,
                    (extras, Vec::new()),
                    &saved,
                )
                .and_then(evaluate);
                let before = PosePlan::new(armature, OBJECT, &pose_data).and_then(evaluate);
                // What the enabled constraints make of an acyclic pose.
                let direct = || {
                    let mut expected = vec![DMat4::IDENTITY; count];
                    for _ in 0..count {
                        for bone in 0..count {
                            expected[bone] = rig.stages(bone, &expected).1;
                        }
                    }
                    expected
                };
                if !ported {
                    let result = result.unwrap();
                    assert_eq!(result, before.unwrap(), "seed {seed}");
                    for (got, expected) in result.iter().zip(direct()) {
                        assert!(close(*got, expected, 1e-4), "seed {seed}");
                    }
                    earlier += 1;
                    continue;
                }
                assert!(before.is_err(), "seed {seed}");
                let result = match result {
                    Ok(result) => result,
                    Err(error) => {
                        let error = format!("{error:#}");
                        assert!(
                            error.contains("cyclic pose constraints")
                                || error.contains("unsupported pose relations"),
                            "seed {seed}: {error}"
                        );
                        // A settled pose is only declined for the order of
                        // a bone and its parent.
                        assert!(checked && (variant != 0 || through_parent), "seed {seed}");
                        declined += 1;
                        continue;
                    }
                };
                assert_eq!(variant, 0, "seed {seed}");
                if !checked {
                    for (got, expected) in result.iter().zip(direct()) {
                        assert!(close(*got, expected, 1e-4), "seed {seed}");
                    }
                    gated += 1;
                    continue;
                }
                settled += 1;
                muted_cycles += usize::from(gate == 1 && links.iter().flatten().any(|l| l.1));
                let result: Vec<DMat4> = result.iter().map(|m| m.as_dmat4()).collect();
                for bone in 0..count {
                    let (unconstrained, constrained) = rig.stages(bone, &result);
                    assert!(
                        matches(result[bone], constrained, 5e-4),
                        "seed {seed} bone {bone}"
                    );
                    if cyclic[bone] {
                        let before = saved.matrices[bone].as_dmat4();
                        assert!(
                            matches(result[bone], before, 2e-4),
                            "seed {seed} bone {bone}"
                        );
                        assert!(
                            matches(unconstrained, before, 5e-4),
                            "seed {seed} bone {bone}"
                        );
                    }
                }
            }
            assert!(
                settled >= 256
                    && declined >= 1024
                    && earlier >= 1024
                    && gated >= 256
                    && muted_cycles >= 64,
                "{settled} settled, {declined} declined, {earlier} earlier, {gated} gated, {muted_cycles} with muted cycles"
            );
        }

        // minmax_evaluate, distlimit_evaluate and locktrack_evaluate in
        // double precision, written from the constraint.cc cases.
        fn floor_model(
            axis: i32,
            offset: f64,
            rotated: bool,
            owner: DMat4,
            target: DMat4,
        ) -> DMat4 {
            let (mut obmat, tarmat) = if rotated {
                (target.inverse() * owner, DMat4::IDENTITY)
            } else {
                (owner, target)
            };
            let index = (axis % 3) as usize;
            let (value1, value2) = if axis < 3 {
                (tarmat.w_axis[index], obmat.w_axis[index] - offset)
            } else {
                (obmat.w_axis[index] - offset, tarmat.w_axis[index])
            };
            if value1 <= value2 {
                return owner;
            }
            obmat.w_axis[index] = tarmat.w_axis[index] + offset;
            if rotated {
                target * obmat
            } else {
                let mut out = owner;
                out.w_axis = obmat.w_axis;
                out
            }
        }

        fn distance_model(
            radius: f64,
            soft: f64,
            flag: i32,
            mode: i32,
            owner: DMat4,
            target: DMat4,
        ) -> DMat4 {
            let (own, tar) = (owner.w_axis.truncate(), target.w_axis.truncate());
            let dist = (own - tar).length();
            let radius = if radius == 0. { dist } else { radius };
            let factor = match mode {
                1 if dist <= radius => radius / dist,
                0 if dist >= radius => radius / dist,
                0 if flag & 1 != 0 && dist >= radius - soft => {
                    (soft * (1. - (-(dist - radius) / soft).exp()) + radius) / dist
                }
                2 if (dist - radius).abs() >= f64::from(f32::EPSILON) => radius / dist,
                _ => return owner,
            };
            let mut out = owner;
            out.w_axis = (tar * (1. - factor) + own * factor).extend(1.);
            out
        }

        fn track_model(track: i32, lock: i32, owner: DMat4, target: DMat4) -> DMat4 {
            let vector = target.w_axis.truncate() - owner.w_axis.truncate();
            let axes = [
                owner.x_axis.truncate(),
                owner.y_axis.truncate(),
                owner.z_axis.truncate(),
            ];
            let fixed = axes[lock as usize];
            let mut tracked = (vector - fixed * (vector.dot(fixed) / fixed.dot(fixed))).normalize();
            if track >= 3 {
                tracked = -tracked;
            }
            let fixed = fixed.normalize();
            // (lock, track axis) -> columns of the tracking matrix.
            let total = match (lock, track % 3) {
                (0, 1) => [fixed, tracked, fixed.cross(tracked)],
                (0, 2) => [fixed, tracked.cross(fixed), tracked],
                (1, 0) => [tracked, fixed, tracked.cross(fixed)],
                (1, 2) => [fixed.cross(tracked), fixed, tracked],
                (2, 0) => [tracked, fixed.cross(tracked), fixed],
                (2, 1) => [tracked.cross(fixed), tracked, fixed],
                _ => [DVec3::X, DVec3::Y, DVec3::Z],
            };
            let basis = DMat3::from_cols(
                axes[0].normalize(),
                axes[1].normalize(),
                axes[2].normalize(),
            );
            let turn = DMat3::from_cols(total[0], total[1], total[2]) * basis.inverse();
            let rotated = turn * DMat3::from_cols(axes[0], axes[1], axes[2]);
            DMat4::from_cols(
                rotated.x_axis.extend(0.),
                rotated.y_axis.extend(0.),
                rotated.z_axis.extend(0.),
                owner.w_axis,
            )
        }

        #[test]
        fn p_pc_54_floor_distance_and_locked_track_match_blender() -> Result<()> {
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let owner = transform(&mut next, seed % 2 == 0);
                let target = transform(&mut next, seed % 3 == 0);
                let (o, t) = (owner.as_dmat4(), target.as_dmat4());
                let axis = (next() % 6) as i32;
                let offset = range(&mut next, -0.5, 0.5);
                let flag = if next().is_multiple_of(2) { 1 << 2 } else { 0 };
                let floor = Data::Floor { axis, offset, flag };
                let got = floor.evaluate(&[], &bone(), owner, Some(target))?;
                let expected = floor_model(axis, f64::from(offset), flag != 0, o, t);
                assert!(close(got, expected, 2e-5), "floor seed {seed}");

                let mode = (next() % 3) as i32;
                let distance = if next().is_multiple_of(8) {
                    0.
                } else {
                    range(&mut next, 0.2, 5.)
                };
                let soft = range(&mut next, 0.05, 1.);
                let flag = (next() % 2) as i32;
                let limit = Data::LimitDistance {
                    distance,
                    soft,
                    flag,
                    mode,
                };
                let got = limit.evaluate(&[], &bone(), owner, Some(target))?;
                let expected =
                    distance_model(f64::from(distance), f64::from(soft), flag, mode, o, t);
                assert!(close(got, expected, 2e-5), "distance seed {seed}");

                let (track, lock) = ((next() % 6) as i32, (next() % 3) as i32);
                let locked = Data::LockedTrack { track, lock };
                let got = locked.evaluate(&[], &bone(), owner, Some(target))?;
                let expected = track_model(track, lock, o, t);
                assert!(close(got, expected, 5e-5), "track seed {seed}");
                // Without a target none of them changes the owner.
                for data in [&floor, &limit, &locked] {
                    assert_eq!(data.evaluate(&[], &bone(), owner, None)?, owner);
                }
            }
            Ok(())
        }

        fn key(frame: f32, value: f32) -> Keyframe {
            Keyframe {
                frame,
                value,
                co: [frame, value],
                handle_left: [frame - 1., value],
                handle_right: [frame + 1., value],
                interpolation: 1,
                ..Keyframe::default()
            }
        }

        // Linear keys with constant extrapolation.
        fn sample(keys: &[(f32, f32)], time: f64) -> f64 {
            let (first, last) = (keys[0], keys[keys.len() - 1]);
            if time <= f64::from(first.0) {
                return f64::from(first.1);
            }
            if time >= f64::from(last.0) {
                return f64::from(last.1);
            }
            let at = keys.iter().rposition(|k| f64::from(k.0) <= time).unwrap();
            let (a, b) = (keys[at], keys[at + 1]);
            let f = (time - f64::from(a.0)) / f64::from(b.0 - a.0);
            f64::from(a.1) + (f64::from(b.1) - f64::from(a.1)) * f
        }

        // mat4_to_loc_rot_size for a matrix without shear or reflection.
        fn parts(m: DMat4) -> (DVec3, DMat3, DVec3) {
            let size = DVec3::new(
                m.x_axis.truncate().length(),
                m.y_axis.truncate().length(),
                m.z_axis.truncate().length(),
            );
            let rotation = DMat3::from_cols(
                m.x_axis.truncate() / size.x,
                m.y_axis.truncate() / size.y,
                m.z_axis.truncate() / size.z,
            );
            (m.w_axis.truncate(), rotation, size)
        }

        fn compose(location: DVec3, rotation: DMat3, size: DVec3) -> DMat4 {
            DMat4::from_cols(
                (rotation.x_axis * size.x).extend(0.),
                (rotation.y_axis * size.y).extend(0.),
                (rotation.z_axis * size.z).extend(0.),
                location.extend(1.),
            )
        }

        // The XYZ Euler angles mat4_to_eul picks: of the two solutions the
        // one with the smaller sum of magnitudes.
        fn euler_xyz(m: DMat4) -> [f64; 3] {
            let (_, r, _) = parts(m);
            let at = |row: usize, col: usize| r.col(col)[row];
            let cy = at(0, 0).hypot(at(1, 0));
            let first = [
                at(2, 1).atan2(at(2, 2)),
                (-at(2, 0)).atan2(cy),
                at(1, 0).atan2(at(0, 0)),
            ];
            let second = [
                (-at(2, 1)).atan2(-at(2, 2)),
                (-at(2, 0)).atan2(-cy),
                (-at(1, 0)).atan2(-at(0, 0)),
            ];
            let sum = |e: [f64; 3]| e[0].abs() + e[1].abs() + e[2].abs();
            if sum(first) > sum(second) {
                second
            } else {
                first
            }
        }

        #[test]
        fn p_pc_54_action_constraint_matches_blender() -> Result<()> {
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let quaternion = next().is_multiple_of(2);
                let rotation = if quaternion {
                    "rotation_quaternion"
                } else {
                    "rotation_euler"
                };
                let grouped = !next().is_multiple_of(4);
                let mut curves = Vec::new();
                let mut wanted = Vec::<(&str, i32, Vec<(f32, f32)>)>::new();
                let mut stray = Vec::new();
                for (path, size) in [
                    ("location", 3),
                    (rotation, 3 + i32::from(quaternion)),
                    ("scale", 3),
                ] {
                    for index in 0..size {
                        if next().is_multiple_of(4) {
                            continue;
                        }
                        let base =
                            if path == "scale" || (quaternion && path == rotation && index == 0) {
                                1.
                            } else {
                                0.
                            };
                        let mut frame = range(&mut next, -4., 4.).round();
                        let keys: Vec<(f32, f32)> = (0..1 + next() % 3)
                            .map(|_| {
                                frame += 1. + (next() % 6) as f32;
                                (frame, base + range(&mut next, -0.7, 0.7))
                            })
                            .collect();
                        let curve = FCurve {
                            rna_path: format!("pose.bones[\"bone\"].{path}"),
                            array_index: index,
                            keyframes: keys.iter().map(|&(f, v)| key(f, v)).collect(),
                            ..FCurve::default()
                        };
                        // With a channel group of the bone's name only its
                        // curves count; some curves are left outside it.
                        if grouped && next().is_multiple_of(5) {
                            stray.push(curve);
                        } else {
                            curves.push(curve);
                            wanted.push((path, index, keys));
                        }
                    }
                }
                // A curve of another bone inside the group changes nothing.
                curves.push(FCurve {
                    rna_path: "pose.bones[\"other\"].location".into(),
                    keyframes: vec![key(0., 5.)],
                    ..FCurve::default()
                });
                let group_length = curves.len() as i32;
                curves.extend(stray);
                let action = Action {
                    old: 1,
                    name: "action".into(),
                    frame_start: 0.,
                    frame_end: 0.,
                    idroot: 0,
                    fcurves: Vec::new(),
                    slots: vec![ActionSlot {
                        old: 2,
                        name: "OBslot".into(),
                        idtype: 0,
                        handle: 7,
                        flag: 0,
                    }],
                    layers: vec![ActionLayer {
                        old: 3,
                        name: "layer".into(),
                        influence: 1.,
                        flags: 0,
                        mix_mode: 0,
                        strips: vec![ActionStrip {
                            old: 4,
                            strip_type: 0,
                            data_index: 0,
                            frame_start: f32::NEG_INFINITY,
                            frame_end: f32::INFINITY,
                            frame_offset: 0.,
                            channelbags: vec![ActionChannelBag {
                                old: 5,
                                name: "OBslot".into(),
                                slot_handle: 7,
                                groups: vec![ActionGroup {
                                    old: 6,
                                    name: if grouped { "bone" } else { "elsewhere" }.into(),
                                    fcurve_range_start: 0,
                                    fcurve_range_length: if grouped { group_length } else { 1 },
                                }],
                                fcurves: curves.clone(),
                            }],
                        }],
                    }],
                };
                if !grouped {
                    // Without a group for the bone every curve of the slot
                    // that resolves on it is used.
                    wanted.clear();
                    for curve in &curves {
                        if let Some(path) = curve.rna_path.strip_prefix("pose.bones[\"bone\"].") {
                            let path = ["location", rotation, "scale"]
                                .into_iter()
                                .find(|p| *p == path)
                                .unwrap();
                            let keys = curve.keyframes.iter().map(|k| (k.frame, k.value)).collect();
                            wanted.push((path, curve.array_index, keys));
                        }
                    }
                }
                let channel = pick(&mut next, &[0, 1, 2, 10, 11, 12, 20, 21, 22]);
                let (min, max) = if channel < 10 {
                    (range(&mut next, -150., 0.), range(&mut next, 0., 150.))
                } else {
                    (range(&mut next, -1.5, 0.5), range(&mut next, 0.5, 2.))
                };
                let (min, max) = match next() % 8 {
                    0 => (max, min),
                    1 => (min, min),
                    _ => (min, max),
                };
                let start = (next() % 20) as i32 - 5;
                let end = start + (next() % 30) as i32;
                let timed = next().is_multiple_of(5);
                let mix_mode = (next() % 7) as i32;
                let data = ActionData {
                    channel,
                    start,
                    end,
                    min,
                    max,
                    flag: if timed { 2 } else { 0 },
                    mix_mode,
                    eval_time: range(&mut next, -0.3, 1.3),
                    action: Some(0),
                    slot: 7,
                    muted: false,
                };
                let owner = transform(&mut next, true);
                let target = transform(&mut next, true);
                let connected = next().is_multiple_of(4);
                let got = Data::Action(data.clone()).evaluate(
                    std::slice::from_ref(&action),
                    &Owner {
                        name: "bone",
                        rotation_mode: i32::from(!quaternion),
                        connected,
                    },
                    owner,
                    Some(target),
                )?;

                let t = target.as_dmat4();
                let s = if timed {
                    f64::from(data.eval_time)
                } else {
                    let value = match channel {
                        0..=2 => {
                            euler_xyz(t)[channel as usize] * f64::from(180. / std::f32::consts::PI)
                        }
                        10..=12 => parts(t).2[(channel - 10) as usize],
                        _ => t.w_axis[(channel - 20) as usize],
                    };
                    let width = f64::from(max - min);
                    if width == 0. {
                        0.
                    } else {
                        (value - f64::from(min)) / width
                    }
                };
                let time =
                    f64::from((s.clamp(0., 1.) * f64::from(end - start) + f64::from(start)) as f32);
                let mut location = DVec3::ZERO;
                let mut scale = DVec3::ONE;
                let mut euler = DVec3::ZERO;
                let mut quat = [1., 0., 0., 0.];
                for (path, index, keys) in &wanted {
                    let value = sample(keys, time);
                    match *path {
                        "location" => location[*index as usize] = value,
                        "scale" => scale[*index as usize] = value,
                        "rotation_euler" => euler[*index as usize] = value,
                        _ => quat[*index as usize] = value,
                    }
                }
                let turn = if quaternion {
                    DMat3::from_quat(
                        DQuat::from_xyzw(quat[1], quat[2], quat[3], quat[0]).normalize(),
                    )
                } else {
                    DMat3::from_euler(EulerRot::ZYX, euler.z, euler.y, euler.x)
                };
                if connected {
                    location = DVec3::ZERO;
                }
                let act = compose(location, turn, scale);
                let o = owner.as_dmat4();
                let aligned = |a: DMat4, b: DMat4| {
                    let ((_, ra, sa), (lb, rb, sb)) = (parts(a), parts(b));
                    compose(a.transform_point3(lb), ra * rb, sa * sb)
                };
                let split = |a: DMat4, b: DMat4| {
                    let ((la, ra, sa), (lb, rb, sb)) = (parts(a), parts(b));
                    compose(la + lb, ra * rb, sa * sb)
                };
                let expected = match mix_mode {
                    0 => o * act,
                    1 => aligned(o, act),
                    2 => aligned(act, o),
                    3 => act * o,
                    4 => split(o, act),
                    5 => split(act, o),
                    _ => act,
                };
                // A mirrored action scale is outside the unsheared model.
                if scale.min_element() > 0.05 {
                    assert!(close(got, expected, 1e-4), "seed {seed} mix {mix_mode}");
                }
            }
            Ok(())
        }

        // hook_falloff: the weight of a hook at a squared distance.
        fn falloff_model(kind: i64, radius: f64, force: f64, len_sq: f64) -> f64 {
            if len_sq > radius * radius {
                return 0.;
            }
            if len_sq <= 0. {
                return force;
            }
            let linear = 1. - len_sq.sqrt() / radius;
            force
                * match kind {
                    2 => linear * linear,
                    3 => 3. * linear * linear - 2. * linear * linear * linear,
                    4 => linear.sqrt(),
                    5 => linear,
                    6 => 1.,
                    7 => (2. * linear - linear * linear).sqrt(),
                    _ => 1. - len_sq / (radius * radius),
                }
        }

        const EVAL: &[u8] = include_bytes!("../../crates/ba-core/tests/fixtures/eval/eval.blend");
        const RIG: u64 = 0x7a10_0000;
        const ARMATURE: u64 = 0x7a11_0000;
        const BONES: [u64; 2] = [0x7a12_0000, 0x7a13_0000];
        const CAGE: u64 = 0x7a20_0000;
        const HOOKS: [u64; 2] = [0x7a21_0000, 0x7a22_0000];
        const INDICES: [u64; 2] = [0x7a23_0000, 0x7a24_0000];
        const LATTICE: u64 = 0x7a30_0000;
        const POINTS: u64 = 0x7a31_0000;
        const VERTS: u64 = 0x7a32_0000;
        const GROUPS: [u64; 2] = [0x7a33_0000, 0x7a34_0000];
        const WEIGHTS: u64 = 0x7a40_0000;
        const MODIFIER: u64 = 0x7a50_0000;
        const DIMS: [usize; 3] = [3, 2, 2];
        const CONTROL: usize = 12;
        const SLOTS: usize = 16;

        // Blocks appended to a 5.3 file keep its DNA. DATA follows the ID
        // that owns its pointer namespace.
        struct HookFile {
            file: Blend<'static>,
            // Size of one element per block.
            stride: HashMap<u64, usize>,
        }

        impl HookFile {
            fn new() -> Result<Self> {
                let dna = Blend::parse(EVAL)?;
                let end = dna.as_bytes().len() - dna.header().block_size();
                let mut bytes = dna.as_bytes()[..end].to_vec();
                let mut stride = HashMap::new();
                let mut block = |code: &[u8; 4], old: u64, ty: &str, count: usize| -> Result<()> {
                    let (sdna, size) = if ty.is_empty() {
                        (0, 4)
                    } else {
                        let sdna = dna.dna().find(ty).with_context(|| ty.to_string())?;
                        (sdna, dna.dna().structure(sdna).context("structure")?.size)
                    };
                    let head = ba_blend::Block {
                        code: *code,
                        old,
                        sdna,
                        count,
                        len: size * count,
                        start: 0,
                    };
                    bytes.extend(head.encode(dna.header())?);
                    bytes.resize(bytes.len() + size * count, 0);
                    stride.insert(old, size);
                    Ok(())
                };
                block(b"OB\0\0", RIG, "Object", 1)?;
                block(b"AR\0\0", ARMATURE, "bArmature", 1)?;
                for bone in BONES {
                    block(b"DATA", bone, "Bone", 1)?;
                }
                block(b"OB\0\0", CAGE, "Object", 1)?;
                for hook in HOOKS {
                    block(b"DATA", hook, "HookModifierData", 1)?;
                }
                for indices in INDICES {
                    block(b"DATA", indices, "", SLOTS)?;
                }
                block(b"DATA", MODIFIER, "LatticeModifierData", 1)?;
                block(b"LT\0\0", LATTICE, "Lattice", 1)?;
                block(b"DATA", POINTS, "BPoint", CONTROL)?;
                block(b"DATA", VERTS, "MDeformVert", CONTROL)?;
                for point in 0..CONTROL as u64 {
                    block(b"DATA", WEIGHTS + point * 0x100, "MDeformWeight", 2)?;
                }
                for group in GROUPS {
                    block(b"DATA", group, "bDeformGroup", 1)?;
                }
                bytes.extend(&dna.as_bytes()[end..]);
                let file = Blend::from_reader(bytes.as_slice(), 64 << 20)?;
                Ok(Self { file, stride })
            }

            fn put(&mut self, old: u64, index: usize, name: &str, bytes: &[u8]) -> Result<()> {
                let field = self
                    .file
                    .get(old)
                    .context("block")?
                    .field(name)
                    .with_context(|| name.to_string())?;
                let (at, n) = (
                    index * self.stride[&old] + field.offset(),
                    field.bytes().len(),
                );
                let target = &mut self.file.data_mut(old)?[at..at + n];
                target.fill(0);
                let n = bytes.len().min(n);
                target[..n].copy_from_slice(&bytes[..n]);
                Ok(())
            }

            fn int(&mut self, old: u64, name: &str, value: i64) -> Result<()> {
                self.put(old, 0, name, &value.to_le_bytes())
            }

            fn floats(&mut self, old: u64, index: usize, name: &str, values: &[f32]) -> Result<()> {
                let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
                self.put(old, index, name, &bytes)
            }
        }

        // One Hook modifier of the lattice object.
        struct HookCase {
            enabled: bool,
            bound: bool,
            // 0: the armature object, 1 and 2: its bones.
            target: usize,
            kind: i64,
            radius: f32,
            force: f32,
            center: Vec3,
            parent_inverse: Mat4,
            uniform: bool,
            invert: bool,
            indices: Option<Vec<u32>>,
            // 0 and 1 name a vertex group of the lattice, 2 none.
            group: usize,
        }

        // MOD_hook.cc deformVerts_do on the control points, in doubles.
        // `target` is the hook target in the space of the lattice object.
        fn hook_model(
            hook: &HookCase,
            target: DMat4,
            weights: Option<&[Vec<(i64, f32)>]>,
            control: &mut [DVec3],
        ) {
            let radius = if hook.kind == 0 {
                0.
            } else {
                f64::from(hook.radius)
            };
            let matrix = target * hook.parent_inverse.as_dmat4();
            let uniform = DMat3::from_mat4(hook.parent_inverse.as_dmat4());
            let center = if hook.uniform {
                uniform * hook.center.as_dvec3()
            } else {
                hook.center.as_dvec3()
            };
            let weights = weights.filter(|_| hook.group < 2);
            let mut apply = |point: usize| {
                let co = control[point];
                let mut factor = if radius != 0. {
                    let at = if hook.uniform { uniform * co } else { co };
                    let len_sq = (center - at).length_squared();
                    falloff_model(hook.kind, radius, f64::from(hook.force), len_sq)
                } else {
                    f64::from(hook.force)
                };
                if let Some(weights) = weights {
                    let found = weights[point].iter().find(|w| w.0 == hook.group as i64);
                    let weight = found.map_or(0., |w| f64::from(w.1));
                    factor *= if hook.invert { 1. - weight } else { weight };
                }
                if factor != 0. {
                    control[point] = co.lerp(matrix.transform_point3(co), factor);
                }
            };
            if hook.force == 0. {
                return;
            }
            match &hook.indices {
                Some(indices) => {
                    for &index in indices.iter().filter(|&&index| (index as usize) < CONTROL) {
                        apply(index as usize);
                    }
                }
                None if weights.is_some() => (0..CONTROL).for_each(apply),
                None => {}
            }
        }

        // BKE_lattice_deform_coords for linear interpolation on every axis:
        // the offsets of the control points from their regular grid, taken
        // to object space, weighted by the cell the point falls into.
        fn lattice_model(
            control: &[DVec3],
            start: DVec3,
            step: DVec3,
            to_lattice: DMat4,
            strength: f64,
            co: DVec3,
        ) -> DVec3 {
            let from_lattice = to_lattice.inverse();
            let at = to_lattice.transform_point3(co);
            let axis = |axis: usize| -> [(usize, f64); 2] {
                let count = DIMS[axis];
                let u = (at[axis] - start[axis]) / step[axis];
                let cell = u.floor();
                let clamp = |index: f64| (index.max(0.) as usize).min(count - 1);
                [(clamp(cell), 1. - (u - cell)), (clamp(cell + 1.), u - cell)]
            };
            let mut out = co;
            for (w, weight_w) in axis(2) {
                for (v, weight_v) in axis(1) {
                    for (u, weight_u) in axis(0) {
                        let grid = start + step * DVec3::new(u as f64, v as f64, w as f64);
                        let offset = control[u + DIMS[0] * (v + DIMS[1] * w)] - grid;
                        out += from_lattice.transform_vector3(offset)
                            * (weight_u * weight_v * weight_w * strength);
                    }
                }
            }
            out
        }

        fn vector(next: &mut impl FnMut() -> u32, size: f32) -> Vec3 {
            Vec3::new(
                range(next, -size, size),
                range(next, -size, size),
                range(next, -size, size),
            )
        }

        // A mesh behind a Lattice modifier whose lattice object carries Hook
        // modifiers to an armature and may be parented to one of its bones:
        // the real modifier evaluation against MOD_hook.cc, ob_parbone and
        // the lattice deformation in doubles.
        #[test]
        fn p_pc_54_hook_falloff_matches_blender() -> Result<()> {
            use super::super::super::super::rigs::Pose;
            let mut fixture = HookFile::new()?;
            let mut owner = fixture
                .file
                .objects()
                .find(|object| object.object_type == 1)
                .context("mesh object")?;
            fixture.int(RIG, "type", 25)?;
            fixture.int(RIG, "data", ARMATURE as i64)?;
            fixture.int(ARMATURE, "bonebase.first", BONES[0] as i64)?;
            fixture.int(ARMATURE, "bonebase.last", BONES[1] as i64)?;
            fixture.int(BONES[0], "next", BONES[1] as i64)?;
            fixture.int(BONES[1], "prev", BONES[0] as i64)?;
            fixture.put(BONES[0], 0, "name", b"b0")?;
            fixture.put(BONES[1], 0, "name", b"b1")?;
            fixture.int(CAGE, "type", 22)?;
            fixture.int(CAGE, "data", LATTICE as i64)?;
            fixture.int(CAGE, "modifiers.first", HOOKS[0] as i64)?;
            fixture.int(CAGE, "modifiers.last", HOOKS[1] as i64)?;
            fixture.int(HOOKS[0], "modifier.next", HOOKS[1] as i64)?;
            fixture.int(HOOKS[1], "modifier.prev", HOOKS[0] as i64)?;
            fixture.int(MODIFIER, "object", CAGE as i64)?;
            for (axis, count) in ["pntsu", "pntsv", "pntsw"].into_iter().zip(DIMS) {
                fixture.int(LATTICE, axis, count as i64)?;
            }
            fixture.int(LATTICE, "def", POINTS as i64)?;
            fixture.int(LATTICE, "vertex_group_names.first", GROUPS[0] as i64)?;
            fixture.int(LATTICE, "vertex_group_names.last", GROUPS[1] as i64)?;
            fixture.int(GROUPS[0], "next", GROUPS[1] as i64)?;
            fixture.int(GROUPS[1], "prev", GROUPS[0] as i64)?;
            fixture.put(GROUPS[0], 0, "name", b"g0")?;
            fixture.put(GROUPS[1], 0, "name", b"g1")?;
            for point in 0..CONTROL {
                let weights = (WEIGHTS + point as u64 * 0x100).to_le_bytes();
                fixture.put(VERTS, point, "dw", &weights)?;
            }
            let (mut deformed, mut declined, mut curves, mut parented, mut grouped) =
                (0, 0, 0, 0, 0);
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                // The armature: authored and evaluated object matrices, rest
                // and pose of both bones.
                let authored_rig = transform(&mut next, true);
                let rig_world = transform(&mut next, true);
                let mut pose = Pose {
                    world: rig_world,
                    bones: HashMap::new(),
                };
                let mut rests = Vec::new();
                for (index, bone) in BONES.into_iter().enumerate() {
                    let rest = transform(&mut next, false);
                    let length = range(&mut next, 0.2, 2.);
                    let relative = next().is_multiple_of(2);
                    fixture.floats(bone, 0, "arm_mat", &rest.to_cols_array())?;
                    fixture.floats(bone, 0, "length", &[length])?;
                    fixture.int(bone, "flag", if relative { 1 << 23 } else { 0 })?;
                    let matrix = transform(&mut next, true);
                    pose.bones.insert(format!("b{index}"), (matrix, length));
                    rests.push((rest, length, relative, matrix));
                }
                // The lattice object: unparented, or parented to a bone.
                let local = transform(&mut next, true);
                let parent_bone = pick(&mut next, &[None, None, Some(0), Some(1)]);
                let between = unit(&mut next);
                let factor = pick(&mut next, &[1.0, 1.0, 0.0, 0.5, between]);
                fixture.int(
                    CAGE,
                    "parent",
                    if parent_bone.is_some() { RIG as i64 } else { 0 },
                )?;
                fixture.int(CAGE, "partype", if parent_bone.is_some() { 7 } else { 0 })?;
                let name = parent_bone.map_or(String::new(), |bone| format!("b{bone}"));
                fixture.put(CAGE, 0, "parsubstr", name.as_bytes())?;
                fixture.floats(CAGE, 0, "parent_bone_head_tail_factor", &[factor])?;
                let (authored_cage, cage_world) = match parent_bone {
                    None => (local, local.as_dmat4()),
                    Some(bone) => {
                        // ob_parbone: the pose channel's deformation for a
                        // relative parent, else a point along the bone.
                        let (rest, length, relative, matrix) = rests[bone];
                        let offset = if relative {
                            rest.as_dmat4().inverse()
                        } else {
                            let along = f64::from(length * factor);
                            DMat4::from_translation(DVec3::new(0., along, 0.))
                        };
                        (
                            authored_rig * local,
                            rig_world.as_dmat4() * matrix.as_dmat4() * offset * local.as_dmat4(),
                        )
                    }
                };
                // The lattice: a regular grid and displaced control points.
                let start = vector(&mut next, 1.);
                let step = Vec3::new(
                    range(&mut next, 0.3, 1.5),
                    range(&mut next, 0.3, 1.5),
                    range(&mut next, 0.3, 1.5),
                );
                for (name, value) in ["fu", "fv", "fw", "du", "dv", "dw"]
                    .into_iter()
                    .zip(start.to_array().into_iter().chain(step.to_array()))
                {
                    fixture.floats(LATTICE, 0, name, &[value])?;
                }
                let mut control = Vec::new();
                let has_weights = !next().is_multiple_of(3);
                fixture.int(LATTICE, "dvert", if has_weights { VERTS as i64 } else { 0 })?;
                let mut weights = Vec::new();
                for point in 0..CONTROL {
                    let cell = [
                        point % DIMS[0],
                        (point / DIMS[0]) % DIMS[1],
                        point / (DIMS[0] * DIMS[1]),
                    ];
                    let grid = start + step * Vec3::from_array(cell.map(|c| c as f32));
                    let co = grid + vector(&mut next, 0.4);
                    fixture.floats(POINTS, point, "vec", &[co.x, co.y, co.z, 1.])?;
                    control.push(co.as_dvec3());
                    let count = next() as usize % 3;
                    fixture.put(VERTS, point, "totweight", &(count as i64).to_le_bytes())?;
                    let mut row = Vec::new();
                    for slot in 0..count {
                        let (group, weight) = (i64::from(next() % 3), unit(&mut next));
                        let block = WEIGHTS + point as u64 * 0x100;
                        fixture.put(block, slot, "def_nr", &group.to_le_bytes())?;
                        fixture.floats(block, slot, "weight", &[weight])?;
                        // BKE_defvert_find_weight takes the first entry.
                        if !row.iter().any(|w: &(i64, f32)| w.0 == group) {
                            row.push((group, weight));
                        }
                    }
                    weights.push(row);
                }
                let mut hooks = Vec::new();
                for (hook, indices) in HOOKS.into_iter().zip(INDICES) {
                    let case = HookCase {
                        enabled: !next().is_multiple_of(5),
                        bound: !next().is_multiple_of(6),
                        target: next() as usize % 3,
                        kind: i64::from(next() % 9),
                        radius: if next().is_multiple_of(5) {
                            0.
                        } else {
                            range(&mut next, 0.5, 4.)
                        },
                        force: if next().is_multiple_of(8) {
                            0.
                        } else {
                            range(&mut next, 0.1, 1.5)
                        },
                        center: start + step + vector(&mut next, 1.),
                        parent_inverse: transform(&mut next, true),
                        uniform: next().is_multiple_of(2),
                        invert: next().is_multiple_of(2),
                        indices: (!next().is_multiple_of(3))
                            .then(|| (0..next() % 13).map(|_| next() % SLOTS as u32).collect()),
                        group: next() as usize % 3,
                    };
                    fixture.int(hook, "modifier.mode", i64::from(case.enabled))?;
                    fixture.int(hook, "object", if case.bound { RIG as i64 } else { 0 })?;
                    let subtarget = ["", "b0", "b1"][case.target];
                    fixture.put(hook, 0, "subtarget", subtarget.as_bytes())?;
                    fixture.int(hook, "falloff_type", case.kind)?;
                    fixture.floats(hook, 0, "falloff", &[case.radius])?;
                    fixture.floats(hook, 0, "force", &[case.force])?;
                    fixture.floats(hook, 0, "cent", &case.center.to_array())?;
                    fixture.floats(hook, 0, "parentinv", &case.parent_inverse.to_cols_array())?;
                    let flag = i64::from(case.uniform) | i64::from(case.invert) << 1;
                    fixture.int(hook, "flag", flag)?;
                    let listed = case.indices.as_deref().unwrap_or_default();
                    fixture.int(
                        hook,
                        "indexar",
                        if case.indices.is_some() {
                            indices as i64
                        } else {
                            0
                        },
                    )?;
                    fixture.int(hook, "totindex", listed.len() as i64)?;
                    for (slot, index) in listed.iter().enumerate() {
                        let at = slot * 4;
                        fixture.file.data_mut(indices)?[at..at + 4]
                            .copy_from_slice(&index.to_le_bytes());
                    }
                    let group = ["g0", "g1", ""][case.group];
                    fixture.put(hook, 0, "name", group.as_bytes())?;
                    hooks.push(case);
                }
                let strength = range(&mut next, 0.2, 1.5);
                fixture.floats(MODIFIER, 0, "strength", &[strength])?;
                let owner_world = transform(&mut next, true);
                owner.matrix_world = owner_world.to_cols_array_2d();
                let mesh = Mesh {
                    positions: (0..8)
                        .map(|_| {
                            let inside = start + step * Vec3::new(1., 0.5, 0.5);
                            let at =
                                cage_world.as_mat4() * (inside + vector(&mut next, 1.5)).extend(1.);
                            (owner_world.inverse() * at).truncate().to_array()
                        })
                        .collect(),
                    ..Mesh::default()
                };
                let mut positions = mesh.positions.clone();
                let world = |old: u64| match old {
                    RIG => Some(authored_rig),
                    CAGE => Some(authored_cage),
                    _ => None,
                };
                let done = lattice_geometry::posed(
                    &fixture.file,
                    &owner,
                    MODIFIER,
                    &mesh,
                    &mut positions,
                    (RIG, &pose),
                    world,
                );
                // The lattice has to follow the armature, and a falloff
                // curve is not modelled.
                let active = |hook: &&HookCase| hook.enabled && hook.bound;
                let follows = parent_bone.is_some() || hooks.iter().any(|hook| hook.bound);
                let curve = hooks
                    .iter()
                    .filter(active)
                    .any(|hook| hook.kind == 1 && hook.radius != 0.);
                curves += usize::from(curve);
                if !follows || curve {
                    assert!(done.is_none(), "seed {seed}");
                    declined += 1;
                    continue;
                }
                assert!(done.is_some(), "seed {seed}");
                for hook in hooks.iter().filter(active) {
                    let target = match hook.target {
                        0 => rig_world.as_dmat4(),
                        bone => rig_world.as_dmat4() * rests[bone - 1].3.as_dmat4(),
                    };
                    let weights = has_weights.then_some(weights.as_slice());
                    grouped += usize::from(weights.is_some() && hook.group < 2);
                    hook_model(hook, cage_world.inverse() * target, weights, &mut control);
                }
                let to_lattice = cage_world.inverse() * owner_world.as_dmat4();
                for (got, co) in positions.iter().zip(&mesh.positions) {
                    let expected = lattice_model(
                        &control,
                        start.as_dvec3(),
                        step.as_dvec3(),
                        to_lattice,
                        f64::from(strength),
                        Vec3::from_array(*co).as_dvec3(),
                    );
                    let got = Vec3::from_array(*got).as_dvec3();
                    assert!(
                        (got - expected).abs().max_element()
                            <= 5e-4 * expected.abs().max_element().max(1.),
                        "seed {seed}: {got} != {expected}"
                    );
                }
                deformed += 1;
                parented += usize::from(parent_bone.is_some());
            }
            assert!(
                deformed >= 512
                    && declined >= 32
                    && curves >= 32
                    && parented >= 128
                    && grouped >= 128,
                "{deformed} deformed, {declined} declined, {curves} curves, {parented} parented, {grouped} grouped"
            );
            Ok(())
        }
    }
}
