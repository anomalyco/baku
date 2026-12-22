//! Native library tests run inside the cage evaluator. Every case builds
//! its own input and compares the native result with an independent model
//! of the Blender 5.3 rule it implements.
#![allow(clippy::needless_range_loop)]
#![allow(unexpected_cfgs)]
#[cfg(not(feature = "standalone-mbt"))]
#[test]
fn parity_track11() {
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
                "pbt_parity_track11"
            ])
            .status()
            .unwrap()
            .success()
    );
}

#[cfg(feature = "standalone-mbt")]
mod cases {
    // P-PC-61: inputs formerly declined by invented count, depth and work
    // ceilings follow the general Blender behaviour instead.
    mod p_pc_61_no_caps {
        use super::super::super::*;
        use ba_geonodes_gpu::FieldExpr;
        use glam::Vec3;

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

        fn single_vertex(engine: &Engine, position: [f32; 3]) -> Result<ba_geonodes_gpu::Mesh> {
            ba_geonodes_gpu::Mesh::new(
                engine,
                &[Vec3::from_array(position)],
                Topology::default(),
                &[],
            )
        }

        #[test]
        fn p_pc_61_field_depth_and_nodes_follow_general_expressions() -> Result<()> {
            let engine = Engine::cpu();
            let mesh = single_vertex(&engine, [0.25, -0.5, 1.5])?;
            let (mut deep, mut wide, mut shallow, mut narrow) = (0, 0, 0, 0);
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let depth = if next().is_multiple_of(2) {
                    20 + (next() % 40) as usize
                } else {
                    65 + (next() % 80) as usize
                };
                let leaves = if next().is_multiple_of(2) {
                    60 + (next() % 150) as usize
                } else {
                    280 + (next() % 120) as usize
                };
                let mut chain = FieldExpr::Float(0.0);
                for _ in 0..depth {
                    chain = FieldExpr::Add(Box::new(chain), Box::new(FieldExpr::Float(1.0)));
                }
                let mut level: Vec<FieldExpr> =
                    (0..leaves).map(|_| FieldExpr::Float(1.0)).collect();
                while level.len() > 1 {
                    let mut upper = Vec::with_capacity(level.len().div_ceil(2));
                    let mut items = level.into_iter();
                    while let Some(a) = items.next() {
                        if let Some(b) = items.next() {
                            upper.push(FieldExpr::Add(Box::new(a), Box::new(b)));
                        } else {
                            upper.push(a);
                        }
                    }
                    level = upper;
                }
                let tree = level.pop().context("leaf tree")?;
                let offset = FieldExpr::Add(Box::new(chain), Box::new(tree));
                let moved = ba_geonodes_gpu::set_position(
                    &engine,
                    &mesh,
                    &FieldExpr::Position,
                    &offset,
                    &FieldExpr::Bool(true),
                )?;
                let out = engine.download(&moved.positions)?;
                let expected = depth as f32 + leaves as f32;
                let got = out[0];
                ensure!(
                    (got.x - (0.25 + expected)).abs() < 1e-4
                        && (got.y - (-0.5 + expected)).abs() < 1e-4
                        && (got.z - (1.5 + expected)).abs() < 1e-4,
                    "seed {seed}: got {got:?} expected offset {expected}"
                );
                let nodes = 2 * depth + 2 * leaves + 1;
                if depth > 64 {
                    deep += 1;
                } else {
                    shallow += 1;
                }
                if nodes > 512 {
                    wide += 1;
                } else {
                    narrow += 1;
                }
            }
            assert!(deep > 0 && shallow > 0 && wide > 0 && narrow > 0);
            Ok(())
        }

        fn ramp_model(t: f32, stops: &[(f32, Vec3)]) -> Vec3 {
            let mut k = 0usize;
            for (i, (position, _)) in stops.iter().enumerate() {
                if *position <= t {
                    k = i;
                }
            }
            if t < stops[0].0 {
                return stops[0].1;
            }
            if k + 1 >= stops.len() {
                return stops[k].1;
            }
            let (a, ca) = stops[k];
            let (b, cb) = stops[k + 1];
            let denom = b - a;
            let f = if denom.abs() > 1e-12 {
                ((t - a) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            ca.lerp(cb, f)
        }

        #[test]
        fn p_pc_61_color_ramp_accepts_more_than_sixteen_stops() -> Result<()> {
            let engine = Engine::cpu();
            let (mut above, mut below) = (0, 0);
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let count = if next().is_multiple_of(2) {
                    1 + (next() % 16) as usize
                } else {
                    17 + (next() % 16) as usize
                };
                let step = 0.9 / count as f32;
                let mut stops: Vec<(f32, Vec3)> = (0..count)
                    .map(|i| {
                        let position =
                            (i as f32 + 0.05 + 0.9 * ((next() % 1000) as f32 / 1000.0)) * step;
                        let color = Vec3::new(
                            (next() % 1001) as f32 / 1000.0,
                            (next() % 1001) as f32 / 1000.0,
                            (next() % 1001) as f32 / 1000.0,
                        );
                        (position, color)
                    })
                    .collect();
                stops.sort_by(|a, b| a.0.total_cmp(&b.0));
                let fac = -0.2 + 1.4 * ((next() % 1000) as f32 / 1000.0);
                let mesh = single_vertex(&engine, [fac, 0.0, 0.0])?;
                let ramp = FieldExpr::ColorRamp {
                    fac: Box::new(FieldExpr::Position),
                    stops: stops.clone(),
                };
                let moved = ba_geonodes_gpu::set_position(
                    &engine,
                    &mesh,
                    &FieldExpr::Position,
                    &ramp,
                    &FieldExpr::Bool(true),
                )?;
                let out = engine.download(&moved.positions)?;
                let expected = ramp_model(fac.clamp(0.0, 1.0), &stops);
                let got = out[0];
                ensure!(
                    (got.x - (fac + expected.x)).abs() < 1e-4
                        && (got.y - expected.y).abs() < 1e-4
                        && (got.z - expected.z).abs() < 1e-4,
                    "seed {seed}: got {got:?} expected {expected:?}"
                );
                if count > 16 {
                    above += 1;
                } else {
                    below += 1;
                }
            }
            assert!(above > 0 && below > 0);
            Ok(())
        }

        #[test]
        fn p_pc_61_preflight_accepts_uncapped_modifier_inputs() -> Result<()> {
            let engine = Engine::cpu();
            let (mut level_above, mut face_above, mut weld_above) = (0, 0, 0);
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let kind = next() % 3;
                let (n, expected_ok, op) = match kind {
                    0 => {
                        let level = next() % 16;
                        let n = if next().is_multiple_of(2) {
                            3 + (next() % 50) as usize
                        } else {
                            260 + (next() % 40) as usize
                        };
                        if (7..=11).contains(&level) {
                            level_above += 1;
                        }
                        if n > 256 {
                            face_above += 1;
                        }
                        (
                            n,
                            level <= 11,
                            Modifier::Subsurf(ba_geonodes_gpu::Subsurf {
                                levels: level,
                                simple: false,
                            }),
                        )
                    }
                    1 => {
                        let segments = 1 + (next() % 1000);
                        let n = if next().is_multiple_of(2) {
                            3 + (next() % 50) as usize
                        } else {
                            260 + (next() % 40) as usize
                        };
                        if n > 256 {
                            face_above += 1;
                        }
                        (
                            n,
                            true,
                            Modifier::Bevel(ba_geonodes_gpu::Bevel::edges(1.0, segments)),
                        )
                    }
                    _ => {
                        let (n, count) = if next().is_multiple_of(2) {
                            (8usize, 1_000_000u32)
                        } else {
                            (3 + (next() % 5) as usize, 1 + (next() % 1000))
                        };
                        if n.checked_mul(n)
                            .and_then(|work| work.checked_mul(count as usize - 1))
                            .is_some_and(|work| work > 32_000_000)
                        {
                            weld_above += 1;
                        }
                        (
                            n,
                            true,
                            Modifier::Array(ba_geonodes_gpu::Array {
                                count,
                                constant: Vec3::ZERO,
                                relative: Vec3::ZERO,
                                object: glam::Mat4::IDENTITY,
                                merge: Some(0.001),
                            }),
                        )
                    }
                };
                let positions: Vec<Vec3> = (0..n)
                    .map(|i| Vec3::new(i as f32, (i % 3) as f32, 0.0))
                    .collect();
                let mut topology = Topology::default();
                let face: Vec<u32> = (0..n as u32).collect();
                topology.push(&face);
                let cage = ba_geonodes_gpu::Mesh::new(&engine, &positions, topology, &[])?;
                let mut remaining = usize::MAX;
                let result = preflight(&op, &cage, &mut remaining);
                assert_eq!(result.is_ok(), expected_ok, "seed {seed} kind {kind}");
                if result.is_ok() {
                    assert!(remaining < usize::MAX);
                } else {
                    assert_eq!(remaining, usize::MAX);
                }
            }
            assert!(level_above > 0 && face_above > 0 && weld_above > 0);
            Ok(())
        }

        #[test]
        fn p_pc_61_overflow_header_counts_return_errors() -> Result<()> {
            use ba_blend::writer;
            let bytes = writer::Scene {
                materials: vec![writer::Shader::default()],
                meshes: vec![writer::MeshObject {
                    name: "Mesh".into(),
                    geometry: writer::Geometry {
                        positions: vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
                        face_offsets: vec![0, 3],
                        corner_verts: vec![0, 1, 2],
                        material_indices: vec![0],
                        ..Default::default()
                    },
                    ..Default::default()
                }],
                ..Default::default()
            }
            .encode(ba_blend::Compression::Raw)?;
            let base = Blend::parse(&bytes)?;
            let mesh = base.ids("ME").next().context("mesh")?;
            let mesh_old = mesh.old();
            let groups = [
                ["verts_num", "totvert"],
                ["edges_num", "totedge"],
                ["faces_num", "totpoly"],
                ["corners_num", "totloop"],
            ];
            let mut targets = Vec::new();
            for pair in groups {
                for name in pair {
                    if let Some(field) = mesh.field(name) {
                        targets.push((name, field.bytes().len()));
                        break;
                    }
                }
            }
            ensure!(!targets.is_empty(), "mesh header fields missing");
            for seed in 0..TRIALS {
                let (name, len) = targets[seed % targets.len()];
                let value = match len {
                    2 => 0x7fffu64,
                    4 => 0x7fff_ffffu64,
                    8 => 0x7fff_ffff_ffff_ffffu64,
                    _ => continue,
                };
                let field = mesh.field(name).context("mesh count field")?;
                let at = field.bytes().as_ptr() as usize - base.as_bytes().as_ptr() as usize;
                let mut patched = bytes.clone();
                patched[at..at + len].copy_from_slice(&value.to_le_bytes()[..len]);
                let file = Blend::parse(&patched)?;
                assert!(
                    file.mesh(mesh_old).is_err(),
                    "seed {seed} field {name} accepted an oversized header count"
                );
            }
            let engine = Engine::cpu();
            let bad = Topology {
                indices: vec![0, 1, 2],
                face_offsets: vec![0, u32::MAX],
            };
            assert!(
                ba_geonodes_gpu::Mesh::new(&engine, &[Vec3::ZERO], bad, &[]).is_err(),
                "topology offset beyond the index buffer must be rejected"
            );
            Ok(())
        }
    }

    // P-PC-63: Geometry Nodes surface queries, object transforms and vector
    // operations follow the Blender 5.3 rules on generated inputs.
    mod p_pc_63_geometry_nodes {
        use super::super::super::*;
        use ba_blend::material::{Link, Node, NodeTree, Socket, SocketValue};
        use mesh_nodes::{Attr, Data, Domain, Geo, Instances, Storage, SurfaceTree};
        use nodes_mesh::{Field, Scalar};
        use std::collections::HashMap;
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
            (next() % 4096) as f32 / 4096.0
        }

        fn close(a: [f32; 3], b: [f32; 3], tol: f32) -> bool {
            (0..3).all(|i| (a[i] - b[i]).abs() <= tol)
        }

        fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
            [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
        }

        fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
            a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
        }

        fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
            [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ]
        }

        fn norm(v: [f32; 3]) -> [f32; 3] {
            let l = dot(v, v).sqrt();
            if l > 0.0 {
                v.map(|c| c / l)
            } else {
                [0.0, 0.0, 1.0]
            }
        }

        fn add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
            [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
        }

        fn scale(a: [f32; 3], s: f32) -> [f32; 3] {
            [a[0] * s, a[1] * s, a[2] * s]
        }

        fn dsub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
            [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
        }
        fn dadd(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
            [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
        }
        fn ddot(a: [f64; 3], b: [f64; 3]) -> f64 {
            a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
        }
        fn dscale(a: [f64; 3], s: f64) -> [f64; 3] {
            [a[0] * s, a[1] * s, a[2] * s]
        }
        fn dcross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
            [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ]
        }
        fn dsegment_closest(p: [f64; 3], a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
            let ab = dsub(b, a);
            let len2 = ddot(ab, ab);
            if len2 <= 0.0 {
                return a;
            }
            let t = (ddot(dsub(p, a), ab) / len2).clamp(0.0, 1.0);
            dadd(a, dscale(ab, t))
        }
        fn dtri_closest(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> [f64; 3] {
            let ab = dsub(b, a);
            let ac = dsub(c, a);
            let n = dcross(ab, ac);
            let nn = ddot(n, n);
            let mut best = a;
            let mut best_d = ddot(dsub(p, a), dsub(p, a));
            if nn > 1e-30 {
                let pn = dsub(p, a);
                let t = ddot(pn, n) / nn;
                let q = dsub(p, dscale(n, t));
                let qq = dsub(q, a);
                let d00 = ddot(ab, ab);
                let d01 = ddot(ab, ac);
                let d11 = ddot(ac, ac);
                let d20 = ddot(qq, ab);
                let d21 = ddot(qq, ac);
                let den = d00 * d11 - d01 * d01;
                if den.abs() > 1e-30 {
                    let v = (d11 * d20 - d01 * d21) / den;
                    let w = (d00 * d21 - d01 * d20) / den;
                    if v >= 0.0 && w >= 0.0 && v + w <= 1.0 {
                        return dadd(a, dadd(dscale(ab, v), dscale(ac, w)));
                    }
                }
            }
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let q = dsegment_closest(p, u, v);
                let d = ddot(dsub(p, q), dsub(p, q));
                if d < best_d {
                    best_d = d;
                    best = q;
                }
            }
            best
        }

        fn triangle_geo(next: &mut impl FnMut() -> u32) -> (Geo, Vec<[u32; 3]>) {
            // A non-overlapping fan around one center vertex with varying
            // vertex normals, so surface sampling mixes distinct values.
            let center = [
                unit(next) * 2.0 - 1.0,
                unit(next) * 2.0 - 1.0,
                unit(next) * 2.0 - 1.0,
            ];
            let normal = norm([
                unit(next) * 2.0 - 1.0,
                unit(next) * 2.0 - 1.0,
                unit(next) * 2.0 - 1.0,
            ]);
            let tangent = norm(if normal[0].abs() < 0.9 {
                cross(normal, [1.0, 0.0, 0.0])
            } else {
                cross(normal, [0.0, 1.0, 0.0])
            });
            let bitangent = cross(normal, tangent);
            let k = 3 + (next() % 3) as usize;
            let mut positions = vec![center];
            for i in 0..k {
                let theta = (i as f32 / k as f32) * std::f32::consts::TAU + unit(next) * 0.2;
                let radius = 0.4 + unit(next) * 1.2;
                let lift = (unit(next) - 0.5) * 0.4;
                positions.push(add(
                    center,
                    add(
                        scale(tangent, theta.cos() * radius),
                        add(scale(bitangent, theta.sin() * radius), scale(normal, lift)),
                    ),
                ));
            }
            let mut tris = Vec::new();
            for i in 0..k {
                let a = 1 + i;
                let b = 1 + (i + 1) % k;
                let n = cross(
                    sub(positions[a], positions[0]),
                    sub(positions[b], positions[0]),
                );
                if dot(n, normal) < 0.0 {
                    tris.push([0, b as u32, a as u32]);
                } else {
                    tris.push([0, a as u32, b as u32]);
                }
            }
            let face_offsets: Vec<i32> = (0..=tris.len()).map(|i| (i * 3) as i32).collect();
            let corner_verts: Vec<i32> = tris.iter().flatten().map(|&v| v as i32).collect();
            let geo = Geo {
                positions,
                corner_verts,
                face_offsets,
                complete: true,
                ..Geo::default()
            };
            (geo, tris)
        }

        #[test]
        fn p_pc_63_proximity_nearest_point_matches_triangle_model() -> Result<()> {
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let (target, tris) = triangle_geo(&mut next);
                let queries: Vec<[f32; 3]> = (0..4)
                    .map(|_| {
                        [
                            unit(&mut next) * 6.0 - 3.0,
                            unit(&mut next) * 6.0 - 3.0,
                            unit(&mut next) * 6.0 - 3.0,
                        ]
                    })
                    .collect();
                let query_geo = Geo {
                    positions: queries.clone(),
                    ..Geo::default()
                };
                let tree = Rc::new(
                    SurfaceTree::from_triangles(target.positions.clone(), tris.clone())
                        .context("surface tree")?,
                );
                let position = Rc::new(Field::Proximity {
                    tree: Some(tree.clone()),
                    position: Rc::new(Field::Position),
                    distance: false,
                });
                let distance = Rc::new(Field::Proximity {
                    tree: Some(tree),
                    position: Rc::new(Field::Position),
                    distance: true,
                });
                let got_pos =
                    nodes_mesh::evaluate_field(&query_geo, Domain::Point, &position, &mut {
                        usize::MAX
                    })?;
                let got_dist =
                    nodes_mesh::evaluate_field(&query_geo, Domain::Point, &distance, &mut {
                        usize::MAX
                    })?;
                let (Data::Vector(got_pos), Data::Float(got_dist)) = (&*got_pos, &*got_dist) else {
                    panic!("proximity output kinds");
                };
                ensure!(got_pos.len() == queries.len() && got_dist.len() == queries.len());
                for (i, &q) in queries.iter().enumerate() {
                    let q64 = q.map(f64::from);
                    let mut best64 = [0.0f64; 3];
                    let mut best_d = f64::INFINITY;
                    for t in &tris {
                        let p = dtri_closest(
                            q64,
                            target.positions[t[0] as usize].map(f64::from),
                            target.positions[t[1] as usize].map(f64::from),
                            target.positions[t[2] as usize].map(f64::from),
                        );
                        let d = ddot(dsub(q64, p), dsub(q64, p));
                        if d < best_d {
                            best_d = d;
                            best64 = p;
                        }
                    }
                    let best = best64.map(|x| x as f32);
                    ensure!(
                        close(got_pos[i], best, 1e-4),
                        "seed {seed} query {i}: {:?} vs {:?}",
                        got_pos[i],
                        best
                    );
                    ensure!(
                        (f64::from(got_dist[i]) - best_d.sqrt()).abs() <= 1e-4,
                        "seed {seed} query {i} distance {} vs {}",
                        got_dist[i],
                        best_d.sqrt()
                    );
                }
            }
            Ok(())
        }

        fn vertex_normals_model(geo: &Geo) -> Vec<[f32; 3]> {
            let face_normals: Vec<[f32; 3]> = (0..geo.face_count())
                .map(|f| {
                    let range = geo.face(f);
                    let verts = &geo.corner_verts[range];
                    let mut sum = [0.0f32; 3];
                    let mut prev = geo.positions[verts[verts.len() - 1] as usize];
                    for &v in verts {
                        let curr = geo.positions[v as usize];
                        sum[0] += (prev[1] - curr[1]) * (prev[2] + curr[2]);
                        sum[1] += (prev[2] - curr[2]) * (prev[0] + curr[0]);
                        sum[2] += (prev[0] - curr[0]) * (prev[1] + curr[1]);
                        prev = curr;
                    }
                    norm(sum)
                })
                .collect();
            (0..geo.positions.len())
                .map(|v| {
                    let p = geo.positions[v];
                    let mut sum = [0.0f32; 3];
                    let mut used = false;
                    for (f, face_normal) in face_normals.iter().enumerate() {
                        let range = geo.face(f);
                        let verts = &geo.corner_verts[range];
                        let Some(i) = verts.iter().position(|&x| x as usize == v) else {
                            continue;
                        };
                        let n = verts.len();
                        let a = norm(sub(geo.positions[verts[(i + n - 1) % n] as usize], p));
                        let b = norm(sub(geo.positions[verts[(i + 1) % n] as usize], p));
                        let angle = dot(a, b).clamp(-1.0, 1.0).acos();
                        sum = add(sum, scale(*face_normal, angle));
                        used = true;
                    }
                    if used { norm(sum) } else { norm(p) }
                })
                .collect()
        }

        #[test]
        fn p_pc_63_sample_nearest_surface_interpolates_normals() -> Result<()> {
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let (target, tris) = triangle_geo(&mut next);
                let queries: Vec<[f32; 3]> = (0..4)
                    .map(|_| {
                        [
                            unit(&mut next) * 5.0 - 2.5,
                            unit(&mut next) * 5.0 - 2.5,
                            unit(&mut next) * 5.0 - 2.5,
                        ]
                    })
                    .collect();
                let query_geo = Geo {
                    positions: queries.clone(),
                    ..Geo::default()
                };
                let tree = Rc::new(
                    SurfaceTree::from_triangles(target.positions.clone(), tris.clone())
                        .context("surface tree")?,
                );
                let field = Rc::new(Field::SampleNearestSurface {
                    tree,
                    target: Rc::new(target.clone()),
                    value: Rc::new(Field::Normal),
                    domain: Domain::Point,
                    position: Rc::new(Field::Position),
                });
                let got = nodes_mesh::evaluate_field(&query_geo, Domain::Point, &field, &mut {
                    usize::MAX
                })?;
                let Data::Vector(got) = &*got else {
                    panic!("sample output kind");
                };
                ensure!(got.len() == queries.len());
                let normals = vertex_normals_model(&target);
                for (i, &q) in queries.iter().enumerate() {
                    let mut best_tri = 0usize;
                    let mut best_p = [0.0f32; 3];
                    let q64 = q.map(f64::from);
                    let mut best_d64 = f64::INFINITY;
                    for (ti, t) in tris.iter().enumerate() {
                        let p64 = dtri_closest(
                            q64,
                            target.positions[t[0] as usize].map(f64::from),
                            target.positions[t[1] as usize].map(f64::from),
                            target.positions[t[2] as usize].map(f64::from),
                        );
                        let d = ddot(dsub(q64, p64), dsub(q64, p64));
                        if d < best_d64 {
                            best_d64 = d;
                            best_p = p64.map(|x| x as f32);
                            best_tri = ti;
                        }
                    }
                    let t = tris[best_tri];
                    let (a, b, c) = (
                        target.positions[t[0] as usize],
                        target.positions[t[1] as usize],
                        target.positions[t[2] as usize],
                    );
                    // Independent barycentric weights from signed sub-triangle areas.
                    let area = |u: [f32; 3], v: [f32; 3], w: [f32; 3]| {
                        dot(cross(sub(v, u), sub(w, u)), cross(sub(b, a), sub(c, a)))
                    };
                    let total = area(a, b, c);
                    let (w0, w1, w2) = if total.abs() > 1e-20 {
                        (
                            area(best_p, b, c) / total,
                            area(a, best_p, c) / total,
                            area(a, b, best_p) / total,
                        )
                    } else {
                        (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
                    };
                    let expected = add(
                        add(
                            scale(normals[t[0] as usize], w0),
                            scale(normals[t[1] as usize], w1),
                        ),
                        scale(normals[t[2] as usize], w2),
                    );
                    ensure!(
                        close(got[i], expected, 2e-4),
                        "seed {seed} query {i}: {:?} vs {:?}",
                        got[i],
                        expected
                    );
                }
            }
            Ok(())
        }

        fn quat_rotate_model(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
            // Rotation matrix built from the quaternion, independent of the
            // two-step quaternion product in the implementation.
            let [x, y, z, w] = q;
            let m = [
                [
                    1.0 - 2.0 * (y * y + z * z),
                    2.0 * (x * y - z * w),
                    2.0 * (x * z + y * w),
                ],
                [
                    2.0 * (x * y + z * w),
                    1.0 - 2.0 * (x * x + z * z),
                    2.0 * (y * z - x * w),
                ],
                [
                    2.0 * (x * z - y * w),
                    2.0 * (y * z + x * w),
                    1.0 - 2.0 * (x * x + y * y),
                ],
            ];
            [
                m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
                m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
                m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
            ]
        }

        #[test]
        fn p_pc_63_rotate_vector_uses_quaternion_rotation() -> Result<()> {
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let axis = norm([
                    unit(&mut next) * 2.0 - 1.0,
                    unit(&mut next) * 2.0 - 1.0,
                    unit(&mut next) * 2.0 - 1.0,
                ]);
                let angle = unit(&mut next) * std::f32::consts::TAU - std::f32::consts::PI;
                let s = (angle * 0.5).sin();
                let q = [axis[0] * s, axis[1] * s, axis[2] * s, (angle * 0.5).cos()];
                let v = [
                    unit(&mut next) * 2.0 - 1.0,
                    unit(&mut next) * 2.0 - 1.0,
                    unit(&mut next) * 2.0 - 1.0,
                ];
                let geo = Geo {
                    positions: vec![v],
                    ..Geo::default()
                };
                let field = Rc::new(Field::RotateVector(
                    glam::Quat::from_xyzw(q[0], q[1], q[2], q[3]),
                    Rc::new(Field::Position),
                ));
                let got =
                    nodes_mesh::evaluate_field(&geo, Domain::Point, &field, &mut { usize::MAX })?;
                let Data::Vector(got) = &*got else {
                    panic!("rotate output kind");
                };
                let expected = quat_rotate_model(q, v);
                ensure!(
                    close(got[0], expected, 1e-5),
                    "seed {seed}: {:?} vs {:?}",
                    got[0],
                    expected
                );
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
            ) -> (usize, u64) {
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
                (self.nodes.len() - 1, old)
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

        #[test]
        fn p_pc_63_object_info_transform_and_mix_nodes() -> Result<()> {
            let bytes = ba_blend::writer::Scene::default().encode(ba_blend::Compression::Raw)?;
            let file = Blend::parse(&bytes)?;
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let self_l = [
                    unit(&mut next) * 2.0 - 1.0,
                    unit(&mut next) * 2.0 - 1.0,
                    unit(&mut next) * 2.0 - 1.0,
                ];
                let target_l = [
                    unit(&mut next) * 2.0 - 1.0,
                    unit(&mut next) * 2.0 - 1.0,
                    unit(&mut next) * 4.0 - 2.0,
                ];
                let axis = norm([
                    unit(&mut next) * 2.0 - 1.0,
                    unit(&mut next) * 2.0 - 1.0,
                    unit(&mut next) * 2.0 - 1.0,
                ]);
                let angle = unit(&mut next) * 2.0 - 1.0;
                let q = glam::Quat::from_axis_angle(glam::Vec3::from_array(axis), angle);
                let self_w = glam::Mat4::from_rotation_translation(
                    glam::Quat::IDENTITY,
                    glam::Vec3::from_array(self_l),
                );
                let target_w =
                    glam::Mat4::from_rotation_translation(q, glam::Vec3::from_array(target_l));
                let relative = self_w.inverse() * target_w;
                let expected_loc = relative.w_axis.truncate().to_array();
                let expected_rot = quat_rotate_model(q.to_array(), [0.0, 0.0, 0.0]);
                let _ = expected_rot;
                let input_vertex = [
                    unit(&mut next) * 2.0 - 1.0,
                    unit(&mut next) * 2.0 - 1.0,
                    unit(&mut next) * 2.0 - 1.0,
                ];
                let v = glam::Vec3::from_array(input_vertex);
                let expected_rotated = (q * v).to_array();
                // Transform output through ObjectInfo Location -> SetPosition.
                let mut g = Graph::default();
                let (gi, _) = g.node("NodeGroupInput", &[], &[("Geometry", 10)]);
                let (set, _) = g.node(
                    "GeometryNodeSetPosition",
                    &[
                        ("Geometry", 10, SocketValue::None),
                        ("Selection", 4, SocketValue::Bool(true)),
                        ("Position", 1, SocketValue::Vector([0.0, 0.0, 0.0, 0.0])),
                        ("Offset", 1, SocketValue::Vector([0.0, 0.0, 0.0, 0.0])),
                    ],
                    &[("Geometry", 10)],
                );
                let (info, info_old) = g.node(
                    "GeometryNodeObjectInfo",
                    &[
                        ("Object", 8, SocketValue::Object(77)),
                        ("As Instance", 4, SocketValue::Bool(false)),
                    ],
                    &[
                        ("Transform", 16),
                        ("Location", 1),
                        ("Rotation", 14),
                        ("Scale", 1),
                        ("Geometry", 10),
                    ],
                );
                let (out, _) = g.node(
                    "NodeGroupOutput",
                    &[("Geometry", 10, SocketValue::None)],
                    &[],
                );
                g.link((gi, "Geometry"), (set, "Geometry"));
                g.link((info, "Location"), (set, "Position"));
                g.link((set, "Geometry"), (out, "Geometry"));
                let mut synthetic = nodes_mesh::Synthetic::default();
                synthetic.trees.insert(10, g.tree(10));
                synthetic.storage.insert((info_old, "transform_space"), 1);
                let mut worlds = HashMap::new();
                worlds.insert(1, self_w);
                worlds.insert(77, target_w);
                let objects = [];
                let skins = HashMap::new();
                let poses = HashMap::new();
                let ctx = NodesContext {
                    objects: &objects,
                    skins: &skins,
                    worlds: &worlds,
                    poses: &poses,
                    active: std::cell::RefCell::new(Vec::new()),
                };
                let geo = Geo {
                    positions: vec![input_vertex],
                    ..Geo::default()
                };
                let out_geo = nodes_mesh::evaluate_group_in(
                    &file,
                    Some(&synthetic),
                    10,
                    geo,
                    &mut { usize::MAX },
                    Some(&ctx),
                    1,
                )?;
                ensure!(
                    close(out_geo.positions[0], expected_loc, 1e-5),
                    "seed {seed} location {:?} vs {:?}",
                    out_geo.positions[0],
                    expected_loc
                );
                // Rotation output through Rotate Vector -> SetPosition.
                let mut g = Graph::default();
                let (gi, _) = g.node("NodeGroupInput", &[], &[("Geometry", 10)]);
                let (pos, _) = g.node("GeometryNodeInputPosition", &[], &[("Position", 1)]);
                let (rot, rot_old) = g.node(
                    "GeometryNodeObjectInfo",
                    &[
                        ("Object", 8, SocketValue::Object(77)),
                        ("As Instance", 4, SocketValue::Bool(false)),
                    ],
                    &[("Rotation", 14)],
                );
                let (rv, _) = g.node(
                    "FunctionNodeRotateVector",
                    &[
                        ("Vector", 1, SocketValue::Vector([0.0, 0.0, 0.0, 0.0])),
                        ("Rotation", 14, SocketValue::None),
                    ],
                    &[("Vector", 1)],
                );
                let (set, _) = g.node(
                    "GeometryNodeSetPosition",
                    &[
                        ("Geometry", 10, SocketValue::None),
                        ("Selection", 4, SocketValue::Bool(true)),
                        ("Position", 1, SocketValue::Vector([0.0, 0.0, 0.0, 0.0])),
                        ("Offset", 1, SocketValue::Vector([0.0, 0.0, 0.0, 0.0])),
                    ],
                    &[("Geometry", 10)],
                );
                let (out, _) = g.node(
                    "NodeGroupOutput",
                    &[("Geometry", 10, SocketValue::None)],
                    &[],
                );
                g.link((gi, "Geometry"), (set, "Geometry"));
                g.link((pos, "Position"), (rv, "Vector"));
                g.link((rot, "Rotation"), (rv, "Rotation"));
                g.link((rv, "Vector"), (set, "Position"));
                g.link((set, "Geometry"), (out, "Geometry"));
                let mut synthetic = nodes_mesh::Synthetic::default();
                synthetic.trees.insert(10, g.tree(10));
                synthetic.storage.insert((rot_old, "transform_space"), 1);
                let geo = Geo {
                    positions: vec![input_vertex],
                    ..Geo::default()
                };
                let out_geo = nodes_mesh::evaluate_group_in(
                    &file,
                    Some(&synthetic),
                    10,
                    geo,
                    &mut { usize::MAX },
                    Some(&ctx),
                    1,
                )?;
                ensure!(
                    close(out_geo.positions[0], expected_rotated, 1e-5),
                    "seed {seed} rotation {:?} vs {:?}",
                    out_geo.positions[0],
                    expected_rotated
                );
                // Mix node with the vector branch.
                let mut g = Graph::default();
                let (gi, _) = g.node("NodeGroupInput", &[], &[("Geometry", 10)]);
                let (pos, _) = g.node("GeometryNodeInputPosition", &[], &[("Position", 1)]);
                let factor = unit(&mut next);
                let b = [
                    unit(&mut next) * 2.0 - 1.0,
                    unit(&mut next) * 2.0 - 1.0,
                    unit(&mut next) * 2.0 - 1.0,
                ];
                let (mix, mix_old) = g.node(
                    "ShaderNodeMix",
                    &[
                        ("Factor_Float", 0, SocketValue::Float(factor)),
                        (
                            "Factor_Vector",
                            1,
                            SocketValue::Vector([0.5, 0.5, 0.5, 0.0]),
                        ),
                        ("A_Float", 0, SocketValue::Float(0.0)),
                        ("B_Float", 0, SocketValue::Float(0.0)),
                        ("A_Vector", 1, SocketValue::Vector([0.0, 0.0, 0.0, 0.0])),
                        ("B_Vector", 1, SocketValue::Vector([b[0], b[1], b[2], 0.0])),
                        ("A_Color", 2, SocketValue::Color([0.5, 0.5, 0.5, 1.0])),
                        ("B_Color", 2, SocketValue::Color([0.5, 0.5, 0.5, 1.0])),
                    ],
                    &[
                        ("Result_Float", 0),
                        ("Result_Vector", 1),
                        ("Result_Color", 2),
                    ],
                );
                let (set, _) = g.node(
                    "GeometryNodeSetPosition",
                    &[
                        ("Geometry", 10, SocketValue::None),
                        ("Selection", 4, SocketValue::Bool(true)),
                        ("Position", 1, SocketValue::Vector([0.0, 0.0, 0.0, 0.0])),
                        ("Offset", 1, SocketValue::Vector([0.0, 0.0, 0.0, 0.0])),
                    ],
                    &[("Geometry", 10)],
                );
                let (out, _) = g.node(
                    "NodeGroupOutput",
                    &[("Geometry", 10, SocketValue::None)],
                    &[],
                );
                g.link((gi, "Geometry"), (set, "Geometry"));
                g.link((pos, "Position"), (mix, "A_Vector"));
                g.link((mix, "Result_Vector"), (set, "Position"));
                g.link((set, "Geometry"), (out, "Geometry"));
                let mut synthetic = nodes_mesh::Synthetic::default();
                synthetic.trees.insert(10, g.tree(10));
                synthetic.storage.insert((mix_old, "data_type"), 1);
                let geo = Geo {
                    positions: vec![input_vertex],
                    ..Geo::default()
                };
                let out_geo = nodes_mesh::evaluate_group_in(
                    &file,
                    Some(&synthetic),
                    10,
                    geo,
                    &mut { usize::MAX },
                    Some(&ctx),
                    1,
                )?;
                let expected_mix =
                    std::array::from_fn(|i| (1.0 - factor) * input_vertex[i] + factor * b[i]);
                ensure!(
                    close(out_geo.positions[0], expected_mix, 1e-5),
                    "seed {seed} mix {:?} vs {:?}",
                    out_geo.positions[0],
                    expected_mix
                );
                let _ = Scalar::Float(0.0);
            }
            Ok(())
        }

        fn eval_graph(
            file: &Blend<'_>,
            g: Graph,
            storage: &[(u64, &'static str, i64)],
            input: Geo,
        ) -> Result<Geo> {
            let mut synthetic = nodes_mesh::Synthetic::default();
            synthetic.trees.insert(10, g.tree(10));
            for &(old, key, value) in storage {
                synthetic.storage.insert((old, key), value);
            }
            nodes_mesh::evaluate_group(file, Some(&synthetic), 10, input, &mut { usize::MAX })
        }

        fn t_mix(a: &mut u32, b: &mut u32, c: &mut u32) {
            *a = a.wrapping_sub(*c);
            *a ^= (*c).rotate_left(4);
            *c = c.wrapping_add(*b);
            *b = b.wrapping_sub(*a);
            *b ^= (*a).rotate_left(6);
            *a = a.wrapping_add(*c);
            *c = c.wrapping_sub(*b);
            *c ^= (*b).rotate_left(8);
            *b = b.wrapping_add(*a);
            *a = a.wrapping_sub(*c);
            *a ^= (*c).rotate_left(16);
            *c = c.wrapping_add(*b);
            *b = b.wrapping_sub(*a);
            *b ^= (*a).rotate_left(19);
            *a = a.wrapping_add(*c);
            *c = c.wrapping_sub(*b);
            *c ^= (*b).rotate_left(4);
            *b = b.wrapping_add(*a);
        }

        fn t_final(a: &mut u32, b: &mut u32, c: &mut u32) {
            *c ^= *b;
            *c = c.wrapping_sub((*b).rotate_left(14));
            *a ^= *c;
            *a = a.wrapping_sub((*c).rotate_left(11));
            *b ^= *a;
            *b = b.wrapping_sub((*a).rotate_left(25));
            *c ^= *b;
            *c = c.wrapping_sub((*b).rotate_left(16));
            *a ^= *c;
            *a = a.wrapping_sub((*c).rotate_left(4));
            *b ^= *a;
            *b = b.wrapping_sub((*a).rotate_left(14));
            *c ^= *b;
            *c = c.wrapping_sub((*b).rotate_left(24));
        }

        fn t_hash(keys: &[u32]) -> u32 {
            let mut a = 0xdeadbeefu32
                .wrapping_add((keys.len() as u32) << 2)
                .wrapping_add(13);
            let mut b = a;
            let mut c = a;
            if keys.len() == 4 {
                a = a.wrapping_add(keys[0]);
                b = b.wrapping_add(keys[1]);
                c = c.wrapping_add(keys[2]);
                t_mix(&mut a, &mut b, &mut c);
                a = a.wrapping_add(keys[3]);
            } else {
                if keys.len() > 2 {
                    c = c.wrapping_add(keys[2]);
                }
                if keys.len() > 1 {
                    b = b.wrapping_add(keys[1]);
                }
                if !keys.is_empty() {
                    a = a.wrapping_add(keys[0]);
                }
            }
            t_final(&mut a, &mut b, &mut c);
            c
        }

        fn t_unit(k: u32) -> f32 {
            k as f32 / u32::MAX as f32
        }

        fn t_rand_float(x: &mut u64) -> f32 {
            *x = (0x5DEECE66Du64.wrapping_mul(*x).wrapping_add(0xB)) & 0xFFFF_FFFF_FFFF;
            ((*x >> 17) as i32 as u32) as f32 / 0x8000_0000u32 as f32
        }

        fn t_bary(x: &mut u64) -> [f32; 3] {
            let mut r1 = t_rand_float(x);
            let mut r2 = t_rand_float(x);
            if r1 + r2 > 1.0 {
                r1 = 1.0 - r1;
                r2 = 1.0 - r2;
            }
            [r1, r2, 1.0 - r1 - r2]
        }

        fn t_mix3(w: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> [f32; 3] {
            [
                w[0] * a[0] + w[1] * b[0] + w[2] * c[0],
                w[0] * a[1] + w[1] * b[1] + w[2] * c[1],
                w[0] * a[2] + w[1] * b[2] + w[2] * c[2],
            ]
        }

        #[test]
        fn p_pc_63_uv_sphere_matches_rings_and_corner_order() -> Result<()> {
            let bytes = ba_blend::writer::Scene::default().encode(ba_blend::Compression::Raw)?;
            let file = Blend::parse(&bytes)?;
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let segments = 3 + (next() % 7) as usize;
                let rings = 2 + (next() % 5) as usize;
                let radius = 0.1 + unit(&mut next) * 3.0;
                let mut g = Graph::default();
                let (uv, _) = g.node(
                    "GeometryNodeMeshUVSphere",
                    &[
                        ("Segments", 6, SocketValue::Int(segments as i32)),
                        ("Rings", 6, SocketValue::Int(rings as i32)),
                        ("Radius", 0, SocketValue::Float(radius)),
                    ],
                    &[("Mesh", 10), ("UV Map", 1)],
                );
                let (out, _) = g.node(
                    "NodeGroupOutput",
                    &[("Geometry", 10, SocketValue::None)],
                    &[],
                );
                g.link((uv, "Mesh"), (out, "Geometry"));
                let geo = eval_graph(&file, g, &[], Geo::default())?;
                // Independent rings/positions/edges/corners model.
                let vnum = segments * (rings - 1) + 2;
                let mut want_v = vec![[0.0f32; 3]; vnum];
                want_v[0] = [0.0, 0.0, radius];
                let del_theta = (std::f64::consts::PI / rings as f64) as f32;
                let del_phi = (2.0 * std::f64::consts::PI / segments as f64) as f32;
                let mut k = 1usize;
                for ring in 1..rings {
                    let theta = ring as f32 * del_theta;
                    for s in 1..=segments {
                        let phi = s as f32 * del_phi;
                        let (st, ct) = (theta.sin(), theta.cos());
                        want_v[k] = [
                            st * phi.cos() * radius,
                            st * phi.sin() * radius,
                            ct * radius,
                        ];
                        k += 1;
                    }
                }
                want_v[vnum - 1] = [0.0, 0.0, -radius];
                ensure!(geo.positions == want_v, "seed {seed} sphere positions");
                ensure!(geo.face_count() == segments * rings, "seed {seed} faces");
                ensure!(
                    geo.edges.len() == segments * (rings * 2 - 1),
                    "seed {seed} edges"
                );
                let sharp = geo.attr("sharp_face").context("sharp_face")?;
                ensure!(
                    matches!(&sharp.data, Data::Bool(v) if v.len() == segments * rings && v.iter().all(|&b| b)),
                    "seed {seed} sharp"
                );
                let mut want_edges = Vec::new();
                for s in 0..segments {
                    want_edges.push([0, 1 + s as i32]);
                }
                let mut ring_start = 1usize;
                for ring in 0..rings - 1 {
                    let next_start = ring_start + segments;
                    for s in 0..segments {
                        want_edges.push([
                            (ring_start + s) as i32,
                            (ring_start + (s + 1) % segments) as i32,
                        ]);
                    }
                    if ring < rings - 2 {
                        for s in 0..segments {
                            want_edges.push([(ring_start + s) as i32, (next_start + s) as i32]);
                        }
                    }
                    ring_start += segments;
                }
                let last = (vnum - 1) as i32;
                for s in 0..segments {
                    want_edges.push([last, last - segments as i32 + s as i32]);
                }
                ensure!(geo.edges == want_edges, "seed {seed} edge order");
                let mut want_cv = Vec::new();
                let mut want_ce = Vec::new();
                for s in 0..segments {
                    let sn = (s + 1) % segments;
                    want_cv.extend_from_slice(&[0, 1 + s as i32, 1 + sn as i32]);
                    want_ce.extend_from_slice(&[s as i32, (segments + s) as i32, sn as i32]);
                }
                for ring in 1..=rings.saturating_sub(2) {
                    let rv = 1 + (ring - 1) * segments;
                    let re = segments + (ring - 1) * segments * 2;
                    let nv = rv + segments;
                    let ne = re + segments * 2;
                    let ve = re + segments;
                    for s in 0..segments {
                        let sn = (s + 1) % segments;
                        want_cv.extend_from_slice(&[
                            (rv + s) as i32,
                            (nv + s) as i32,
                            (nv + sn) as i32,
                            (rv + sn) as i32,
                        ]);
                        want_ce.extend_from_slice(&[
                            (ve + s) as i32,
                            (ne + s) as i32,
                            (ve + sn) as i32,
                            (re + s) as i32,
                        ]);
                    }
                }
                let bottom_loop = segments * 3 + segments * (rings.saturating_sub(2)) * 4;
                let last_edge_ring = segments * rings.saturating_sub(2) * 2 + segments;
                let bottom_edge = last_edge_ring + segments;
                for s in 0..segments {
                    let sn = (s + 1) % segments;
                    want_cv.extend_from_slice(&[
                        last,
                        last - segments as i32 + sn as i32,
                        last - segments as i32 + s as i32,
                    ]);
                    want_ce.extend_from_slice(&[
                        (bottom_edge + sn) as i32,
                        (last_edge_ring + s) as i32,
                        (bottom_edge + s) as i32,
                    ]);
                }
                let _ = bottom_loop;
                ensure!(geo.corner_verts == want_cv, "seed {seed} corner verts");
                ensure!(geo.corner_edges == want_ce, "seed {seed} corner edges");
                geo.check()?;
            }
            Ok(())
        }

        #[test]
        fn p_pc_63_flip_faces_reverses_selected_faces_and_corner_attributes() -> Result<()> {
            let bytes = ba_blend::writer::Scene::default().encode(ba_blend::Compression::Raw)?;
            let file = Blend::parse(&bytes)?;
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let nx = 1 + (next() % 3) as usize;
                let ny = 1 + (next() % 2) as usize;
                let mut positions = Vec::new();
                for j in 0..=ny {
                    for i in 0..=nx {
                        positions.push([
                            i as f32 + unit(&mut next) * 0.1,
                            j as f32,
                            unit(&mut next) * 0.2,
                        ]);
                    }
                }
                let mut corner_verts = Vec::new();
                let mut face_offsets = vec![0i32];
                let mut faces = Vec::new();
                for j in 0..ny {
                    for i in 0..nx {
                        let a = (j * (nx + 1) + i) as i32;
                        let quad = [a, a + 1, a + (nx + 2) as i32, a + (nx + 1) as i32];
                        corner_verts.extend_from_slice(&quad);
                        faces.push(quad.to_vec());
                        face_offsets.push(corner_verts.len() as i32);
                    }
                }
                let mut edges: Vec<[i32; 2]> = Vec::new();
                let mut corner_edges = Vec::new();
                for face in &faces {
                    for i in 0..face.len() {
                        let (a, b) = (face[i], face[(i + 1) % face.len()]);
                        let key = if a < b { (a, b) } else { (b, a) };
                        let id = match edges
                            .iter()
                            .position(|p| (p[0].min(p[1]), p[0].max(p[1])) == key)
                        {
                            Some(e) => e as i32,
                            None => {
                                edges.push([a, b]);
                                (edges.len() - 1) as i32
                            }
                        };
                        corner_edges.push(id);
                    }
                }
                let corner_data: Vec<f32> = (0..corner_verts.len())
                    .map(|_| unit(&mut next) * 5.0)
                    .collect();
                let mut geo = Geo {
                    positions: positions.clone(),
                    edges: edges.clone(),
                    corner_verts: corner_verts.clone(),
                    corner_edges: corner_edges.clone(),
                    face_offsets: face_offsets.clone(),
                    complete: true,
                    ..Geo::default()
                };
                geo.set_attr(
                    "c",
                    Domain::Corner,
                    Data::Float(corner_data.clone()),
                    Storage::Array,
                );
                let threshold = (next() % (faces.len() as u32 + 1)) as f32 - 0.5;
                let mut g = Graph::default();
                let (gi, _) = g.node("NodeGroupInput", &[], &[("Geometry", 10)]);
                let (idx, _) = g.node("GeometryNodeInputIndex", &[], &[("Index", 6)]);
                let (cmp, cmp_old) = g.node(
                    "FunctionNodeCompare",
                    &[
                        ("A", 0, SocketValue::Float(0.0)),
                        ("B", 0, SocketValue::Float(threshold)),
                    ],
                    &[("Result", 4)],
                );
                let (flip, _) = g.node(
                    "GeometryNodeFlipFaces",
                    &[
                        ("Mesh", 10, SocketValue::None),
                        ("Selection", 4, SocketValue::Bool(true)),
                    ],
                    &[("Mesh", 10)],
                );
                let (out, _) = g.node(
                    "NodeGroupOutput",
                    &[("Geometry", 10, SocketValue::None)],
                    &[],
                );
                g.link((gi, "Geometry"), (flip, "Mesh"));
                g.link((idx, "Index"), (cmp, "A"));
                g.link((cmp, "Result"), (flip, "Selection"));
                g.link((flip, "Mesh"), (out, "Geometry"));
                let out_geo = eval_graph(
                    &file,
                    g,
                    &[(cmp_old, "data_type", 0), (cmp_old, "operation", 2)],
                    geo,
                )?;
                let mut want_verts = corner_verts.clone();
                let mut want_edges = corner_edges.clone();
                let mut want_c = corner_data.clone();
                for f in 0..faces.len() {
                    if (f as i32 as f32) <= threshold {
                        continue;
                    }
                    let s = face_offsets[f] as usize;
                    let e = face_offsets[f + 1] as usize;
                    let n = e - s;
                    for j in 0..n / 2 {
                        want_verts.swap(s + j + 1, e - 1 - j);
                        want_edges.swap(s + j, e - 1 - j);
                    }
                    want_c[s + 1..e].reverse();
                }
                ensure!(out_geo.corner_verts == want_verts, "seed {seed} corners");
                ensure!(out_geo.corner_edges == want_edges, "seed {seed} edges");
                let c = out_geo.attr("c").context("c attr")?;
                ensure!(
                    matches!(&c.data, Data::Float(v) if *v == want_c),
                    "seed {seed} corner attr"
                );
                ensure!(out_geo.positions == positions, "seed {seed} positions");
            }
            Ok(())
        }

        #[test]
        fn p_pc_63_switch_and_index_switch_choose_per_element() -> Result<()> {
            let bytes = ba_blend::writer::Scene::default().encode(ba_blend::Compression::Raw)?;
            let file = Blend::parse(&bytes)?;
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let n = 2 + (next() % 4) as usize;
                let positions: Vec<[f32; 3]> = (0..n)
                    .map(|_| [unit(&mut next), unit(&mut next), unit(&mut next)])
                    .collect();
                let threshold = (next() % (n as u32)) as f32 - 0.5;
                let f_val = unit(&mut next) * 4.0 - 2.0;
                let t_val = unit(&mut next) * 4.0 - 2.0;
                let mut g = Graph::default();
                let (gi, _) = g.node("NodeGroupInput", &[], &[("Geometry", 10)]);
                let (idx, _) = g.node("GeometryNodeInputIndex", &[], &[("Index", 6)]);
                let (cmp, cmp_old) = g.node(
                    "FunctionNodeCompare",
                    &[
                        ("A", 0, SocketValue::Float(0.0)),
                        ("B", 0, SocketValue::Float(threshold)),
                    ],
                    &[("Result", 4)],
                );
                let (sw, sw_old) = g.node(
                    "GeometryNodeSwitch",
                    &[
                        ("Switch", 4, SocketValue::Bool(false)),
                        ("False", 0, SocketValue::Float(f_val)),
                        ("True", 0, SocketValue::Float(t_val)),
                    ],
                    &[("Output", 0)],
                );
                let (store, store_old) = g.node(
                    "GeometryNodeStoreNamedAttribute",
                    &[
                        ("Geometry", 10, SocketValue::None),
                        ("Selection", 4, SocketValue::Bool(true)),
                        ("Name", 7, SocketValue::String("out".into())),
                        ("Value", 0, SocketValue::Float(0.0)),
                    ],
                    &[("Geometry", 10)],
                );
                let (out, _) = g.node(
                    "NodeGroupOutput",
                    &[("Geometry", 10, SocketValue::None)],
                    &[],
                );
                g.link((gi, "Geometry"), (store, "Geometry"));
                g.link((idx, "Index"), (cmp, "A"));
                g.link((cmp, "Result"), (sw, "Switch"));
                g.link((sw, "Output"), (store, "Value"));
                g.link((store, "Geometry"), (out, "Geometry"));
                let geo = eval_graph(
                    &file,
                    g,
                    &[
                        (cmp_old, "data_type", 0),
                        (cmp_old, "operation", 2),
                        (sw_old, "input_type", 0),
                        (store_old, "data_type", 10),
                        (store_old, "domain", 0),
                    ],
                    Geo {
                        positions: positions.clone(),
                        complete: true,
                        ..Geo::default()
                    },
                )?;
                let attr = geo.attr("out").context("out attr")?;
                let Data::Float(v) = &attr.data else {
                    panic!("out kind")
                };
                let want: Vec<f32> = (0..n)
                    .map(|i| if i as f32 > threshold { t_val } else { f_val })
                    .collect();
                ensure!(v == &want, "seed {seed} switch");

                let k = 2 + (next() % 3) as usize;
                let items: Vec<f32> = (0..k).map(|_| unit(&mut next) * 6.0 - 3.0).collect();
                let ids: Vec<String> = (0..k).map(|j| format!("Item_{j}")).collect();
                let mut g = Graph::default();
                let (gi, _) = g.node("NodeGroupInput", &[], &[("Geometry", 10)]);
                let (idx, _) = g.node("GeometryNodeInputIndex", &[], &[("Index", 6)]);
                let mut ins: Vec<(&str, i32, SocketValue)> =
                    vec![("Index", 6, SocketValue::Int(0))];
                for (j, id) in ids.iter().enumerate() {
                    ins.push((id.as_str(), 0, SocketValue::Float(items[j])));
                }
                let (isw, isw_old) = g.node("GeometryNodeIndexSwitch", &ins, &[("Output", 0)]);
                let (store, store_old) = g.node(
                    "GeometryNodeStoreNamedAttribute",
                    &[
                        ("Geometry", 10, SocketValue::None),
                        ("Selection", 4, SocketValue::Bool(true)),
                        ("Name", 7, SocketValue::String("out".into())),
                        ("Value", 0, SocketValue::Float(0.0)),
                    ],
                    &[("Geometry", 10)],
                );
                let (out, _) = g.node(
                    "NodeGroupOutput",
                    &[("Geometry", 10, SocketValue::None)],
                    &[],
                );
                g.link((gi, "Geometry"), (store, "Geometry"));
                g.link((idx, "Index"), (isw, "Index"));
                g.link((isw, "Output"), (store, "Value"));
                g.link((store, "Geometry"), (out, "Geometry"));
                let geo = eval_graph(
                    &file,
                    g,
                    &[
                        (isw_old, "data_type", 0),
                        (store_old, "data_type", 10),
                        (store_old, "domain", 0),
                    ],
                    Geo {
                        positions: positions.clone(),
                        complete: true,
                        ..Geo::default()
                    },
                )?;
                let attr = geo.attr("out").context("index switch out")?;
                let Data::Float(v) = &attr.data else {
                    panic!("out kind")
                };
                let want: Vec<f32> = (0..n)
                    .map(|i| items.get(i).copied().unwrap_or(0.0))
                    .collect();
                ensure!(v == &want, "seed {seed} index switch");
            }
            Ok(())
        }

        #[test]
        fn p_pc_63_random_value_matches_hash_models() -> Result<()> {
            let bytes = ba_blend::writer::Scene::default().encode(ba_blend::Compression::Raw)?;
            let file = Blend::parse(&bytes)?;
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let n = 1 + (next() % 4) as usize;
                let positions: Vec<[f32; 3]> = (0..n).map(|_| [seed as f32, 0.0, 0.0]).collect();
                let kind = next() % 4;
                let seed_val = next() as i32 % 200 - 100;
                let mut min_f = 0.0f32;
                let mut max_f = 0.0f32;
                let mut min_i = 0i32;
                let mut max_i = 0i32;
                let mut min_v = [0.0f32; 3];
                let mut max_v = [0.0f32; 3];
                let mut prob = 0.0f32;
                let mut g = Graph::default();
                let (gi, _) = g.node("NodeGroupInput", &[], &[("Geometry", 10)]);
                let (rv, rv_old) = match kind {
                    0 => {
                        min_f = unit(&mut next) * 4.0 - 2.0;
                        max_f = min_f + 0.1 + unit(&mut next) * 4.0;
                        g.node(
                            "FunctionNodeRandomValue",
                            &[
                                ("Min", 0, SocketValue::Float(min_f)),
                                ("Max", 0, SocketValue::Float(max_f)),
                                ("ID", 6, SocketValue::Int(0)),
                                ("Seed", 6, SocketValue::Int(seed_val)),
                            ],
                            &[("Value", 0)],
                        )
                    }
                    1 => {
                        min_i = (next() % 17) as i32 - 9;
                        max_i = min_i + 1 + (next() % 13) as i32;
                        g.node(
                            "FunctionNodeRandomValue",
                            &[
                                ("Min", 6, SocketValue::Int(min_i)),
                                ("Max", 6, SocketValue::Int(max_i)),
                                ("ID", 6, SocketValue::Int(0)),
                                ("Seed", 6, SocketValue::Int(seed_val)),
                            ],
                            &[("Value", 6)],
                        )
                    }
                    2 => {
                        for k in 0..3 {
                            min_v[k] = unit(&mut next) * 2.0 - 1.0;
                            max_v[k] = min_v[k] + unit(&mut next) * 2.0;
                        }
                        g.node(
                            "FunctionNodeRandomValue",
                            &[
                                (
                                    "Min",
                                    1,
                                    SocketValue::Vector([min_v[0], min_v[1], min_v[2], 0.0]),
                                ),
                                (
                                    "Max",
                                    1,
                                    SocketValue::Vector([max_v[0], max_v[1], max_v[2], 0.0]),
                                ),
                                ("ID", 6, SocketValue::Int(0)),
                                ("Seed", 6, SocketValue::Int(seed_val)),
                            ],
                            &[("Value", 1)],
                        )
                    }
                    _ => {
                        prob = unit(&mut next);
                        g.node(
                            "FunctionNodeRandomValue",
                            &[
                                ("Probability", 0, SocketValue::Float(prob)),
                                ("ID", 6, SocketValue::Int(0)),
                                ("Seed", 6, SocketValue::Int(seed_val)),
                            ],
                            &[("Value", 4)],
                        )
                    }
                };
                let (dtype, val_type, val_default) = match kind {
                    0 => (10, 0, SocketValue::Float(0.0)),
                    1 => (11, 6, SocketValue::Int(0)),
                    2 => (48, 1, SocketValue::Vector([0.0; 4])),
                    _ => (50, 4, SocketValue::Bool(false)),
                };
                let (store, store_old) = g.node(
                    "GeometryNodeStoreNamedAttribute",
                    &[
                        ("Geometry", 10, SocketValue::None),
                        ("Selection", 4, SocketValue::Bool(true)),
                        ("Name", 7, SocketValue::String("out".into())),
                        ("Value", val_type, val_default),
                    ],
                    &[("Geometry", 10)],
                );
                let (out, _) = g.node(
                    "NodeGroupOutput",
                    &[("Geometry", 10, SocketValue::None)],
                    &[],
                );
                g.link((gi, "Geometry"), (store, "Geometry"));
                g.link((rv, "Value"), (store, "Value"));
                g.link((store, "Geometry"), (out, "Geometry"));
                let geo = eval_graph(
                    &file,
                    g,
                    &[
                        (rv_old, "data_type", dtype),
                        (store_old, "data_type", dtype),
                        (store_old, "domain", 0),
                    ],
                    Geo {
                        positions: positions.clone(),
                        complete: true,
                        ..Geo::default()
                    },
                )?;
                let attr = geo.attr("out").context("random out")?;
                let su = seed_val as u32;
                match kind {
                    0 => {
                        let Data::Float(v) = &attr.data else {
                            panic!("float kind")
                        };
                        for (i, &value) in v.iter().enumerate() {
                            let id = i as u32;
                            let h = t_unit(t_hash(&[su, id]));
                            let want = h * (max_f - min_f) + min_f;
                            ensure!(
                                (value - want).abs() <= 0.0,
                                "seed {seed} float {i}: {} vs {}",
                                value,
                                want
                            );
                        }
                    }
                    1 => {
                        let Data::Int(v) = &attr.data else {
                            panic!("int kind")
                        };
                        for (i, &value) in v.iter().enumerate() {
                            let id = i as u32;
                            let h = t_hash(&[id, su]);
                            let range = (max_i as u32).wrapping_sub(min_i as u32).wrapping_add(1);
                            let m = if range == 0 { h } else { h % range };
                            let want = (min_i as u32).wrapping_add(m) as i32;
                            ensure!(value == want, "seed {seed} int {i}: {} vs {}", value, want);
                        }
                    }
                    2 => {
                        let Data::Vector(v) = &attr.data else {
                            panic!("vector kind")
                        };
                        for (i, value) in v.iter().enumerate() {
                            let id = i as u32;
                            let want = [0, 1, 2].map(|axis| {
                                let h = t_unit(t_hash(&[su, id, axis as u32]));
                                h * (max_v[axis] - min_v[axis]) + min_v[axis]
                            });
                            for (k, &got) in value.iter().enumerate() {
                                ensure!((got - want[k]).abs() <= 0.0, "seed {seed} vector {i}.{k}");
                            }
                        }
                    }
                    _ => {
                        let Data::Bool(v) = &attr.data else {
                            panic!("bool kind")
                        };
                        for (i, &value) in v.iter().enumerate() {
                            let id = i as u32;
                            let want = t_unit(t_hash(&[id, su])) <= prob;
                            ensure!(value == want, "seed {seed} bool {i}");
                        }
                    }
                }
            }
            Ok(())
        }
        fn tri_mesh(next: &mut impl FnMut() -> u32, nt: usize) -> Geo {
            let mut positions = Vec::new();
            for t in 0..nt {
                let base = [
                    t as f32 * 2.0 + unit(next) * 0.3,
                    unit(next) * 0.3,
                    unit(next) * 0.2,
                ];
                positions.push(base);
                positions.push([
                    base[0] + 1.0 + unit(next) * 0.4,
                    base[1] + unit(next) * 0.2,
                    base[2] + unit(next) * 0.2,
                ]);
                positions.push([
                    base[0] + unit(next) * 0.2,
                    base[1] + 1.0 + unit(next) * 0.4,
                    base[2] + unit(next) * 0.2,
                ]);
            }
            let corner_verts: Vec<i32> = (0..positions.len() as i32).collect();
            let mut face_offsets = vec![0i32];
            for t in 0..nt {
                face_offsets.push((3 * (t + 1)) as i32);
            }
            let mut edges = Vec::new();
            let mut corner_edges = Vec::new();
            for t in 0..nt {
                let b = (3 * t) as i32;
                for k in 0..3 {
                    let a = b + k;
                    let c = b + ((k + 1) % 3);
                    let key = if a < c { (a, c) } else { (c, a) };
                    let id = match edges
                        .iter()
                        .position(|p: &[i32; 2]| (p[0].min(p[1]), p[0].max(p[1])) == key)
                    {
                        Some(e) => e as i32,
                        None => {
                            edges.push([a, c]);
                            (edges.len() - 1) as i32
                        }
                    };
                    corner_edges.push(id);
                }
            }
            Geo {
                positions,
                edges,
                corner_verts,
                corner_edges,
                face_offsets,
                complete: true,
                ..Geo::default()
            }
        }

        #[allow(clippy::type_complexity)]
        fn tri_areas_positions(
            geo: &Geo,
            seed: i32,
            densities: &[f32],
            constant: Option<f32>,
        ) -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<usize>, Vec<[f32; 3]>) {
            let nt = geo.face_count();
            let mut counts = Vec::new();
            for t in 0..nt {
                let cv = &geo.corner_verts[3 * t..3 * t + 3];
                let (v0, v1, v2) = (
                    geo.positions[cv[0] as usize],
                    geo.positions[cv[1] as usize],
                    geo.positions[cv[2] as usize],
                );
                let n1 = [v0[0] - v1[0], v0[1] - v1[1], v0[2] - v1[2]];
                let n2 = [v1[0] - v2[0], v1[1] - v2[1], v1[2] - v2[2]];
                let cr = [
                    n1[1] * n2[2] - n1[2] * n2[1],
                    n1[2] * n2[0] - n1[0] * n2[2],
                    n1[0] * n2[1] - n1[1] * n2[0],
                ];
                let area = (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt() * 0.5;
                let d = match constant {
                    Some(d) => d,
                    None => (densities[3 * t] + densities[3 * t + 1] + densities[3 * t + 2]) / 3.0,
                };
                let ts = t_hash(&[t as u32, seed as u32]);
                let mut state = ((ts as u64) << 16) | 0x330E;
                let x = area * d;
                let fract = x - x.floor();
                let up = fract > t_rand_float(&mut state);
                counts.push(x as i32 + i32::from(up));
            }
            let mut pos = Vec::new();
            let mut bary = Vec::new();
            let mut tri = Vec::new();
            let mut bary_pos = Vec::new();
            for t in 0..nt {
                let count = counts[t].max(0);
                if count == 0 {
                    continue;
                }
                let ts = t_hash(&[t as u32, seed as u32]);
                let mut state = ((ts as u64) << 16) | 0x330E;
                t_rand_float(&mut state);
                let cv = &geo.corner_verts[3 * t..3 * t + 3];
                let (v0, v1, v2) = (
                    geo.positions[cv[0] as usize],
                    geo.positions[cv[1] as usize],
                    geo.positions[cv[2] as usize],
                );
                for _ in 0..count {
                    let b = t_bary(&mut state);
                    pos.push(t_mix3(b, v0, v1, v2));
                    bary.push(b);
                    tri.push(t);
                    bary_pos.push(b);
                }
            }
            (pos, bary, tri, bary_pos)
        }

        #[test]
        fn p_pc_63_distribute_points_random_matches_sampler_model() -> Result<()> {
            let bytes = ba_blend::writer::Scene::default().encode(ba_blend::Compression::Raw)?;
            let file = Blend::parse(&bytes)?;
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let nt = 1 + (next() % 3) as usize;
                let mut geo = tri_mesh(&mut next, nt);
                let w: Vec<f32> = (0..geo.positions.len())
                    .map(|_| unit(&mut next) * 3.0 - 1.0)
                    .collect();
                geo.set_attr("w", Domain::Point, Data::Float(w.clone()), Storage::Array);
                let density = unit(&mut next) * 12.0 - 1.0;
                let raw_seed = (next() % 50) as i32 - 25;
                let mut g = Graph::default();
                let (gi, _) = g.node("NodeGroupInput", &[], &[("Geometry", 10)]);
                let (d, _) = g.node(
                    "GeometryNodeDistributePointsOnFaces",
                    &[
                        ("Mesh", 10, SocketValue::None),
                        ("Selection", 4, SocketValue::Bool(true)),
                        ("Density", 0, SocketValue::Float(density)),
                        ("Seed", 6, SocketValue::Int(raw_seed)),
                    ],
                    &[("Points", 10), ("Normal", 1), ("Rotation", 14)],
                );
                g.nodes[d].custom1 = 0;
                let (out, _) = g.node(
                    "NodeGroupOutput",
                    &[("Geometry", 10, SocketValue::None)],
                    &[],
                );
                g.link((gi, "Geometry"), (d, "Mesh"));
                g.link((d, "Points"), (out, "Geometry"));
                let cloud = eval_graph(&file, g, &[], geo.clone())?;
                let seed_i = raw_seed.wrapping_mul(5_383_843);
                let (want_pos, want_bary, want_tri, _) =
                    tri_areas_positions(&geo, seed_i, &[], Some(density.max(0.0)));
                ensure!(
                    cloud.positions.len() == want_pos.len(),
                    "seed {seed} count {} vs {}",
                    cloud.positions.len(),
                    want_pos.len()
                );
                if want_pos.is_empty() {
                    continue;
                }
                for i in 0..want_pos.len() {
                    ensure!(
                        close(cloud.positions[i], want_pos[i], 1e-5),
                        "seed {seed} pos {i}"
                    );
                }
                let radius = cloud.attr("radius").context("radius")?;
                ensure!(
                    matches!(&radius.data, Data::Float(v) if v.len() == want_pos.len() && v.iter().all(|&x| x == 0.05)),
                    "seed {seed} radius"
                );
                let wa = cloud.attr("w").context("w")?;
                let Data::Float(wv) = &wa.data else {
                    panic!("w kind")
                };
                let ids = cloud.attr("id").context("id")?;
                let Data::Int(iv) = &ids.data else {
                    panic!("id kind")
                };
                for i in 0..want_pos.len() {
                    let cv = geo.face(want_tri[i]);
                    let (a, b, c) = (
                        geo.corner_verts[cv.start] as usize,
                        geo.corner_verts[cv.start + 1] as usize,
                        geo.corner_verts[cv.start + 2] as usize,
                    );
                    let want_w =
                        want_bary[i][0] * w[a] + want_bary[i][1] * w[b] + want_bary[i][2] * w[c];
                    ensure!((wv[i] - want_w).abs() <= 1e-5, "seed {seed} w {i}");
                    let h = t_hash(&[
                        want_bary[i][0].to_bits(),
                        want_bary[i][1].to_bits(),
                        want_bary[i][2].to_bits(),
                    ]);
                    let want_id = t_hash(&[h, want_tri[i] as u32]) as i32;
                    ensure!(iv[i] == want_id, "seed {seed} id {i}");
                }
            }
            Ok(())
        }

        #[test]
        fn p_pc_63_distribute_points_poisson_eliminates_in_order() -> Result<()> {
            let bytes = ba_blend::writer::Scene::default().encode(ba_blend::Compression::Raw)?;
            let file = Blend::parse(&bytes)?;
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let nt = 1 + (next() % 3) as usize;
                let mut geo = tri_mesh(&mut next, nt);
                let w: Vec<f32> = (0..geo.positions.len())
                    .map(|_| unit(&mut next) * 2.0 - 1.0)
                    .collect();
                geo.set_attr("w", Domain::Point, Data::Float(w.clone()), Storage::Array);
                let min_d = unit(&mut next) * 0.35;
                let dmax = 15.0 + unit(&mut next) * 45.0;
                let factor = unit(&mut next) * 1.4 - 0.2;
                let raw_seed = (next() % 50) as i32 - 25;
                let mut g = Graph::default();
                let (gi, _) = g.node("NodeGroupInput", &[], &[("Geometry", 10)]);
                let (d, _) = g.node(
                    "GeometryNodeDistributePointsOnFaces",
                    &[
                        ("Mesh", 10, SocketValue::None),
                        ("Selection", 4, SocketValue::Bool(true)),
                        ("Distance Min", 0, SocketValue::Float(min_d)),
                        ("Density Max", 0, SocketValue::Float(dmax)),
                        ("Density Factor", 0, SocketValue::Float(factor)),
                        ("Seed", 6, SocketValue::Int(raw_seed)),
                    ],
                    &[("Points", 10), ("Normal", 1), ("Rotation", 14)],
                );
                g.nodes[d].custom1 = 1;
                let (out, _) = g.node(
                    "NodeGroupOutput",
                    &[("Geometry", 10, SocketValue::None)],
                    &[],
                );
                g.link((gi, "Geometry"), (d, "Mesh"));
                g.link((d, "Points"), (out, "Geometry"));
                let cloud = eval_graph(&file, g, &[], geo.clone())?;
                let seed_i = raw_seed.wrapping_mul(5_383_843);
                let (mut pos, mut bary, mut tri, _) =
                    tri_areas_positions(&geo, seed_i, &[], Some(dmax));
                if dmax <= 0.0 {
                    pos.clear();
                }
                let mut elim = vec![false; pos.len()];
                if min_d > 0.0 {
                    let r2 = min_d * min_d;
                    for i in 0..pos.len() {
                        if elim[i] {
                            continue;
                        }
                        for j in 0..pos.len() {
                            if j == i {
                                continue;
                            }
                            let dx = pos[i][0] - pos[j][0];
                            let dy = pos[i][1] - pos[j][1];
                            let dz = pos[i][2] - pos[j][2];
                            if dx * dx + dy * dy + dz * dz <= r2 {
                                elim[j] = true;
                            }
                        }
                    }
                }
                let f = factor.max(0.0);
                for i in 0..pos.len() {
                    if elim[i] {
                        continue;
                    }
                    let b = bary[i];
                    let prob = f * b[0] + f * b[1] + f * b[2];
                    let h = t_unit(t_hash(&[b[0].to_bits(), b[1].to_bits(), b[2].to_bits()]));
                    if h > prob {
                        elim[i] = true;
                    }
                }
                for i in (0..pos.len()).rev() {
                    if elim[i] {
                        let last = pos.len() - 1;
                        pos.swap(i, last);
                        pos.pop();
                        let last = bary.len() - 1;
                        bary.swap(i, last);
                        bary.pop();
                        let last = tri.len() - 1;
                        tri.swap(i, last);
                        tri.pop();
                    }
                }
                ensure!(
                    cloud.positions.len() == pos.len(),
                    "seed {seed} count {} vs {}",
                    cloud.positions.len(),
                    pos.len()
                );
                if pos.is_empty() {
                    continue;
                }
                for i in 0..pos.len() {
                    ensure!(
                        close(cloud.positions[i], pos[i], 1e-5),
                        "seed {seed} pos {i}"
                    );
                }
                let wa = cloud.attr("w").context("w")?;
                let Data::Float(wv) = &wa.data else {
                    panic!("w kind")
                };
                let ids = cloud.attr("id").context("id")?;
                let Data::Int(iv) = &ids.data else {
                    panic!("id kind")
                };
                for i in 0..pos.len() {
                    let cv = geo.face(tri[i]);
                    let (a, b, c) = (
                        geo.corner_verts[cv.start] as usize,
                        geo.corner_verts[cv.start + 1] as usize,
                        geo.corner_verts[cv.start + 2] as usize,
                    );
                    let want_w = bary[i][0] * w[a] + bary[i][1] * w[b] + bary[i][2] * w[c];
                    ensure!((wv[i] - want_w).abs() <= 1e-5, "seed {seed} w {i}");
                    let h = t_hash(&[
                        bary[i][0].to_bits(),
                        bary[i][1].to_bits(),
                        bary[i][2].to_bits(),
                    ]);
                    ensure!(
                        iv[i] == t_hash(&[h, tri[i] as u32]) as i32,
                        "seed {seed} id {i}"
                    );
                }
            }
            Ok(())
        }

        #[test]
        fn p_pc_63_instance_on_points_copies_selected_attributes_and_transforms() -> Result<()> {
            let bytes = ba_blend::writer::Scene::default().encode(ba_blend::Compression::Raw)?;
            let file = Blend::parse(&bytes)?;
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let n = 2 + (next() % 4) as usize;
                let positions: Vec<[f32; 3]> = (0..n)
                    .map(|_| {
                        [
                            unit(&mut next) * 4.0 - 2.0,
                            unit(&mut next) * 4.0 - 2.0,
                            unit(&mut next) * 4.0 - 2.0,
                        ]
                    })
                    .collect();
                let w: Vec<f32> = (0..n).map(|_| unit(&mut next) * 6.0 - 3.0).collect();
                let ids: Vec<i32> = (0..n).map(|_| next() as i32 % 100 - 50).collect();
                let mut points = Geo {
                    positions: positions.clone(),
                    cloud: true,
                    complete: true,
                    ..Geo::default()
                };
                points.attrs.push(Attr {
                    name: "radius".into(),
                    domain: Domain::Point,
                    data: Data::Float(vec![0.1; n]),
                    storage: Storage::Single,
                });
                points.attrs.push(Attr {
                    name: "w".into(),
                    domain: Domain::Point,
                    data: Data::Float(w.clone()),
                    storage: Storage::Array,
                });
                points.attrs.push(Attr {
                    name: "id".into(),
                    domain: Domain::Point,
                    data: Data::Int(ids.clone()),
                    storage: Storage::Array,
                });
                let scale = [
                    0.2 + unit(&mut next) * 2.0,
                    0.2 + unit(&mut next) * 2.0,
                    0.2 + unit(&mut next) * 2.0,
                ];
                let threshold = (next() % n as u32) as f32 - 0.5;
                let seg = 3 + (next() % 3) as usize;
                let rings = 2 + (next() % 3) as usize;
                let radius = 0.2 + unit(&mut next);
                let mut g = Graph::default();
                let (gi, _) = g.node("NodeGroupInput", &[], &[("Geometry", 10)]);
                let (idx, _) = g.node("GeometryNodeInputIndex", &[], &[("Index", 6)]);
                let (cmp, cmp_old) = g.node(
                    "FunctionNodeCompare",
                    &[
                        ("A", 0, SocketValue::Float(0.0)),
                        ("B", 0, SocketValue::Float(threshold)),
                    ],
                    &[("Result", 4)],
                );
                let (uv, _) = g.node(
                    "GeometryNodeMeshUVSphere",
                    &[
                        ("Segments", 6, SocketValue::Int(seg as i32)),
                        ("Rings", 6, SocketValue::Int(rings as i32)),
                        ("Radius", 0, SocketValue::Float(radius)),
                    ],
                    &[("Mesh", 10), ("UV Map", 1)],
                );
                let (inst, _) = g.node(
                    "GeometryNodeInstanceOnPoints",
                    &[
                        ("Points", 10, SocketValue::None),
                        ("Selection", 4, SocketValue::Bool(true)),
                        ("Instance", 10, SocketValue::None),
                        ("Pick Instance", 4, SocketValue::Bool(false)),
                        ("Instance Index", 6, SocketValue::Int(0)),
                        ("Rotation", 14, SocketValue::None),
                        (
                            "Scale",
                            1,
                            SocketValue::Vector([scale[0], scale[1], scale[2], 0.0]),
                        ),
                    ],
                    &[("Instances", 10)],
                );
                let (out, _) = g.node(
                    "NodeGroupOutput",
                    &[("Geometry", 10, SocketValue::None)],
                    &[],
                );
                g.link((gi, "Geometry"), (inst, "Points"));
                g.link((uv, "Mesh"), (inst, "Instance"));
                g.link((idx, "Index"), (cmp, "A"));
                g.link((cmp, "Result"), (inst, "Selection"));
                g.link((inst, "Instances"), (out, "Geometry"));
                let geo = eval_graph(
                    &file,
                    g,
                    &[(cmp_old, "data_type", 0), (cmp_old, "operation", 2)],
                    points,
                )?;
                let instances = geo.instances.context("instances")?;
                let selected: Vec<usize> = (0..n).filter(|&i| i as f32 > threshold).collect();
                ensure!(
                    instances.handles.len() == selected.len(),
                    "seed {seed} count"
                );
                ensure!(
                    instances.handles.iter().all(|&h| h == 0),
                    "seed {seed} handles"
                );
                ensure!(instances.references.len() == 1, "seed {seed} refs");
                let reference = instances.references[0].clone().context("ref")?;
                ensure!(
                    reference.positions.len() == seg * (rings - 1) + 2,
                    "seed {seed} sphere ref"
                );
                for (k, &i) in selected.iter().enumerate() {
                    let m = instances.transforms[k];
                    let want_loc = positions[i];
                    ensure!(
                        close(m.w_axis.truncate().to_array(), want_loc, 1e-6),
                        "seed {seed} loc {k}"
                    );
                    ensure!(close(
                        m.x_axis.truncate().to_array(),
                        [scale[0], 0.0, 0.0],
                        1e-6
                    ));
                    ensure!(close(
                        m.y_axis.truncate().to_array(),
                        [0.0, scale[1], 0.0],
                        1e-6
                    ));
                    ensure!(close(
                        m.z_axis.truncate().to_array(),
                        [0.0, 0.0, scale[2]],
                        1e-6
                    ));
                }
                ensure!(
                    instances
                        .attrs
                        .iter()
                        .all(|a| a.name != "radius" && a.name != "position"),
                    "seed {seed} builtin copied"
                );
                let wa = instances
                    .attrs
                    .iter()
                    .find(|a| a.name == "w")
                    .context("w attr")?;
                let Data::Float(wv) = &wa.data else {
                    panic!("w kind")
                };
                let want_w: Vec<f32> = selected.iter().map(|&i| w[i]).collect();
                ensure!(wv == &want_w, "seed {seed} w attrs");
                let ida = instances
                    .attrs
                    .iter()
                    .find(|a| a.name == "id")
                    .context("id attr")?;
                let Data::Int(idv) = &ida.data else {
                    panic!("id kind")
                };
                let want_id: Vec<i32> = selected.iter().map(|&i| ids[i]).collect();
                ensure!(idv == &want_id, "seed {seed} id attrs");
            }
            Ok(())
        }

        #[test]
        fn p_pc_63_realize_instances_orders_meshes_and_attributes() -> Result<()> {
            let bytes = ba_blend::writer::Scene::default().encode(ba_blend::Compression::Raw)?;
            let file = Blend::parse(&bytes)?;
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let n = 1 + (next() % 3) as usize;
                let src_positions: Vec<[f32; 3]> = (0..4)
                    .map(|_| {
                        [
                            unit(&mut next) * 2.0 - 1.0,
                            unit(&mut next) * 2.0 - 1.0,
                            unit(&mut next) * 2.0 - 1.0,
                        ]
                    })
                    .collect();
                let src = Geo {
                    positions: src_positions.clone(),
                    edges: vec![[0, 1], [1, 2], [2, 3], [3, 0]],
                    corner_verts: vec![0, 1, 2, 3],
                    corner_edges: vec![0, 1, 2, 3],
                    face_offsets: vec![0, 4],
                    complete: true,
                    ..Geo::default()
                };
                let mut handles = Vec::new();
                let mut transforms = Vec::new();
                let mut w = Vec::new();
                let mut inst_ids = Vec::new();
                let mut locs = Vec::new();
                let mut scales = Vec::new();
                for _ in 0..n {
                    handles.push(0);
                    let axis = norm([
                        unit(&mut next) * 2.0 - 1.0,
                        unit(&mut next) * 2.0 - 1.0,
                        unit(&mut next) * 2.0 - 1.0,
                    ]);
                    let angle = (unit(&mut next) * 2.0 - 1.0) * std::f32::consts::PI;
                    let q = glam::Quat::from_axis_angle(glam::Vec3::from_array(axis), angle);
                    let loc = [
                        unit(&mut next) * 4.0 - 2.0,
                        unit(&mut next) * 4.0 - 2.0,
                        unit(&mut next) * 4.0 - 2.0,
                    ];
                    let sc = [
                        0.3 + unit(&mut next),
                        0.3 + unit(&mut next),
                        0.3 + unit(&mut next),
                    ];
                    transforms.push(glam::Mat4::from_scale_rotation_translation(
                        glam::Vec3::from_array(sc),
                        q,
                        glam::Vec3::from_array(loc),
                    ));
                    w.push(unit(&mut next) * 6.0 - 3.0);
                    inst_ids.push(next() as i32 % 10000);
                    locs.push(loc);
                    scales.push(sc);
                }
                let instances = Instances {
                    references: vec![Some(Rc::new(src.clone()))],
                    handles,
                    transforms: transforms.clone(),
                    attrs: vec![
                        Attr {
                            name: "w".into(),
                            domain: Domain::Point,
                            data: Data::Float(w.clone()),
                            storage: Storage::Array,
                        },
                        Attr {
                            name: "id".into(),
                            domain: Domain::Point,
                            data: Data::Int(inst_ids.clone()),
                            storage: Storage::Array,
                        },
                    ],
                };
                let input = Geo {
                    instances: Some(instances),
                    complete: true,
                    ..Geo::default()
                };
                let mut g = Graph::default();
                let (gi, _) = g.node("NodeGroupInput", &[], &[("Geometry", 10)]);
                let (realize, _) = g.node(
                    "GeometryNodeRealizeInstances",
                    &[
                        ("Geometry", 10, SocketValue::None),
                        ("Selection", 4, SocketValue::Bool(true)),
                        ("Realize All", 4, SocketValue::Bool(true)),
                        ("Depth", 6, SocketValue::Int(0)),
                        ("Preserve Normals", 4, SocketValue::Bool(false)),
                    ],
                    &[("Geometry", 10)],
                );
                let (out, _) = g.node(
                    "NodeGroupOutput",
                    &[("Geometry", 10, SocketValue::None)],
                    &[],
                );
                g.link((gi, "Geometry"), (realize, "Geometry"));
                g.link((realize, "Geometry"), (out, "Geometry"));
                let geo = eval_graph(&file, g, &[], input)?;
                ensure!(geo.positions.len() == n * 4, "seed {seed} verts");
                ensure!(geo.edges.len() == n * 4, "seed {seed} edges");
                ensure!(geo.corner_verts.len() == n * 4, "seed {seed} corners");
                ensure!(geo.face_count() == n, "seed {seed} faces");
                let mut want_pos = Vec::new();
                let mut want_w = Vec::new();
                let mut want_id = Vec::new();
                for i in 0..n {
                    let task_id = t_hash(&[0, inst_ids[i] as u32]);
                    for (vi, &p) in src_positions.iter().enumerate() {
                        let v = transforms[i].transform_point3(glam::Vec3::from_array(p));
                        want_pos.push(v.to_array());
                        want_w.push(w[i]);
                        want_id.push(t_hash(&[task_id, vi as u32]) as i32);
                    }
                }
                for i in 0..want_pos.len() {
                    ensure!(
                        close(geo.positions[i], want_pos[i], 1e-5),
                        "seed {seed} pos {i}"
                    );
                }
                let mut want_edges = Vec::new();
                for i in 0..n {
                    let off = i as i32 * 4;
                    for &[a, b] in &src.edges {
                        want_edges.push([a + off, b + off]);
                    }
                }
                ensure!(geo.edges == want_edges, "seed {seed} edges");
                let mut want_corners = Vec::new();
                for i in 0..n {
                    let off = i as i32 * 4;
                    for &c in &src.corner_verts {
                        want_corners.push(c + off);
                    }
                }
                ensure!(geo.corner_verts == want_corners, "seed {seed} corners");
                let wa = geo.attr("w").context("w attr")?;
                let Data::Float(wv) = &wa.data else {
                    panic!("w kind")
                };
                for i in 0..n * 4 {
                    ensure!(wv[i] == want_w[i], "seed {seed} w {i}");
                }
                let ida = geo.attr("id").context("id attr")?;
                let Data::Int(idv) = &ida.data else {
                    panic!("id kind")
                };
                for i in 0..n * 4 {
                    ensure!(idv[i] == want_id[i], "seed {seed} id {i}");
                }
                geo.check()?;
            }
            Ok(())
        }
        fn grid_mesh(next: &mut impl FnMut() -> u32) -> Geo {
            let (nx, ny) = (2usize, 2usize);
            let mut positions = Vec::new();
            for j in 0..=ny {
                for i in 0..=nx {
                    positions.push([
                        i as f32 * 0.7 + unit(next) * 0.1,
                        j as f32 * 0.8 + unit(next) * 0.1,
                        unit(next) * 0.3,
                    ]);
                }
            }
            let mut faces = Vec::new();
            for j in 0..ny {
                for i in 0..nx {
                    let a = (j * (nx + 1) + i) as i32;
                    faces.push([a, a + 1, a + (nx + 2) as i32, a + (nx + 1) as i32]);
                }
            }
            let mut corner_verts = Vec::new();
            let mut face_offsets = vec![0i32];
            let mut edges: Vec<[i32; 2]> = Vec::new();
            let mut corner_edges = Vec::new();
            for face in &faces {
                for k in 0..4 {
                    let (a, b) = (face[k], face[(k + 1) % 4]);
                    let key = if a < b { (a, b) } else { (b, a) };
                    let id = match edges
                        .iter()
                        .position(|p| (p[0].min(p[1]), p[0].max(p[1])) == key)
                    {
                        Some(e) => e as i32,
                        None => {
                            edges.push([a, b]);
                            (edges.len() - 1) as i32
                        }
                    };
                    corner_edges.push(id);
                    corner_verts.push(a);
                }
                face_offsets.push(corner_verts.len() as i32);
            }
            Geo {
                positions,
                edges,
                corner_verts,
                corner_edges,
                face_offsets,
                complete: true,
                ..Geo::default()
            }
        }

        #[test]
        fn p_pc_63_blur_attribute_matches_neighbor_mixing_model() -> Result<()> {
            let bytes = ba_blend::writer::Scene::default().encode(ba_blend::Compression::Raw)?;
            let file = Blend::parse(&bytes)?;
            for seed in 0..TRIALS * 2 {
                let mut next = rng(seed);
                let geo = grid_mesh(&mut next);
                let vector = seed.is_multiple_of(2);
                let iterations = 1 + (next() % 4) as i32;
                let weight = 0.2 + unit(&mut next) * 0.8;
                let mut g = Graph::default();
                let (gi, _) = g.node("NodeGroupInput", &[], &[("Geometry", 10)]);
                let (blur, blur_old) = if vector {
                    let (pos, _) = g.node("GeometryNodeInputPosition", &[], &[("Position", 1)]);
                    let (b, old) = g.node(
                        "GeometryNodeBlurAttribute",
                        &[
                            ("Value", 1, SocketValue::Vector([0.0; 4])),
                            ("Iterations", 6, SocketValue::Int(iterations)),
                            ("Weight", 0, SocketValue::Float(weight)),
                        ],
                        &[("Value", 1)],
                    );
                    g.nodes[b].custom1 = 48;
                    g.link((pos, "Position"), (b, "Value"));
                    (b, old)
                } else {
                    let (pos, _) = g.node("GeometryNodeInputPosition", &[], &[("Position", 1)]);
                    let (sep, _) = g.node(
                        "ShaderNodeSeparateXYZ",
                        &[("Vector", 1, SocketValue::Vector([0.0; 4]))],
                        &[("X", 0), ("Y", 0), ("Z", 0)],
                    );
                    let (b, old) = g.node(
                        "GeometryNodeBlurAttribute",
                        &[
                            ("Value", 0, SocketValue::Float(0.0)),
                            ("Iterations", 6, SocketValue::Int(iterations)),
                            ("Weight", 0, SocketValue::Float(weight)),
                        ],
                        &[("Value", 0)],
                    );
                    g.nodes[b].custom1 = 10;
                    g.link((pos, "Position"), (sep, "Vector"));
                    g.link((sep, "X"), (b, "Value"));
                    (b, old)
                };
                let (val_type, dtype, val_default) = if vector {
                    (1, 48, SocketValue::Vector([0.0; 4]))
                } else {
                    (0, 10, SocketValue::Float(0.0))
                };
                let (store, store_old) = g.node(
                    "GeometryNodeStoreNamedAttribute",
                    &[
                        ("Geometry", 10, SocketValue::None),
                        ("Selection", 4, SocketValue::Bool(true)),
                        ("Name", 7, SocketValue::String("out".into())),
                        ("Value", val_type, val_default),
                    ],
                    &[("Geometry", 10)],
                );
                let (out, _) = g.node(
                    "NodeGroupOutput",
                    &[("Geometry", 10, SocketValue::None)],
                    &[],
                );
                g.link((gi, "Geometry"), (store, "Geometry"));
                g.link((blur, "Value"), (store, "Value"));
                g.link((store, "Geometry"), (out, "Geometry"));
                let _ = blur_old;
                let out_geo = eval_graph(
                    &file,
                    g,
                    &[(store_old, "data_type", dtype), (store_old, "domain", 0)],
                    geo.clone(),
                )?;
                // Independent point-neighbor mixing model.
                let n = geo.positions.len();
                let mut neighbors: Vec<Vec<usize>> = vec![Vec::new(); n];
                for e in &geo.edges {
                    let (a, b) = (e[0] as usize, e[1] as usize);
                    if a != b {
                        neighbors[a].push(b);
                        neighbors[b].push(a);
                    }
                }
                let attr = out_geo.attr("out").context("out attr")?;
                if vector {
                    let mut src = geo.positions.clone();
                    let mut dst = src.clone();
                    for _ in 0..iterations {
                        std::mem::swap(&mut src, &mut dst);
                        for i in 0..n {
                            let mut acc = [src[i][0] * 1.0, src[i][1] * 1.0, src[i][2] * 1.0];
                            let mut total = 1.0f32;
                            for &nb in &neighbors[i] {
                                for k in 0..3 {
                                    acc[k] += src[nb][k] * weight;
                                }
                                total += weight;
                            }
                            let inv = 1.0f32 / total;
                            dst[i] = [acc[0] * inv, acc[1] * inv, acc[2] * inv];
                        }
                    }
                    let Data::Vector(v) = &attr.data else {
                        panic!("blur vector kind")
                    };
                    for i in 0..n {
                        ensure!(
                            close(v[i], dst[i], 1e-5),
                            "seed {seed} blur vec {i}: {:?} vs {:?}",
                            v[i],
                            dst[i]
                        );
                    }
                } else {
                    let mut src: Vec<f32> = geo.positions.iter().map(|p| p[0]).collect();
                    let mut dst = src.clone();
                    for _ in 0..iterations {
                        std::mem::swap(&mut src, &mut dst);
                        for i in 0..n {
                            let mut acc = src[i] * 1.0;
                            let mut total = 1.0f32;
                            for &nb in &neighbors[i] {
                                acc += src[nb] * weight;
                                total += weight;
                            }
                            dst[i] = if total > 0.0 {
                                acc * (1.0f32 / total)
                            } else {
                                0.0
                            };
                        }
                    }
                    let Data::Float(v) = &attr.data else {
                        panic!("blur float kind")
                    };
                    for i in 0..n {
                        ensure!(
                            (v[i] - dst[i]).abs() <= 1e-5,
                            "seed {seed} blur float {i}: {} vs {}",
                            v[i],
                            dst[i]
                        );
                    }
                }
            }
            Ok(())
        }

        #[test]
        fn p_pc_63_merge_by_distance_averages_positions_and_attributes() -> Result<()> {
            let bytes = ba_blend::writer::Scene::default().encode(ba_blend::Compression::Raw)?;
            let file = Blend::parse(&bytes)?;
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let dx = unit(&mut next) * 0.3 - 0.15;
                let dy = unit(&mut next) * 0.3 - 0.15;
                let dz = unit(&mut next) * 0.2 - 0.1;
                let positions = vec![
                    [0.0f32, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [1.0, 1.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [1.0 + dx, dy, dz],
                    [2.0, 0.0, 0.0],
                    [2.0, 1.0, 0.0],
                    [1.0, 1.8, 0.0],
                ];
                let v: Vec<f32> = (0..8).map(|_| unit(&mut next) * 4.0 - 2.0).collect();
                let fv = [unit(&mut next), unit(&mut next)];
                let mut geo = Geo {
                    positions: positions.clone(),
                    edges: vec![
                        [0, 1],
                        [1, 2],
                        [2, 3],
                        [3, 0],
                        [4, 5],
                        [5, 6],
                        [6, 7],
                        [7, 4],
                    ],
                    corner_verts: vec![0, 1, 2, 3, 4, 5, 6, 7],
                    corner_edges: vec![0, 1, 2, 3, 4, 5, 6, 7],
                    face_offsets: vec![0, 4, 8],
                    complete: true,
                    ..Geo::default()
                };
                geo.set_attr("v", Domain::Point, Data::Float(v.clone()), Storage::Array);
                geo.set_attr("f", Domain::Face, Data::Float(fv.to_vec()), Storage::Array);
                let distance = unit(&mut next) * 0.5;
                let mut g = Graph::default();
                let (gi, _) = g.node("NodeGroupInput", &[], &[("Geometry", 10)]);
                let (merge, _) = g.node(
                    "GeometryNodeMergeByDistance",
                    &[
                        ("Geometry", 10, SocketValue::None),
                        ("Selection", 4, SocketValue::Bool(true)),
                        ("Mode", 15, SocketValue::Menu(0)),
                        ("Distance", 0, SocketValue::Float(distance)),
                    ],
                    &[("Geometry", 10)],
                );
                let (out, _) = g.node(
                    "NodeGroupOutput",
                    &[("Geometry", 10, SocketValue::None)],
                    &[],
                );
                g.link((gi, "Geometry"), (merge, "Geometry"));
                g.link((merge, "Geometry"), (out, "Geometry"));
                let out_geo = eval_graph(&file, g, &[], geo)?;
                let p = positions[1];
                let q = positions[4];
                let d2 = (p[0] - q[0]) * (p[0] - q[0])
                    + (p[1] - q[1]) * (p[1] - q[1])
                    + (p[2] - q[2]) * (p[2] - q[2]);
                let merged = d2 <= distance * distance;
                if !merged {
                    ensure!(out_geo.positions == positions, "seed {seed} unchanged pos");
                    ensure!(
                        out_geo.corner_verts == vec![0, 1, 2, 3, 4, 5, 6, 7],
                        "seed {seed} unchanged corners"
                    );
                    let av = out_geo.attr("v").context("v")?;
                    ensure!(
                        matches!(&av.data, Data::Float(x) if *x == v),
                        "seed {seed} unchanged v"
                    );
                    continue;
                }
                let want_pos = [
                    positions[0],
                    [
                        p[0] * 0.5 + q[0] * 0.5,
                        p[1] * 0.5 + q[1] * 0.5,
                        p[2] * 0.5 + q[2] * 0.5,
                    ],
                    positions[2],
                    positions[3],
                    positions[5],
                    positions[6],
                    positions[7],
                ];
                ensure!(
                    out_geo.positions.len() == want_pos.len(),
                    "seed {seed} merged verts"
                );
                for i in 0..want_pos.len() {
                    ensure!(
                        close(out_geo.positions[i], want_pos[i], 1e-5),
                        "seed {seed} merged pos {i}"
                    );
                }
                ensure!(
                    out_geo.corner_verts == vec![0, 1, 2, 3, 1, 4, 5, 6],
                    "seed {seed} merged corners"
                );
                ensure!(
                    out_geo.edges
                        == vec![
                            [0, 1],
                            [1, 2],
                            [2, 3],
                            [3, 0],
                            [1, 4],
                            [4, 5],
                            [5, 6],
                            [6, 1]
                        ],
                    "seed {seed} merged edges"
                );
                let av = out_geo.attr("v").context("v")?;
                let Data::Float(avv) = &av.data else {
                    panic!("v kind")
                };
                let want_v = [v[0], v[1] * 0.5 + v[4] * 0.5, v[2], v[3], v[5], v[6], v[7]];
                for i in 0..want_v.len() {
                    ensure!((avv[i] - want_v[i]).abs() <= 1e-6, "seed {seed} v {i}");
                }
                let af = out_geo.attr("f").context("f")?;
                ensure!(
                    matches!(&af.data, Data::Float(x) if *x == fv),
                    "seed {seed} face attr"
                );
            }
            Ok(())
        }

        fn t_grad2(h: u32, x: f32, y: f32) -> f32 {
            let h = h & 7;
            let u = if h < 4 { x } else { y };
            let v = 2.0 * if h < 4 { y } else { x };
            (if h & 1 != 0 { -u } else { u }) + (if h & 2 != 0 { -v } else { v })
        }

        fn t_grad3(h: u32, x: f32, y: f32, z: f32) -> f32 {
            let h = h & 15;
            let u = if h < 8 { x } else { y };
            let vt = if h == 12 || h == 14 { x } else { z };
            let v = if h < 4 { y } else { vt };
            (if h & 1 != 0 { -u } else { u }) + (if h & 2 != 0 { -v } else { v })
        }

        fn t_fade(x: f32) -> f32 {
            x * x * x * (x * (x * 6.0 - 15.0) + 10.0)
        }

        fn t_perlin_signed(dim: usize, p: [f32; 4]) -> f32 {
            let mut pos = p;
            for value in pos.iter_mut().take(dim) {
                let corr = if value.abs() >= 1_000_000.0 { 0.5 } else { 0.0 };
                *value = *value % 100_000.0 + corr;
            }
            if dim == 2 {
                let (fx, ix) = (pos[0] - pos[0].floor(), pos[0].floor() as i32 as u32);
                let (fy, iy) = (pos[1] - pos[1].floor(), pos[1].floor() as i32 as u32);
                let (u, v) = (t_fade(fx), t_fade(fy));
                let v0 = t_grad2(t_hash(&[ix, iy]), fx, fy);
                let v1 = t_grad2(t_hash(&[ix.wrapping_add(1), iy]), fx - 1.0, fy);
                let v2 = t_grad2(t_hash(&[ix, iy.wrapping_add(1)]), fx, fy - 1.0);
                let v3 = t_grad2(
                    t_hash(&[ix.wrapping_add(1), iy.wrapping_add(1)]),
                    fx - 1.0,
                    fy - 1.0,
                );
                let (x1, y1) = (1.0 - u, 1.0 - v);
                (y1 * (v0 * x1 + v1 * u) + v * (v2 * x1 + v3 * u)) * 0.6616
            } else {
                let (fx, ix) = (pos[0] - pos[0].floor(), pos[0].floor() as i32 as u32);
                let (fy, iy) = (pos[1] - pos[1].floor(), pos[1].floor() as i32 as u32);
                let (fz, iz) = (pos[2] - pos[2].floor(), pos[2].floor() as i32 as u32);
                let (u, v, w) = (t_fade(fx), t_fade(fy), t_fade(fz));
                let v0 = t_grad3(t_hash(&[ix, iy, iz]), fx, fy, fz);
                let v1 = t_grad3(t_hash(&[ix.wrapping_add(1), iy, iz]), fx - 1.0, fy, fz);
                let v2 = t_grad3(t_hash(&[ix, iy.wrapping_add(1), iz]), fx, fy - 1.0, fz);
                let v3 = t_grad3(
                    t_hash(&[ix.wrapping_add(1), iy.wrapping_add(1), iz]),
                    fx - 1.0,
                    fy - 1.0,
                    fz,
                );
                let v4 = t_grad3(t_hash(&[ix, iy, iz.wrapping_add(1)]), fx, fy, fz - 1.0);
                let v5 = t_grad3(
                    t_hash(&[ix.wrapping_add(1), iy, iz.wrapping_add(1)]),
                    fx - 1.0,
                    fy,
                    fz - 1.0,
                );
                let v6 = t_grad3(
                    t_hash(&[ix, iy.wrapping_add(1), iz.wrapping_add(1)]),
                    fx,
                    fy - 1.0,
                    fz - 1.0,
                );
                let v7 = t_grad3(
                    t_hash(&[ix.wrapping_add(1), iy.wrapping_add(1), iz.wrapping_add(1)]),
                    fx - 1.0,
                    fy - 1.0,
                    fz - 1.0,
                );
                let (x1, y1, z1) = (1.0 - u, 1.0 - v, 1.0 - w);
                (z1 * (y1 * (v0 * x1 + v1 * u) + v * (v2 * x1 + v3 * u))
                    + w * (y1 * (v4 * x1 + v5 * u) + v * (v6 * x1 + v7 * u)))
                    * 0.982
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn t_perlin_select(
            dim: usize,
            p: [f32; 4],
            detail: f32,
            rough: f32,
            lac: f32,
            offset: f32,
            gain: f32,
            ty: i32,
            normalize: bool,
        ) -> f32 {
            match ty {
                0 => {
                    let (mut val, mut pwr, mut q) = (1.0f32, 1.0f32, p);
                    for _ in 0..=detail as i32 {
                        val *= pwr * t_perlin_signed(dim, q) + 1.0;
                        pwr *= rough;
                        for value in q.iter_mut().take(dim) {
                            *value *= lac;
                        }
                    }
                    let rmd = detail - detail.floor();
                    if rmd != 0.0 {
                        val *= rmd * pwr * t_perlin_signed(dim, q) + 1.0;
                    }
                    val
                }
                1 => {
                    let (mut fscale, mut amp, mut maxamp, mut sum) =
                        (1.0f32, 1.0f32, 0.0f32, 0.0f32);
                    for _ in 0..=detail as i32 {
                        let mut q = [0.0f32; 4];
                        for (value, &pv) in q.iter_mut().zip(p.iter()).take(dim) {
                            *value = fscale * pv;
                        }
                        sum += t_perlin_signed(dim, q) * amp;
                        maxamp += amp;
                        amp *= rough;
                        fscale *= lac;
                    }
                    let rmd = detail - detail.floor();
                    let out_f = |s: f32, m: f32| if normalize { 0.5 * s / m + 0.5 } else { s };
                    if rmd != 0.0 {
                        let mut q = [0.0f32; 4];
                        for (value, &pv) in q.iter_mut().zip(p.iter()).take(dim) {
                            *value = fscale * pv;
                        }
                        let t = t_perlin_signed(dim, q);
                        let a = out_f(sum, maxamp);
                        let b = out_f(sum + t * amp, maxamp + amp);
                        (1.0 - rmd) * a + rmd * b
                    } else {
                        out_f(sum, maxamp)
                    }
                }
                2 => {
                    let (mut pwr, mut val, mut weight, mut q, mut i) =
                        (1.0f32, 0.0f32, 1.0f32, p, 0i32);
                    while weight > 0.001 && i <= detail as i32 {
                        weight = weight.min(1.0);
                        let signal = (t_perlin_signed(dim, q) + offset) * pwr;
                        pwr *= rough;
                        val += weight * signal;
                        weight *= gain * signal;
                        for value in q.iter_mut().take(dim) {
                            *value *= lac;
                        }
                        i += 1;
                    }
                    let rmd = detail - detail.floor();
                    if rmd != 0.0 && weight > 0.001 {
                        weight = weight.min(1.0);
                        val += rmd * weight * (t_perlin_signed(dim, q) + offset) * pwr;
                    }
                    val
                }
                3 => {
                    let mut pwr = rough;
                    let mut sig = offset - t_perlin_signed(dim, p).abs();
                    sig *= sig;
                    let mut val = sig;
                    let mut q = p;
                    for _ in 1..=detail as i32 {
                        for value in q.iter_mut().take(dim) {
                            *value *= lac;
                        }
                        let weight = (sig * gain).clamp(0.0, 1.0);
                        sig = offset - t_perlin_signed(dim, q).abs();
                        sig *= sig;
                        sig *= weight;
                        val += sig * pwr;
                        pwr *= rough;
                    }
                    val
                }
                _ => {
                    let mut pwr = rough;
                    let mut q = p;
                    let mut val = offset + t_perlin_signed(dim, q);
                    for value in q.iter_mut().take(dim) {
                        *value *= lac;
                    }
                    for _ in 1..=detail as i32 {
                        val += (t_perlin_signed(dim, q) + offset) * pwr * val;
                        pwr *= rough;
                        for value in q.iter_mut().take(dim) {
                            *value *= lac;
                        }
                    }
                    let rmd = detail - detail.floor();
                    if rmd != 0.0 {
                        val += rmd * (t_perlin_signed(dim, q) + offset) * pwr * val;
                    }
                    val
                }
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn t_noise_factor(
            dim: usize,
            p: [f32; 4],
            detail: f32,
            rough: f32,
            lac: f32,
            offset: f32,
            gain: f32,
            distortion: f32,
            ty: i32,
            normalize: bool,
        ) -> f32 {
            let mut distorted = [0.0f32; 4];
            for axis in 0..dim {
                let seed = axis as f32;
                let offs = [0, 1, 2, 3].map(|k| {
                    100.0 + t_unit(t_hash(&[seed.to_bits(), (k as f32).to_bits()])) * 100.0
                });
                let mut q = [0.0f32; 4];
                for k in 0..dim {
                    q[k] = p[k] + offs[k];
                }
                distorted[axis] = p[axis] + t_perlin_signed(dim, q) * distortion;
            }
            t_perlin_select(
                dim, distorted, detail, rough, lac, offset, gain, ty, normalize,
            )
        }

        #[test]
        fn p_pc_63_noise_texture_matches_fbm_model() -> Result<()> {
            let bytes = ba_blend::writer::Scene::default().encode(ba_blend::Compression::Raw)?;
            let file = Blend::parse(&bytes)?;
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let n = 2 + (next() % 3) as usize;
                let positions: Vec<[f32; 3]> = (0..n)
                    .map(|_| {
                        [
                            unit(&mut next) * 8.0 - 4.0,
                            unit(&mut next) * 8.0 - 4.0,
                            unit(&mut next) * 8.0 - 4.0,
                        ]
                    })
                    .collect();
                let dim = if next().is_multiple_of(2) { 2 } else { 3 };
                let ty = (next() % 5) as i32;
                let normalize = next().is_multiple_of(2);
                let scale = 0.2 + unit(&mut next) * 5.0;
                let detail = unit(&mut next) * 6.0;
                let rough = unit(&mut next);
                let lac = 1.0 + unit(&mut next) * 2.4;
                let offset = unit(&mut next) * 2.0;
                let gain = unit(&mut next) * 2.0;
                let distortion = unit(&mut next) * 1.5;
                let mut g = Graph::default();
                let (gi, _) = g.node("NodeGroupInput", &[], &[("Geometry", 10)]);
                let (noise, noise_old) = g.node(
                    "ShaderNodeTexNoise",
                    &[
                        ("Vector", 1, SocketValue::None),
                        ("W", 0, SocketValue::Float(0.0)),
                        ("Scale", 0, SocketValue::Float(scale)),
                        ("Detail", 0, SocketValue::Float(detail)),
                        ("Roughness", 0, SocketValue::Float(rough)),
                        ("Lacunarity", 0, SocketValue::Float(lac)),
                        ("Offset", 0, SocketValue::Float(offset)),
                        ("Gain", 0, SocketValue::Float(gain)),
                        ("Distortion", 0, SocketValue::Float(distortion)),
                    ],
                    &[("Fac", 0), ("Color", 2)],
                );
                let (store, store_old) = g.node(
                    "GeometryNodeStoreNamedAttribute",
                    &[
                        ("Geometry", 10, SocketValue::None),
                        ("Selection", 4, SocketValue::Bool(true)),
                        ("Name", 7, SocketValue::String("out".into())),
                        ("Value", 0, SocketValue::Float(0.0)),
                    ],
                    &[("Geometry", 10)],
                );
                let (out, _) = g.node(
                    "NodeGroupOutput",
                    &[("Geometry", 10, SocketValue::None)],
                    &[],
                );
                g.link((gi, "Geometry"), (store, "Geometry"));
                g.link((noise, "Fac"), (store, "Value"));
                g.link((store, "Geometry"), (out, "Geometry"));
                let geo = eval_graph(
                    &file,
                    g,
                    &[
                        (noise_old, "dimensions", dim as i64),
                        (noise_old, "type", ty as i64),
                        (noise_old, "normalize", i64::from(normalize)),
                        (store_old, "data_type", 10),
                        (store_old, "domain", 0),
                    ],
                    Geo {
                        positions: positions.clone(),
                        complete: true,
                        ..Geo::default()
                    },
                )?;
                let attr = geo.attr("out").context("noise out")?;
                let Data::Float(v) = &attr.data else {
                    panic!("noise kind")
                };
                for i in 0..n {
                    let s = scale;
                    let mut p = [0.0f32; 4];
                    if dim == 2 {
                        p[0] = positions[i][0] * s;
                        p[1] = positions[i][1] * s;
                    } else {
                        p[0] = positions[i][0] * s;
                        p[1] = positions[i][1] * s;
                        p[2] = positions[i][2] * s;
                    }
                    let want = t_noise_factor(
                        dim,
                        p,
                        detail.clamp(0.0, 15.0),
                        rough.max(0.0),
                        lac,
                        offset,
                        gain,
                        distortion,
                        ty,
                        normalize,
                    );
                    ensure!(
                        (v[i] - want).abs() <= 2e-5,
                        "seed {seed} noise {i} ty {ty} dim {dim}: {} vs {}",
                        v[i],
                        want
                    );
                }
            }
            Ok(())
        }
    }

    // P-PC-57: Cycles light and integrator settings follow Blender's sync
    // rules, including legacy file versioning and light node tree lowering.
    mod p_pc_57_lights_integrator {
        use super::super::super::*;
        use crate::blend_bridge::surface::{self, light_settings, world_settings};
        use ba_blend::material::{
            Link as NodeLink, Node as ShaderNode, NodeTree, Socket, SocketValue,
        };
        use ba_blend::{Compression, writer};
        use ba_scene_graph::shader::Value as GraphValue;
        use ba_scene_graph::{MaterialGraph, Scene};
        use std::collections::HashMap;
        use std::path::Path;

        const TRIALS: usize = 1024;

        struct Rng(u64);
        impl Rng {
            fn new(seed: usize) -> Self {
                Self((seed as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
            }
            fn next(&mut self) -> u32 {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 7;
                self.0 ^= self.0 << 17;
                (self.0 >> 32) as u32
            }
            fn unit(&mut self) -> f32 {
                (self.next() >> 8) as f32 / 16_777_216.
            }
        }

        fn header_version(bytes: &[u8]) -> Result<u16> {
            Ok(Blend::parse(bytes)?.header().version)
        }

        fn abs_field(file: &Blend<'_>, old: u64, key: &str) -> Result<(usize, usize)> {
            let field = file.get(old).context("id")?.field(key).context("field")?;
            let start = field.bytes().as_ptr() as usize - file.as_bytes().as_ptr() as usize;
            Ok((start, field.bytes().len()))
        }

        fn random_value(rng: &mut Rng, kind: usize) -> f32 {
            match kind % 10 {
                0 => 0.,
                1 => 1.,
                2 => -1.,
                3 => 2.,
                4 => rng.unit() * 4.,
                5 => rng.unit() * 2048.,
                6 => 1024.,
                7 => rng.unit() * 1e7,
                8 => 10. + rng.unit() * 100.,
                _ => rng.unit(),
            }
        }

        fn random_version(rng: &mut Rng) -> (u16, i64) {
            let versions = [
                200u16, 270, 271, 276, 278, 279, 280, 293, 300, 305, 306, 402, 403, 500, 503,
            ];
            let v = versions[(rng.next() as usize) % versions.len()];
            let sub = match rng.next() % 6 {
                0 => 0,
                1 => 2,
                2 => 8,
                3 => 16,
                4 => 39,
                _ => (rng.next() % 60) as i64,
            };
            (v, sub)
        }

        fn model_integrator(
            version: (u16, i64),
            simplify: bool,
            scene: &HashMap<&'static str, f32>,
            world: &HashMap<&'static str, f32>,
            world_ao: Option<(Option<f32>, Option<f32>)>,
            alphamode: i64,
        ) -> Vec<f32> {
            let get = |map: &HashMap<&'static str, f32>, key: &str| {
                map.get(key).copied().filter(|v| v.is_finite())
            };
            let bounded = |map: &HashMap<&'static str, f32>, key: &str, max: f32| {
                get(map, key).filter(|v| (0.0..=max).contains(v))
            };
            let bounce =
                |key: &str, default: f32| bounded(scene, key, 1024.).unwrap_or(default) as u32;
            let mut clamp_direct = get(scene, "sample_clamp_direct");
            let mut clamp_indirect = get(scene, "sample_clamp_indirect");
            if version <= (270, 0)
                && clamp_direct.is_none()
                && clamp_indirect.is_none()
                && let Some(v) = get(scene, "sample_clamp").filter(|v| *v != 0.)
            {
                clamp_direct = Some(v);
                clamp_indirect = Some(v);
            }
            let clamp = |v: Option<f32>, default: f32| {
                v.filter(|v| (0.0..=1e8).contains(v)).unwrap_or(default)
            };
            let direct = clamp(clamp_direct, 0.);
            let indirect = clamp(clamp_indirect, if version <= (279, 0) { 0. } else { 10. });
            let blur = bounded(scene, "blur_glossy", 100.).unwrap_or(if version <= (279, 0) {
                0.
            } else {
                1.
            });
            let volume = bounce("volume_bounces", if version <= (271, 0) { 1. } else { 0. });
            let sampling = match get(world, "sampling_method") {
                Some(v) if (0.0..=2.0).contains(&v) => v,
                _ if version <= (279, 4) || ((280, 0)..=(280, 18)).contains(&version) => {
                    if get(world, "sample_as_light") != Some(0.) {
                        2.
                    } else {
                        0.
                    }
                }
                _ => 1.,
            };
            let map_resolution = if sampling == 2. {
                bounded(world, "sample_map_resolution", 8192.)
                    .filter(|v| *v >= 4.)
                    .unwrap_or(if version <= (276, 9) { 256. } else { 1024. })
                    as u32
            } else {
                0
            };
            let light_tree = bounded(scene, "use_light_tree", 1.)
                .unwrap_or(if version <= (305, 3) { 0. } else { 1. })
                as u32;
            let mut fast_gi = get(scene, "use_fast_gi").is_some_and(|v| v != 0.);
            let ao_bounces_raw = bounded(scene, "ao_bounces", 1024.).map_or(0, |v| v as u32);
            let ao_render_raw = bounded(scene, "ao_bounces_render", 1024.).map_or(0, |v| v as u32);
            let ao_bounces = if version <= (293, 16) {
                if simplify && (ao_bounces_raw != 0 || ao_render_raw != 0) {
                    fast_gi = true;
                    ao_render_raw
                } else {
                    1
                }
            } else {
                bounded(scene, "ao_bounces_render", 1024.).map_or(1, |v| v as u32)
            };
            let fast_gi_method = bounded(scene, "fast_gi_method", 1.).unwrap_or(0.) as u32;
            let (mut ao_energy, mut ao_distance) = match world_ao {
                Some((energy, distance)) => (
                    energy
                        .filter(|v| v.is_finite() && (0.0..=2_147_483_647.).contains(v))
                        .unwrap_or(1.),
                    distance
                        .filter(|v| v.is_finite() && *v >= 0.)
                        .unwrap_or(10.),
                ),
                None => (0., 10.),
            };
            if world_ao.is_some() && version.0 <= 232 {
                if ao_distance == 0. {
                    ao_distance = 10.;
                }
                if ao_energy == 0. {
                    ao_energy = 1.;
                }
            }
            vec![
                bounce("max_bounces", 12.) as f32,
                bounce("diffuse_bounces", 4.) as f32,
                bounce("glossy_bounces", 4.) as f32,
                bounce("transmission_bounces", 12.) as f32,
                bounce("transparent_max_bounces", 8.) as f32,
                volume as f32,
                direct,
                indirect,
                blur,
                bounded(scene, "film_exposure", 1e6).unwrap_or(1.),
                light_tree as f32,
                (alphamode & 1) as f32,
                f32::from(sampling != 0.),
                map_resolution as f32,
                f32::from(fast_gi),
                ao_bounces as f32,
                fast_gi_method as f32,
                ao_energy,
                ao_distance,
            ]
        }

        #[test]
        fn p_pc_57_integrator_profile_versioning() -> Result<()> {
            let scene_keys = [
                "max_bounces",
                "diffuse_bounces",
                "glossy_bounces",
                "transmission_bounces",
                "transparent_max_bounces",
                "volume_bounces",
                "sample_clamp_direct",
                "sample_clamp_indirect",
                "sample_clamp",
                "blur_glossy",
                "film_exposure",
                "use_light_tree",
                "use_fast_gi",
                "ao_bounces",
                "ao_bounces_render",
                "fast_gi_method",
            ];
            let world_keys = [
                "sampling_method",
                "sample_as_light",
                "sample_map_resolution",
            ];
            let mut rng = Rng::new(0x57_1001);
            for trial in 0..TRIALS {
                let version = random_version(&mut rng);
                let simplify = rng.next().is_multiple_of(2);
                let mut scene = HashMap::new();
                for key in scene_keys {
                    if rng.next() % 10 < 7 {
                        let kind = if matches!(key, "fast_gi_method" | "use_light_tree") {
                            rng.next() as usize % 3
                        } else {
                            rng.next() as usize
                        };
                        scene.insert(key, random_value(&mut rng, kind));
                    }
                }
                let mut world = HashMap::new();
                for key in world_keys {
                    if rng.next() % 10 < 6 {
                        let kind = if key == "sampling_method" {
                            rng.next() as usize % 4
                        } else {
                            rng.next() as usize
                        };
                        world.insert(key, random_value(&mut rng, kind));
                    }
                }
                let world_ao = if rng.next().is_multiple_of(10) {
                    None
                } else {
                    Some((
                        if rng.next().is_multiple_of(2) {
                            let kind = rng.next() as usize;
                            Some(random_value(&mut rng, kind))
                        } else {
                            None
                        },
                        if rng.next().is_multiple_of(2) {
                            let kind = rng.next() as usize;
                            Some(random_value(&mut rng, kind))
                        } else {
                            None
                        },
                    ))
                };
                let alphamode = (rng.next() % 4) as i64 - 1;
                let profile = world_settings::integrator_profile(
                    version,
                    simplify,
                    &|name| scene.get(name).copied(),
                    &|name| world.get(name).copied(),
                    world_ao,
                    alphamode,
                );
                let got = vec![
                    profile.total as f32,
                    profile.diffuse as f32,
                    profile.glossy as f32,
                    profile.transmission as f32,
                    profile.transparent as f32,
                    profile.volume as f32,
                    profile.direct,
                    profile.indirect,
                    profile.blur,
                    profile.exposure,
                    profile.light_tree as f32,
                    profile.alphamode as f32,
                    profile.world_mis as f32,
                    profile.map_resolution as f32,
                    profile.fast_gi as f32,
                    profile.ao_bounces as f32,
                    profile.fast_gi_method as f32,
                    profile.ao_energy,
                    profile.ao_distance,
                ];
                let expected =
                    model_integrator(version, simplify, &scene, &world, world_ao, alphamode);
                assert_eq!(got, expected, "integrator seed {trial} version {version:?}");
            }
            Ok(())
        }

        #[test]
        fn p_pc_57_integrator_entry_profile() -> Result<()> {
            const SOURCE: &[u8] =
                include_bytes!("../../crates/ba-core/tests/fixtures/eval/eval.blend");
            let source = Blend::parse(SOURCE)?;
            let template = source.as_bytes().to_vec();
            assert!(template.starts_with(b"BLENDER17-01v"));
            let base = Blend::parse(&template)?;
            let glob_old = base.ids("GLOB").next().context("glob")?.old();
            let (sub_at, sub_len) =
                abs_field(&base, glob_old, "subversion").context("glob subversion")?;
            assert!(sub_len == 2 || sub_len == 4);
            let sc = base.ids("SC").next().context("scene")?;
            let root = sc.follow("id.system_properties").context("props")?;
            let cycles = root
                .list("data.group")
                .find(|g| g.string("name") == "cycles")
                .context("cycles group")?;
            let prop = cycles.list("data.group").next().context("prop")?;
            let prop_old = prop.old();
            let (name_at, name_len) = abs_field(&base, prop_old, "name").context("prop name")?;
            let (type_at, type_len) = abs_field(&base, prop_old, "type").context("prop type")?;
            let (val_at, val_len) = abs_field(&base, prop_old, "data.val").context("prop val")?;
            assert!(matches!(type_len, 1 | 2 | 4) && matches!(val_len, 4 | 8));
            let scene_keys = [
                "max_bounces",
                "diffuse_bounces",
                "glossy_bounces",
                "transmission_bounces",
                "transparent_max_bounces",
                "volume_bounces",
                "sample_clamp_direct",
                "sample_clamp_indirect",
                "sample_clamp",
                "blur_glossy",
                "film_exposure",
                "use_light_tree",
                "use_fast_gi",
                "ao_bounces",
                "ao_bounces_render",
                "fast_gi_method",
                "sampling_pattern",
            ];
            let empty_world = HashMap::new();
            let mut rng = Rng::new(0x57_1002);
            for trial in 0..TRIALS {
                let version = if rng.next().is_multiple_of(4) {
                    random_version(&mut rng)
                } else {
                    (503, 31)
                };
                let sub = rng.next() % 60;
                let mut patched = template.clone();
                patched[13..17].copy_from_slice(format!("{:04}", version.0).as_bytes());
                let sub_bytes = sub.to_le_bytes();
                patched[sub_at..sub_at + sub_len].copy_from_slice(&sub_bytes[..sub_len]);
                let key = scene_keys[(rng.next() as usize) % scene_keys.len()];
                let present = rng.next() % 10 < 7;
                let mut scene_props = HashMap::new();
                if present {
                    let name = key.as_bytes();
                    patched[name_at..name_at + name_len].fill(0);
                    patched[name_at..name_at + name.len()].copy_from_slice(name);
                    let as_int = rng.next().is_multiple_of(2);
                    let kind = rng.next() as usize;
                    let value = random_value(&mut rng, kind);
                    let ty = if as_int { 1u32 } else { 2u32 };
                    patched[type_at..type_at + type_len]
                        .copy_from_slice(&ty.to_le_bytes()[..type_len]);
                    if as_int {
                        let iv = value as i32;
                        patched[val_at..val_at + 4].copy_from_slice(&iv.to_le_bytes());
                        scene_props.insert(key, iv as f32);
                    } else {
                        patched[val_at..val_at + 4].copy_from_slice(&value.to_le_bytes());
                        scene_props.insert(key, value);
                    }
                } else {
                    patched[name_at..name_at + name_len].fill(0);
                }
                let file = Blend::parse(&patched)?;
                assert_eq!(header_version(&patched)?, version.0);
                let mut scene = Scene::default();
                world_settings::apply(&file, &mut scene)?;
                let before = scene.provenance.clone();
                world_settings::apply(&file, &mut scene)?;
                assert_eq!(before, scene.provenance, "not idempotent {trial}");
                let line = scene
                    .provenance
                    .lines()
                    .find(|line| line.starts_with("cycles-v1 "))
                    .context("cycles profile")?;
                let got: Vec<f32> = line
                    .split_whitespace()
                    .skip(1)
                    .map(|token| token.parse::<f32>().context("profile number"))
                    .collect::<Result<_>>()?;
                let expected = model_integrator(
                    (version.0, i64::from(sub)),
                    false,
                    &scene_props,
                    &empty_world,
                    None,
                    0,
                );
                assert_eq!(got, expected, "entry seed {trial} version {version:?}");
            }
            Ok(())
        }

        fn model_light_cycles(
            version: (u16, i64),
            legacy_shadow: bool,
            mode: i64,
            cycles: &HashMap<&'static str, f32>,
        ) -> (bool, bool, bool, bool, u32) {
            let get = |key: &str| cycles.get(key).copied().filter(|v| v.is_finite());
            let cast_shadow = if legacy_shadow {
                get("cast_shadow") != Some(0.)
            } else {
                mode & 1 != 0
            };
            let mis = match get("use_multiple_importance_sampling") {
                Some(v) => v != 0.,
                None => version > (276, 5),
            };
            let portal = get("is_portal") == Some(1.);
            let caustics = get("is_caustics_light") == Some(1.);
            let max_bounces = get("max_bounces")
                .filter(|v| (0.0..=1024.).contains(v))
                .unwrap_or(1024.) as u32;
            (cast_shadow, mis, portal, caustics, max_bounces)
        }

        #[test]
        fn p_pc_57_light_cycles_sync() -> Result<()> {
            let light_keys = [
                "cast_shadow",
                "use_multiple_importance_sampling",
                "is_portal",
                "is_caustics_light",
                "max_bounces",
            ];
            let caustic_keys = [
                "caustics_reflective",
                "caustics_refractive",
                "no_caustics",
                "volume_biased",
            ];
            let mut rng = Rng::new(0x57_2001);
            for trial in 0..TRIALS {
                let version = random_version(&mut rng);
                let legacy_shadow = version < (402, 39);
                let mode = (rng.next() as i64) & 0x7ff;
                let mut props = HashMap::new();
                for key in light_keys {
                    if rng.next() % 10 < 7 {
                        let kind = if key == "max_bounces" {
                            rng.next() as usize
                        } else {
                            rng.next() as usize % 3
                        };
                        props.insert(key, random_value(&mut rng, kind));
                    }
                }
                let got = light_settings::light_cycles(version, legacy_shadow, mode, &|name| {
                    props.get(name).copied()
                });
                let expected = model_light_cycles(version, legacy_shadow, mode, &props);
                assert_eq!(
                    (
                        got.cast_shadow,
                        got.mis,
                        got.portal,
                        got.caustics,
                        got.max_bounces
                    ),
                    expected,
                    "light sync seed {trial} version {version:?}"
                );
                let mut cprops = HashMap::new();
                for key in caustic_keys {
                    if rng.next() % 10 < 7 {
                        let kind = rng.next() as usize % 3;
                        cprops.insert(key, random_value(&mut rng, kind));
                    }
                }
                let (r, f, b) =
                    light_settings::caustic_settings(version, &|name| cprops.get(name).copied());
                let mut refl = cprops
                    .get("caustics_reflective")
                    .copied()
                    .filter(|v| v.is_finite());
                let mut refr = cprops
                    .get("caustics_refractive")
                    .copied()
                    .filter(|v| v.is_finite());
                if version <= (272, 0)
                    && refl.is_none()
                    && refr.is_none()
                    && cprops.get("no_caustics").copied().is_some_and(|v| v != 0.)
                {
                    refl = Some(0.);
                    refr = Some(0.);
                }
                let expected_caustic = (
                    refl != Some(0.),
                    refr != Some(0.),
                    cprops.get("volume_biased").copied() == Some(1.),
                );
                assert_eq!((r, f, b), expected_caustic, "caustic seed {trial}");
            }
            Ok(())
        }

        fn parse_balit(data: &[u8], name: &str) -> Option<(u32, u32, f32, u32, u32)> {
            if data.len() < 36 || !data.starts_with(b"BALIT001") {
                return None;
            }
            let mut at = 36usize;
            while at < data.len() {
                let len = u32::from_le_bytes(data[at..at + 4].try_into().ok()?) as usize;
                at += 4;
                let this_name = std::str::from_utf8(data.get(at..at + len)?).ok()?;
                at += len;
                let flags = u32::from_le_bytes(data.get(at..at + 4)?.try_into().ok()?);
                at += 4;
                let pass = u32::from_le_bytes(data.get(at..at + 4)?.try_into().ok()?);
                at += 4;
                let spread = f32::from_le_bytes(data.get(at..at + 4)?.try_into().ok()?);
                at += 4;
                let receiver = *data.get(at)?;
                at += 1;
                let _lights = u64::from_le_bytes(data.get(at..at + 8)?.try_into().ok()?);
                at += 8;
                let blocker = *data.get(at)?;
                at += 1;
                let _shadows = u64::from_le_bytes(data.get(at..at + 8)?.try_into().ok()?);
                at += 8;
                let light_flags = u32::from_le_bytes(data.get(at..at + 4)?.try_into().ok()?);
                at += 4;
                let max_bounces = u32::from_le_bytes(data.get(at..at + 4)?.try_into().ok()?);
                at += 4;
                if this_name == name {
                    return Some((
                        flags,
                        light_flags,
                        spread,
                        max_bounces,
                        (u32::from(receiver) << 8) | u32::from(blocker) | pass,
                    ));
                }
            }
            None
        }

        #[test]
        fn p_pc_57_light_entry_balit() -> Result<()> {
            let template = writer::Scene::default().encode(Compression::Raw)?;
            assert!(template.starts_with(b"BLENDER17-01v"));
            let base = Blend::parse(&template)?;
            let glob_old = base.ids("GLOB").next().context("glob")?.old();
            let (sub_at, sub_len) =
                abs_field(&base, glob_old, "subversion").context("glob subversion")?;
            assert!(sub_len == 2 || sub_len == 4);
            let obj = base
                .objects()
                .find(|o| o.object_type == 10)
                .context("light object")?;
            let obj_old = base
                .ids("OB")
                .find(|v| v.old() == obj.old)
                .context("object block")?
                .old();
            let (vis_at, vis_len) = abs_field(&base, obj_old, "visibility_flag")
                .or_else(|_| abs_field(&base, obj_old, "restrictflag"))
                .context("visibility flag")?;
            let light_old = base.lights().next().context("light")?.old;
            let (mode_at, mode_len) = abs_field(&base, light_old, "mode").context("light mode")?;
            assert!(vis_len == 2 || vis_len == 4);
            assert!(mode_len > 0);
            let mut rng = Rng::new(0x57_2002);
            for trial in 0..TRIALS {
                let version = random_version(&mut rng);
                let sub = rng.next() % 60;
                let visibility = rng.next() & 0x3ff;
                let mode = rng.next() & 0xff;
                let mut patched = template.clone();
                patched[13..17].copy_from_slice(format!("{:04}", version.0).as_bytes());
                let sub_bytes = sub.to_le_bytes();
                patched[sub_at..sub_at + sub_len].copy_from_slice(&sub_bytes[..sub_len]);
                patched[vis_at..vis_at + vis_len]
                    .copy_from_slice(&visibility.to_le_bytes()[..vis_len]);
                patched[mode_at..mode_at + mode_len]
                    .copy_from_slice(&mode.to_le_bytes()[..mode_len]);
                let file = Blend::parse(&patched)?;
                let mut scene = Scene::default();
                light_settings::apply(&file, &mut scene);
                let got = scene
                    .assets
                    .0
                    .values()
                    .find(|b| b.starts_with(b"BALIT001"))
                    .and_then(|data| parse_balit(data, "Light"));
                let version = (version.0, i64::from(sub));
                let legacy_shadow = version < (402, 39);
                let (cast_shadow, mis, portal, caustics, max_bounces) =
                    model_light_cycles(version, legacy_shadow, i64::from(mode), &HashMap::new());
                let legacy_visibility = version < (300, 17);
                let mut flags = if legacy_visibility {
                    let mut f = 0u32;
                    // The lamp is invisible to camera rays in old files.
                    f |= 1 << 4 | 2;
                    f
                } else {
                    (visibility >> 9) & 3
                };
                if !cast_shadow {
                    flags |= 4;
                }
                if !mis {
                    flags |= 8;
                }
                let light_flags = u32::from(portal) | (u32::from(caustics) << 1);
                let include = !(flags == 0 && light_flags == 0 && max_bounces == 1024);
                if include {
                    let (f, lf, spread, mb, tail) = got.context("light record")?;
                    assert_eq!(f, flags, "flags seed {trial} version {version:?}");
                    assert_eq!(lf, light_flags, "light flags seed {trial}");
                    assert_eq!(spread, std::f32::consts::PI, "spread seed {trial}");
                    assert_eq!(mb, max_bounces, "max bounces seed {trial}");
                    assert_eq!(tail, 0, "pass/receiver seed {trial}");
                } else {
                    assert!(got.is_none(), "unexpected light record seed {trial}");
                }
            }
            Ok(())
        }

        fn sock(old: u64, name: &str, default: SocketValue, input: bool) -> Socket {
            Socket {
                old,
                identifier: name.into(),
                name: name.into(),
                idname: "NodeSocketFloat".into(),
                type_code: 0,
                flag: 0,
                in_out: if input { 1 } else { 2 },
                is_input: input,
                is_output: !input,
                linked: false,
                default,
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn add_node(
            tree: &mut NodeTree,
            next: &mut (u64, u64),
            idname: &str,
            ins: &[(&str, SocketValue)],
            outs: &[&str],
            custom1: i16,
            custom2: i16,
            flag: i32,
        ) -> usize {
            let id = next.0;
            next.0 += 1;
            let inputs = ins
                .iter()
                .map(|(name, value)| {
                    let old = next.1;
                    next.1 += 1;
                    sock(old, name, value.clone(), true)
                })
                .collect();
            let outputs = outs
                .iter()
                .map(|name| {
                    let old = next.1;
                    next.1 += 1;
                    sock(old, name, SocketValue::None, false)
                })
                .collect();
            let index = tree.nodes.len();
            tree.nodes.push(ShaderNode {
                old: id,
                name: format!("{idname}.{index}"),
                idname: idname.into(),
                label: String::new(),
                node_type: 0,
                identifier: index as i32,
                flag,
                location: [0.; 2],
                width: 0.,
                height: 0.,
                custom1,
                custom2,
                custom3: 0.,
                custom4: 0.,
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
            index
        }

        fn add_link(
            tree: &mut NodeTree,
            next: &mut (u64, u64),
            from: usize,
            out_idx: usize,
            to: usize,
            in_idx: usize,
        ) {
            let old = next.0;
            next.0 += 1;
            let from_node = &tree.nodes[from];
            let to_node = &tree.nodes[to];
            let from_socket = &from_node.outputs[out_idx];
            let to_socket = &to_node.inputs[in_idx];
            let link = NodeLink {
                old,
                from_node: from_node.old,
                to_node: to_node.old,
                from_socket: from_socket.old,
                to_socket: to_socket.old,
                from_node_name: from_node.name.clone(),
                to_node_name: to_node.name.clone(),
                from_socket_name: from_socket.name.clone(),
                to_socket_name: to_socket.name.clone(),
                from_socket_identifier: from_socket.identifier.clone(),
                to_socket_identifier: to_socket.identifier.clone(),
                flag: 0,
                multi_input_index: 0,
                muted: false,
            };
            tree.links.push(link);
        }

        fn mod_node(idname: &str, custom1: i16, custom2: i16) -> Option<String> {
            Some(match idname {
                "ShaderNodeEmission" => "emission".into(),
                "ShaderNodeBlackbody" => "color".into(),
                "ShaderNodeLightPath" => "light_path".into(),
                "ShaderNodeMath" => {
                    let ops = [
                        "add",
                        "subtract",
                        "multiply",
                        "divide",
                        "sine",
                        "cosine",
                        "tangent",
                        "arcsine",
                        "arccosine",
                        "arctangent",
                        "power",
                        "logarithm",
                        "minimum",
                        "maximum",
                        "round",
                        "less_than",
                        "greater_than",
                        "modulo",
                        "absolute",
                        "arctan2",
                        "floor",
                        "ceil",
                        "fraction",
                        "sqrt",
                        "inversesqrt",
                        "sign",
                        "exponent",
                        "radians",
                        "degrees",
                        "sinh",
                        "cosh",
                        "tanh",
                        "trunc",
                        "snap",
                        "wrap",
                        "compare",
                        "multiply_add",
                        "pingpong",
                        "smoothmin",
                        "smoothmax",
                        "floored_modulo",
                    ];
                    format!("math:{}:{}", ops.get(custom1 as usize)?, custom2 != 0)
                }
                "ShaderNodeMapRange" => "map_range:linear:true".into(),
                "ShaderNodeMixShader" => "mix_closure".into(),
                "ShaderNodeLightFalloff" => "light_falloff".into(),
                _ => return None,
            })
        }

        fn mod_type(idname: &str) -> &'static str {
            match idname {
                "ShaderNodeBlackbody" => "color",
                "ShaderNodeEmission" => "emission",
                "ShaderNodeLightPath" => "light_path",
                "ShaderNodeMath" => "math",
                "ShaderNodeMapRange" => "map_range",
                "ShaderNodeMixShader" => "mix_closure",
                "ShaderNodeLightFalloff" => "light_falloff",
                _ => "unknown",
            }
        }

        fn mod_out(idname: &str, idx: usize) -> Option<&'static str> {
            Some(match (idname, idx) {
                ("ShaderNodeEmission", 0) => "emission",
                ("ShaderNodeBlackbody", 0) => "color",
                ("ShaderNodeLightPath", 0) => "ray_length",
                ("ShaderNodeMath", 0) => "value",
                ("ShaderNodeMapRange", 0) => "result",
                ("ShaderNodeMixShader", 0) => "closure",
                ("ShaderNodeLightFalloff", 0) => "quadratic",
                ("ShaderNodeLightFalloff", 1) => "linear",
                ("ShaderNodeLightFalloff", 2) => "constant",
                _ => return None,
            })
        }

        fn mod_in(idname: &str, idx: usize) -> Option<&'static str> {
            Some(match (idname, idx) {
                ("ShaderNodeOutputLight", 0) => "surface",
                ("ShaderNodeEmission", 0) => "color",
                ("ShaderNodeEmission", 1) => "strength",
                ("ShaderNodeMath", 0) => "value1",
                ("ShaderNodeMath", 1) => "value2",
                ("ShaderNodeMath", 2) => "value3",
                ("ShaderNodeMapRange", 0) => "value",
                ("ShaderNodeMapRange", 1) => "from_min",
                ("ShaderNodeMapRange", 2) => "from_max",
                ("ShaderNodeMapRange", 3) => "to_min",
                ("ShaderNodeMapRange", 4) => "to_max",
                ("ShaderNodeMapRange", 5) => "steps",
                ("ShaderNodeMixShader", 0) => "fac",
                ("ShaderNodeMixShader", 1) => "closure1",
                ("ShaderNodeMixShader", 2) => "closure2",
                ("ShaderNodeLightFalloff", 0) => "strength",
                ("ShaderNodeLightFalloff", 1) => "smooth",
                _ => return None,
            })
        }

        fn graph_sig(graph: &MaterialGraph) -> (Vec<String>, Vec<String>) {
            let mut nodes = Vec::new();
            for node in graph.nodes.values() {
                let label = match node.ty {
                    "math" => {
                        let op = match node.params.get("math_type") {
                            Some(GraphValue::Enum(v)) => v.as_str(),
                            _ => "?",
                        };
                        let clamp =
                            matches!(node.params.get("use_clamp"), Some(GraphValue::Bool(true)));
                        format!("math:{op}:{clamp}")
                    }
                    "map_range" => {
                        let range = match node.params.get("range_type") {
                            Some(GraphValue::Enum(v)) => v.as_str(),
                            _ => "?",
                        };
                        let clamp =
                            matches!(node.params.get("clamp"), Some(GraphValue::Bool(true)));
                        format!("map_range:{range}:{clamp}")
                    }
                    other => other.to_string(),
                };
                nodes.push(label);
            }
            nodes.sort();
            let mut links = Vec::new();
            let name = |id: u32| -> String {
                if id == 0 {
                    "output".into()
                } else {
                    graph.nodes[&id].ty.to_string()
                }
            };
            for link in &graph.links {
                links.push(format!(
                    "{}:{}->{}:{}",
                    name(link.src),
                    link.out,
                    name(link.dst),
                    link.inlet
                ));
            }
            links.sort();
            (nodes, links)
        }

        struct Build {
            tree: NodeTree,
            next: (u64, u64),
            nodes: Vec<String>,
            links: Vec<String>,
            unsupported: bool,
        }
        impl Build {
            fn new() -> Self {
                Self {
                    tree: NodeTree {
                        old: 0,
                        name: "LightTree".into(),
                        idname: "ShaderNodeTree".into(),
                        description: String::new(),
                        tree_type: 0,
                        owner_id: 0,
                        nodes: Vec::new(),
                        links: Vec::new(),
                    },
                    next: (0x1000, 0x10000),
                    nodes: Vec::new(),
                    links: Vec::new(),
                    unsupported: false,
                }
            }
            fn node(
                &mut self,
                idname: &str,
                ins: &[(&str, SocketValue)],
                outs: &[&str],
                custom1: i16,
                custom2: i16,
                flag: i32,
            ) -> usize {
                if idname != "ShaderNodeOutputLight" {
                    match mod_node(idname, custom1, custom2) {
                        Some(s) => self.nodes.push(s),
                        None => self.unsupported = true,
                    }
                }
                add_node(
                    &mut self.tree,
                    &mut self.next,
                    idname,
                    ins,
                    outs,
                    custom1,
                    custom2,
                    flag,
                )
            }
            fn link(&mut self, from: usize, out_idx: usize, to: usize, in_idx: usize) {
                let f = &self.tree.nodes[from];
                let t = &self.tree.nodes[to];
                if let (Some(out), Some(inlet)) =
                    (mod_out(&f.idname, out_idx), mod_in(&t.idname, in_idx))
                {
                    let src = mod_type(&f.idname);
                    let dst = if t.idname == "ShaderNodeOutputLight" {
                        "output"
                    } else {
                        mod_type(&t.idname)
                    };
                    self.links.push(format!("{src}:{out}->{dst}:{inlet}"));
                }
                add_link(&mut self.tree, &mut self.next, from, out_idx, to, in_idx);
            }
            fn expected(&self) -> Option<(Vec<String>, Vec<String>)> {
                if self.unsupported {
                    return None;
                }
                let mut nodes = self.nodes.clone();
                let mut links = self.links.clone();
                nodes.sort();
                links.sort();
                Some((nodes, links))
            }
        }

        #[test]
        fn p_pc_57_light_node_graphs() -> Result<()> {
            let template = writer::Scene::default().encode(Compression::Raw)?;
            let file = Blend::parse(&template)?;
            let mut rng = Rng::new(0x57_3001);
            for trial in 0..TRIALS {
                let mut b = Build::new();
                let out = b.node(
                    "ShaderNodeOutputLight",
                    &[("Surface", SocketValue::None)],
                    &[],
                    0,
                    0,
                    64,
                );
                let pattern = rng.next() % 100;
                if pattern < 8 {
                    let unknown = b.node("ShaderNodeUnknown", &[], &["Surface"], 0, 0, 0);
                    b.link(unknown, 0, out, 0);
                } else if pattern < 38 {
                    let emission = b.node(
                        "ShaderNodeEmission",
                        &[
                            ("Color", SocketValue::Color([1.; 4])),
                            ("Strength", SocketValue::Float(1.0)),
                        ],
                        &["Emission"],
                        0,
                        0,
                        0,
                    );
                    if rng.next().is_multiple_of(2) {
                        let temp = 800. + rng.unit() * 11_000.;
                        let bb = b.node(
                            "ShaderNodeBlackbody",
                            &[("Temperature", SocketValue::Float(temp))],
                            &["Color"],
                            0,
                            0,
                            0,
                        );
                        b.link(bb, 0, emission, 0);
                    }
                    match rng.next() % 4 {
                        0 => {}
                        1 => {
                            let math = b.node(
                                "ShaderNodeMath",
                                &[
                                    ("Value", SocketValue::Float(1.)),
                                    ("Value", SocketValue::Float(2.)),
                                    ("Value", SocketValue::Float(0.)),
                                ],
                                &["Value"],
                                [0, 2, 3, 10][(rng.next() % 4) as usize],
                                (rng.next() % 2) as i16,
                                0,
                            );
                            let lp = b.node("ShaderNodeLightPath", &[], &["Ray Length"], 0, 0, 0);
                            b.link(lp, 0, math, 0);
                            b.link(math, 0, emission, 1);
                        }
                        2 => {
                            let mp = b.node(
                                "ShaderNodeMapRange",
                                &[
                                    ("Value", SocketValue::Float(0.5)),
                                    ("From Min", SocketValue::Float(0.)),
                                    ("From Max", SocketValue::Float(1.)),
                                    ("To Min", SocketValue::Float(0.)),
                                    ("To Max", SocketValue::Float(1.)),
                                    ("Steps", SocketValue::Float(4.)),
                                ],
                                &["Result"],
                                0,
                                0,
                                0,
                            );
                            b.link(mp, 0, emission, 1);
                        }
                        _ => {
                            let lf = b.node(
                                "ShaderNodeLightFalloff",
                                &[
                                    ("Strength", SocketValue::Float(100.)),
                                    ("Smooth", SocketValue::Float(0.5)),
                                ],
                                &["Quadratic", "Linear", "Constant"],
                                0,
                                0,
                                0,
                            );
                            let idx = (rng.next() as usize) % 3;
                            b.link(lf, idx, emission, 1);
                        }
                    }
                    b.link(emission, 0, out, 0);
                } else if pattern < 68 {
                    let mix = b.node(
                        "ShaderNodeMixShader",
                        &[
                            ("Fac", SocketValue::Float(0.5)),
                            ("Shader", SocketValue::None),
                            ("Shader", SocketValue::None),
                        ],
                        &["Shader"],
                        0,
                        0,
                        0,
                    );
                    let emission = b.node(
                        "ShaderNodeEmission",
                        &[
                            ("Color", SocketValue::Color([1.; 4])),
                            ("Strength", SocketValue::Float(10.)),
                        ],
                        &["Emission"],
                        0,
                        0,
                        0,
                    );
                    let bb = b.node(
                        "ShaderNodeBlackbody",
                        &[("Temperature", SocketValue::Float(4500.))],
                        &["Color"],
                        0,
                        0,
                        0,
                    );
                    b.link(bb, 0, emission, 0);
                    let mp = b.node(
                        "ShaderNodeMapRange",
                        &[
                            ("Value", SocketValue::Float(0.)),
                            ("From Min", SocketValue::Float(0.)),
                            ("From Max", SocketValue::Float(1.)),
                            ("To Min", SocketValue::Float(0.)),
                            ("To Max", SocketValue::Float(1.)),
                            ("Steps", SocketValue::Float(4.)),
                        ],
                        &["Result"],
                        0,
                        0,
                        0,
                    );
                    let math = b.node(
                        "ShaderNodeMath",
                        &[
                            ("Value", SocketValue::Float(1.)),
                            ("Value", SocketValue::Float(2.)),
                            ("Value", SocketValue::Float(0.)),
                        ],
                        &["Value"],
                        3,
                        0,
                        0,
                    );
                    let lp = b.node("ShaderNodeLightPath", &[], &["Ray Length"], 0, 0, 0);
                    b.link(lp, 0, math, 0);
                    b.link(math, 0, mp, 0);
                    b.link(emission, 0, mix, 1);
                    b.link(mp, 0, mix, 0);
                    b.link(mix, 0, out, 0);
                } else {
                    let emission = b.node(
                        "ShaderNodeEmission",
                        &[
                            ("Color", SocketValue::Color([1.; 4])),
                            ("Strength", SocketValue::Float(1.5)),
                        ],
                        &["Emission"],
                        0,
                        0,
                        0,
                    );
                    let lf = b.node(
                        "ShaderNodeLightFalloff",
                        &[
                            ("Strength", SocketValue::Float(2.0)),
                            ("Smooth", SocketValue::Float(0.)),
                        ],
                        &["Quadratic", "Linear", "Constant"],
                        0,
                        0,
                        0,
                    );
                    let idx = (rng.next() as usize) % 3;
                    b.link(lf, idx, emission, 1);
                    b.link(emission, 0, out, 0);
                }
                let expected = b.expected();
                let mut scene = Scene {
                    provenance: "test\ncycles-v1 x".into(),
                    ..Default::default()
                };
                let got = surface::light_graph(&file, &b.tree, &mut scene, Path::new("."))?;
                match (expected, got) {
                    (None, None) => {}
                    (Some((nodes, links)), Some(graph)) => {
                        let sig = graph_sig(&graph);
                        assert_eq!(sig.0, nodes, "nodes seed {trial}");
                        assert_eq!(sig.1, links, "links seed {trial}");
                    }
                    (expected, got) => panic!(
                        "seed {trial}: expected {} got {}",
                        expected.is_some(),
                        got.is_some()
                    ),
                }
            }
            Ok(())
        }
    }

    // P-PC-59: topology modifiers on generated cages follow the general
    // Blender rules: exact boolean box cuts, the closed-form cube bevel and
    // nearest-point triangle projection.
    mod p_pc_59_topology_modifiers {
        use super::super::super::*;
        use std::collections::HashMap;

        const TRIALS: usize = 1024;
        const BOX: [[u32; 4]; 6] = [
            [0, 3, 2, 1],
            [4, 5, 6, 7],
            [0, 1, 5, 4],
            [1, 2, 6, 5],
            [2, 3, 7, 6],
            [3, 0, 4, 7],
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

        fn unit(next: &mut impl FnMut() -> u32) -> f64 {
            f64::from(next() % 4096) / 4096.
        }

        fn rng_range(next: &mut impl FnMut() -> u32, lo: f64, hi: f64) -> f64 {
            lo + unit(next) * (hi - lo)
        }

        fn box_points(center: [f32; 3], half: [f32; 3]) -> [[f32; 3]; 8] {
            const SIGNS: [[f32; 3]; 8] = [
                [-1., -1., -1.],
                [1., -1., -1.],
                [1., 1., -1.],
                [-1., 1., -1.],
                [-1., -1., 1.],
                [1., -1., 1.],
                [1., 1., 1.],
                [-1., 1., 1.],
            ];
            SIGNS.map(|s| {
                [
                    center[0] + s[0] * half[0],
                    center[1] + s[1] * half[1],
                    center[2] + s[2] * half[2],
                ]
            })
        }

        fn face_area(positions: &[[f32; 3]], face: &[i32]) -> f64 {
            let p = |i: usize| {
                let v = positions[face[i] as usize];
                [f64::from(v[0]), f64::from(v[1]), f64::from(v[2])]
            };
            let origin = p(0);
            let mut sum = [0f64; 3];
            for i in 1..face.len() - 1 {
                let a = p(i);
                let b = p(i + 1);
                let u = [a[0] - origin[0], a[1] - origin[1], a[2] - origin[2]];
                let v = [b[0] - origin[0], b[1] - origin[1], b[2] - origin[2]];
                sum[0] += u[1] * v[2] - u[2] * v[1];
                sum[1] += u[2] * v[0] - u[0] * v[2];
                sum[2] += u[0] * v[1] - u[1] * v[0];
            }
            0.5 * (sum[0] * sum[0] + sum[1] * sum[1] + sum[2] * sum[2]).sqrt()
        }

        fn signed_volume(positions: &[[f32; 3]], faces: &[Vec<u32>]) -> f64 {
            let mut total = 0.;
            for face in faces {
                let a = positions[face[0] as usize];
                let a = [f64::from(a[0]), f64::from(a[1]), f64::from(a[2])];
                for i in 1..face.len() - 1 {
                    let b = positions[face[i] as usize];
                    let c = positions[face[i + 1] as usize];
                    let b = [f64::from(b[0]), f64::from(b[1]), f64::from(b[2])];
                    let c = [f64::from(c[0]), f64::from(c[1]), f64::from(c[2])];
                    total += a[0] * (b[1] * c[2] - b[2] * c[1])
                        + a[1] * (b[2] * c[0] - b[0] * c[2])
                        + a[2] * (b[0] * c[1] - b[1] * c[0]);
                }
            }
            total / 6.
        }

        fn assert_closed(positions: &[[f32; 3]], faces: &[Vec<u32>]) {
            let mut edges: HashMap<(u32, u32), u32> = HashMap::new();
            for face in faces {
                assert!(face.len() >= 3);
                for (i, &a) in face.iter().enumerate() {
                    let b = face[(i + 1) % face.len()];
                    assert!((a as usize) < positions.len());
                    assert!((b as usize) < positions.len());
                    assert_ne!(a, b);
                    *edges.entry((a, b)).or_default() += 1;
                }
            }
            for (&(a, b), &count) in &edges {
                assert_eq!(count, 1);
                assert_eq!(edges.get(&(b, a)), Some(&1));
            }
        }

        fn inter_volume(a_c: [f64; 3], a_h: [f64; 3], b_c: [f64; 3], b_h: [f64; 3]) -> f64 {
            let mut volume = 1.;
            for axis in 0..3 {
                let lo = (a_c[axis] - a_h[axis]).max(b_c[axis] - b_h[axis]);
                let hi = (a_c[axis] + a_h[axis]).min(b_c[axis] + b_h[axis]);
                volume *= (hi - lo).max(0.);
            }
            volume
        }

        #[test]
        fn p_pc_59_boolean_boxes_counts_order_and_volume() -> Result<()> {
            for trial in 0..TRIALS {
                let mut next = rng(trial);
                let mode = trial % 4;
                match mode {
                    0 => {
                        let base_c = [0f32; 3];
                        let base_h = [
                            rng_range(&mut next, 0.7, 1.8) as f32,
                            rng_range(&mut next, 0.7, 1.8) as f32,
                            rng_range(&mut next, 0.7, 1.8) as f32,
                        ];
                        let cutter_h = [
                            rng_range(&mut next, 0.2, 0.5) as f32,
                            rng_range(&mut next, 0.2, 0.5) as f32,
                            rng_range(&mut next, 0.2, 0.5) as f32,
                        ];
                        let offset = base_h[0] + cutter_h[0] + 0.35;
                        let cutter_c = [offset, 0.1, -0.15];
                        let out = boolean::test_box_boolean(2, base_c, base_h, cutter_c, cutter_h)?;
                        let expected_points = box_points(base_c, base_h);
                        assert_eq!(out.positions.len(), 8, "trial {trial}");
                        assert_eq!(out.faces.len(), 6, "trial {trial}");
                        for (got, want) in out.positions.iter().zip(&expected_points) {
                            for k in 0..3 {
                                assert!((got[k] - want[k]).abs() < 1e-4, "trial {trial}");
                            }
                        }
                        let expected: Vec<Vec<u32>> = BOX.iter().map(|f| f.to_vec()).collect();
                        assert_eq!(
                            out.faces, expected,
                            "disjoint difference keeps the input mesh"
                        );
                        assert_closed(&out.positions, &out.faces);
                    }
                    1 => {
                        let base_h = [
                            rng_range(&mut next, 1.5, 2.5) as f32,
                            rng_range(&mut next, 1.5, 2.5) as f32,
                            rng_range(&mut next, 1.5, 2.5) as f32,
                        ];
                        let cutter_h = [
                            rng_range(&mut next, 0.25, 0.7) as f32,
                            rng_range(&mut next, 0.25, 0.7) as f32,
                            rng_range(&mut next, 0.25, 0.7) as f32,
                        ];
                        let room: [f32; 3] =
                            std::array::from_fn(|k| base_h[k] - cutter_h[k] - 0.05);
                        let mut base_c = [0f32; 3];
                        for value in &mut base_c {
                            *value = rng_range(&mut next, -0.6, 0.6) as f32;
                        }
                        let cutter_c: [f32; 3] = std::array::from_fn(|k| {
                            base_c[k]
                                + rng_range(&mut next, -f64::from(room[k]), f64::from(room[k]))
                                    as f32
                        });
                        let out = boolean::test_box_boolean(0, base_c, base_h, cutter_c, cutter_h)?;
                        let expected_points = box_points(cutter_c, cutter_h);
                        assert_eq!(out.positions.len(), 8, "trial {trial}");
                        assert_eq!(out.faces.len(), 6, "trial {trial}");
                        for (got, want) in out.positions.iter().zip(&expected_points) {
                            for k in 0..3 {
                                assert!((got[k] - want[k]).abs() < 1e-4, "trial {trial}");
                            }
                        }
                        let expected: Vec<Vec<u32>> = BOX.iter().map(|f| f.to_vec()).collect();
                        assert_eq!(
                            out.faces, expected,
                            "contained intersection is the cutter cage"
                        );
                        let want_volume = 8.
                            * f64::from(cutter_h[0])
                            * f64::from(cutter_h[1])
                            * f64::from(cutter_h[2]);
                        assert!(
                            (signed_volume(&out.positions, &out.faces) - want_volume).abs()
                                < 1e-4 * want_volume
                        );
                        assert_closed(&out.positions, &out.faces);
                    }
                    2 => {
                        let base_h = [
                            rng_range(&mut next, 0.6, 1.4) as f32,
                            rng_range(&mut next, 0.6, 1.4) as f32,
                            rng_range(&mut next, 0.6, 1.4) as f32,
                        ];
                        let cutter_h = [
                            rng_range(&mut next, 0.6, 1.4) as f32,
                            rng_range(&mut next, 0.6, 1.4) as f32,
                            rng_range(&mut next, 0.6, 1.4) as f32,
                        ];
                        let base_c = [-1.5f32, 0.2, -0.1];
                        let cutter_c = [1.5 + base_h[0] + cutter_h[0], 0.2, -0.1];
                        let out = boolean::test_box_boolean(1, base_c, base_h, cutter_c, cutter_h)?;
                        assert_eq!(out.positions.len(), 16, "trial {trial}");
                        assert_eq!(out.faces.len(), 12, "trial {trial}");
                        assert_closed(&out.positions, &out.faces);
                        for face in &out.faces[..6] {
                            for &index in face {
                                let p = out.positions[index as usize];
                                assert!((p[0] - base_c[0]).abs() <= base_h[0] + 1e-4);
                            }
                        }
                        for face in &out.faces[6..] {
                            for &index in face {
                                let p = out.positions[index as usize];
                                assert!((p[0] - cutter_c[0]).abs() <= cutter_h[0] + 1e-4);
                            }
                        }
                        let want_volume = 8. * f64::from(base_h[0] * base_h[1] * base_h[2])
                            + 8. * f64::from(cutter_h[0] * cutter_h[1] * cutter_h[2]);
                        assert!(
                            (signed_volume(&out.positions, &out.faces) - want_volume).abs()
                                < 1e-4 * want_volume
                        );
                    }
                    _ => {
                        let base_h = [
                            rng_range(&mut next, 0.4, 1.3) as f32,
                            rng_range(&mut next, 0.4, 1.3) as f32,
                            rng_range(&mut next, 0.4, 1.3) as f32,
                        ];
                        let cutter_h = [
                            rng_range(&mut next, 0.4, 1.3) as f32,
                            rng_range(&mut next, 0.4, 1.3) as f32,
                            rng_range(&mut next, 0.4, 1.3) as f32,
                        ];
                        let mut base_c = [0f32; 3];
                        let mut cutter_c = [0f32; 3];
                        for axis in 0..3 {
                            base_c[axis] = rng_range(&mut next, -0.8, 0.8) as f32;
                            cutter_c[axis] = base_c[axis] + rng_range(&mut next, -1.2, 1.2) as f32;
                        }
                        let operation = ((trial / 4) % 3) as u8;
                        let out = boolean::test_box_boolean(
                            operation, base_c, base_h, cutter_c, cutter_h,
                        )?;
                        let bc: [f64; 3] = std::array::from_fn(|k| f64::from(base_c[k]));
                        let bh: [f64; 3] = std::array::from_fn(|k| f64::from(base_h[k]));
                        let cc: [f64; 3] = std::array::from_fn(|k| f64::from(cutter_c[k]));
                        let ch: [f64; 3] = std::array::from_fn(|k| f64::from(cutter_h[k]));
                        let va = 8. * bh[0] * bh[1] * bh[2];
                        let vb = 8. * ch[0] * ch[1] * ch[2];
                        let inter = inter_volume(bc, bh, cc, ch);
                        let want = match operation {
                            0 => inter,
                            1 => va + vb - inter,
                            _ => va - inter,
                        };
                        if want <= 1e-6 || out.faces.is_empty() {
                            assert!(out.faces.is_empty());
                            assert!(want <= 1e-4, "trial {trial} vanished {want}");
                            continue;
                        }
                        assert_closed(&out.positions, &out.faces);
                        let got = signed_volume(&out.positions, &out.faces);
                        assert!(
                            (got - want).abs() <= 2e-4 * want,
                            "trial {trial} op {operation}: got {got} want {want}"
                        );
                        if operation == 0 || operation == 1 {
                            let mut lo = [0f32; 3];
                            let mut hi = [0f32; 3];
                            for axis in 0..3 {
                                let a0 = base_c[axis] - base_h[axis];
                                let a1 = base_c[axis] + base_h[axis];
                                let b0 = cutter_c[axis] - cutter_h[axis];
                                let b1 = cutter_c[axis] + cutter_h[axis];
                                if operation == 0 {
                                    lo[axis] = a0.max(b0);
                                    hi[axis] = a1.min(b1);
                                } else {
                                    lo[axis] = a0.min(b0);
                                    hi[axis] = a1.max(b1);
                                }
                            }
                            for point in &out.positions {
                                for axis in 0..3 {
                                    assert!(point[axis] >= lo[axis] - 1e-4);
                                    assert!(point[axis] <= hi[axis] + 1e-4);
                                }
                            }
                        }
                    }
                }
            }
            Ok(())
        }

        fn cube_mesh(half: [f32; 3]) -> Mesh {
            let points = box_points([0.; 3], half);
            let mut edges: Vec<[i32; 2]> = Vec::new();
            let mut lookup: HashMap<(u32, u32), i32> = HashMap::new();
            let mut corner_verts = Vec::new();
            let mut corner_edges = Vec::new();
            for face in BOX {
                for i in 0..4 {
                    let a = face[i];
                    let b = face[(i + 1) % 4];
                    corner_verts.push(a as i32);
                    let key = (a.min(b), a.max(b));
                    let index = *lookup.entry(key).or_insert_with(|| {
                        let index = edges.len() as i32;
                        edges.push([key.0 as i32, key.1 as i32]);
                        index
                    });
                    corner_edges.push(index);
                }
            }
            Mesh {
                positions: points.to_vec(),
                edges,
                corner_verts,
                corner_edges,
                face_offsets: (0..=6).map(|i| i * 4).collect(),
                material_indices: vec![0; 6],
                sharp_face: vec![false; 6],
                ..Default::default()
            }
        }

        fn bevel_params(width: f32, segments: usize, limit: bm_bevel::Limit) -> bm_bevel::Params {
            bm_bevel::Params {
                offset: width,
                offset_type: bm_bevel::OffsetType::Offset,
                seg: segments,
                profile: 0.5,
                limit,
                limit_offset: true,
                loop_slide: true,
                mat_nr: -1,
                miter_outer: bm_bevel::Miter::Sharp,
                miter_inner: bm_bevel::Miter::Sharp,
                spread: 0.1,
            }
        }

        #[test]
        fn p_pc_59_bevel_single_segment_rounded_box_and_angle_identity() -> Result<()> {
            for trial in 0..TRIALS {
                let mut next = rng(trial);
                let half = [
                    rng_range(&mut next, 0.6, 2.2) as f32,
                    rng_range(&mut next, 0.6, 2.2) as f32,
                    rng_range(&mut next, 0.6, 2.2) as f32,
                ];
                let min_dim = half[0].min(half[1]).min(half[2]);
                let width = rng_range(&mut next, 0.04, 0.32 * f64::from(min_dim)) as f32;
                let mesh = cube_mesh(half);
                let mut remaining = usize::MAX;
                if trial % 2 == 0 {
                    let params = bevel_params(width, 1, bm_bevel::Limit::None);
                    let out = bm_bevel::apply(&mesh, &params, None, None, 0, &mut remaining)
                        .context("single-segment bevel")?;
                    assert_eq!(out.positions.len(), 24, "trial {trial}");
                    assert_eq!(out.face_count(), 26, "trial {trial}");
                    let mut tris = 0;
                    let mut quads = 0;
                    let mut area = 0.;
                    for face in 0..out.face_count() {
                        let verts = out.face_verts(face).context("face")?;
                        match verts.len() {
                            3 => tris += 1,
                            4 => quads += 1,
                            other => panic!("unexpected face len {other}"),
                        }
                        area += face_area(&out.positions, verts);
                    }
                    assert_eq!((tris, quads), (8, 18), "trial {trial}");
                    let w = f64::from(width);
                    let h: [f64; 3] = std::array::from_fn(|k| f64::from(half[k]));
                    let inner: [f64; 3] = h.map(|x| x - w);
                    for point in &out.positions {
                        let p: [f64; 3] = std::array::from_fn(|k| f64::from(point[k]));
                        let mut dist_sq = 0.;
                        for axis in 0..3 {
                            assert!(p[axis].abs() <= h[axis] + 1e-4);
                            let clamped = p[axis].clamp(-inner[axis], inner[axis]);
                            let d = p[axis] - clamped;
                            dist_sq += d * d;
                        }
                        assert!(
                            (dist_sq.sqrt() - w).abs()
                                < 2e-4 * h.iter().fold(1f64, |a, &b| a.max(b)),
                            "trial {trial}: point {p:?} not at distance {w} from the inner box"
                        );
                    }
                    let base_area = 8.
                        * ((h[1] - w) * (h[2] - w)
                            + (h[0] - w) * (h[2] - w)
                            + (h[0] - w) * (h[1] - w));
                    let edge_area = 8. * 2f64.sqrt() * w * ((h[0] - w) + (h[1] - w) + (h[2] - w));
                    let corner_area = 4. * 3f64.sqrt() * w * w;
                    let expected = base_area + edge_area + corner_area;
                    assert!(
                        (area - expected).abs() < 2e-4 * expected,
                        "trial {trial}: area {area} expected {expected}"
                    );
                    assert!(
                        signed_volume(&out.positions, &{
                            (0..out.face_count())
                                .map(|f| {
                                    out.face_verts(f)
                                        .map(|v| v.iter().map(|&i| i as u32).collect::<Vec<_>>())
                                        .unwrap_or_default()
                                })
                                .collect::<Vec<_>>()
                        }) > 0.
                    );
                } else {
                    let angle = rng_range(&mut next, 1.65, 3.0) as f32;
                    let params = bevel_params(width, 1, bm_bevel::Limit::Angle(angle));
                    let out = bm_bevel::apply(&mesh, &params, None, None, 0, &mut remaining)
                        .context("angle-limited identity bevel")?;
                    assert_eq!(out.positions, mesh.positions, "trial {trial}");
                    assert_eq!(out.corner_verts, mesh.corner_verts, "trial {trial}");
                    assert_eq!(out.face_offsets, mesh.face_offsets, "trial {trial}");
                    assert_eq!(out.corner_edges, mesh.corner_edges, "trial {trial}");
                }
            }
            Ok(())
        }

        fn closest_model(q: Vec3, a: Vec3, b: Vec3, c: Vec3) -> (Vec3, f32) {
            let normal = (b - a).cross(c - a);
            let len_sq = normal.length_squared();
            if len_sq > 1e-20 {
                let p = q - normal * ((q - a).dot(normal) / len_sq);
                let v0 = b - a;
                let v1 = c - a;
                let v2 = p - a;
                let d00 = v0.dot(v0);
                let d01 = v0.dot(v1);
                let d11 = v1.dot(v1);
                let denom = d00 * d11 - d01 * d01;
                if denom > 1e-20 {
                    let d20 = v2.dot(v0);
                    let d21 = v2.dot(v1);
                    let v = (d11 * d20 - d01 * d21) / denom;
                    let w = (d00 * d21 - d01 * d20) / denom;
                    let u = 1. - v - w;
                    if u >= -1e-6 && v >= -1e-6 && w >= -1e-6 {
                        return (p, (q - p).length_squared());
                    }
                }
            }
            let segment = |u: Vec3, v: Vec3| {
                let d = v - u;
                let t = ((q - u).dot(d) / d.length_squared().max(1e-30)).clamp(0., 1.);
                let p = u + d * t;
                (p, (q - p).length_squared())
            };
            let candidates = [segment(a, b), segment(b, c), segment(c, a)];
            let mut best = candidates[0];
            for candidate in candidates.into_iter().skip(1) {
                if candidate.1 < best.1 {
                    best = candidate;
                }
            }
            best
        }

        fn random_point(next: &mut impl FnMut() -> u32) -> Vec3 {
            Vec3::new(
                rng_range(next, -4., 4.) as f32,
                rng_range(next, -4., 4.) as f32,
                rng_range(next, -4., 4.) as f32,
            )
        }

        #[test]
        fn p_pc_59_shrinkwrap_projection_matches_brute_closest_point() -> Result<()> {
            for trial in 0..TRIALS {
                let mut next = rng(trial);
                let (a, b, c, q) = loop {
                    let a = random_point(&mut next);
                    let b = random_point(&mut next);
                    let c = random_point(&mut next);
                    let q = random_point(&mut next);
                    if (b - a).cross(c - a).length_squared() > 1e-3 {
                        break (a, b, c, q);
                    }
                };
                let (hit, bary, dist_sq) = shrinkwrap_geometry::test_closest_on_tri(q, a, b, c);
                let (want_hit, want_dist) = closest_model(q, a, b, c);
                assert!(
                    (hit - want_hit).length() < 2e-4,
                    "trial {trial}: {hit} vs {want_hit}"
                );
                assert!(
                    (dist_sq - want_dist).abs() < 3e-4,
                    "trial {trial}: dist {dist_sq} vs {want_dist}"
                );
                assert!(
                    (bary[0] + bary[1] + bary[2] - 1.).abs() < 1e-5,
                    "trial {trial}"
                );
                assert!(bary.iter().all(|&w| w >= -1e-4), "trial {trial}");
            }
            Ok(())
        }
    }

    // P-PC-62: particle instances use Blender's dupli matrix and member
    // pick rules, and particle-system modifiers pass the emitter mesh
    // through unchanged.
    mod p_pc_62_particle_instances {
        use super::super::super::*;
        use crate::blend_bridge::eval::particle_geometry;
        use ba_blend::mesh::Mesh as Cage;
        use ba_blend::scene::ModifierSummary;
        use glam::{Mat4, Quat, Vec3, Vec4};

        const TRIALS: usize = 1024;
        const ROTATE_OB: i64 = 1 << 7;
        const NO_SCALE_OB: i64 = 1 << 16;
        const GLOBAL_OB: i64 = 1 << 1;
        const WHOLE_GR: i64 = 1 << 14;
        const RAND_GR: i64 = 1 << 10;
        const TRAND: i64 = 1 << 7;
        const EDISTR: i64 = 1 << 8;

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

        fn signed(next: &mut impl FnMut() -> u32) -> f32 {
            unit(next) * 4. - 2.
        }

        fn random_world(next: &mut impl FnMut() -> u32) -> Mat4 {
            let axis = Vec3::new(signed(next), signed(next), signed(next)).normalize_or_zero();
            let axis = if axis.length_squared() < 1e-6 {
                Vec3::Y
            } else {
                axis
            };
            let rotation = Quat::from_axis_angle(axis, signed(next) * 2.);
            let scale = Vec3::new(
                0.2 + unit(next) * 2.,
                0.2 + unit(next) * 2.,
                0.2 + unit(next) * 2.,
            );
            Mat4::from_scale_rotation_translation(
                scale,
                rotation,
                Vec3::new(signed(next) * 8., signed(next) * 8., signed(next) * 8.),
            )
        }

        // Closed-form basis for Blender vec_to_quat(-X, OB_POSY, OB_POSZ).
        fn model_default_basis() -> Mat4 {
            Mat4::from_quat(Quat::from_axis_angle(Vec3::Z, -std::f32::consts::FRAC_PI_2))
        }

        fn model_dupli_matrix(
            pamat: Mat4,
            world: Mat4,
            draw: i64,
            size: f32,
            path_scale: f32,
            offset: Option<[f32; 3]>,
        ) -> Mat4 {
            let factor = size * path_scale;
            let mut matrix = if draw & WHOLE_GR != 0 && offset.is_some() {
                let offset = offset.unwrap_or([0.; 3]);
                let mut member = world;
                member.w_axis = Vec4::new(
                    member.w_axis.x - offset[0],
                    member.w_axis.y - offset[1],
                    member.w_axis.z - offset[2],
                    1.,
                );
                let columns = member.to_cols_array();
                let mut rows = [[0f32; 4]; 4];
                for r in 0..4 {
                    for c in 0..4 {
                        rows[r][c] = columns[c * 4 + r];
                    }
                }
                for row in rows.iter_mut().take(3) {
                    for cell in row.iter_mut() {
                        *cell *= factor;
                    }
                }
                let mut out = [0f32; 16];
                for r in 0..4 {
                    for c in 0..4 {
                        out[c * 4 + r] = rows[r][c];
                    }
                }
                pamat * Mat4::from_cols_array(&out)
            } else {
                let scale = Vec3::new(
                    world.x_axis.truncate().length(),
                    world.y_axis.truncate().length(),
                    world.z_axis.truncate().length(),
                );
                let mut obmat = world;
                obmat.w_axis = Vec4::new(0., 0., 0., 1.);
                if draw & ROTATE_OB == 0 {
                    let mut basis = model_default_basis();
                    if draw & NO_SCALE_OB == 0 {
                        basis *= Mat4::from_scale(scale);
                    }
                    obmat = basis;
                } else if draw & NO_SCALE_OB != 0 {
                    let inv = Vec3::new(1. / scale.x, 1. / scale.y, 1. / scale.z);
                    obmat *= Mat4::from_scale(inv);
                }
                let mut tmat = pamat * obmat;
                tmat.x_axis *= factor;
                tmat.y_axis *= factor;
                tmat.z_axis *= factor;
                tmat.w_axis.w = 1.;
                if draw & GLOBAL_OB != 0 {
                    let t = world.w_axis.truncate();
                    tmat.w_axis.x += t.x;
                    tmat.w_axis.y += t.y;
                    tmat.w_axis.z += t.z;
                }
                tmat
            };
            matrix.w_axis.w = 1.;
            matrix
        }

        #[test]
        fn p_pc_62_dupli_matrix_and_member_pick() -> Result<()> {
            let mut checked_pick = 0;
            for trial in 0..TRIALS {
                let mut next = rng(trial);
                let proto = random_world(&mut next);
                let translation = proto.w_axis.truncate();
                let pamat = random_world(&mut next);
                let size = 0.05 + unit(&mut next);
                let path_scale = 0.1 + unit(&mut next) * 2.;
                let whole = next().is_multiple_of(2);
                let mut draw = 0i64;
                if whole {
                    draw |= WHOLE_GR;
                }
                if next().is_multiple_of(2) {
                    draw |= ROTATE_OB;
                }
                if next().is_multiple_of(2) {
                    draw |= NO_SCALE_OB;
                }
                if next().is_multiple_of(2) {
                    draw |= GLOBAL_OB;
                }
                let offset = whole.then(|| {
                    [
                        signed(&mut next) * 5.,
                        signed(&mut next) * 5.,
                        signed(&mut next) * 5.,
                    ]
                });
                let got = particle_geometry::place_instance_matrix(
                    pamat,
                    proto,
                    translation,
                    1,
                    2,
                    draw,
                    size,
                    path_scale,
                    offset,
                );
                let want = model_dupli_matrix(pamat, proto, draw, size, path_scale, offset);
                let err = got
                    .to_cols_array()
                    .into_iter()
                    .zip(want.to_cols_array())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max);
                ensure!(
                    err < 2e-4,
                    "trial {trial}: dupli matrix differs by {err}: got {got:?} want {want:?}"
                );

                let len = 1 + (next() as usize % 16);
                let rand_pick = next().is_multiple_of(2);
                let pick_draw = if rand_pick { RAND_GR } else { 0 };
                let seed = next();
                let mut native_rng =
                    particle_geometry::Rng::new_srandom(31415926u32.wrapping_add(seed));
                let mut mirror_rng =
                    particle_geometry::Rng::new_srandom(31415926u32.wrapping_add(seed));
                for index in 0..8usize {
                    let got_pick =
                        particle_geometry::member_pick(pick_draw, index, len, &mut native_rng);
                    let replay =
                        particle_geometry::member_pick(pick_draw, index, len, &mut mirror_rng);
                    ensure!(
                        got_pick < len && got_pick == replay,
                        "trial {trial}: pick replay"
                    );
                    if rand_pick {
                        checked_pick += 1;
                    } else {
                        ensure!(
                            got_pick == index % len,
                            "trial {trial}: deterministic member pick"
                        );
                    }
                }
            }
            ensure!(checked_pick > 0);
            Ok(())
        }

        fn model_faces(
            cage: &Cage,
            totpart: usize,
            from: i64,
            flag: i64,
            seed: i64,
            virtual_parents: bool,
        ) -> Option<Vec<usize>> {
            let count = cage.face_count();
            if count == 0 || totpart == 0 || !matches!(from, 1 | 2) {
                return None;
            }
            let mut weight = vec![0f32; count];
            if flag & EDISTR != 0 {
                let mut total = 0f32;
                for (face, slot) in weight.iter_mut().enumerate() {
                    let verts = cage.face_verts(face)?;
                    let mut n = [0f32; 3];
                    let mut prev = cage.positions[*verts.last()? as usize];
                    for &i in verts {
                        let curr = cage.positions[i as usize];
                        n[0] += (prev[1] - curr[1]) * (prev[2] + curr[2]);
                        n[1] += (prev[2] - curr[2]) * (prev[0] + curr[0]);
                        n[2] += (prev[0] - curr[0]) * (prev[1] + curr[1]);
                        prev = curr;
                    }
                    *slot = 0.5 * (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                    total += *slot;
                }
                for w in &mut weight {
                    *w /= total;
                }
            } else {
                weight.fill(1. / count.min(totpart) as f32);
            }
            let sum_total: f32 = weight.iter().copied().filter(|&w| w > 0.).sum();
            let mut accum = 0f32;
            let mut positive = Vec::new();
            for (face, &w) in weight.iter().enumerate() {
                if w > 0. {
                    accum += w / sum_total;
                    positive.push((face, accum));
                }
            }
            let mut rng =
                particle_geometry::Rng::new_srandom(31415926u32.wrapping_add(seed as u32));
            let mut element = Vec::with_capacity(totpart);
            if flag & TRAND != 0 {
                for _ in 0..totpart {
                    let pos = rng.float() * positive.last()?.1;
                    let face = positive
                        .iter()
                        .find(|&&(_, end)| end >= pos)
                        .map(|&(face, _)| face)?;
                    element.push(face);
                }
            } else {
                let step = if totpart < 2 {
                    0.5f64
                } else {
                    1. / totpart as f64
                };
                let mut pos = if totpart < positive.len() {
                    0.5 / positive.len() as f64
                } else {
                    step * 0.5
                };
                for _ in 0..totpart {
                    let face = positive
                        .iter()
                        .find(|&&(_, end)| pos <= f64::from(end))
                        .map(|&(face, _)| face)
                        .unwrap_or(positive.last()?.0);
                    element.push(face);
                    pos += step;
                }
            }
            if !virtual_parents {
                element.sort_unstable();
            }
            Some(element)
        }

        fn sample_cage(next: &mut impl FnMut() -> u32, faces: usize) -> Cage {
            let mut positions = Vec::new();
            let mut corner_verts = Vec::new();
            let mut face_offsets = vec![0];
            for face in 0..faces {
                let n = if face % 3 == 0 { 3 } else { 4 };
                let base = positions.len() as i32;
                for _ in 0..n {
                    positions.push([signed(next), signed(next), signed(next) * 0.3]);
                }
                corner_verts.extend(base..base + n);
                face_offsets.push(corner_verts.len() as i32);
            }
            Cage {
                positions,
                corner_verts,
                face_offsets,
                sharp_face: vec![false; faces],
                ..Cage::default()
            }
        }

        fn modifier(next: &mut impl FnMut() -> u32, old: u64) -> ModifierSummary {
            let kinds = [
                "MIRROR",
                "SUBSURF",
                "SOLIDIFY",
                "PARTICLE_SYSTEM",
                "PARTICLE_SYSTEM",
                "COLLISION",
                "BEVEL",
            ];
            let kind = kinds[next() as usize % kinds.len()].to_string();
            ModifierSummary {
                old,
                name: String::new(),
                kind: kind.clone(),
                ty: kind,
                type_id: 19,
                mode: 0,
                enabled: true,
                show_viewport: next().is_multiple_of(2),
                show_render: !next().is_multiple_of(4),
                show_in_editmode: false,
                show_on_cage: false,
                persistent_uid: 0,
                error: String::new(),
                target: None,
                node_group: None,
                levels: None,
                render_levels: None,
                simple: false,
                count: None,
                width: None,
                segments: None,
                thickness: None,
                offset: None,
                axes: None,
                clipping: false,
            }
        }

        #[test]
        fn p_pc_62_face_distribution_and_pass_through() -> Result<()> {
            for trial in 0..TRIALS {
                let mut next = rng(trial + 17);
                let faces = 1 + (next() as usize % 24);
                let cage = sample_cage(&mut next, faces);
                let totpart = 1 + next() as usize % 400;
                let from = if next().is_multiple_of(3) { 2 } else { 1 };
                let mut flag = 0;
                if next().is_multiple_of(2) {
                    flag |= TRAND;
                }
                if next().is_multiple_of(2) {
                    flag |= EDISTR;
                }
                let seed = next() as i64;
                let virtual_parents = next().is_multiple_of(4);
                let got = particle_geometry::distribution_faces_core(
                    &cage,
                    totpart,
                    from,
                    flag,
                    seed,
                    virtual_parents,
                );
                let want = model_faces(&cage, totpart, from, flag, seed, virtual_parents);
                ensure!(
                    got == want,
                    "trial {trial}: face distribution differs: got {got:?} want {want:?}"
                );

                let count = 1 + (next() as usize % 12);
                let mut mods = Vec::new();
                for i in 0..count {
                    mods.push(modifier(&mut next, i as u64 + 1));
                }
                let without_particles: Vec<_> = mods
                    .iter()
                    .filter(|m| m.kind != "PARTICLE_SYSTEM")
                    .cloned()
                    .collect();
                let native: Vec<u64> = mods
                    .iter()
                    .filter(|m| m.show_render && !crate::blend_bridge::eval::skip_in_stack(&m.kind))
                    .map(|m| m.old)
                    .collect();
                let model: Vec<u64> = without_particles
                    .iter()
                    .filter(|m| m.show_render && m.kind != "COLLISION")
                    .map(|m| m.old)
                    .collect();
                ensure!(
                    native == model,
                    "trial {trial}: particle stack pass-through differs: {native:?} vs {model:?}"
                );
                let stripped_native: Vec<u64> = without_particles
                    .iter()
                    .filter(|m| m.show_render && !crate::blend_bridge::eval::skip_in_stack(&m.kind))
                    .map(|m| m.old)
                    .collect();
                ensure!(
                    native == stripped_native,
                    "trial {trial}: removing particle modifiers changed the evaluated stack"
                );
            }
            Ok(())
        }
    }

    // P-PC-65: deform modifiers follow Blender's Smooth edge averaging and
    // Curve frame construction on generated cages and poses.
    mod p_pc_65_deform_modifiers {
        use super::super::super::*;
        use std::collections::HashMap;

        const TRIALS: usize = 1024;
        const EVAL: &[u8] = include_bytes!("../../crates/ba-core/tests/fixtures/eval/eval.blend");
        const SMOOTH: u64 = 0x7c10_0000;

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

        fn range(next: &mut impl FnMut() -> u32, lo: f64, hi: f64) -> f64 {
            lo + (hi - lo) * unit(next)
        }

        fn fixture() -> Result<Vec<u8>> {
            let dna = Blend::parse(EVAL)?;
            let end = dna.as_bytes().len() - dna.header().block_size();
            let mut bytes = dna.as_bytes()[..end].to_vec();
            let sdna = dna
                .dna()
                .find("SmoothModifierData")
                .context("SmoothModifierData")?;
            let size = dna.dna().structure(sdna).context("structure")?.size;
            let head = ba_blend::Block {
                code: *b"DATA",
                old: SMOOTH,
                sdna,
                count: 1,
                len: size,
                start: 0,
            };
            bytes.extend(head.encode(dna.header())?);
            bytes.resize(bytes.len() + size, 0);
            bytes.extend(&dna.as_bytes()[end..]);
            Ok(bytes)
        }

        // Independent model of MOD_smooth.cc: edge midpoints averaged per
        // vertex, repeated `repeat` times, with bl_x/y/z gating and fac_orig.
        fn smooth_model(
            positions: &[[f64; 3]],
            faces: &[Vec<usize>],
            fac: f64,
            repeat: usize,
            axes: [bool; 3],
        ) -> Vec<[f64; 3]> {
            let mut out = positions.to_vec();
            let mut edges = Vec::new();
            let mut seen = HashMap::new();
            for face in faces {
                for (i, &a) in face.iter().enumerate() {
                    let b = face[(i + 1) % face.len()];
                    let key = (a.min(b), a.max(b));
                    if seen.insert(key, ()).is_none() {
                        edges.push([a, b]);
                    }
                }
            }
            for _ in 0..repeat {
                let mut accum = vec![[0.0f64; 3]; out.len()];
                let mut counts = vec![0usize; out.len()];
                for &[a, b] in &edges {
                    let mid: [f64; 3] = std::array::from_fn(|k| 0.5 * (out[a][k] + out[b][k]));
                    for k in 0..3 {
                        accum[a][k] += mid[k];
                        accum[b][k] += mid[k];
                    }
                    counts[a] += 1;
                    counts[b] += 1;
                }
                for v in 0..out.len() {
                    let avg: [f64; 3] = if counts[v] > 0 {
                        std::array::from_fn(|k| accum[v][k] / counts[v] as f64)
                    } else {
                        [0.0; 3]
                    };
                    let f_new = fac;
                    let f_orig = 1.0 - f_new;
                    for k in 0..3 {
                        if axes[k] {
                            out[v][k] = f_orig * out[v][k] + f_new * avg[k];
                        }
                    }
                }
            }
            out
        }

        #[test]
        fn p_pc_65_smooth_modifier_matches_blender() -> Result<()> {
            let bytes = fixture()?;
            let mut file = Blend::from_reader(bytes.as_slice(), 64 << 20)?;
            let owner = file.objects().next().context("fixture object")?;
            let field_offsets = {
                let raw = file.get(SMOOTH).context("smooth")?;
                let mut offsets = Vec::new();
                for name in ["fac", "flag", "repeat", "defgrp_name"] {
                    let field = raw.field(name).with_context(|| name.to_string())?;
                    offsets.push((field.offset(), field.bytes().len()));
                }
                offsets
            };
            let mut exercised = 0usize;
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let nx = 2 + (next() % 3) as usize;
                let ny = 2 + (next() % 2) as usize;
                let mut positions = Vec::new();
                for y in 0..ny {
                    for x in 0..nx {
                        let _ = (x, y);
                        positions.push([
                            range(&mut next, -2., 2.) as f32,
                            range(&mut next, -2., 2.) as f32,
                            range(&mut next, -2., 2.) as f32,
                        ]);
                    }
                }
                // One isolated vertex exercises the zero-incidence branch.
                positions.push([
                    range(&mut next, -2., 2.) as f32,
                    range(&mut next, -2., 2.) as f32,
                    range(&mut next, -2., 2.) as f32,
                ]);
                let mut faces = Vec::new();
                for y in 0..ny - 1 {
                    for x in 0..nx - 1 {
                        let a = y * nx + x;
                        faces.push(vec![a, a + 1, a + nx + 1, a + nx]);
                    }
                }
                let fac = if seed % 37 == 0 {
                    0.0
                } else {
                    range(&mut next, -0.9, 0.9) as f32
                };
                let repeat = 1 + (next() % 4) as i64;
                let bits = 1 + (next() % 7) as i64;
                let flag = bits;
                {
                    let data = file.data_mut(SMOOTH)?;
                    let put = |data: &mut [u8], slot: usize, value: &[u8]| {
                        let (off, len) = field_offsets[slot];
                        data[off..off + len].fill(0);
                        let n = len.min(value.len());
                        data[off..off + n].copy_from_slice(&value[..n]);
                    };
                    put(data, 0, &fac.to_le_bytes());
                    put(data, 1, &(flag as i16).to_le_bytes());
                    put(data, 2, &(repeat as i16).to_le_bytes());
                    put(data, 3, &[0u8; 64]);
                }
                let raw = file.get(SMOOTH).context("smooth")?;
                let mut mesh = Mesh {
                    positions: positions.clone(),
                    face_offsets: vec![0],
                    ..Mesh::default()
                };
                for face in &faces {
                    mesh.corner_verts.extend(face.iter().map(|&v| v as i32));
                    mesh.face_offsets.push(mesh.corner_verts.len() as i32);
                }
                let output = super::super::super::smooth_modifier::apply(raw, &owner, &file, &mesh)
                    .context("smooth apply")?;
                let axes = [flag & 2 != 0, flag & 4 != 0, flag & 8 != 0];
                let model = smooth_model(
                    &positions
                        .iter()
                        .map(|p| p.map(f64::from))
                        .collect::<Vec<_>>(),
                    &faces,
                    f64::from(fac),
                    repeat as usize,
                    axes,
                );
                assert_eq!(output.positions.len(), model.len(), "seed {seed}");
                for (v, (got, want)) in output.positions.iter().zip(&model).enumerate() {
                    for k in 0..3 {
                        assert!(
                            (f64::from(got[k]) - want[k]).abs() <= 1e-4,
                            "seed {seed} vertex {v} axis {k}: {} vs {}",
                            got[k],
                            want[k]
                        );
                    }
                }
                if fac != 0.0 && bits != 0 {
                    exercised += 1;
                }
            }
            assert!(exercised > TRIALS / 2);
            Ok(())
        }

        // mul_qt_qtqt followed by quat_apply_track in Blender's order.
        fn quat_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
            [
                a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
                a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
                a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
                a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
            ]
        }

        fn track_table(axis: usize) -> [f64; 4] {
            let h = std::f64::consts::FRAC_1_SQRT_2;
            match axis {
                0 => [h, 0., -h, 0.],
                1 => [0.5, 0.5, 0.5, 0.5],
                2 => [h, 0., 0., h],
                3 => [h, 0., h, 0.],
                4 => [0.5, -0.5, -0.5, 0.5],
                5 => [0., h, h, 0.],
                _ => unreachable!(),
            }
        }

        fn curve_frame_model(
            axis: usize,
            local: [f64; 3],
            point: [f64; 3],
            quat: [f64; 4],
            radius: f64,
        ) -> [f64; 3] {
            // quat_apply_track: multiply by the axis track, then the up-axis
            // correction when upflag differs from (2 - axis) >> 1, with
            // upflag = ELEM(axis, 0, 2) ? 1 : 0.
            let mut q = quat_mul(quat, track_table(axis));
            let mut a = if axis > 2 { axis - 3 } else { axis };
            let upflag = if axis == 0 || axis == 2 { 1 } else { 0 };
            if upflag != ((2 - a as i64) >> 1) {
                let h = std::f64::consts::FRAC_1_SQRT_2;
                let mut q_up = [h, 0., 0., 0.];
                q_up[a + 1] = if a == 1 { h } else { -h };
                q = quat_mul(q, q_up);
            }
            a = if axis > 2 { axis - 3 } else { axis };
            let _ = a;
            let inv = 1.0 / (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
            let q = q.map(|x| x * inv);
            // vec_apply_track then zero the axis component and scale radius.
            let mut d = local;
            let t = local;
            match axis {
                0 | 3 => {
                    d[1] = t[2];
                    d[2] = -t[1];
                }
                1 => {}
                2 => {}
                4 => {
                    d[0] = -t[2];
                    d[2] = t[0];
                }
                5 => {
                    d[0] = -t[0];
                    d[1] = -t[1];
                }
                _ => unreachable!(),
            }
            d[axis % 3] = 0.0;
            for x in &mut d {
                *x *= radius;
            }
            // mul_qt_v3
            let (w, x, y, z) = (q[0], q[1], q[2], q[3]);
            let cross = |a: [f64; 3], b: [f64; 3]| {
                [
                    a[1] * b[2] - a[2] * b[1],
                    a[2] * b[0] - a[0] * b[2],
                    a[0] * b[1] - a[1] * b[0],
                ]
            };
            let v = [d[0], d[1], d[2]];
            let qv = [x, y, z];
            let t1 = cross(qv, v);
            let t2 = cross(qv, t1);
            let rotated = [
                v[0] + 2.0 * (w * t1[0] + t2[0]),
                v[1] + 2.0 * (w * t1[1] + t2[1]),
                v[2] + 2.0 * (w * t1[2] + t2[2]),
            ];
            [
                point[0] + rotated[0],
                point[1] + rotated[1],
                point[2] + rotated[2],
            ]
        }

        #[test]
        fn p_pc_65_curve_deform_frames_match_blender() -> Result<()> {
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let axis = seed % 6;
                let local = [
                    range(&mut next, -3., 3.),
                    range(&mut next, -3., 3.),
                    range(&mut next, -3., 3.),
                ];
                let point = [
                    range(&mut next, -3., 3.),
                    range(&mut next, -3., 3.),
                    range(&mut next, -3., 3.),
                ];
                let mut q = [0.0f64; 4];
                for x in &mut q {
                    *x = range(&mut next, -1., 1.);
                }
                let len = q.iter().map(|x| x * x).sum::<f64>().sqrt();
                for x in &mut q {
                    *x /= len;
                }
                let radius = range(&mut next, 0.1, 2.0);
                let got = super::super::super::curve_geometry::deform_local(
                    axis,
                    local.map(|x| x as f32),
                    point.map(|x| x as f32),
                    q.map(|x| x as f32),
                    radius as f32,
                )
                .context("curve frame")?;
                let want = curve_frame_model(axis, local, point, q, radius);
                for k in 0..3 {
                    assert!(
                        (f64::from(got[k]) - want[k]).abs() <= 1e-4,
                        "seed {seed} axis {axis} component {k}: {} vs {}",
                        got[k],
                        want[k]
                    );
                }
            }
            assert!(
                super::super::super::curve_geometry::deform_local(6, [0.; 3], [0.; 3], [1.; 4], 1.)
                    .is_none()
            );
            Ok(())
        }
    }

    // P-PC-60: generated skinning in the armature/mesh bind space, bone
    // chains with constraints and driven influences, and saved pose matrices
    // only where every evaluated stage keeps the saved value.
    mod p_pc_60_rig_stacks {
        use super::super::super::*;
        use ba_anim::action::Values;
        use ba_anim::pose::PosePlan;
        use ba_anim::pose_order::{Link, Saved};
        use ba_blend::pose::{COPY_LOCATION, Constraint, Pose, PoseChannel};
        use ba_blend::rig::{Armature as Skeleton, Bone};
        use ba_geonodes_gpu::{Armature, Engine, Topology};
        use glam::{DMat4, EulerRot, Mat4, Quat, Vec3};
        const TRIALS: usize = 1024;
        const OBJECT: u64 = 11;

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

        fn range(next: &mut impl FnMut() -> u32, lo: f64, hi: f64) -> f64 {
            lo + (hi - lo) * unit(next)
        }

        fn transform(next: &mut impl FnMut() -> u32) -> Mat4 {
            let rotation = Quat::from_euler(
                EulerRot::ZYX,
                range(next, -3., 3.) as f32,
                range(next, -1.4, 1.4) as f32,
                range(next, -3., 3.) as f32,
            );
            let scale = Vec3::new(
                range(next, 0.4, 2.0) as f32,
                range(next, 0.4, 2.0) as f32,
                range(next, 0.4, 2.0) as f32,
            );
            let location = Vec3::new(
                range(next, -2., 2.) as f32,
                range(next, -2., 2.) as f32,
                range(next, -2., 2.) as f32,
            );
            Mat4::from_scale_rotation_translation(scale, rotation, location)
        }

        fn point(m: DMat4, p: [f64; 3]) -> [f64; 3] {
            let x = m.x_axis.truncate();
            let y = m.y_axis.truncate();
            let z = m.z_axis.truncate();
            let t = m.w_axis.truncate();
            [
                p[0] * x.x + p[1] * y.x + p[2] * z.x + t.x,
                p[0] * x.y + p[1] * y.y + p[2] * z.y + t.y,
                p[0] * x.z + p[1] * y.z + p[2] * z.z + t.z,
            ]
        }

        fn as_d(m: Mat4) -> DMat4 {
            DMat4::from_cols_array(&m.to_cols_array().map(f64::from))
        }

        // Linear blend skinning: every vertex travels through the bind
        // space, sums weighted bone offsets and is divided by its summed
        // weight; zero summed weight leaves it at the bind point.
        #[test]
        fn p_pc_60_generated_skin_lbs() -> Result<()> {
            let engine = Engine::cpu();
            let mut moved = 0usize;
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let bones = 1 + (next() % 5) as usize;
                let vertices = 1 + (next() % 7) as usize;
                let palette: Vec<Mat4> = (0..bones).map(|_| transform(&mut next)).collect();
                let pre = transform(&mut next);
                let post = transform(&mut next);
                let positions: Vec<Vec3> = (0..vertices)
                    .map(|_| {
                        Vec3::new(
                            range(&mut next, -2., 2.) as f32,
                            range(&mut next, -2., 2.) as f32,
                            range(&mut next, -2., 2.) as f32,
                        )
                    })
                    .collect();
                let mut weights = Vec::with_capacity(vertices);
                for vertex in 0..vertices {
                    let mut row = Vec::new();
                    let drop_vertex = next();
                    if !drop_vertex.is_multiple_of(6) {
                        for bone in 0..bones {
                            if vertex == 0 || next().is_multiple_of(2) {
                                let weight = range(&mut next, 0.05, 2.0) as f32;
                                row.push((bone as u32, weight));
                            }
                        }
                    }
                    weights.push(row);
                }
                let cage =
                    ba_geonodes_gpu::Mesh::new(&engine, &positions, Topology::default(), &[])?;
                let armature = Armature {
                    bones: vec![Mat4::IDENTITY; bones],
                    weights: weights.clone(),
                    dual_quaternion: false,
                };
                let mut program = armature.prepare_deform(&engine, &cage, &[])?;
                let deformed = program.run_in_space(&engine, &palette, &[], pre, post)?;
                let got = engine.download(&deformed.positions)?;
                let pre64 = as_d(pre);
                let post64 = as_d(post);
                let bones64: Vec<DMat4> = palette.iter().copied().map(as_d).collect();
                for (i, position) in positions.iter().enumerate() {
                    let co = point(pre64, position.to_array().map(f64::from));
                    let co32 = co.map(|v| v as f32);
                    let mut delta = [0.0f64; 3];
                    let mut sum = 0.0f64;
                    for &(bone, weight) in &weights[i] {
                        let after = point(bones64[bone as usize], co32.map(f64::from));
                        let w = f64::from(weight);
                        for k in 0..3 {
                            delta[k] += w * (after[k] - co[k]);
                        }
                        sum += w;
                    }
                    let blended = if sum > 1e-4 {
                        std::array::from_fn(|k| co[k] + delta[k] / sum)
                    } else {
                        co
                    };
                    let expected = point(post64, blended);
                    let actual = got[i].to_array().map(f64::from);
                    for k in 0..3 {
                        assert!(
                            (actual[k] - expected[k]).abs() <= 2e-4 * expected[k].abs().max(1.),
                            "seed {seed} vertex {i} axis {k}: {actual:?} vs {expected:?}"
                        );
                    }
                    if sum > 1e-4 && !weights[i].is_empty() {
                        moved += 1;
                    }
                }
            }
            assert!(moved > 0);
            Ok(())
        }

        fn close(a: Mat4, b: DMat4, tolerance: f64) -> bool {
            a.to_cols_array()
                .iter()
                .zip(b.to_cols_array())
                .all(|(x, y)| (f64::from(*x) - y).abs() <= tolerance * y.abs().max(1.))
        }

        fn make_bone(
            index: usize,
            parent: Option<usize>,
            rest: Mat4,
            offset: Mat4,
            head: Vec3,
        ) -> Bone {
            Bone {
                old: 0,
                name: format!("b{index}"),
                parent,
                parent_old: 0,
                children: Vec::new(),
                head: head.to_array(),
                tail: (head + Vec3::Y).to_array(),
                roll: 0.0,
                arm_head: rest.w_axis.truncate().to_array(),
                arm_tail: (rest.w_axis + rest.y_axis).truncate().to_array(),
                arm_roll: 0.0,
                rest: rest.to_cols_array_2d(),
                bone_mat: glam::Mat3::from_mat4(offset).to_cols_array_2d(),
                length: 1.0,
                flag: 0,
                segments: 1,
                inherit_scale_mode: 0,
            }
        }

        // Pose channels, Copy Location constraints and the influence values
        // a driver writes follow the same base-then-constraint rule as an
        // independent double-precision sweep in hierarchy order. Saved pose
        // matrices are used only on a settled cycle and never on an acyclic
        // pose.
        #[test]
        fn p_pc_60_chain_constraints_drivers_and_saved() -> Result<()> {
            let (mut constrained_count, mut driven_off, mut declined, mut settled) = (0, 0, 0, 0);
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let count = 2 + (next() % 5) as usize;
                let cyclic_case = seed % 4 == 0;
                let fixed = cyclic_case && (seed / 4) % 2 == 0;
                let mut parents = vec![None; count];
                let mut targets = vec![None; count];
                if cyclic_case {
                    for (bone, parent) in parents.iter_mut().enumerate().skip(2) {
                        *parent = Some((bone - 1).min(1));
                    }
                    targets[0] = Some(1);
                    targets[1] = Some(0);
                } else {
                    for (bone, parent) in parents.iter_mut().enumerate().skip(1) {
                        if next().is_multiple_of(2) {
                            *parent = Some(bone - 1);
                        }
                    }
                    for (bone, target) in targets.iter_mut().enumerate() {
                        if next().is_multiple_of(2) {
                            let earlier = next() as usize % bone.max(1);
                            if earlier < bone {
                                *target = Some(earlier);
                            }
                        }
                    }
                }
                let mut bones: Vec<Bone> = Vec::new();
                let mut channels = Vec::new();
                let mut offsets = Vec::new();
                let mut locations = Vec::new();
                let mut share = Vec3::new(
                    range(&mut next, -2., 2.) as f32,
                    range(&mut next, -2., 2.) as f32,
                    range(&mut next, -2., 2.) as f32,
                );
                for (bone, parent) in parents.iter().copied().enumerate() {
                    let mut offset = transform(&mut next);
                    if cyclic_case && parent.is_none() {
                        offset.w_axis = share.extend(1.0);
                    }
                    let mut head = offset.w_axis.truncate();
                    let rest = match parent {
                        Some(parent) => {
                            head.y -= 1.0;
                            Mat4::from_cols_array_2d(&bones[parent].rest) * offset
                        }
                        None => offset,
                    };
                    let mut effective = offset;
                    if parent.is_some() {
                        effective.w_axis.y = head.y + 1.0;
                    }
                    let location = if parent.is_some() || cyclic_case {
                        Vec3::ZERO
                    } else {
                        Vec3::new(
                            range(&mut next, -1., 1.) as f32,
                            range(&mut next, -1., 1.) as f32,
                            range(&mut next, -1., 1.) as f32,
                        )
                    };
                    if cyclic_case && parent.is_none() {
                        share = offset.w_axis.truncate();
                    }
                    locations.push(location);
                    offsets.push(effective.as_dmat4());
                    channels.push(PoseChannel {
                        name: format!("b{bone}"),
                        location: location.to_array(),
                        ..PoseChannel::default()
                    });
                    bones.push(make_bone(bone, parent, rest, offset, head));
                }
                let mut extras = Vec::new();
                let mut driven = Values::new();
                let mut constraint_on = vec![false; count];
                for (bone, target) in targets.iter().copied().enumerate() {
                    if let Some(target) = target {
                        let drive = next() % 3;
                        let value = if drive == 0 { 0.0 } else { 1.0 };
                        let original = 0.0;
                        if value == 1.0 {
                            constrained_count += 1;
                        } else {
                            driven_off += 1;
                        }
                        channels[bone].constraints.push(Constraint {
                            kind: COPY_LOCATION,
                            name: "C".into(),
                            flags: 0,
                            influence: original,
                            owner_space: 2,
                            target_space: 2,
                            target: OBJECT,
                            subtarget: format!("b{target}"),
                            data_flags: 7,
                            ..Constraint::default()
                        });
                        if drive != 0 {
                            driven.insert(
                                (
                                    format!(
                                        "pose.bones[{:?}].constraints[{:?}].influence",
                                        channels[bone].name, "C"
                                    ),
                                    0,
                                ),
                                value,
                            );
                        }
                        constraint_on[bone] = value == 1.0;
                    }
                    extras.push(Vec::new());
                }
                let armature = Skeleton {
                    old: 0,
                    name: "rig".into(),
                    roots: (0..count).filter(|&b| parents[b].is_none()).collect(),
                    bones,
                };
                let pose_data = Pose { channels };
                // Independent hierarchy sweep in double precision.
                let mut model = vec![DMat4::IDENTITY; count];
                if !cyclic_case {
                    for bone in 0..count {
                        let base = match parents[bone] {
                            Some(parent) => model[parent] * offsets[bone],
                            None => offsets[bone],
                        };
                        let mut m = base * DMat4::from_translation(locations[bone].as_dvec3());
                        if constraint_on[bone]
                            && let Some(target) = targets[bone]
                        {
                            m.w_axis = model[target].w_axis;
                        }
                        model[bone] = m;
                    }
                }
                let mut saved = Saved::default();
                for (bone, channel) in pose_data.channels.iter().enumerate() {
                    let mut matrix = if cyclic_case {
                        let current = channel_base(channel);
                        Mat4::from_cols_array_2d(&armature.bones[bone].rest)
                            * Mat4::from_cols_array_2d(&current)
                    } else {
                        transform(&mut next)
                    };
                    if cyclic_case && !fixed && bone == 1 {
                        matrix.w_axis.x += 0.3;
                    }
                    saved.matrices.push(matrix);
                    let link = |c: &Constraint| Link {
                        bone: (!c.subtarget.is_empty()).then(|| c.subtarget.clone()),
                    };
                    saved
                        .links
                        .push(channel.constraints.iter().map(link).collect());
                }
                let evaluate = |plan: PosePlan| {
                    plan.evaluate(
                        plan.channels(),
                        Mat4::IDENTITY,
                        &Default::default(),
                        &driven,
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
                match (cyclic_case, fixed) {
                    (false, _) => {
                        let got = result?;
                        for (bone, (a, b)) in got.iter().zip(&model).enumerate() {
                            assert!(
                                close(*a, *b, 1e-4),
                                "seed {seed} bone {bone}: saved matrix changed an acyclic pose"
                            );
                        }
                    }
                    (true, true) => {
                        let got = result?;
                        for (bone, m) in got.iter().enumerate() {
                            assert!(
                                close(*m, saved.matrices[bone].as_dmat4(), 1e-4),
                                "seed {seed} bone {bone}"
                            );
                        }
                        settled += 1;
                    }
                    (true, false) => match result {
                        Ok(_) => panic!("seed {seed}: unsettled cycle accepted saved matrices"),
                        Err(error) => {
                            let error = format!("{error:#}");
                            assert!(
                                error.contains("cyclic pose constraints")
                                    || error.contains("unsupported pose relations"),
                                "seed {seed}: {error}"
                            );
                            declined += 1;
                        }
                    },
                }
            }
            assert!(constrained_count > 0 && driven_off > 0 && declined > 0 && settled > 0);
            Ok(())
        }

        fn channel_base(channel: &PoseChannel) -> [[f32; 4]; 4] {
            ba_anim::armature::Transform::from_channel(channel)
                .matrix()
                .map(|m| m.to_cols_array_2d())
                .unwrap_or([[0.0; 4]; 4])
        }
    }

    // P-PC-56: collection-instancing Empties expand off-scene members once
    // per occurrence with Blender's collection cache visibility, offsets,
    // random ids and light copies.
    mod p_pc_56_collection_instances {
        use super::super::super::*;
        use crate::blend_bridge::key;
        use anyhow::{Context, Result, ensure};
        use ba_blend::{
            Blend, Block, Compression, Dna, Header,
            writer::{Geometry, MeshObject, Scene as WriterScene, Shader as WriterShader},
        };
        use ba_scene_graph::{Entity, Id, Scene};
        use std::collections::HashMap;
        use std::path::Path;

        const TRIALS: usize = 1024;
        const NAMESPACE: Id = [0x56; 16];
        const POOL: [&str; 5] = ["Nested", "Member0", "Member1", "Member2", "Light"];

        fn rng(seed: usize) -> impl FnMut() -> u32 {
            let mut s = (seed as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            move || {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 32) as u32
            }
        }

        fn field_offset(dna: &Dna, ty: &str, path: &str) -> Result<usize> {
            let parts: Vec<_> = path.split('.').collect();
            let mut index = dna.find(ty).with_context(|| ty.to_owned())?;
            let mut offset = 0;
            for (i, part) in parts.iter().enumerate() {
                let field = dna.field(index, part).with_context(|| path.to_owned())?;
                offset += field.offset;
                if i + 1 < parts.len() {
                    index = dna
                        .find(dna.type_name(field.ty))
                        .with_context(|| dna.type_name(field.ty).to_owned())?;
                }
            }
            Ok(offset)
        }

        fn field_size(dna: &Dna, ty: &str, path: &str) -> Result<usize> {
            let parts: Vec<_> = path.split('.').collect();
            let mut index = dna.find(ty).with_context(|| ty.to_owned())?;
            for (i, part) in parts.iter().enumerate() {
                let field = dna.field(index, part).with_context(|| path.to_owned())?;
                if i + 1 == parts.len() {
                    return Ok(field.size);
                }
                index = dna
                    .find(dna.type_name(field.ty))
                    .with_context(|| dna.type_name(field.ty).to_owned())?;
            }
            unreachable!()
        }

        fn spec(dna: &Dna, ty: &str, path: &str) -> Result<(usize, usize)> {
            Ok((field_offset(dna, ty, path)?, field_size(dna, ty, path)?))
        }

        fn put_int(bytes: &mut [u8], offset: usize, size: usize, value: i64) {
            bytes[offset..offset + size].copy_from_slice(&value.to_le_bytes()[..size]);
        }

        fn put_ptr(bytes: &mut [u8], offset: usize, value: u64) {
            bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
        }

        fn put_f32(bytes: &mut [u8], offset: usize, values: &[f32]) {
            for (i, &v) in values.iter().enumerate() {
                bytes[offset + i * 4..offset + i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
        }

        fn record_block(
            dna: &Dna,
            header: Header,
            code: &str,
            old: u64,
            ty: &str,
            payload: &[u8],
        ) -> Result<Vec<u8>> {
            let sdna = dna.find(ty).with_context(|| ty.to_owned())?;
            let mut code_bytes = [0u8; 4];
            code_bytes[..code.len()].copy_from_slice(code.as_bytes());
            let block = Block {
                code: code_bytes,
                old,
                sdna,
                count: 1,
                len: payload.len(),
                start: 0,
            };
            let mut out = block.encode(header)?;
            out.extend_from_slice(payload);
            Ok(out)
        }

        fn insert_after(bytes: &mut Vec<u8>, owner: u64, extra: &[u8]) -> Result<()> {
            let file = Blend::parse(bytes)?;
            let block = file.block(owner).context("owner block")?;
            let at = block.start + block.len;
            bytes.splice(at..at, extra.iter().copied());
            Ok(())
        }

        fn write_int(
            file: &mut Blend<'_>,
            old: u64,
            (offset, size): (usize, usize),
            value: i64,
        ) -> Result<()> {
            ensure!(matches!(size, 1 | 2 | 4 | 8), "integer field size");
            put_int(
                &mut file.data_mut(old)?[offset..offset + size],
                0,
                size,
                value,
            );
            Ok(())
        }

        fn write_ptr(
            file: &mut Blend<'_>,
            old: u64,
            (offset, _): (usize, usize),
            value: u64,
        ) -> Result<()> {
            put_ptr(file.data_mut(old)?, offset, value);
            Ok(())
        }

        fn write_f32(
            file: &mut Blend<'_>,
            old: u64,
            (offset, _): (usize, usize),
            values: &[f32],
        ) -> Result<()> {
            put_f32(file.data_mut(old)?, offset, values);
            Ok(())
        }

        struct Fixture {
            bytes: Vec<u8>,
            objects: HashMap<&'static str, u64>,
            collections: [u64; 3],
            members: [[u64; 5]; 3],
            children: [[u64; 2]; 3],
            modifier: u64,
            fields: Fields,
        }

        struct Fields {
            obj_loc: (usize, usize),
            obj_type: (usize, usize),
            obj_data: (usize, usize),
            obj_transflag: (usize, usize),
            obj_dup_group: (usize, usize),
            obj_parent: (usize, usize),
            obj_restrict: (usize, usize),
            obj_col: (usize, usize),
            obj_mod_first: (usize, usize),
            obj_mod_last: (usize, usize),
            coll_flag: (usize, usize),
            coll_offset: (usize, usize),
            coll_gobject_first: (usize, usize),
            coll_gobject_last: (usize, usize),
            coll_children_first: (usize, usize),
            coll_children_last: (usize, usize),
            link_next: (usize, usize),
            link_prev: (usize, usize),
            child_next: (usize, usize),
            child_prev: (usize, usize),
            mod_mode: (usize, usize),
        }

        fn fixture() -> Result<Fixture> {
            let mesh = |name: &'static str| MeshObject {
                name: name.into(),
                geometry: Geometry {
                    positions: vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
                    corner_verts: vec![0, 1, 2],
                    face_offsets: vec![0, 3],
                    material_indices: vec![0],
                    ..Default::default()
                },
                ..Default::default()
            };
            let names = ["Instancer", "Nested", "Member0", "Member1", "Member2"];
            let mut bytes = WriterScene {
                materials: vec![WriterShader::default()],
                meshes: names.iter().map(|n| mesh(n)).collect(),
                ..Default::default()
            }
            .encode(Compression::Raw)?;
            let modifier = 0x7100_0000u64;
            let collections = [0x7200_0000u64, 0x7200_1000, 0x7200_2000];
            let member_old = |collection: usize, slot: usize| {
                0x7210_0000u64 + collection as u64 * 0x100 + slot as u64 * 0x10
            };
            let child_old = |collection: usize, slot: usize| {
                0x7220_0000u64 + collection as u64 * 0x100 + slot as u64 * 0x10
            };
            let (objects, fields, mod_block, extra, header) = {
                let base = Blend::parse(&bytes)?;
                let header = base.header();
                let dna = base.dna();
                let object = |name: &str| -> Result<u64> {
                    base.objects()
                        .find(|o| o.name == name)
                        .map(|o| o.old)
                        .with_context(|| name.to_owned())
                };
                let objects = HashMap::from([
                    ("Instancer", object("Instancer")?),
                    ("Nested", object("Nested")?),
                    ("Member0", object("Member0")?),
                    ("Member1", object("Member1")?),
                    ("Member2", object("Member2")?),
                    ("Light", object("Light")?),
                ]);
                let fields = Fields {
                    obj_loc: spec(dna, "Object", "loc")?,
                    obj_type: spec(dna, "Object", "type")?,
                    obj_data: spec(dna, "Object", "data")?,
                    obj_transflag: spec(dna, "Object", "transflag")?,
                    obj_dup_group: spec(dna, "Object", "dup_group")?,
                    obj_parent: spec(dna, "Object", "parent")?,
                    obj_restrict: spec(dna, "Object", "restrictflag")?,
                    obj_col: spec(dna, "Object", "col")?,
                    obj_mod_first: spec(dna, "Object", "modifiers.first")?,
                    obj_mod_last: spec(dna, "Object", "modifiers.last")?,
                    coll_flag: spec(dna, "Collection", "flag")?,
                    coll_offset: spec(dna, "Collection", "dupli_ofs")?,
                    coll_gobject_first: spec(dna, "Collection", "gobject.first")?,
                    coll_gobject_last: spec(dna, "Collection", "gobject.last")?,
                    coll_children_first: spec(dna, "Collection", "children.first")?,
                    coll_children_last: spec(dna, "Collection", "children.last")?,
                    link_next: spec(dna, "CollectionObject", "next")?,
                    link_prev: spec(dna, "CollectionObject", "prev")?,
                    child_next: spec(dna, "CollectionChild", "next")?,
                    child_prev: spec(dna, "CollectionChild", "prev")?,
                    mod_mode: spec(dna, "SubsurfModifierData", "modifier.mode")?,
                };
                let modifier_size = dna
                    .structure(dna.find("SubsurfModifierData").context("subsurf")?)
                    .context("subsurf layout")?
                    .size;
                let mut payload = vec![0u8; modifier_size];
                put_int(
                    &mut payload,
                    field_offset(dna, "SubsurfModifierData", "modifier.type")?,
                    4,
                    1,
                );
                put_int(&mut payload, fields.mod_mode.0, fields.mod_mode.1, 3);
                put_int(
                    &mut payload,
                    field_offset(dna, "SubsurfModifierData", "levels")?,
                    2,
                    1,
                );
                put_int(
                    &mut payload,
                    field_offset(dna, "SubsurfModifierData", "renderLevels")?,
                    2,
                    1,
                );
                let mod_block = record_block(
                    dna,
                    header,
                    "DATA",
                    modifier,
                    "SubsurfModifierData",
                    &payload,
                )?;
                let pool_old: Vec<u64> = POOL.iter().map(|n| objects[*n]).collect();
                let mut extra = Vec::new();
                let coll_size = dna
                    .structure(dna.find("Collection").context("collection")?)
                    .context("collection layout")?
                    .size;
                let link_size = dna
                    .structure(dna.find("CollectionObject").context("link")?)
                    .context("link layout")?
                    .size;
                let child_size = dna
                    .structure(dna.find("CollectionChild").context("child")?)
                    .context("child layout")?
                    .size;
                for (i, &collection) in collections.iter().enumerate() {
                    let mut payload = vec![0u8; coll_size];
                    let name = format!("GRC{i}");
                    let name_offset = field_offset(dna, "Collection", "id.name")?;
                    payload[name_offset..name_offset + name.len()].copy_from_slice(name.as_bytes());
                    extra.extend(record_block(
                        dna,
                        header,
                        "GR",
                        collection,
                        "Collection",
                        &payload,
                    )?);
                    for (slot, &object_old) in pool_old.iter().enumerate() {
                        let mut payload = vec![0u8; link_size];
                        put_ptr(
                            &mut payload,
                            field_offset(dna, "CollectionObject", "ob")?,
                            object_old,
                        );
                        extra.extend(record_block(
                            dna,
                            header,
                            "DATA",
                            member_old(i, slot),
                            "CollectionObject",
                            &payload,
                        )?);
                    }
                    for slot in 0..2 {
                        let mut payload = vec![0u8; child_size];
                        put_ptr(
                            &mut payload,
                            field_offset(dna, "CollectionChild", "collection")?,
                            collections[1 + slot],
                        );
                        extra.extend(record_block(
                            dna,
                            header,
                            "DATA",
                            child_old(i, slot),
                            "CollectionChild",
                            &payload,
                        )?);
                    }
                }
                (objects, fields, mod_block, extra, header)
            };
            insert_after(&mut bytes, objects["Member0"], &mod_block)?;
            let header_start = {
                let fresh = Blend::parse(&bytes)?;
                let last = fresh.blocks().last().context("end block")?;
                last.start - header.block_size()
            };
            bytes.splice(header_start..header_start, extra);
            let mut file = Blend::parse(&bytes)?;
            write_ptr(
                &mut file,
                objects["Member0"],
                fields.obj_mod_first,
                modifier,
            )?;
            write_ptr(&mut file, objects["Member0"], fields.obj_mod_last, modifier)?;
            write_ptr(
                &mut file,
                objects["Member1"],
                fields.obj_parent,
                objects["Member0"],
            )?;
            bytes = file.as_bytes().to_vec();
            Ok(Fixture {
                bytes,
                objects,
                collections,
                members: std::array::from_fn(|i| std::array::from_fn(|k| member_old(i, k))),
                children: std::array::from_fn(|i| std::array::from_fn(|k| child_old(i, k))),
                modifier,
                fields,
            })
        }

        fn ray_mask(bits: u32) -> u32 {
            let mut mask = 0;
            for bit in 0..6 {
                if bits & (1 << (3 + bit)) == 0 {
                    mask |= 1 << bit;
                }
            }
            mask
        }

        fn hidden_render(bits: u32) -> bool {
            bits & (1 << 2) != 0
        }

        fn rot(value: u32, bits: u32) -> u32 {
            value.rotate_left(bits)
        }

        fn final_mix(a: &mut u32, b: &mut u32, c: &mut u32) {
            *c ^= *b;
            *c = c.wrapping_sub(rot(*b, 14));
            *a ^= *c;
            *a = a.wrapping_sub(rot(*c, 11));
            *b ^= *a;
            *b = b.wrapping_sub(rot(*a, 25));
            *c ^= *b;
            *c = c.wrapping_sub(rot(*b, 16));
            *a ^= *c;
            *a = a.wrapping_sub(rot(*c, 4));
            *b ^= *a;
            *b = b.wrapping_sub(rot(*a, 14));
            *c ^= *b;
            *c = c.wrapping_sub(rot(*b, 24));
        }

        fn model_hash_int_2d(kx: u32, ky: u32) -> u32 {
            let base = 0xdead_beefu32.wrapping_add(2 << 2).wrapping_add(13);
            let (mut a, mut b, mut c) = (base.wrapping_add(kx), base.wrapping_add(ky), base);
            final_mix(&mut a, &mut b, &mut c);
            c
        }

        fn model_hash_string(text: &str) -> u32 {
            let mut hash = 0u32;
            for byte in text.bytes() {
                hash = hash.wrapping_mul(37).wrapping_add(u32::from(byte));
            }
            hash
        }

        fn model_random(member: &str, indices: &[u32], root: &str) -> u32 {
            let mut id = model_hash_string(member);
            for &index in indices.iter().rev() {
                id = model_hash_int_2d(id, index);
            }
            id ^ model_hash_int_2d(model_hash_string(root), 0)
        }

        #[derive(Clone)]
        struct FlatMember {
            name: &'static str,
            hidden: bool,
            index: u32,
        }

        fn flatten(
            trial: &Trial,
            collection: usize,
            inherited_hidden: bool,
            order: &mut Vec<FlatMember>,
            indices: &mut HashMap<&'static str, usize>,
        ) {
            let hidden = inherited_hidden || trial.collection_hide_render[collection];
            for &slot in &trial.members[collection] {
                let name = POOL[slot];
                if let Some(&index) = indices.get(name) {
                    order[index].hidden &= hidden;
                } else {
                    let entry = order.len();
                    indices.insert(name, entry);
                    order.push(FlatMember {
                        name,
                        hidden,
                        index: entry as u32,
                    });
                }
            }
            for &child in &trial.children[collection] {
                flatten(trial, child, hidden, order, indices);
            }
        }

        fn flatten_tree(trial: &Trial, root: usize) -> Vec<FlatMember> {
            let mut order = Vec::new();
            let mut indices = HashMap::new();
            flatten(trial, root, false, &mut order, &mut indices);
            order
        }

        struct Expected {
            name: &'static str,
            pos: [f32; 3],
            rays: u32,
            random: u32,
            color: Option<[f32; 4]>,
            light: bool,
        }

        struct Trial {
            loc: HashMap<&'static str, [f32; 3]>,
            bits: HashMap<&'static str, u32>,
            root_col: [f32; 4],
            collection_hide_render: [bool; 3],
            collection_flag: [i64; 3],
            collection_offset: [[f32; 3]; 3],
            members: [Vec<usize>; 3],
            children: [Vec<usize>; 3],
            nested_target: usize,
            modifier: bool,
        }

        #[derive(Default)]
        struct Stats {
            copies: usize,
            nested: usize,
            lights: usize,
            hidden: usize,
            ray_zero: usize,
            colored: usize,
            modifier_on: usize,
            modifier_off: usize,
        }

        fn run_trial(fixture: &Fixture, seed: usize) -> Result<Stats> {
            let mut next = rng(seed.wrapping_add(0x5600));
            fn coord(next: &mut impl FnMut() -> u32) -> f32 {
                ((next() % 41) as f32 - 20.) / 4.
            }
            let mut loc = HashMap::new();
            for name in [
                "Instancer",
                "Nested",
                "Member0",
                "Member1",
                "Member2",
                "Light",
            ] {
                loc.insert(name, [coord(&mut next), coord(&mut next), coord(&mut next)]);
            }
            let mut bits = HashMap::new();
            for name in ["Nested", "Member0", "Member1", "Member2", "Light"] {
                let mut value = 0u32;
                if next().is_multiple_of(8) {
                    value |= 1 << 2;
                }
                for bit in 3..=8 {
                    if next().is_multiple_of(7) {
                        value |= 1 << bit;
                    }
                }
                if next().is_multiple_of(3) {
                    value |= 1 << 0;
                }
                if next().is_multiple_of(3) {
                    value |= 1 << 1;
                }
                if next().is_multiple_of(16) {
                    value |= 0x1f8;
                }
                bits.insert(name, value);
            }
            let mut root_bits = 0u32;
            for bit in 3..=8 {
                if next().is_multiple_of(8) {
                    root_bits |= 1 << bit;
                }
            }
            if next().is_multiple_of(64) {
                root_bits |= 0x1f8;
            }
            bits.insert("Instancer", root_bits);
            let root_col = if next().is_multiple_of(3) {
                [1.; 4]
            } else {
                [
                    0.1 + (next() % 16) as f32 / 10.,
                    0.1 + (next() % 16) as f32 / 10.,
                    0.1 + (next() % 16) as f32 / 10.,
                    0.25 + (next() % 12) as f32 / 10.,
                ]
            };
            let mut collection_hide_render = [false; 3];
            let mut collection_flag = [0i64; 3];
            for i in 0..3 {
                if next().is_multiple_of(if i == 0 { 8 } else { 3 }) {
                    collection_hide_render[i] = true;
                    collection_flag[i] |= 1 << 3;
                }
                if next().is_multiple_of(3) {
                    collection_flag[i] |= 1 << 0;
                }
            }
            let collection_offset: [[f32; 3]; 3] =
                std::array::from_fn(|_| [coord(&mut next), coord(&mut next), coord(&mut next)]);
            let mut children: [Vec<usize>; 3] = Default::default();
            if !next().is_multiple_of(3) {
                children[0].push(1);
            }
            if next().is_multiple_of(2) {
                children[0].push(2);
            }
            if next().is_multiple_of(2) {
                children[1].push(2);
            }
            let mut members: [Vec<usize>; 3] = Default::default();
            if !next().is_multiple_of(4) {
                members[0].push(0);
            }
            for list in &mut members {
                for slot in 1..5 {
                    if next().is_multiple_of(2) {
                        list.push(slot);
                    }
                }
            }
            let nested_target = if next().is_multiple_of(2) { 1 } else { 2 };
            let modifier = next().is_multiple_of(2);
            let trial = Trial {
                loc,
                bits,
                root_col,
                collection_hide_render,
                collection_flag,
                collection_offset,
                members,
                children,
                nested_target,
                modifier,
            };
            let mut file = Blend::parse(&fixture.bytes)?;
            for (name, &old) in &fixture.objects {
                write_f32(&mut file, old, fixture.fields.obj_loc, &trial.loc[*name])?;
                write_int(
                    &mut file,
                    old,
                    fixture.fields.obj_restrict,
                    i64::from(trial.bits[*name]),
                )?;
            }
            write_f32(
                &mut file,
                fixture.objects["Instancer"],
                fixture.fields.obj_col,
                &trial.root_col,
            )?;
            for (name, target) in [
                ("Instancer", fixture.collections[0]),
                ("Nested", fixture.collections[trial.nested_target]),
            ] {
                let old = fixture.objects[name];
                write_int(&mut file, old, fixture.fields.obj_type, 0)?;
                write_ptr(&mut file, old, fixture.fields.obj_data, 0)?;
                write_int(&mut file, old, fixture.fields.obj_transflag, 1 << 8)?;
                write_ptr(&mut file, old, fixture.fields.obj_dup_group, target)?;
            }
            write_int(
                &mut file,
                fixture.modifier,
                fixture.fields.mod_mode,
                if trial.modifier { 3 } else { 1 },
            )?;
            for collection in 0..3 {
                let old = fixture.collections[collection];
                write_int(
                    &mut file,
                    old,
                    fixture.fields.coll_flag,
                    trial.collection_flag[collection],
                )?;
                write_f32(
                    &mut file,
                    old,
                    fixture.fields.coll_offset,
                    &trial.collection_offset[collection],
                )?;
                let list = &trial.members[collection];
                if list.is_empty() {
                    write_ptr(&mut file, old, fixture.fields.coll_gobject_first, 0)?;
                    write_ptr(&mut file, old, fixture.fields.coll_gobject_last, 0)?;
                } else {
                    let links: Vec<u64> = list
                        .iter()
                        .map(|&slot| fixture.members[collection][slot])
                        .collect();
                    write_ptr(&mut file, old, fixture.fields.coll_gobject_first, links[0])?;
                    write_ptr(
                        &mut file,
                        old,
                        fixture.fields.coll_gobject_last,
                        *links.last().unwrap(),
                    )?;
                    for (i, &link) in links.iter().enumerate() {
                        write_ptr(
                            &mut file,
                            link,
                            fixture.fields.link_next,
                            links.get(i + 1).copied().unwrap_or(0),
                        )?;
                        write_ptr(
                            &mut file,
                            link,
                            fixture.fields.link_prev,
                            i.checked_sub(1).map_or(0, |j| links[j]),
                        )?;
                    }
                }
                let list = &trial.children[collection];
                if list.is_empty() {
                    write_ptr(&mut file, old, fixture.fields.coll_children_first, 0)?;
                    write_ptr(&mut file, old, fixture.fields.coll_children_last, 0)?;
                } else {
                    let links: Vec<u64> = list
                        .iter()
                        .map(|&child| fixture.children[collection][child - 1])
                        .collect();
                    write_ptr(&mut file, old, fixture.fields.coll_children_first, links[0])?;
                    write_ptr(
                        &mut file,
                        old,
                        fixture.fields.coll_children_last,
                        *links.last().unwrap(),
                    )?;
                    for (i, &link) in links.iter().enumerate() {
                        write_ptr(
                            &mut file,
                            link,
                            fixture.fields.child_next,
                            links.get(i + 1).copied().unwrap_or(0),
                        )?;
                        write_ptr(
                            &mut file,
                            link,
                            fixture.fields.child_prev,
                            i.checked_sub(1).map_or(0, |j| links[j]),
                        )?;
                    }
                }
            }
            let root_old = fixture.objects["Instancer"];
            let root_matrix = file
                .objects()
                .find(|o| o.name == "Instancer")
                .context("root")?
                .matrix_world;
            let mut scene = Scene::default();
            scene.render.shutter = [0., 0.];
            let mut root_entity = Entity::new(key(NAMESPACE, b"OB", root_old));
            root_entity.geometry = [0; 16];
            root_entity.transform = std::array::from_fn(|i| root_matrix[i % 4][i / 4]);
            root_entity.visibility = ray_mask(trial.bits["Instancer"]);
            scene.entities.insert(root_entity.id, root_entity);
            nonmesh::render_instances(&file, Path::new("."), &mut scene, NAMESPACE, |_| true)?;

            let root_ray = ray_mask(trial.bits["Instancer"]);
            let world_loc = |name: &str| {
                let mut position = trial.loc[name];
                if name == "Member1" {
                    for i in 0..3 {
                        position[i] += trial.loc["Member0"][i];
                    }
                }
                position
            };
            let mut expected: Vec<Expected> = Vec::new();
            let mut stats = Stats::default();
            let offset0 = trial.collection_offset[0];
            let mut nested_visible = None;
            if root_ray == 0 {
                stats.ray_zero += 1;
            }
            if root_ray != 0 {
                for member in flatten_tree(&trial, 0) {
                    if member.hidden || hidden_render(trial.bits[member.name]) {
                        stats.hidden += 1;
                        continue;
                    }
                    if member.name == "Nested" {
                        nested_visible = Some(member.index);
                        continue;
                    }
                    let rays = ray_mask(trial.bits[member.name]) & root_ray;
                    if rays == 0 {
                        stats.ray_zero += 1;
                        continue;
                    }
                    let source = world_loc(member.name);
                    let pos = [
                        trial.loc["Instancer"][0] - offset0[0] + source[0],
                        trial.loc["Instancer"][1] - offset0[1] + source[1],
                        trial.loc["Instancer"][2] - offset0[2] + source[2],
                    ];
                    expected.push(Expected {
                        name: member.name,
                        pos,
                        rays,
                        random: model_random(member.name, &[member.index], "Instancer"),
                        color: (trial.root_col != [1.; 4]).then_some(trial.root_col),
                        light: member.name == "Light",
                    });
                }
            }
            if let Some(nested_index) = nested_visible {
                let target = trial.nested_target;
                let offset_t = trial.collection_offset[target];
                let nested_base = [
                    trial.loc["Instancer"][0] - offset0[0] + trial.loc["Nested"][0],
                    trial.loc["Instancer"][1] - offset0[1] + trial.loc["Nested"][1],
                    trial.loc["Instancer"][2] - offset0[2] + trial.loc["Nested"][2],
                ];
                for member in flatten_tree(&trial, target) {
                    if member.hidden || hidden_render(trial.bits[member.name]) {
                        stats.hidden += 1;
                        continue;
                    }
                    if member.name == "Nested" {
                        continue;
                    }
                    let rays = ray_mask(trial.bits[member.name]) & root_ray;
                    if rays == 0 {
                        stats.ray_zero += 1;
                        continue;
                    }
                    let source = world_loc(member.name);
                    let pos = [
                        nested_base[0] - offset_t[0] + source[0],
                        nested_base[1] - offset_t[1] + source[1],
                        nested_base[2] - offset_t[2] + source[2],
                    ];
                    expected.push(Expected {
                        name: member.name,
                        pos,
                        rays,
                        random: model_random(
                            member.name,
                            &[nested_index, member.index],
                            "Instancer",
                        ),
                        color: (trial.root_col != [1.; 4]).then_some(trial.root_col),
                        light: member.name == "Light",
                    });
                    stats.nested += 1;
                }
            }
            let root_id = key(NAMESPACE, b"OB", root_old);
            let name_of = |entity: &Entity| -> Result<String> {
                let bytes = scene.resources.bytes(entity.name).context("entity name")?;
                let len = u32::from_le_bytes(bytes[4..8].try_into()?) as usize;
                Ok(std::str::from_utf8(&bytes[8..8 + len])?.to_owned())
            };
            let attr = |entity: &Entity, label: &str| -> Result<Option<Vec<u8>>> {
                if entity.attrs == ba_scene_graph::NULL {
                    return Ok(None);
                }
                let records = scene.resources.bytes(entity.attrs).context("attrs")?;
                ensure!(records.len().is_multiple_of(80), "attribute record size");
                for record in records.as_chunks::<80>().0 {
                    let name_hash: [u8; 32] = record[..32].try_into().unwrap();
                    let text = scene.resources.bytes(name_hash).context("label")?;
                    let len = u32::from_le_bytes(text[4..8].try_into()?) as usize;
                    if std::str::from_utf8(&text[8..8 + len])? != label {
                        continue;
                    }
                    ensure!(
                        u16::from_le_bytes(record[32..34].try_into()?) == 9
                            && u16::from_le_bytes(record[34..36].try_into()?) == 8
                            && u64::from_le_bytes(record[40..48].try_into()?) == 1,
                        "entity attribute layout"
                    );
                    let data: [u8; 32] = record[48..80].try_into().unwrap();
                    return Ok(Some(
                        scene
                            .resources
                            .bytes(data)
                            .context("attribute data")?
                            .to_vec(),
                    ));
                }
                Ok(None)
            };
            let mut actual_keys = Vec::new();
            let mut geometry_by_name: HashMap<String, Id> = HashMap::new();
            for entity in scene.entities.values().filter(|e| e.id != root_id) {
                let name = name_of(entity)?;
                let pos = [
                    entity.transform[3],
                    entity.transform[7],
                    entity.transform[11],
                ];
                let dupli = attr(entity, "dupli")?.context("missing dupli attribute")?;
                let low = f32::from_le_bytes(dupli[0..4].try_into()?);
                let high = f32::from_le_bytes(dupli[4..8].try_into()?);
                ensure!(
                    (0. ..=65535.).contains(&low) && (0. ..=65535.).contains(&high),
                    "dupli random id range"
                );
                let random = (low as u32) | ((high as u32) << 16);
                let color = attr(entity, "color")?.map(|bytes| {
                    std::array::from_fn(|i| {
                        f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap())
                    })
                });
                if color.is_some() {
                    stats.colored += 1;
                }
                let is_light = name == "Light";
                ensure!(
                    scene.lights.contains_key(&entity.id) == is_light,
                    "light copy record parity"
                );
                if is_light {
                    ensure!(entity.geometry == [0; 16], "light copy geometry");
                } else {
                    if let Some(&geometry) = geometry_by_name.get(&name) {
                        ensure!(geometry == entity.geometry, "member copies share geometry");
                    } else {
                        ensure!(
                            !geometry_by_name
                                .values()
                                .any(|&other| other == entity.geometry),
                            "distinct members shared geometry"
                        );
                        geometry_by_name.insert(name.clone(), entity.geometry);
                    }
                }
                actual_keys.push((
                    name,
                    pos.map(|x| (x * 1000.).round() as i64),
                    entity.visibility,
                    random,
                    color.map(|c| c.map(f32::to_bits)),
                    entity.id,
                ));
            }
            ensure!(
                scene.lights.len() == expected.iter().filter(|e| e.light).count(),
                "light copy count"
            );
            let mut expected_keys: Vec<_> = expected
                .iter()
                .map(|e| {
                    (
                        e.name.to_owned(),
                        e.pos.map(|x| (x * 1000.).round() as i64),
                        e.rays,
                        e.random,
                        e.color.map(|c| c.map(f32::to_bits)),
                    )
                })
                .collect();
            let mut actual_short: Vec<_> = actual_keys
                .iter()
                .cloned()
                .map(|(a, b, c, d, e, _)| (a, b, c, d, e))
                .collect();
            expected_keys.sort();
            actual_short.sort();
            ensure!(
                actual_short == expected_keys,
                "seed {seed}: copy list differs (expected {} actual {})",
                expected_keys.len(),
                actual_short.len()
            );
            for entity_id in actual_keys.iter().filter(|k| k.0 == "Light").map(|k| k.5) {
                ensure!(scene.lights.contains_key(&entity_id), "light record");
            }
            if let Some(&geometry) = geometry_by_name.get("Member0") {
                let triangles = scene.meshes[&geometry].indices.len();
                if trial.modifier {
                    ensure!(triangles > 1, "modifier member was not evaluated");
                    stats.modifier_on += 1;
                } else {
                    ensure!(triangles == 1, "unmodified member changed topology");
                    stats.modifier_off += 1;
                }
            }
            stats.copies = actual_keys.len();
            stats.lights = expected.iter().filter(|e| e.light).count();
            Ok(stats)
        }

        #[test]
        fn p_pc_56_collection_copies_follow_dupli_expansion() -> Result<()> {
            let fixture = fixture()?;
            let mut total = Stats::default();
            for seed in 0..TRIALS {
                let stats = run_trial(&fixture, seed)?;
                total.copies += stats.copies;
                total.nested += stats.nested;
                total.lights += stats.lights;
                total.hidden += stats.hidden;
                total.ray_zero += stats.ray_zero;
                total.colored += stats.colored;
                total.modifier_on += stats.modifier_on;
                total.modifier_off += stats.modifier_off;
            }
            ensure!(total.copies > 0 && total.nested > 0 && total.lights > 0);
            ensure!(total.hidden > 0 && total.ray_zero > 0 && total.colored > 0);
            ensure!(total.modifier_on > 0 && total.modifier_off > 0);
            Ok(())
        }

        #[test]
        fn p_pc_56_visibility_color_and_random_ids_match_blender() -> Result<()> {
            let fixture = fixture()?;
            let (mut colored, mut hidden, mut zero_rays, mut nested) = (0, 0, 0, 0);
            for seed in 0..TRIALS {
                let stats = run_trial(&fixture, seed + 7 * TRIALS)?;
                colored += stats.colored;
                hidden += stats.hidden;
                zero_rays += stats.ray_zero;
                nested += stats.nested;
            }
            ensure!(colored > 0 && hidden > 0 && zero_rays > 0 && nested > 0);
            Ok(())
        }
    }

    // P-PC-64: material graphs lower displacement outputs, group roots and
    // newly mapped nodes by the Blender 5.3 rules, without invented graph
    // size limits and with the legacy node versioning applied on read.
    mod p_pc_64_material_graphs {
        use super::super::super::*;
        use crate::blend_bridge::groups::legacy_nodes::upgrade_tree;
        use crate::blend_bridge::surface;
        use anyhow::bail;
        use ba_blend::material::{Link, Node, NodeTree, Socket, SocketValue};
        use ba_scene_graph::Scene;
        use ba_scene_graph::shader::{MaterialGraph, Value};
        use std::path::Path;

        const TRIALS: usize = 1024;
        const SOURCE: &[u8] = include_bytes!("../../crates/ba-core/tests/fixtures/eval/eval.blend");
        const SOCK_SHADER: i32 = 3;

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
            let type_code = match default {
                SocketValue::Float(_) => 0,
                SocketValue::Vector(_) => 1,
                SocketValue::Color(_) => 2,
                _ => 0,
            };
            Socket {
                old,
                identifier: identifier.into(),
                name: identifier.into(),
                idname: String::new(),
                type_code,
                flag: 0,
                in_out: if input { 1 } else { 2 },
                is_input: input,
                is_output: !input,
                linked: false,
                default,
            }
        }

        fn shader_socket(old: u64, identifier: &str, input: bool) -> Socket {
            let mut s = socket(old, identifier, input, SocketValue::Float(0.));
            s.type_code = SOCK_SHADER;
            s
        }

        fn node(
            old: u64,
            idname: &str,
            custom1: i16,
            inputs: Vec<Socket>,
            outputs: Vec<Socket>,
        ) -> Node {
            Node {
                old,
                name: format!("{idname}.{old}"),
                idname: idname.into(),
                label: String::new(),
                node_type: 0,
                identifier: 0,
                flag: 0,
                location: [0.; 2],
                width: 0.,
                height: 0.,
                custom1,
                custom2: 0,
                custom3: 0.,
                custom4: 0.,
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
            }
        }

        fn link(old: u64, from_node: u64, from_socket: u64, to_node: u64, to_socket: u64) -> Link {
            Link {
                old,
                from_node,
                to_node,
                from_socket,
                to_socket,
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

        fn output(old: u64) -> Node {
            let mut n = node(
                old,
                "ShaderNodeOutputMaterial",
                0,
                vec![
                    shader_socket(old * 10 + 1, "Surface", true),
                    shader_socket(old * 10 + 2, "Volume", true),
                    socket(
                        old * 10 + 3,
                        "Displacement",
                        true,
                        SocketValue::Vector([0.; 4]),
                    ),
                ],
                vec![],
            );
            n.flag = 1 << 6;
            n
        }

        fn diffuse(old: u64, color: [f32; 4]) -> Node {
            node(
                old,
                "ShaderNodeBsdfDiffuse",
                0,
                vec![
                    socket(old * 10 + 1, "Color", true, SocketValue::Color(color)),
                    socket(old * 10 + 2, "Roughness", true, SocketValue::Float(0.5)),
                    socket(old * 10 + 3, "Normal", true, SocketValue::Vector([0.; 4])),
                ],
                vec![shader_socket(old * 10 + 4, "BSDF", false)],
            )
        }

        fn mix(old: u64, fac: f32) -> Node {
            node(
                old,
                "ShaderNodeMixShader",
                0,
                vec![
                    socket(old * 10 + 1, "Fac", true, SocketValue::Float(fac)),
                    shader_socket(old * 10 + 2, "Shader", true),
                    shader_socket(old * 10 + 3, "Shader_001", true),
                ],
                vec![shader_socket(old * 10 + 4, "Shader", false)],
            )
        }

        fn find_node<'a>(
            graph: &'a MaterialGraph,
            ty: &str,
        ) -> Option<(u32, &'a ba_scene_graph::shader::Node)> {
            graph
                .nodes
                .iter()
                .find(|(_, n)| n.ty == ty)
                .map(|(&id, n)| (id, n))
        }

        fn f32_param(node: &ba_scene_graph::shader::Node, key: &str) -> Option<f32> {
            match node.params.get(key) {
                Some(Value::F32(v)) => Some(*v),
                _ => None,
            }
        }

        fn enum_param<'a>(node: &'a ba_scene_graph::shader::Node, key: &str) -> Option<&'a str> {
            match node.params.get(key) {
                Some(Value::Enum(v)) => Some(v.as_str()),
                _ => None,
            }
        }

        #[test]
        fn p_pc_64_displacement_outputs_follow_method_and_node() -> Result<()> {
            let file = Blend::parse(SOURCE)?;
            let methods = ["bump", "true", "both"];
            let mut modes = [0usize; 3];
            let mut wrapped = 0usize;
            for seed in 0..TRIALS {
                let mut next = rng(seed + 17 * TRIALS);
                let method = methods[(next() % 3) as usize];
                let mode = (next() % 3) as usize;
                modes[mode] += 1;
                let (h, m, s) = (real(&mut next), real(&mut next), real(&mut next));
                let mut nodes = vec![output(1), diffuse(2, [0.2, 0.3, 0.4, 1.])];
                let mut links = vec![link(1, 2, 24, 1, 11)];
                let expected_method = match method {
                    "true" => Some("true"),
                    "both" => Some("both"),
                    _ => Some("bump"),
                };
                match mode {
                    0 => {
                        let space = 1 + (next() % 2) as i16;
                        let linked = !next().is_multiple_of(2);
                        let mut height = socket(31, "Height", true, SocketValue::Float(h));
                        height.linked = linked;
                        if linked {
                            nodes.push(node(
                                4,
                                "ShaderNodeValue",
                                0,
                                vec![],
                                vec![socket(41, "Value", false, SocketValue::Float(h))],
                            ));
                            links.push(link(2, 4, 41, 3, 31));
                        }
                        nodes.push(node(
                            3,
                            "ShaderNodeDisplacement",
                            space,
                            vec![
                                height,
                                socket(32, "Midlevel", true, SocketValue::Float(m)),
                                socket(33, "Scale", true, SocketValue::Float(s)),
                                socket(34, "Normal", true, SocketValue::Vector([0.; 4])),
                            ],
                            vec![socket(
                                35,
                                "Displacement",
                                false,
                                SocketValue::Vector([0.; 4]),
                            )],
                        ));
                        links.push(link(3, 3, 35, 1, 13));
                        let mut scene = Scene::default();
                        let graph = surface::graph_method(
                            &file,
                            &tree(nodes, links),
                            &mut scene,
                            Path::new("."),
                            "ShaderNodeOutputMaterial",
                            method,
                        )?
                        .context("material graph")?;
                        let (id, disp) =
                            find_node(&graph, "displacement").context("displacement node")?;
                        ensure!(f32_param(disp, "height") == Some(h));
                        ensure!(f32_param(disp, "midlevel") == Some(m));
                        ensure!(f32_param(disp, "scale") == Some(s));
                        ensure!(
                            enum_param(disp, "space")
                                == Some(if space == 1 { "object" } else { "world" })
                        );
                        let want = if method == "bump" {
                            None
                        } else {
                            expected_method
                        };
                        ensure!(enum_param(disp, "displacement_method") == want);
                        let out = graph
                            .links
                            .iter()
                            .find(|l| l.dst == 0 && l.inlet == "displacement")
                            .context("displacement output link")?;
                        ensure!(out.src == id && out.out == "displacement");
                        ensure!(
                            graph
                                .links
                                .iter()
                                .any(|l| l.dst == 0 && l.inlet == "surface")
                        );
                    }
                    1 => {
                        let space = (next() % 3) as i16;
                        let vector = triple(&mut next);
                        nodes.push(node(
                            3,
                            "ShaderNodeVectorDisplacement",
                            space,
                            vec![
                                socket(
                                    31,
                                    "Vector",
                                    true,
                                    SocketValue::Color([vector[0], vector[1], vector[2], 1.]),
                                ),
                                socket(32, "Midlevel", true, SocketValue::Float(m)),
                                socket(33, "Scale", true, SocketValue::Float(s)),
                            ],
                            vec![socket(
                                35,
                                "Displacement",
                                false,
                                SocketValue::Vector([0.; 4]),
                            )],
                        ));
                        links.push(link(3, 3, 35, 1, 13));
                        let mut scene = Scene::default();
                        let graph = surface::graph_method(
                            &file,
                            &tree(nodes, links),
                            &mut scene,
                            Path::new("."),
                            "ShaderNodeOutputMaterial",
                            method,
                        )?
                        .context("material graph")?;
                        let (id, disp) =
                            find_node(&graph, "vector_displacement").context("vector node")?;
                        ensure!(f32_param(disp, "midlevel") == Some(m));
                        ensure!(f32_param(disp, "scale") == Some(s));
                        let space_name = match space {
                            0 => "tangent",
                            1 => "object",
                            _ => "world",
                        };
                        ensure!(enum_param(disp, "space") == Some(space_name));
                        ensure!(
                            matches!(disp.params.get("vector"), Some(Value::F3(v)) if (0..3).all(|i| (v[i] - vector[i]).abs() < 1e-6))
                        );
                        let want = if method == "bump" {
                            None
                        } else {
                            expected_method
                        };
                        ensure!(enum_param(disp, "displacement_method") == want);
                        let out = graph
                            .links
                            .iter()
                            .find(|l| l.dst == 0 && l.inlet == "displacement")
                            .context("displacement output link")?;
                        ensure!(out.src == id && out.out == "displacement");
                    }
                    _ => {
                        nodes.push(node(
                            3,
                            "ShaderNodeMath",
                            0,
                            vec![
                                socket(31, "Value", true, SocketValue::Float(h)),
                                socket(32, "Value_001", true, SocketValue::Float(m)),
                            ],
                            vec![socket(33, "Value", false, SocketValue::Float(0.))],
                        ));
                        links.push(link(3, 3, 33, 1, 13));
                        let mut scene = Scene::default();
                        let graph = surface::graph_method(
                            &file,
                            &tree(nodes, links),
                            &mut scene,
                            Path::new("."),
                            "ShaderNodeOutputMaterial",
                            method,
                        )?
                        .context("material graph")?;
                        let out = graph
                            .links
                            .iter()
                            .find(|l| l.dst == 0 && l.inlet == "displacement")
                            .context("displacement output link")?;
                        if method == "bump" {
                            let source = graph.nodes.get(&out.src).context("source")?;
                            ensure!(source.ty == "math" && out.out == "value");
                            ensure!(find_node(&graph, "vector_displacement").is_none());
                        } else {
                            wrapped += 1;
                            let (wid, wrap) =
                                find_node(&graph, "vector_displacement").context("wrapper")?;
                            ensure!(out.src == wid && out.out == "displacement");
                            ensure!(enum_param(wrap, "space") == Some("world"));
                            ensure!(f32_param(wrap, "midlevel") == Some(0.));
                            ensure!(f32_param(wrap, "scale") == Some(1.));
                            ensure!(enum_param(wrap, "displacement_method") == expected_method);
                            let input = graph
                                .links
                                .iter()
                                .find(|l| l.dst == wid && l.inlet == "vector")
                                .context("wrapper input")?;
                            ensure!(graph.nodes[&input.src].ty == "math");
                        }
                    }
                }
            }
            ensure!(modes.iter().all(|&n| n > 250), "modes {modes:?}");
            ensure!(wrapped > 100);
            Ok(())
        }

        #[test]
        fn p_pc_64_group_roots_and_wide_graphs() -> Result<()> {
            let file = Blend::parse(SOURCE)?;
            let group = file
                .ids("NT")
                .find(|v| v.id_name() == "Surface")
                .context("group datablock")?;
            let group_old = group.old();
            let inner = NodeTree::from_value(group);
            let group_in = inner
                .nodes
                .iter()
                .find(|n| n.idname == "NodeGroupInput")
                .context("group input")?;
            let group_out = inner
                .nodes
                .iter()
                .find(|n| n.idname == "NodeGroupOutput")
                .context("group output")?;
            let mut grouped = 0usize;
            for seed in 0..TRIALS {
                let mut next = rng(seed + 23 * TRIALS);
                let out = output(1);
                let mut g = node(2, "ShaderNodeGroup", 0, vec![], vec![]);
                g.id = group_old;
                let mut fresh = 0x5000u64;
                for s in &group_in.outputs {
                    fresh += 1;
                    g.inputs
                        .push(socket(fresh, &s.identifier, true, s.default.clone()));
                }
                for s in group_out
                    .inputs
                    .iter()
                    .filter(|s| s.identifier != "__extend__")
                {
                    fresh += 1;
                    let mut o = socket(fresh, &s.identifier, false, s.default.clone());
                    o.type_code = s.type_code;
                    g.outputs.push(o);
                }
                let group_out_socket = g.outputs[0].old;
                let mut nodes = vec![out, g];
                let mut links = vec![link(1, 2, group_out_socket, 1, 11)];
                // Random reroutes on the active path between the group and output.
                let reroutes = (next() % 4) as usize;
                let mut prev_src = 2u64;
                let mut prev_sock = group_out_socket;
                for r in 0..reroutes {
                    let id = 20 + r as u64;
                    nodes.push(node(
                        id,
                        "NodeReroute",
                        0,
                        vec![socket(
                            id * 10 + 1,
                            "Input",
                            true,
                            SocketValue::Vector([0.; 4]),
                        )],
                        vec![socket(
                            id * 10 + 2,
                            "Output",
                            false,
                            SocketValue::Vector([0.; 4]),
                        )],
                    ));
                    links.push(link(10 + r as u64, prev_src, prev_sock, id, id * 10 + 1));
                    prev_src = id;
                    prev_sock = id * 10 + 2;
                }
                links[0] = link(1, prev_src, prev_sock, 1, 11);
                // Stale links with null endpoints and disconnected groups must not
                // invalidate the active group path.
                let stale = (next() % 4) as usize;
                for i in 0..stale {
                    let l = link(100 + i as u64, 0, 700 + i as u64, 2, 800 + i as u64);
                    links.push(l);
                }
                let bad = node(60, "ShaderNodeGroup", 0, vec![], vec![]);
                nodes.push(bad);
                if next().is_multiple_of(2) {
                    let mut muted = link(200, 0, 900, 0, 901);
                    muted.muted = true;
                    links.push(muted);
                }
                let mut scene = Scene::default();
                let graph = surface::graph_method(
                    &file,
                    &tree(nodes, links),
                    &mut scene,
                    Path::new("."),
                    "ShaderNodeOutputMaterial",
                    "bump",
                )?
                .context("group material graph")?;
                ensure!(graph.nodes.values().any(|n| n.ty == "principled_bsdf"));
                ensure!(graph.nodes.values().all(|n| n.ty != "group"));
                ensure!(
                    graph
                        .links
                        .iter()
                        .any(|l| l.dst == 0 && l.inlet == "surface")
                );
                grouped += 1;
            }
            ensure!(grouped == TRIALS);
            let mut wide = 0usize;
            for seed in 0..TRIALS {
                let mut next = rng(seed + 29 * TRIALS);
                let chain = 1 + (next() % 220) as usize;
                let mut nodes = vec![output(1)];
                let mut links = Vec::new();
                for i in 0..chain {
                    let id = 10 + i as u64;
                    nodes.push(node(
                        id,
                        "ShaderNodeMath",
                        0,
                        vec![
                            socket(
                                id * 10 + 1,
                                "Value",
                                true,
                                SocketValue::Float(real(&mut next)),
                            ),
                            socket(
                                id * 10 + 2,
                                "Value_001",
                                true,
                                SocketValue::Float(real(&mut next)),
                            ),
                        ],
                        vec![socket(id * 10 + 3, "Value", false, SocketValue::Float(0.))],
                    ));
                    if i > 0 {
                        let prev = id - 1;
                        links.push(link(1000 + i as u64, prev, prev * 10 + 3, id, id * 10 + 1));
                    }
                }
                let last = 10 + chain as u64 - 1;
                links.push(link(5000, last, last * 10 + 3, 1, 11));
                let mut scene = Scene::default();
                let graph = surface::graph_method(
                    &file,
                    &tree(nodes, links),
                    &mut scene,
                    Path::new("."),
                    "ShaderNodeOutputMaterial",
                    "bump",
                )?
                .context("wide graph")?;
                ensure!(graph.nodes.len() == chain + 1);
                ensure!(graph.links.len() == chain + 1);
                ensure!(graph.nodes.values().filter(|n| n.ty == "math").count() == chain);
                ensure!(graph.encode().is_ok());
                if chain > 128 {
                    wide += 1;
                }
            }
            ensure!(wide > 300, "wide graphs {wide}");
            Ok(())
        }

        #[test]
        fn p_pc_64_new_nodes_lower_with_independent_expectations() -> Result<()> {
            let file = Blend::parse(SOURCE)?;
            let mut counts = [0usize; 5];
            for seed in 0..TRIALS {
                let mut next = rng(seed + 31 * TRIALS);
                let scenario = (next() % 5) as usize;
                counts[scenario] += 1;
                let mut nodes = vec![output(1)];
                let links;
                match scenario {
                    0 => {
                        let component = (next() % 2) as i16;
                        let (size, smooth) = (real(&mut next), real(&mut next));
                        let dir = triple(&mut next);
                        let mut normal_node = node(
                            5,
                            "ShaderNodeNormal",
                            0,
                            vec![socket(51, "Normal", true, SocketValue::Vector([0.; 4]))],
                            vec![
                                socket(
                                    52,
                                    "Normal",
                                    false,
                                    SocketValue::Vector([dir[0], dir[1], dir[2], 0.]),
                                ),
                                socket(53, "Dot", false, SocketValue::Float(0.)),
                            ],
                        );
                        normal_node.outputs[0].default =
                            SocketValue::Vector([dir[0], dir[1], dir[2], 0.]);
                        let mut toon = node(
                            4,
                            "ShaderNodeBsdfToon",
                            component,
                            vec![
                                socket(41, "Color", true, SocketValue::Color([0.1, 0.2, 0.3, 1.])),
                                socket(42, "Size", true, SocketValue::Float(size)),
                                socket(43, "Smooth", true, SocketValue::Float(smooth)),
                                socket(44, "Normal", true, SocketValue::Vector([0.; 4])),
                            ],
                            vec![shader_socket(45, "BSDF", false)],
                        );
                        toon.inputs[3].linked = true;
                        nodes.push(diffuse(2, [0.5, 0.5, 0.5, 1.]));
                        nodes.push(mix(3, 0.25));
                        nodes.push(toon);
                        nodes.push(normal_node);
                        links = vec![
                            link(1, 2, 24, 3, 32),
                            link(2, 4, 45, 3, 33),
                            link(3, 3, 34, 1, 11),
                            link(4, 5, 52, 4, 44),
                        ];
                        let mut scene = Scene::default();
                        let graph = surface::graph_method(
                            &file,
                            &tree(nodes, links),
                            &mut scene,
                            Path::new("."),
                            "ShaderNodeOutputMaterial",
                            "bump",
                        )?
                        .context("toon graph")?;
                        let (toon_id, n) = find_node(&graph, "toon_bsdf").context("toon")?;
                        let want = if component == 0 { "diffuse" } else { "glossy" };
                        ensure!(enum_param(n, "component") == Some(want));
                        ensure!(f32_param(n, "size") == Some(size));
                        ensure!(f32_param(n, "smooth") == Some(smooth));
                        let (normal_id, normal) = find_node(&graph, "normal").context("normal")?;
                        let Value::F3(actual) =
                            normal.params.get("direction").context("direction")?
                        else {
                            bail!("direction type");
                        };
                        ensure!((0..3).all(|i| (actual[i] - dir[i]).abs() < 1e-6));
                        ensure!(graph.links.iter().any(|l| l.dst == toon_id
                            && l.inlet == "normal"
                            && l.src == normal_id
                            && l.out == "normal"));
                    }
                    1 => {
                        let dir = triple(&mut next);
                        let rough = real(&mut next);
                        let mut normal = node(
                            4,
                            "ShaderNodeNormal",
                            0,
                            vec![socket(41, "Normal", true, SocketValue::Vector([0.; 4]))],
                            vec![
                                socket(
                                    42,
                                    "Normal",
                                    false,
                                    SocketValue::Vector([dir[0], dir[1], dir[2], 0.]),
                                ),
                                socket(43, "Dot", false, SocketValue::Float(0.)),
                            ],
                        );
                        normal.outputs[0].default =
                            SocketValue::Vector([dir[0], dir[1], dir[2], 0.]);
                        let mut diff = diffuse(2, [0.5, 0.5, 0.5, 1.]);
                        diff.inputs[0].linked = true;
                        diff.inputs[1].default = SocketValue::Float(rough);
                        nodes.push(diff);
                        nodes.push(normal);
                        links = vec![link(1, 2, 24, 1, 11), link(2, 4, 43, 2, 21)];
                        let mut scene = Scene::default();
                        let graph = surface::graph_method(
                            &file,
                            &tree(nodes, links),
                            &mut scene,
                            Path::new("."),
                            "ShaderNodeOutputMaterial",
                            "bump",
                        )?
                        .context("normal graph")?;
                        let (nid, n) = find_node(&graph, "normal").context("normal node")?;
                        let Value::F3(actual) = n.params.get("direction").context("direction")?
                        else {
                            bail!("direction type");
                        };
                        ensure!((0..3).all(|i| (actual[i] - dir[i]).abs() < 1e-6));
                        ensure!(graph.links.iter().any(|l| l.src == nid && l.out == "dot"));
                    }
                    2 => {
                        let code = (next() % 8) as i16;
                        let color = [0.2, 0.4, 0.7, 1.];
                        let (scale, radius) = (real(&mut next).abs(), triple(&mut next));
                        let mut sss = node(
                            4,
                            "ShaderNodeSubsurfaceScattering",
                            code,
                            vec![
                                socket(41, "Color", true, SocketValue::Color(color)),
                                socket(42, "Scale", true, SocketValue::Float(scale)),
                                socket(
                                    43,
                                    "Radius",
                                    true,
                                    SocketValue::Vector([radius[0], radius[1], radius[2], 0.]),
                                ),
                                socket(44, "IOR", true, SocketValue::Float(1.4)),
                                socket(45, "Roughness", true, SocketValue::Float(0.5)),
                                socket(46, "Anisotropy", true, SocketValue::Float(0.1)),
                                socket(47, "Normal", true, SocketValue::Vector([0.; 4])),
                            ],
                            vec![shader_socket(48, "BSSRDF", false)],
                        );
                        sss.inputs[0].default = SocketValue::Color(color);
                        nodes.push(diffuse(2, [0.5, 0.5, 0.5, 1.]));
                        nodes.push(mix(3, 0.4));
                        nodes.push(sss);
                        links = vec![
                            link(1, 2, 24, 3, 32),
                            link(2, 4, 48, 3, 33),
                            link(3, 3, 34, 1, 11),
                        ];
                        let mut scene = Scene::default();
                        let graph = surface::graph_method(
                            &file,
                            &tree(nodes, links),
                            &mut scene,
                            Path::new("."),
                            "ShaderNodeOutputMaterial",
                            "bump",
                        )?
                        .context("sss graph")?;
                        let (sid, n) = find_node(&graph, "subsurface_scattering").context("sss")?;
                        let want = match code {
                            3 => "burley",
                            4 => "random_walk_legacy",
                            5 => "random_walk_skin",
                            _ => "random_walk",
                        };
                        ensure!(enum_param(n, "method") == Some(want));
                        ensure!(f32_param(n, "scale") == Some(scale));
                        ensure!(
                            graph
                                .links
                                .iter()
                                .any(|l| l.src == sid && l.out == "BSSRDF")
                        );
                    }
                    3 => {
                        let sheen = next().is_multiple_of(2);
                        let variant = (next() % 2) as i16;
                        let rough = real(&mut next);
                        let sigma = real(&mut next);
                        if sheen {
                            let mut n = node(
                                4,
                                "ShaderNodeBsdfSheen",
                                variant,
                                vec![
                                    socket(
                                        41,
                                        "Color",
                                        true,
                                        SocketValue::Color([0.7, 0.6, 0.5, 1.]),
                                    ),
                                    socket(42, "Roughness", true, SocketValue::Float(rough)),
                                    socket(43, "Normal", true, SocketValue::Vector([0.; 4])),
                                ],
                                vec![shader_socket(44, "BSDF", false)],
                            );
                            n.inputs[2].linked = true;
                            nodes.push(n);
                        } else {
                            let mut n = node(
                                4,
                                "ShaderNodeBsdfVelvet",
                                variant,
                                vec![
                                    socket(
                                        41,
                                        "Color",
                                        true,
                                        SocketValue::Color([0.7, 0.6, 0.5, 1.]),
                                    ),
                                    socket(42, "Sigma", true, SocketValue::Float(sigma)),
                                    socket(43, "Normal", true, SocketValue::Vector([0.; 4])),
                                ],
                                vec![shader_socket(44, "BSDF", false)],
                            );
                            n.inputs[2].linked = true;
                            nodes.push(n);
                        }
                        // A linked normal source for the sheen normal input.
                        nodes.push(node(
                            5,
                            "ShaderNodeNewGeometry",
                            0,
                            vec![],
                            vec![socket(
                                51,
                                "Normal",
                                false,
                                SocketValue::Vector([0., 0., 1., 0.]),
                            )],
                        ));
                        nodes.push(diffuse(2, [0.4, 0.4, 0.4, 1.]));
                        nodes.push(mix(3, 0.5));
                        links = vec![
                            link(1, 2, 24, 3, 32),
                            link(2, 4, 44, 3, 33),
                            link(3, 3, 34, 1, 11),
                            link(4, 5, 51, 4, 43),
                        ];
                        let mut upgraded = tree(nodes, links.clone());
                        ensure!(upgrade_tree((400, 11), &mut upgraded, |_| None).is_some());
                        let mut scene = Scene::default();
                        let graph = surface::graph_method(
                            &file,
                            &upgraded,
                            &mut scene,
                            Path::new("."),
                            "ShaderNodeOutputMaterial",
                            "bump",
                        )?
                        .context("sheen graph")?;
                        let (sid, n) = find_node(&graph, "sheen_bsdf").context("sheen")?;
                        let want_dist = if sheen && variant == 1 {
                            "microfiber"
                        } else {
                            "ashikhmin"
                        };
                        ensure!(enum_param(n, "distribution") == Some(want_dist));
                        let want_rough = if sheen { rough } else { sigma };
                        ensure!(f32_param(n, "roughness") == Some(want_rough));
                        ensure!(
                            graph
                                .links
                                .iter()
                                .any(|l| l.dst == sid && l.inlet == "normal")
                        );
                    }
                    _ => {
                        let outputs = [
                            ("Index", "index", 0),
                            ("Random", "random", 0),
                            ("Age", "age", 0),
                            ("Lifetime", "lifetime", 0),
                            ("Location", "location", 1),
                            ("Size", "size", 0),
                            ("Velocity", "velocity", 1),
                            ("Angular Velocity", "angular_velocity", 1),
                        ];
                        let pick = (next() % outputs.len() as u32) as usize;
                        let (ui, reg, vector) = outputs[pick];
                        let out_socket = socket(
                            42,
                            ui,
                            false,
                            if vector == 1 {
                                SocketValue::Vector([
                                    real(&mut next),
                                    real(&mut next),
                                    real(&mut next),
                                    0.,
                                ])
                            } else {
                                SocketValue::Float(real(&mut next))
                            },
                        );
                        let mut particle = node(4, "ShaderNodeParticleInfo", 0, vec![], vec![]);
                        let mut s = out_socket.clone();
                        s.old = 42;
                        particle.outputs.push(s);
                        let mut diff = diffuse(2, [0.5, 0.5, 0.5, 1.]);
                        diff.inputs[0].linked = true;
                        nodes.push(diff);
                        nodes.push(particle);
                        links = vec![link(1, 2, 24, 1, 11), link(2, 4, 42, 2, 21)];
                        let mut scene = Scene::default();
                        let graph = surface::graph_method(
                            &file,
                            &tree(nodes, links),
                            &mut scene,
                            Path::new("."),
                            "ShaderNodeOutputMaterial",
                            "bump",
                        )?
                        .context("particle graph")?;
                        let (pid, n) = find_node(&graph, "particle_info").context("particle")?;
                        ensure!(n.params.is_empty());
                        ensure!(graph.links.iter().any(|l| l.src == pid && l.out == reg));
                    }
                }
            }
            ensure!(counts.iter().all(|&n| n > 150), "counts {counts:?}");
            Ok(())
        }

        #[test]
        fn p_pc_64_legacy_versioning_rules() -> Result<()> {
            let mut counts = [0usize; 4];
            for seed in 0..TRIALS {
                let mut next = rng(seed + 37 * TRIALS);
                let kind = (next() % 4) as usize;
                counts[kind] += 1;
                match kind {
                    0 => {
                        let versions = [
                            (276u16, 0i64),
                            (279, 0),
                            (279, 2),
                            (279, 3),
                            (280, 0),
                            (280, 4),
                            (280, 5),
                            (281, 11),
                            (400, 11),
                            (503, 0),
                        ];
                        let version = versions[(next() % versions.len() as u32) as usize];
                        let mut out = output(1);
                        out.inputs.retain(|s| s.identifier != "Volume");
                        // Existing displacement node space conversion before 2.79.3.
                        let existing = !next().is_multiple_of(3);
                        let existing_space = (next() % 3) as i16;
                        let mut t;
                        if existing {
                            let mut disp = node(
                                3,
                                "ShaderNodeDisplacement",
                                existing_space,
                                vec![],
                                vec![socket(
                                    31,
                                    "Displacement",
                                    false,
                                    SocketValue::Vector([0.; 4]),
                                )],
                            );
                            disp.outputs[0].identifier = "Displacement".into();
                            t = tree(vec![out, disp], vec![link(1, 3, 31, 1, 13)]);
                        } else {
                            let mut source = node(
                                2,
                                "ShaderNodeMath",
                                0,
                                vec![],
                                vec![socket(21, "Value", false, SocketValue::Float(0.5))],
                            );
                            source.idname = if next().is_multiple_of(2) {
                                "ShaderNodeMath".into()
                            } else {
                                "ShaderNodeValue".into()
                            };
                            source.outputs[0].identifier = "Value".into();
                            t = tree(vec![out, source], vec![link(1, 2, 21, 1, 13)]);
                        }
                        let before = t
                            .nodes
                            .iter()
                            .find(|n| n.idname == "ShaderNodeDisplacement")
                            .map(|n| n.custom1);
                        ensure!(upgrade_tree(version, &mut t, |_| None).is_some());
                        let inserted =
                            version < (279, 2) || ((280, 0)..(280, 4)).contains(&version);
                        if existing {
                            let n = t
                                .nodes
                                .iter()
                                .find(|n| n.idname == "ShaderNodeDisplacement")
                                .context("existing displacement")?;
                            let want = if before == Some(2) {
                                2
                            } else if version < (279, 3) {
                                1
                            } else {
                                before.unwrap()
                            };
                            ensure!(n.custom1 == want, "space version {version:?}");
                            ensure!(
                                t.nodes
                                    .iter()
                                    .filter(|n| n.idname == "ShaderNodeDisplacement")
                                    .count()
                                    == 1
                            );
                        } else if inserted {
                            let n = t
                                .nodes
                                .iter()
                                .find(|n| n.idname == "ShaderNodeDisplacement")
                                .context("inserted displacement")?;
                            ensure!(n.custom1 == 1);
                            let mid = n
                                .inputs
                                .iter()
                                .find(|s| s.identifier == "Midlevel")
                                .context("mid")?;
                            let scale = n
                                .inputs
                                .iter()
                                .find(|s| s.identifier == "Scale")
                                .context("scale")?;
                            ensure!(matches!(mid.default, SocketValue::Float(v) if v == 0.));
                            ensure!(
                                matches!(scale.default, SocketValue::Float(v) if (v - 0.1).abs() < 1e-6)
                            );
                            let height = n
                                .inputs
                                .iter()
                                .find(|s| s.identifier == "Height")
                                .context("height")?;
                            let disp = n
                                .outputs
                                .iter()
                                .find(|s| s.identifier == "Displacement")
                                .context("out")?;
                            ensure!(t.links.iter().any(|l| l.from_node == 2
                                && l.to_node == n.old
                                && l.to_socket == height.old));
                            ensure!(t.links.iter().any(|l| l.from_node == n.old
                                && l.from_socket == disp.old
                                && l.to_node == 1
                                && l.to_socket == 13));
                        } else {
                            ensure!(t.nodes.iter().all(|n| n.idname != "ShaderNodeDisplacement"));
                            ensure!(
                                t.links.iter().any(|l| l.from_node == 2
                                    && l.to_node == 1
                                    && l.to_socket == 13)
                            );
                        }
                    }
                    1 => {
                        let versions = [
                            (276u16, 0i64),
                            (280, 5),
                            (281, 10),
                            (281, 11),
                            (400, 0),
                            (503, 0),
                        ];
                        let version = versions[(next() % versions.len() as u32) as usize];
                        let mut voronoi = node(
                            2,
                            "ShaderNodeTexVoronoi",
                            0,
                            vec![],
                            vec![
                                socket(21, "Color", false, SocketValue::Color([0.; 4])),
                                socket(22, "Fac", false, SocketValue::Float(0.)),
                            ],
                        );
                        voronoi.outputs[1].identifier = "Fac".into();
                        voronoi.outputs[1].name = "Fac".into();
                        let mut t = tree(vec![voronoi], vec![]);
                        ensure!(upgrade_tree(version, &mut t, |_| None).is_some());
                        let s = &t.nodes[0].outputs[1];
                        if version < (281, 11) {
                            ensure!(s.identifier == "Distance" && s.name == "Distance");
                        } else {
                            ensure!(s.identifier == "Fac" && s.name == "Fac");
                        }
                    }
                    2 => {
                        let versions = [(276u16, 0i64), (400, 11), (400, 12), (503, 0)];
                        let version = versions[(next() % versions.len() as u32) as usize];
                        let mode = (next() % 3) as i16;
                        let mut velvet = node(
                            2,
                            "ShaderNodeBsdfVelvet",
                            mode,
                            vec![
                                socket(21, "Color", true, SocketValue::Color([0.5, 0.5, 0.5, 1.])),
                                socket(22, "Sigma", true, SocketValue::Float(real(&mut next))),
                                socket(23, "Normal", true, SocketValue::Vector([0.; 4])),
                            ],
                            vec![shader_socket(24, "BSDF", false)],
                        );
                        velvet.outputs[0].identifier = "BSDF".into();
                        let mut t = tree(vec![velvet], vec![]);
                        ensure!(upgrade_tree(version, &mut t, |_| None).is_some());
                        let n = &t.nodes[0];
                        if version < (400, 12) {
                            ensure!(n.idname == "ShaderNodeBsdfSheen");
                            ensure!(n.custom1 == 0);
                            let s = n
                                .inputs
                                .iter()
                                .find(|s| s.identifier == "Roughness")
                                .context("roughness")?;
                            ensure!(s.name == "Roughness");
                        } else {
                            ensure!(n.idname == "ShaderNodeBsdfVelvet");
                            ensure!(n.custom1 == mode);
                            ensure!(n.inputs.iter().any(|s| s.identifier == "Sigma"));
                        }
                    }
                    _ => {
                        // A mapping node saved before 2.81.8 moves its transform to sockets.
                        let versions = [(276u16, 0i64), (281, 7), (281, 8), (503, 0)];
                        let version = versions[(next() % versions.len() as u32) as usize];
                        let loc = triple(&mut next);
                        let rot = [0., 0., 0.];
                        let scale = [1., 1., 1.];
                        let mapping = node(
                            2,
                            "ShaderNodeMapping",
                            0,
                            vec![
                                socket(21, "Vector", true, SocketValue::Vector([0.; 4])),
                                socket(22, "Location", true, SocketValue::Vector([0.; 4])),
                                socket(23, "Rotation", true, SocketValue::Vector([0.; 4])),
                                socket(24, "Scale", true, SocketValue::Vector([1., 1., 1., 0.])),
                            ],
                            vec![socket(25, "Vector", false, SocketValue::Vector([0.; 4]))],
                        );
                        let mut t = tree(vec![mapping], vec![]);
                        let legacy = crate::blend_bridge::groups::legacy_nodes::LegacyMapping {
                            kind: 0,
                            location: loc,
                            rotation: rot,
                            scale,
                            min: None,
                            max: None,
                        };
                        let before_nodes = t.nodes.len();
                        ensure!(
                            upgrade_tree(version, &mut t, |_| Some(
                                crate::blend_bridge::groups::legacy_nodes::LegacyMapping {
                                    ..legacy
                                }
                            ))
                            .is_some()
                        );
                        let n = &t.nodes[0];
                        let loc_socket = n
                            .inputs
                            .iter()
                            .find(|s| s.identifier == "Location")
                            .context("location")?;
                        let want = if version < (281, 8) { loc } else { [0.; 3] };
                        match loc_socket.default {
                            SocketValue::Vector(v)
                                if (0..3).all(|i| (v[i] - want[i]).abs() < 1e-6) => {}
                            _ => bail!("mapping location version"),
                        }
                        if version < (281, 8) {
                            ensure!(t.nodes.len() == before_nodes);
                        }
                    }
                }
            }
            ensure!(counts.iter().all(|&n| n > 150), "counts {counts:?}");
            Ok(())
        }
    }

    // P-PC-58: particle PATH hair follows Blender's key interpolation,
    // child offset, shaperadius and curve arc-length attributes.
    #[allow(clippy::needless_range_loop)]
    mod p_pc_58_hair {
        use super::super::super::*;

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
            (next() % 1_000_001) as f32 / 1_000_000.0
        }

        fn signed(next: &mut impl FnMut() -> u32) -> f32 {
            unit(next) * 2.0 - 1.0
        }

        fn key_weights(t: f64, bspline: bool) -> [f64; 4] {
            if bspline {
                [
                    (1.0 - t).powi(3) / 6.0,
                    (3.0 * t.powi(3) - 6.0 * t * t + 4.0) / 6.0,
                    (-3.0 * t.powi(3) + 3.0 * t * t + 3.0 * t + 1.0) / 6.0,
                    t.powi(3) / 6.0,
                ]
            } else {
                let fc = 0.71;
                [
                    -fc * t.powi(3) + 2.0 * fc * t * t - fc * t,
                    (2.0 - fc) * t.powi(3) + (fc - 3.0) * t * t + 1.0,
                    (fc - 2.0) * t.powi(3) + (3.0 - 2.0 * fc) * t * t + fc * t,
                    fc * t.powi(3) - fc * t * t,
                ]
            }
        }

        #[test]
        fn p_pc_58_parent_path_interpolation() {
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let n = 2 + (next() % 7) as usize;
                let mut time = signed(&mut next);
                let mut keys = Vec::new();
                let mut co = [0f32; 3];
                for _ in 0..n {
                    time += 0.05 + unit(&mut next) * 0.5;
                    for c in &mut co {
                        *c += signed(&mut next) * 2.0;
                    }
                    keys.push((co, time));
                }
                let axes = std::array::from_fn::<_, 3, _>(|_| {
                    std::array::from_fn::<_, 3, _>(|_| signed(&mut next))
                });
                let origin = std::array::from_fn::<_, 3, _>(|_| signed(&mut next) * 4.0);
                let segments = 2 + (next() % 15) as usize;
                let bspline = next() & 1 == 0;
                let got =
                    ba_blend::hair::sample_parent_path(&keys, &axes, origin, bspline, segments)
                        .context("parent path")
                        .unwrap();
                assert_eq!(got.len(), segments + 1, "seed {seed}");
                let birth = keys[0].1 as f64;
                let diet = keys[n - 1].1 as f64;
                let mut hi = 1usize;
                for k in 0..=segments {
                    let t = k as f64 / segments as f64;
                    let real_t = birth + t * (diet - birth);
                    while hi + 1 < n && (keys[hi].1 as f64) < real_t {
                        hi += 1;
                    }
                    let lo = hi - 1;
                    let p0 = keys[lo.saturating_sub(1)].0;
                    let p1 = keys[lo].0;
                    let p2 = keys[hi].0;
                    let p3 = keys[(hi + 1).min(n - 1)].0;
                    let span = keys[hi].1 as f64 - keys[lo].1 as f64;
                    let kt = if span != 0.0 {
                        (real_t - keys[lo].1 as f64) / span
                    } else {
                        0.0
                    };
                    let w = key_weights(kt, bspline);
                    assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-9, "seed {seed}");
                    let local = std::array::from_fn::<f64, 3, _>(|c| {
                        w[0] * p0[c] as f64
                            + w[1] * p1[c] as f64
                            + w[2] * p2[c] as f64
                            + w[3] * p3[c] as f64
                    });
                    let expected = std::array::from_fn::<f64, 3, _>(|c| {
                        origin[c] as f64
                            + axes[0][c] as f64 * local[0]
                            + axes[1][c] as f64 * local[1]
                            + axes[2][c] as f64 * local[2]
                    });
                    for c in 0..3 {
                        assert!(
                            (got[k][c] as f64 - expected[c]).abs() < 2e-4,
                            "seed {seed} key {k} axis {c}: {} vs {}",
                            got[k][c],
                            expected[c]
                        );
                    }
                }
                if !bspline {
                    let mapped = |p: [f32; 3]| -> [f64; 3] {
                        std::array::from_fn(|c| {
                            origin[c] as f64
                                + axes[0][c] as f64 * p[0] as f64
                                + axes[1][c] as f64 * p[1] as f64
                                + axes[2][c] as f64 * p[2] as f64
                        })
                    };
                    let first = mapped(keys[0].0);
                    let last = mapped(keys[n - 1].0);
                    for c in 0..3 {
                        assert!((got[0][c] as f64 - first[c]).abs() < 2e-4);
                        assert!((got[segments][c] as f64 - last[c]).abs() < 2e-4);
                    }
                }
            }
        }

        fn rotate(q: [f64; 4], p: [f64; 3]) -> [f64; 3] {
            let (w, x, y, z) = (q[0], q[1], q[2], q[3]);
            let t = [
                2.0 * (y * p[2] - z * p[1]),
                2.0 * (z * p[0] - x * p[2]),
                2.0 * (x * p[1] - y * p[0]),
            ];
            [
                p[0] + w * t[0] + (y * t[2] - z * t[1]),
                p[1] + w * t[1] + (z * t[0] - x * t[2]),
                p[2] + w * t[2] + (x * t[1] - y * t[0]),
            ]
        }

        #[test]
        fn p_pc_58_child_offset_and_face_weights() {
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                for quad in [false, true] {
                    let u = unit(&mut next);
                    let v = unit(&mut next);
                    let w = ba_blend::hair::mean_value_weights(u, v, quad);
                    let mut sum = 0f64;
                    for value in w {
                        assert!(value.is_finite() && value >= -1e-5, "seed {seed}");
                        sum += value as f64;
                    }
                    assert!((sum - 1.0).abs() < 2e-4, "seed {seed} quad {quad}");
                    let (pu, pv) = if quad {
                        (u as f64, v as f64)
                    } else if u + v > 1.0 {
                        (u as f64, 1.0 - v as f64)
                    } else {
                        (1.0 - u as f64, v as f64)
                    };
                    let verts: &[[f64; 2]] = if quad {
                        &[[0., 0.], [1., 0.], [1., 1.], [0., 1.]]
                    } else {
                        &[[0., 0.], [1., 0.], [1., 1.]]
                    };
                    let x: f64 = w.iter().zip(verts).map(|(wi, p)| *wi as f64 * p[0]).sum();
                    let y: f64 = w.iter().zip(verts).map(|(wi, p)| *wi as f64 * p[1]).sum();
                    assert!((x - pu).abs() < 2e-4, "seed {seed} quad {quad} x");
                    assert!((y - pv).abs() < 2e-4, "seed {seed} quad {quad} y");
                }
                let mut q = std::array::from_fn::<f64, 4, _>(|_| signed(&mut next) as f64);
                let norm = q.iter().map(|v| v * v).sum::<f64>().sqrt();
                if norm < 1e-3 {
                    q = [1., 0., 0., 0.];
                } else {
                    for v in &mut q {
                        *v /= norm;
                    }
                }
                let parent = std::array::from_fn::<_, 3, _>(|_| signed(&mut next) * 3.0);
                let fuv = std::array::from_fn::<_, 4, _>(|_| signed(&mut next));
                let flat = unit(&mut next);
                let radius = 0.01 + unit(&mut next) * 0.5;
                let got =
                    ba_blend::hair::place_child(&fuv, parent, q.map(|v| v as f32), flat, radius);
                let local = [
                    fuv[0] as f64 * radius as f64 * flat as f64,
                    fuv[1] as f64 * radius as f64,
                    fuv[2] as f64 * radius as f64,
                ];
                let rot = rotate(q, local);
                for c in 0..3 {
                    let expected = parent[c] as f64 + rot[c];
                    assert!(
                        (got[c] as f64 - expected).abs() < 2e-4,
                        "seed {seed} child axis {c}"
                    );
                }
            }
        }

        #[test]
        fn p_pc_58_shape_radius() {
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let shape = (signed(&mut next) * 0.95) as f64;
                let root = 0.001 + unit(&mut next) * 0.05;
                let tip = unit(&mut next) * root;
                let time = unit(&mut next);
                let got = ba_blend::hair::shape_radius(shape as f32, root, tip, time);
                let base = 1.0 - time as f64;
                let shaped = if shape == 0.0 {
                    base
                } else if shape < 0.0 {
                    base.powf(1.0 + shape)
                } else {
                    base.powf(1.0 / (1.0 - shape))
                };
                let expected = shaped * (root as f64 - tip as f64) + tip as f64;
                assert!(
                    (got as f64 - expected).abs() < 5e-5 * (root as f64).max(1e-3),
                    "seed {seed}: {got} vs {expected}"
                );
                let start = ba_blend::hair::shape_radius(shape as f32, root, tip, 0.0);
                let end = ba_blend::hair::shape_radius(shape as f32, root, tip, 1.0);
                assert!((start as f64 - root as f64).abs() < 1e-5, "seed {seed}");
                assert!((end as f64 - tip as f64).abs() < 1e-5, "seed {seed}");
            }
        }

        #[test]
        fn p_pc_58_hair_info() {
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let curves = 1 + (next() % 8) as usize;
                let mut positions = Vec::new();
                let mut offsets = vec![0u32];
                let mut expected_lengths = Vec::new();
                for _ in 0..curves {
                    let keys = 2 + (next() % 7) as usize;
                    let mut p = std::array::from_fn::<_, 3, _>(|_| signed(&mut next) * 2.0);
                    positions.push(p);
                    let mut length = 0.0f64;
                    for _ in 1..keys {
                        let q = std::array::from_fn::<_, 3, _>(|_| signed(&mut next) * 2.0);
                        let mut d = 0.0f64;
                        for c in 0..3 {
                            let delta = q[c] as f64 - p[c] as f64;
                            d += delta * delta;
                        }
                        if !next().is_multiple_of(11) {
                            p = q;
                            positions.push(p);
                            length += d.sqrt();
                        } else {
                            positions.push(p);
                        }
                    }
                    expected_lengths.push(length);
                    offsets.push(positions.len() as u32);
                }
                let (intercept, length) = ba_blend::hair::hair_info(&positions, &offsets);
                assert_eq!(intercept.len(), positions.len(), "seed {seed}");
                assert_eq!(length.len(), curves, "seed {seed}");
                for (curve, &expected) in expected_lengths.iter().enumerate() {
                    let start = offsets[curve] as usize;
                    let end = offsets[curve + 1] as usize;
                    assert!(
                        (length[curve] as f64 - expected).abs() < 5e-5,
                        "seed {seed} curve {curve}: {} vs {expected}",
                        length[curve]
                    );
                    let mut acc = 0.0f64;
                    for key in start..end {
                        let norm = if expected > 0.0 { acc / expected } else { 0.0 };
                        assert!(
                            (intercept[key] as f64 - norm).abs() < 5e-5,
                            "seed {seed} curve {curve} key {key}"
                        );
                        if key + 1 < end {
                            let a = positions[key];
                            let b = positions[key + 1];
                            let mut d = 0.0f64;
                            for c in 0..3 {
                                let delta = b[c] as f64 - a[c] as f64;
                                d += delta * delta;
                            }
                            acc += d.sqrt();
                        }
                    }
                    assert!((intercept[start] - 0.0).abs() < 1e-6, "seed {seed}");
                    if expected > 0.0 {
                        assert!((intercept[end - 1] - 1.0).abs() < 5e-5, "seed {seed}");
                    }
                }
            }
        }
    }

    mod p_pc_66_round2_parity {
        use super::super::super::*;
        use ba_blend::material::{Link, Node, NodeTree, Socket, SocketValue};
        use ba_geonodes_gpu::{Engine, Mesh as GpuMesh, Modifier, Subsurf, Topology, Vec3};
        use mesh_nodes::{Data, Geo};

        const TRIALS: usize = 1024;
        const EVAL: &[u8] = include_bytes!("../../crates/ba-core/tests/fixtures/eval/eval.blend");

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
            (next() % 4096) as f32 / 4096.0
        }

        fn signed(next: &mut impl FnMut() -> u32) -> f32 {
            unit(next) * 2.0 - 1.0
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
                custom1: i16,
                custom2: i16,
                inputs: &[(&str, i32, SocketValue)],
                outputs: &[(&str, i32)],
            ) -> (usize, u64) {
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
                    custom1,
                    custom2,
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
                (self.nodes.len() - 1, old)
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

        fn seg_closest(p: [f64; 3], a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
            let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let ap = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
            let l2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
            if l2 <= 0.0 {
                return a;
            }
            let t = ((ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / l2).clamp(0.0, 1.0);
            [a[0] + ab[0] * t, a[1] + ab[1] * t, a[2] + ab[2] * t]
        }

        fn tri_dist(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
            let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let n = [
                ab[1] * ac[2] - ab[2] * ac[1],
                ab[2] * ac[0] - ab[0] * ac[2],
                ab[0] * ac[1] - ab[1] * ac[0],
            ];
            let nl2 = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
            let best_edge = || {
                [
                    seg_closest(p, a, b),
                    seg_closest(p, b, c),
                    seg_closest(p, c, a),
                ]
                .into_iter()
                .map(|q| {
                    let d = [p[0] - q[0], p[1] - q[1], p[2] - q[2]];
                    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
                })
                .fold(f64::INFINITY, f64::min)
            };
            if nl2 <= 1e-24 {
                return best_edge();
            }
            let ap = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
            let h = (ap[0] * n[0] + ap[1] * n[1] + ap[2] * n[2]) / nl2;
            let proj = [p[0] - n[0] * h, p[1] - n[1] * h, p[2] - n[2] * h];
            let edge_ok = |u: [f64; 3], v: [f64; 3]| {
                let e = [v[0] - u[0], v[1] - u[1], v[2] - u[2]];
                let w = [proj[0] - u[0], proj[1] - u[1], proj[2] - u[2]];
                let cx = [
                    e[1] * w[2] - e[2] * w[1],
                    e[2] * w[0] - e[0] * w[2],
                    e[0] * w[1] - e[1] * w[0],
                ];
                cx[0] * n[0] + cx[1] * n[1] + cx[2] * n[2] >= -1e-12
            };
            if edge_ok(a, b) && edge_ok(b, c) && edge_ok(c, a) {
                let d = [p[0] - proj[0], p[1] - proj[1], p[2] - proj[2]];
                (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
            } else {
                best_edge()
            }
        }

        #[test]
        fn p_pc_66_sample_nearest_quad_proximity_and_shader_attr_packing() -> Result<()> {
            let bytes = ba_blend::writer::Scene::default().encode(ba_blend::Compression::Raw)?;
            let file = Blend::parse(&bytes)?;
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let dom_code = (seed % 4) as i16;
                // Build a non-degenerate quad target (0, 1, 2, 3) plus query vertices.
                let q0 = [
                    signed(&mut next),
                    signed(&mut next),
                    signed(&mut next) * 0.2,
                ];
                let q1 = [
                    q0[0] + 1.0 + unit(&mut next),
                    q0[1] + 0.1 * signed(&mut next),
                    q0[2],
                ];
                let q2 = [
                    q1[0] + 0.1 * signed(&mut next),
                    q0[1] + 1.0 + unit(&mut next),
                    q0[2] + 0.1 * signed(&mut next),
                ];
                let q3 = [q0[0] + 0.1 * signed(&mut next), q2[1], q0[2]];
                let positions = vec![q0, q1, q2, q3];
                let edges = vec![[0, 1], [1, 2], [2, 3], [3, 0]];
                let corner_verts = vec![0, 1, 2, 3];
                let corner_edges = vec![0, 1, 2, 3];
                let face_offsets = vec![0, 4];
                let input = Geo {
                    positions: positions.clone(),
                    edges: edges.clone(),
                    corner_verts: corner_verts.clone(),
                    corner_edges,
                    face_offsets,
                    complete: true,
                    ..Geo::default()
                };
                let sample_pt = [
                    signed(&mut next) * 2.5,
                    signed(&mut next) * 2.5,
                    signed(&mut next) * 2.5,
                ];

                let mut g = Graph::default();
                let (gi, _) = g.node("NodeGroupInput", 0, 0, &[], &[("Geometry", 10)]);
                let (cxyz, _) = g.node(
                    "ShaderNodeCombineXYZ",
                    0,
                    0,
                    &[
                        ("X", 0, SocketValue::Float(sample_pt[0])),
                        ("Y", 0, SocketValue::Float(sample_pt[1])),
                        ("Z", 0, SocketValue::Float(sample_pt[2])),
                    ],
                    &[("Vector", 1)],
                );
                let (sn, _) = g.node(
                    "GeometryNodeSampleNearest",
                    0,
                    dom_code,
                    &[
                        ("Geometry", 10, SocketValue::None),
                        ("Sample Position", 1, SocketValue::Vector([0.0; 4])),
                    ],
                    &[("Index", 6)],
                );
                let (prox, prox_old) = g.node(
                    "GeometryNodeProximity",
                    0,
                    0,
                    &[
                        ("Target", 10, SocketValue::None),
                        ("Source Position", 1, SocketValue::Vector([0.0; 4])),
                    ],
                    &[("Position", 1), ("Distance", 0)],
                );
                let (store_idx, store_idx_old) = g.node(
                    "GeometryNodeStoreNamedAttribute",
                    0,
                    0,
                    &[
                        ("Geometry", 10, SocketValue::None),
                        ("Selection", 4, SocketValue::Bool(true)),
                        ("Name", 7, SocketValue::String("near_idx".into())),
                        ("Value", 0, SocketValue::Float(0.0)),
                    ],
                    &[("Geometry", 10)],
                );
                let (store_dist, store_dist_old) = g.node(
                    "GeometryNodeStoreNamedAttribute",
                    0,
                    2,
                    &[
                        ("Geometry", 10, SocketValue::None),
                        ("Selection", 4, SocketValue::Bool(true)),
                        ("Name", 7, SocketValue::String("quad_dist".into())),
                        ("Value", 0, SocketValue::Float(0.0)),
                    ],
                    &[("Geometry", 10)],
                );
                let (store_vec, store_vec_old) = g.node(
                    "GeometryNodeStoreNamedAttribute",
                    0,
                    0,
                    &[
                        ("Geometry", 10, SocketValue::None),
                        ("Selection", 4, SocketValue::Bool(true)),
                        ("Name", 7, SocketValue::String("near_pos".into())),
                        ("Value", 1, SocketValue::Vector([0.0; 4])),
                    ],
                    &[("Geometry", 10)],
                );
                let (go, _) = g.node(
                    "NodeGroupOutput",
                    0,
                    0,
                    &[("Geometry", 10, SocketValue::None)],
                    &[],
                );
                g.link((gi, "Geometry"), (sn, "Geometry"));
                g.link((cxyz, "Vector"), (sn, "Sample Position"));
                g.link((gi, "Geometry"), (prox, "Target"));
                g.link((cxyz, "Vector"), (prox, "Source Position"));
                g.link((gi, "Geometry"), (store_idx, "Geometry"));
                g.link((sn, "Index"), (store_idx, "Value"));
                g.link((store_idx, "Geometry"), (store_dist, "Geometry"));
                g.link((prox, "Distance"), (store_dist, "Value"));
                g.link((store_dist, "Geometry"), (store_vec, "Geometry"));
                g.link((prox, "Position"), (store_vec, "Value"));
                g.link((store_vec, "Geometry"), (go, "Geometry"));

                let mut syn = nodes_mesh::Synthetic::default();
                syn.trees.insert(1, g.tree(1));
                syn.storage.insert((prox_old, "target_element"), 2);
                syn.storage.insert((store_idx_old, "domain"), 0);
                syn.storage.insert((store_idx_old, "data_type"), 10);
                syn.storage.insert((store_dist_old, "domain"), 2);
                syn.storage.insert((store_dist_old, "data_type"), 10);
                syn.storage.insert((store_vec_old, "domain"), 0);
                syn.storage.insert((store_vec_old, "data_type"), 48);

                let mut budget = usize::MAX;
                let out = nodes_mesh::evaluate_group(&file, Some(&syn), 1, input, &mut budget)?;

                // Independent model of SampleNearest domain positions.
                let dom_pts: Vec<[f32; 3]> = match dom_code {
                    0 | 3 => positions.clone(),
                    1 => edges
                        .iter()
                        .map(|&[a, b]| {
                            let pa = positions[a as usize];
                            let pb = positions[b as usize];
                            [
                                0.5 * (pa[0] + pb[0]),
                                0.5 * (pa[1] + pb[1]),
                                0.5 * (pa[2] + pb[2]),
                            ]
                        })
                        .collect(),
                    _ => vec![[
                        0.25 * (q0[0] + q1[0] + q2[0] + q3[0]),
                        0.25 * (q0[1] + q1[1] + q2[1] + q3[1]),
                        0.25 * (q0[2] + q1[2] + q2[2] + q3[2]),
                    ]],
                };
                let mut best_idx = 0usize;
                let mut best_d2 = f64::INFINITY;
                for (idx, &pt) in dom_pts.iter().enumerate() {
                    let dx = f64::from(pt[0]) - f64::from(sample_pt[0]);
                    let dy = f64::from(pt[1]) - f64::from(sample_pt[1]);
                    let dz = f64::from(pt[2]) - f64::from(sample_pt[2]);
                    let d2 = dx * dx + dy * dy + dz * dz;
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_idx = idx;
                    }
                }
                let Some(near_attr) = out.attr("near_idx") else {
                    anyhow::bail!("missing near_idx");
                };
                let Data::Float(near_vals) = &near_attr.data else {
                    anyhow::bail!("unexpected near_idx type");
                };
                ensure!(
                    (near_vals[0] - best_idx as f32).abs() < 1e-5,
                    "seed {seed}: near_idx {} vs {best_idx}",
                    near_vals[0]
                );

                // Independent quad proximity distance across triangulated quad.
                let mut tri_buf = Vec::new();
                crate::triangulate::triangles(4, |i| positions[i], &mut tri_buf)?;
                let sp64 = sample_pt.map(f64::from);
                let expected_dist = tri_buf
                    .iter()
                    .map(|&[a, b, c]| {
                        tri_dist(
                            sp64,
                            positions[a].map(f64::from),
                            positions[b].map(f64::from),
                            positions[c].map(f64::from),
                        )
                    })
                    .fold(f64::INFINITY, f64::min) as f32;
                let Some(dist_attr) = out.attr("quad_dist") else {
                    anyhow::bail!("missing quad_dist");
                };
                let Data::Float(dist_vals) = &dist_attr.data else {
                    anyhow::bail!("unexpected quad_dist type");
                };
                ensure!(
                    (dist_vals[0] - expected_dist).abs() <= 1e-4,
                    "seed {seed}: quad_dist {} vs {expected_dist}",
                    dist_vals[0]
                );

                // Lower to BlendMesh and verify both shader RGBA copies and typed round-trip.
                let lowered = out.to_mesh(&[], &[])?;
                let near_rgba = lowered
                    .colors
                    .iter()
                    .find(|c| c.name == "near_idx")
                    .context("shader near_idx color")?;
                ensure!(
                    near_rgba.domain == ba_blend::mesh::MeshDomain::Point
                        && near_rgba.values[0]
                            == [best_idx as f32, best_idx as f32, best_idx as f32, 1.0],
                    "seed {seed}: unexpected near_idx RGBA {:?}",
                    near_rgba.values[0]
                );
                let face_rgba = lowered
                    .colors
                    .iter()
                    .find(|c| c.name == "quad_dist")
                    .context("shader quad_dist color")?;
                ensure!(
                    face_rgba.domain == ba_blend::mesh::MeshDomain::Face
                        && (face_rgba.values[0][0] - expected_dist).abs() <= 1e-4
                        && face_rgba.values[0][0] == face_rgba.values[0][1]
                        && face_rgba.values[0][1] == face_rgba.values[0][2],
                    "seed {seed}: unexpected quad_dist RGBA {:?}",
                    face_rgba.values[0]
                );
                let roundtrip = Geo::from_mesh(&file, &lowered, &[], false)?;
                ensure!(
                    matches!(
                        roundtrip.attr("near_idx").map(|a| &a.data),
                        Some(Data::Float(_))
                    ) && matches!(
                        roundtrip.attr("near_pos").map(|a| &a.data),
                        Some(Data::Vector(_))
                    ),
                    "seed {seed}: typed attribute roundtrip lost kind"
                );
            }
            Ok(())
        }

        #[test]
        fn p_pc_66_subsurf_face_varying_uv_smoothing_modes() -> Result<()> {
            let engine = Engine::cpu();
            // 3x3 vertex grid -> 4 quads sharing interior vertex 4.
            let pts: Vec<Vec3> = (0..9)
                .map(|i| Vec3::new((i % 3) as f32, (i / 3) as f32, 0.0))
                .collect();
            let indices = vec![
                0, 1, 4, 3, // Q0
                1, 2, 5, 4, // Q1
                3, 4, 7, 6, // Q2
                4, 5, 8, 7, // Q3
            ];
            let face_offsets = vec![0, 4, 8, 12, 16];
            let before = GpuMesh::new(
                &engine,
                &pts,
                Topology {
                    indices,
                    face_offsets,
                },
                &[],
            )?;
            let op = Modifier::Subsurf(Subsurf {
                levels: 1,
                simple: false,
            });
            let after = op.apply(&engine, &before)?;

            for seed in 0..TRIALS {
                let mut next = rng(seed);
                // Randomized warped UV lattice on the 9 vertices, optionally splitting vertex 4 across a seam.
                let base_uv: Vec<[f32; 2]> = (0..9)
                    .map(|i| {
                        [
                            (i % 3) as f32 + 0.35 * signed(&mut next),
                            (i / 3) as f32 + 0.35 * signed(&mut next),
                        ]
                    })
                    .collect();
                let seam = seed % 3 == 0;
                let quad_verts = [[0usize, 1, 4, 3], [1, 2, 5, 4], [3, 4, 7, 6], [4, 5, 8, 7]];
                let mut uvs = Vec::with_capacity(16);
                for (q, verts) in quad_verts.iter().enumerate() {
                    for &v in verts {
                        let mut uv = base_uv[v];
                        if seam && q >= 2 {
                            uv[0] += 2.0;
                        }
                        uvs.push(uv);
                    }
                }

                let uv_none =
                    corner_uv::remap_corners_uv(&op, &before, &after, &uvs, Some((0, 6)))?;
                let uv_corn =
                    corner_uv::remap_corners_uv(&op, &before, &after, &uvs, Some((1, 6)))?;
                let uv_pres =
                    corner_uv::remap_corners_uv(&op, &before, &after, &uvs, Some((4, 6)))?;
                let uv_all = corner_uv::remap_corners_uv(&op, &before, &after, &uvs, Some((5, 6)))?;
                ensure!(
                    uv_none.len() == 64
                        && uv_corn.len() == 64
                        && uv_pres.len() == 64
                        && uv_all.len() == 64
                );

                // Outer corner 0 of Q0 (`inc_f == 1`) stays pinned under NONE (0), PRESERVE_CORNERS (1),
                // and PRESERVE_BOUNDARIES (4), while ALL (5) smooths it along boundary 3 - 0 - 1.
                ensure!(
                    (uv_none[0][0] - base_uv[0][0]).abs() < 1e-5
                        && (uv_corn[0][0] - base_uv[0][0]).abs() < 1e-5
                        && (uv_pres[0][0] - base_uv[0][0]).abs() < 1e-5,
                    "seed {seed}: pinned corner drifted"
                );
                let exp_c0 = [
                    (base_uv[3][0] + 4.0 * base_uv[0][0] + base_uv[1][0]) / 6.0,
                    (base_uv[3][1] + 4.0 * base_uv[0][1] + base_uv[1][1]) / 6.0,
                ];
                ensure!(
                    (uv_all[0][0] - exp_c0[0]).abs() < 2e-3
                        && (uv_all[0][1] - exp_c0[1]).abs() < 2e-3
                        && ((uv_all[0][0] - base_uv[0][0]).abs()
                            + (uv_all[0][1] - base_uv[0][1]).abs()
                            > 0.01),
                    "seed {seed}: ALL corner {:?} vs {:?}",
                    uv_all[0],
                    exp_c0
                );

                if !seam {
                    // Stitched interior vertex 4 (corner 8) converges to the bicubic Catmull-Clark limit:
                    // (16*u4 + 4*(u1+u3+u5+u7) + (u0+u2+u6+u8)) / 36.
                    let exp_int: [f32; 2] = std::array::from_fn(|k| {
                        (16.0 * base_uv[4][k]
                            + 4.0 * (base_uv[1][k] + base_uv[3][k] + base_uv[5][k] + base_uv[7][k])
                            + (base_uv[0][k] + base_uv[2][k] + base_uv[6][k] + base_uv[8][k]))
                            / 36.0
                    });
                    ensure!(
                        (uv_pres[8][0] - exp_int[0]).abs() < 2e-3
                            && (uv_pres[8][1] - exp_int[1]).abs() < 2e-3
                            && (uv_corn[8][0] - uv_pres[8][0]).abs() < 1e-6,
                        "seed {seed}: stitched interior {:?} vs {:?}",
                        uv_pres[8],
                        exp_int
                    );
                } else {
                    // Along the horizontal seam (3 - 4 - 5), PRESERVE_BOUNDARIES (4) pins seam vertex 4,
                    // whereas PRESERVE_CORNERS (1) smooths it along the 2-face seam crease: (u3 + 4*u4 + u5)/6.
                    ensure!(
                        (uv_pres[8][0] - base_uv[4][0]).abs() < 1e-5
                            && (uv_pres[8][1] - base_uv[4][1]).abs() < 1e-5,
                        "seed {seed}: PRESERVE_BOUNDARIES failed to pin seam"
                    );
                    let exp_seam: [f32; 2] = std::array::from_fn(|k| {
                        (base_uv[3][k] + 4.0 * base_uv[4][k] + base_uv[5][k]) / 6.0
                    });
                    ensure!(
                        (uv_corn[8][0] - exp_seam[0]).abs() < 2e-3
                            && (uv_corn[8][1] - exp_seam[1]).abs() < 2e-3,
                        "seed {seed}: seam crease {:?} vs {:?}",
                        uv_corn[8],
                        exp_seam
                    );
                }
            }
            Ok(())
        }

        #[test]
        fn p_pc_66_font_offset_dilation_and_curve_bevel_factor_trim() -> Result<()> {
            let dna = Blend::parse(EVAL)?;
            let header = dna.header();
            let end = dna.as_bytes().len() - header.block_size();
            let curve_sdna = dna.dna().find("Curve").context("Curve")?;
            let curve_size = dna.dna().structure(curve_sdna).context("Curve size")?.size;
            let vfont_sdna = dna.dna().find("VFont").context("VFont")?;
            let vfont_size = dna.dna().structure(vfont_sdna).context("VFont size")?.size;
            let nurb_sdna = dna.dna().find("Nurb").context("Nurb")?;
            let nurb_size = dna.dna().structure(nurb_sdna).context("Nurb size")?.size;
            let bp_sdna = dna.dna().find("BPoint").context("BPoint")?;
            let bp_size = dna.dna().structure(bp_sdna).context("BPoint size")?.size;

            const FONT_CU: u64 = 0x7d10_0000;
            const FONT_STR: u64 = 0x7d10_1000;
            const FONT_VF: u64 = 0x7d10_2000;
            const BEV_CU: u64 = 0x7d20_0000;
            const BEV_NU: u64 = 0x7d20_1000;
            const BEV_BP: u64 = 0x7d20_2000;
            const PTS_N: usize = 5;

            let text_bytes = b"Compress\0";
            let mut bytes = dna.as_bytes()[..end].to_vec();
            for (code, old, sdna, count, len, payload) in [
                (*b"VF\0\0", FONT_VF, vfont_sdna, 1usize, vfont_size, None),
                (*b"CU\0\0", FONT_CU, curve_sdna, 1usize, curve_size, None),
                (
                    *b"DATA",
                    FONT_STR,
                    0usize,
                    1usize,
                    text_bytes.len(),
                    Some(&text_bytes[..]),
                ),
                (*b"CU\0\0", BEV_CU, curve_sdna, 1usize, curve_size, None),
                (*b"DATA", BEV_NU, nurb_sdna, 1usize, nurb_size, None),
                (*b"DATA", BEV_BP, bp_sdna, PTS_N, bp_size * PTS_N, None),
            ] {
                let head = ba_blend::Block {
                    code,
                    old,
                    sdna,
                    count,
                    len,
                    start: 0,
                };
                bytes.extend(head.encode(header)?);
                if let Some(p) = payload {
                    bytes.extend_from_slice(p);
                } else {
                    bytes.resize(bytes.len() + len, 0);
                }
            }
            bytes.extend(&dna.as_bytes()[end..]);

            let write_ptr = |buf: &mut [u8], ofs: usize, sz: usize, val: u64| {
                if sz == 8 {
                    buf[ofs..ofs + 8].copy_from_slice(&val.to_le_bytes());
                } else {
                    buf[ofs..ofs + 4].copy_from_slice(&(val as u32).to_le_bytes());
                }
            };
            let write_i = |buf: &mut [u8], ofs: usize, sz: usize, val: i64| match sz {
                1 => buf[ofs] = val as u8,
                2 => buf[ofs..ofs + 2].copy_from_slice(&(val as i16).to_le_bytes()),
                4 => buf[ofs..ofs + 4].copy_from_slice(&(val as i32).to_le_bytes()),
                8 => buf[ofs..ofs + 8].copy_from_slice(&val.to_le_bytes()),
                _ => unreachable!(),
            };
            let write_f32 = |buf: &mut [u8], ofs: usize, val: f32| {
                buf[ofs..ofs + 4].copy_from_slice(&val.to_le_bytes());
            };

            // Locate block-relative field offsets once and mutate payloads via `Blend::data_mut`.
            let mut bl = Blend::from_reader(bytes.as_slice(), 64 << 20)?;
            let (
                f_str,
                f_len,
                f_fsize,
                f_linedist,
                f_spacing,
                f_wordspace,
                f_ulheight,
                f_flag,
                f_offset,
            ) = {
                let fcu = bl.get(FONT_CU).context("font cu")?;
                (
                    (
                        fcu.field("str").context("str")?.offset(),
                        fcu.field("str").context("str")?.bytes().len(),
                    ),
                    fcu.field("len_char32")
                        .or_else(|| fcu.field("len"))
                        .map(|f| (f.offset(), f.bytes().len()))
                        .context("len")?,
                    fcu.field("fsize").context("fsize")?.offset(),
                    fcu.field("linedist").context("linedist")?.offset(),
                    fcu.field("spacing").context("spacing")?.offset(),
                    fcu.field("wordspace").context("wordspace")?.offset(),
                    fcu.field("ulheight").context("ulheight")?.offset(),
                    (
                        fcu.field("flag").context("flag")?.offset(),
                        fcu.field("flag").context("flag")?.bytes().len(),
                    ),
                    fcu.field("offset")
                        .or_else(|| fcu.field("width"))
                        .context("offset")?
                        .offset(),
                )
            };
            let (
                b_flag,
                b_first,
                b_last,
                b_bevel,
                b_offset,
                b_bevresol,
                b_fac1,
                b_fac2,
                b_map1,
                b_map2,
            ) = {
                let bcu = bl.get(BEV_CU).context("bev cu")?;
                (
                    (
                        bcu.field("flag").context("flag")?.offset(),
                        bcu.field("flag").context("flag")?.bytes().len(),
                    ),
                    (
                        bcu.field("nurb.first").context("nurb.first")?.offset(),
                        bcu.field("nurb.first").context("nurb.first")?.bytes().len(),
                    ),
                    (
                        bcu.field("nurb.last").context("nurb.last")?.offset(),
                        bcu.field("nurb.last").context("nurb.last")?.bytes().len(),
                    ),
                    bcu.field("bevel_radius")
                        .or_else(|| bcu.field("ext2"))
                        .context("bevel_radius")?
                        .offset(),
                    bcu.field("offset")
                        .or_else(|| bcu.field("width"))
                        .context("offset")?
                        .offset(),
                    (
                        bcu.field("bevresol").context("bevresol")?.offset(),
                        bcu.field("bevresol").context("bevresol")?.bytes().len(),
                    ),
                    bcu.field("bevfac1").context("bevfac1")?.offset(),
                    bcu.field("bevfac2").context("bevfac2")?.offset(),
                    (
                        bcu.field("bevfac1_mapping").context("map1")?.offset(),
                        bcu.field("bevfac1_mapping").context("map1")?.bytes().len(),
                    ),
                    (
                        bcu.field("bevfac2_mapping").context("map2")?.offset(),
                        bcu.field("bevfac2_mapping").context("map2")?.bytes().len(),
                    ),
                )
            };
            let (nu_type, nu_pntsu, nu_pntsv, nu_resolu, nu_bp) = {
                let nu = bl.get(BEV_NU).context("nurb")?;
                (
                    (
                        nu.field("type").context("type")?.offset(),
                        nu.field("type").context("type")?.bytes().len(),
                    ),
                    (
                        nu.field("pntsu").context("pntsu")?.offset(),
                        nu.field("pntsu").context("pntsu")?.bytes().len(),
                    ),
                    (
                        nu.field("pntsv").context("pntsv")?.offset(),
                        nu.field("pntsv").context("pntsv")?.bytes().len(),
                    ),
                    (
                        nu.field("resolu").context("resolu")?.offset(),
                        nu.field("resolu").context("resolu")?.bytes().len(),
                    ),
                    (
                        nu.field("bp").context("bp")?.offset(),
                        nu.field("bp").context("bp")?.bytes().len(),
                    ),
                )
            };
            let (bp_vec, bp_rad) = {
                let bp0 = bl.get(BEV_BP).context("bp")?;
                (
                    bp0.field("vec").context("vec")?.offset(),
                    bp0.field("radius").context("radius")?.offset(),
                )
            };

            let (f_vfont, f_resolu, vf_path) = {
                let fcu = bl.get(FONT_CU).context("font cu")?;
                let vf = bl.get(FONT_VF).context("vfont")?;
                let vf_pf = vf
                    .field("filepath")
                    .or_else(|| vf.field("name"))
                    .context("vfont filepath")?
                    .offset();
                (
                    (
                        fcu.field("vfont").context("vfont")?.offset(),
                        fcu.field("vfont").context("vfont")?.bytes().len(),
                    ),
                    (
                        fcu.field("resolu").context("resolu")?.offset(),
                        fcu.field("resolu").context("resolu")?.bytes().len(),
                    ),
                    vf_pf,
                )
            };
            {
                let d = bl.data_mut(FONT_VF)?;
                d[vf_path..vf_path + 10].copy_from_slice(b"<builtin>\0");
            }
            {
                let d = bl.data_mut(FONT_CU)?;
                write_ptr(d, f_vfont.0, f_vfont.1, FONT_VF);
                write_i(d, f_resolu.0, f_resolu.1, 12);
                write_ptr(d, f_str.0, f_str.1, FONT_STR);
                write_i(d, f_len.0, f_len.1, 8);
                write_f32(d, f_fsize, 0.25);
                write_f32(d, f_linedist, 1.0);
                write_f32(d, f_spacing, 1.0);
                write_f32(d, f_wordspace, 1.0);
                write_f32(d, f_ulheight, 0.05);
                write_i(d, f_flag.0, f_flag.1, 2 | 4);
                write_f32(d, f_offset, 1.0);
            }
            {
                let d = bl.data_mut(BEV_CU)?;
                write_i(d, b_flag.0, b_flag.1, 1 | (1 << 12));
                write_ptr(d, b_first.0, b_first.1, BEV_NU);
                write_ptr(d, b_last.0, b_last.1, BEV_NU);
                write_f32(d, b_bevel, 0.05);
                write_f32(d, b_offset, 1.0);
                write_i(d, b_bevresol.0, b_bevresol.1, 2);
            }
            {
                let d = bl.data_mut(BEV_NU)?;
                write_i(d, nu_type.0, nu_type.1, 0);
                write_i(d, nu_pntsu.0, nu_pntsu.1, PTS_N as i64);
                write_i(d, nu_pntsv.0, nu_pntsv.1, 1);
                write_i(d, nu_resolu.0, nu_resolu.1, 4);
                write_ptr(d, nu_bp.0, nu_bp.1, BEV_BP);
            }
            {
                let d = bl.data_mut(BEV_BP)?;
                for k in 0..PTS_N {
                    let base = k * bp_size;
                    write_f32(d, bp_vec + base, k as f32);
                    write_f32(d, bp_vec + base + 4, 0.0);
                    write_f32(d, bp_vec + base + 8, 0.0);
                    write_f32(d, bp_vec + base + 12, 1.0);
                    write_f32(d, bp_rad + base, 1.0);
                }
            }

            let base_font = ba_blend::font::tessellate(&bl, FONT_CU).context("base font")?;
            ensure!(base_font.positions.len() > 500);

            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let ofs = 1.0 + 0.0005 + unit(&mut next) * 0.004;
                {
                    let d = bl.data_mut(FONT_CU)?;
                    write_f32(d, f_offset, ofs);
                }
                let map_mode = (seed % 3) as i64;
                if seed % 16 == 0 {
                    let f = unit(&mut next);
                    {
                        let d = bl.data_mut(BEV_CU)?;
                        write_i(d, b_map1.0, b_map1.1, map_mode);
                        write_i(d, b_map2.0, b_map2.1, map_mode);
                        write_f32(d, b_fac1, f);
                        write_f32(d, b_fac2, f);
                    }
                    let trimmed = ba_blend::curves::tessellate(&bl, BEV_CU).context("empty bev")?;
                    ensure!(
                        trimmed.positions.is_empty(),
                        "seed {seed}: non-empty zero span"
                    );
                } else {
                    let mut a = unit(&mut next) * 0.85;
                    let mut b = (a + 0.05 + unit(&mut next) * 0.9).min(1.0);
                    if b - a < 0.02 {
                        a = 0.1;
                        b = 0.7;
                    }
                    let (lo, hi) = (a, b);
                    if seed % 2 == 1 {
                        std::mem::swap(&mut a, &mut b);
                    }
                    {
                        let d = bl.data_mut(BEV_CU)?;
                        write_i(d, b_map1.0, b_map1.1, map_mode);
                        write_i(d, b_map2.0, b_map2.1, map_mode);
                        write_f32(d, b_fac1, a);
                        write_f32(d, b_fac2, b);
                    }
                    let fmesh = ba_blend::font::tessellate(&bl, FONT_CU).context("dilated font")?;
                    ensure!(
                        fmesh.positions.len() >= 400
                            && fmesh.positions.iter().flatten().all(|v| v.is_finite()),
                        "seed {seed}: dilated font lost glyphs ({})",
                        fmesh.positions.len()
                    );

                    let cmesh = ba_blend::curves::tessellate(&bl, BEV_CU).context("trimmed bev")?;
                    ensure!(
                        !cmesh.positions.is_empty() && cmesh.positions.len() % 8 == 0,
                        "seed {seed}: unexpected ring vertex count {}",
                        cmesh.positions.len()
                    );
                    // On our uniform 4-unit X-axis polyline [0, 4], every mapping places the
                    // first ring at x = 4 * lo and the last ring at x = 4 * hi.
                    let x_min = cmesh
                        .positions
                        .iter()
                        .map(|p| p[0])
                        .fold(f32::INFINITY, f32::min);
                    let x_max = cmesh
                        .positions
                        .iter()
                        .map(|p| p[0])
                        .fold(f32::NEG_INFINITY, f32::max);
                    ensure!(
                        (x_min - 4.0 * lo).abs() <= 1e-3 && (x_max - 4.0 * hi).abs() <= 1e-3,
                        "seed {seed}: x span [{x_min}, {x_max}] vs [{}, {}]",
                        4.0 * lo,
                        4.0 * hi
                    );
                }
            }
            Ok(())
        }
    }
}
