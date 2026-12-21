//! Native library tests run inside the cage evaluator. Every case builds
//! its own input and compares the native result with an independent model
//! of the Blender 5.3 rule it implements.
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
                let ctx = NodesContext {
                    objects: &objects,
                    skins: &skins,
                    worlds: &worlds,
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
}
