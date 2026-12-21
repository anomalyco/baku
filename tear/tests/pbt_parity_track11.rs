//! Native library tests run inside the cage evaluator. Every case builds
//! its own input and compares the native result with an independent model
//! of the Blender 5.3 rule it implements.
#![allow(unexpected_cfgs)]
#[cfg(not(feature = "standalone-mbt"))]
#[test]
fn parity_track11() {
    assert!(std::process::Command::new(env!("CARGO"))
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
        .success());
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
        use mesh_nodes::{Data, Domain, Geo, SurfaceTree};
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
                    if used {
                        norm(sum)
                    } else {
                        norm(p)
                    }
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
    }
}
