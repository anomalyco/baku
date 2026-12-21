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

    // P-PC-58: particle PATH hair follows Blender's key interpolation,
    // child offset, shaperadius and curve arc-length attributes.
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
                        if next() % 11 != 0 {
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
}
