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
}
