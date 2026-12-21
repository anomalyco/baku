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
}
