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
            Mat4::from_quat(Quat::from_axis_angle(
                Vec3::Z,
                -std::f32::consts::FRAC_PI_2,
            ))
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
                    ensure!(got_pick < len && got_pick == replay, "trial {trial}: pick replay");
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
            let mut rng = particle_geometry::Rng::new_srandom(
                31415926u32.wrapping_add(seed as u32),
            );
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
                    .filter(|m| {
                        m.show_render && !crate::blend_bridge::eval::skip_in_stack(&m.kind)
                    })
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
                    .filter(|m| {
                        m.show_render && !crate::blend_bridge::eval::skip_in_stack(&m.kind)
                    })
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
}
