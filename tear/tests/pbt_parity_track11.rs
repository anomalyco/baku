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
}
