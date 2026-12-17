//! Stream changing poses, not a repeated static batch. The oracle below
//! deliberately reads back; the XPBD consumers only bind device buffers.
use ba_cloth_gpu::{
    Collider, PRESETS, Settings, Solver, Topology,
    softbody::{self, Cage, SoftSolver},
};
use ba_eval_gpu::{Mesh, Modifier, Pose};
use glam::{Mat4, Vec3};
use tear_pbt::prelude::*;

fn plane() -> Mesh {
    Mesh {
        positions: vec![[-1., -1., 0.], [1., -1., 0.], [1., 1., 0.], [-1., 1., 0.]],
        faces: vec![vec![0, 1, 2, 3]],
        edges: vec![[0, 1], [1, 2], [2, 3], [3, 0]],
    }
}
const LIMIT: u64 = 16 << 20;

#[test]
fn moving_stack() {
    if !ba_fluid_gpu::gpu_context::gpu_available() {
        return;
    }
    let _hold = ba_fluid_gpu::gpu_context::GpuContext::acquire().unwrap();
    property(
        r#gen::tuple((
            r#gen::u32_range(1..=2),
            r#gen::u32_range(0..=3),
            r#gen::f64_range(0.125..=0.75),
            r#gen::f64_range(-0.1..=0.1),
        )),
        |_cx, (levels, flags, factor, shift)| {
            let mesh = plane();
            let bone = Mat4::from_translation(Vec3::X * shift as f32)
                * Mat4::from_rotation_z(std::f32::consts::PI);
            let world = Mat4::from_scale(Vec3::new(
                if flags & 1 == 0 { 1.25 } else { -1.25 },
                0.75,
                1.5,
            ));
            let mut stack = [
                Modifier::Armature {
                    weights: vec![vec![(0, 1.)]; 4],
                    poses: vec![vec![Mat4::IDENTITY]],
                    rig_to_mesh: vec![],
                    preserve_volume: flags & 2 != 0,
                },
                Modifier::Smooth {
                    factor: factor as f32,
                    iterations: 2,
                    axes: [true; 3],
                    corrective: true,
                    only_smooth: false,
                },
                Modifier::Subsurf {
                    levels,
                    keep_corners: true,
                    limit: false,
                },
                Modifier::Shrinkwrap {
                    triangles: vec![[[-4., -4., 0.], [4., -4., 0.], [0., 4., 0.]]],
                    offset: 0.,
                },
            ];
            let n = (1 + (1usize << levels)).pow(2);
            let mut gpu = Collider::new(n, Some((&mesh, &stack)), LIMIT).unwrap();
            let bytes = gpu.bytes();
            prop_assert!(bytes <= LIMIT);
            prop_assert!(Collider::new(n, Some((&mesh, &stack)), bytes - 1).is_err());
            prop_assert!(Collider::new(n, Some((&mesh, &stack)), bytes).is_ok());
            let mut first = None;
            for dz in [0.0625, -0.125, 0.0625] {
                let pose = Pose {
                    armatures: vec![(vec![bone], Mat4::IDENTITY)],
                    targets: vec![Mat4::from_translation(Vec3::Z * dz).into()],
                };
                gpu.evaluate(pose, world, true).unwrap();
                let result = gpu.read_positions().unwrap();
                if let Modifier::Armature { poses, .. } = &mut stack[0] {
                    poses[0][0] = bone;
                }
                if let Modifier::Shrinkwrap { triangles, .. } = &mut stack[3] {
                    for p in &mut triangles[0] {
                        p[2] = dz;
                    }
                }
                let oracle = ba_eval_gpu::evaluate(&mesh, &stack, 1, LIMIT).unwrap();
                prop_assert_eq!(result.len(), n);
                for (a, b) in result.iter().zip(oracle.positions) {
                    let error = Vec3::from(*a).distance(world.transform_point3(b.into()));
                    prop_assert!(error <= 1e-6, "world delta {} mm", error * 1000.);
                    prop_assert!((a[2] - 1.5 * dz).abs() <= 1e-6);
                }
                if dz > 0. {
                    if let Some(old) = &first {
                        prop_assert_eq!(&result, old);
                    }
                    first = Some(result);
                }
            }
        },
    )
    .property_id("P-COLLIDER-1")
    .title("Streaming modifier parity and exact budget")
    .seed(0xc011_1de1)
    .runs(24)
    .check();
}

fn sweep(mirror: bool, speed: f32, cpu: bool) -> Vec<Vec<[f32; 3]>> {
    let mesh = plane();
    let world = Mat4::from_scale(Vec3::new(if mirror { -1.5 } else { 1.5 }, 0.8, 1.));
    let stack = [Modifier::Displace {
        axis: Some([0., 0., 1.]),
        distance: 0.003,
    }];
    let mut bodies = [
        Collider::new(4, None, LIMIT).unwrap(),
        Collider::new(4, (!cpu).then_some((&mesh, &stack[..])), LIMIT).unwrap(),
    ];
    let faces = [[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]];
    let rest = [
        [0., 0., 0.025],
        [0.1, 0., 0.025],
        [0., 0.1, 0.025],
        [0., 0., 0.125],
    ];
    let t = Topology::new(&rest[..3], &[[0, 1, 2]], &[], &[0.; 3], PRESETS[0]).unwrap();
    let init = [[0.; 3]; 8];
    let mut cloth = Solver::new(t, Settings::default(), &init, &faces).unwrap();
    let cage = Cage::explicit(rest.to_vec(), vec![[0, 1, 2, 3]]);
    let mut solid = SoftSolver::new(
        cage,
        &rest,
        &[0.; 4],
        softbody::PRESETS[1],
        Settings::default(),
        &init,
        &faces,
    )
    .unwrap();
    cloth.bind_evaluated(&bodies).unwrap();
    solid.bind_evaluated(&bodies).unwrap();
    for i in 0..=9 {
        let matrix = Mat4::from_translation(Vec3::Z * speed * i as f32) * world;
        bodies[0]
            .upload(&mesh.positions, Mat4::from_translation(-Vec3::Z), true)
            .unwrap();
        if cpu {
            let p = mesh
                .positions
                .iter()
                .map(|p| [p[0], p[1], 0.003])
                .collect::<Vec<_>>();
            bodies[1].upload(&p, matrix, true).unwrap();
        } else {
            bodies[1].evaluate(Pose::default(), matrix, true).unwrap();
        }
        if i > 0 {
            cloth.enqueue(&rest[..3], &[]).unwrap();
            solid.enqueue(&rest, &[]).unwrap();
        }
    }
    drop(bodies);
    let mut frames = cloth.drain().unwrap();
    frames.extend(solid.drain().unwrap());
    frames
}

#[test]
fn mixed_queued_sweeps() {
    if !ba_fluid_gpu::gpu_context::gpu_available() {
        return;
    }
    let _hold = ba_fluid_gpu::gpu_context::GpuContext::acquire().unwrap();
    property(
        r#gen::tuple((r#gen::u32_range(0..=1), r#gen::f64_range(0.001..=0.003))),
        |_cx, (sign, speed)| {
            let speed = speed as f32;
            let frames = sweep(sign == 1, speed, false);
            prop_assert_eq!(frames.len(), 18);
            for (i, frame) in frames.iter().enumerate() {
                let height = 0.003 + speed * (1 + i % 9) as f32;
                for p in frame {
                    prop_assert!(p[2] >= height, "frame {i} {p:?} penetrates {height}");
                }
            }
            prop_assert_eq!(&frames, &sweep(sign == 1, speed, true));
            prop_assert_eq!(&frames, &sweep(sign == 1, speed, false));
        },
    )
    .property_id("P-COLLIDER-2")
    .title("Mixed contact replay after producer drop")
    .seed(0xc011_1de2)
    // Each case creates six pipelines and runs both solvers three times.
    .slow_case_ms(Some(20_000))
    .total_generation_timeout_ms(Some(240_000))
    .runs(12)
    .check();
}

#[test]
fn sticky_shrinkwrap_admission() {
    if !ba_fluid_gpu::gpu_context::gpu_available() {
        return;
    }
    let _hold = ba_fluid_gpu::gpu_context::GpuContext::acquire().unwrap();
    property(r#gen::u32_range(1..=11), |_cx, late| {
        let mut mesh = plane();
        mesh.positions.truncate(3);
        mesh.faces = vec![vec![0, 1, 2]];
        mesh.edges = vec![[0, 1], [1, 2], [2, 0]];
        let tri = |z| [[-4., -4., z], [4., -4., z], [0., 4., z]];
        let stack = [Modifier::Shrinkwrap {
            triangles: vec![tri(-0.0625), tri(0.0625)],
            offset: 0.,
        }];
        let mut collider = Collider::new(3, Some((&mesh, &stack)), LIMIT).unwrap();
        let pose = |z| Pose {
            armatures: vec![],
            targets: vec![Mat4::from_translation(Vec3::Z * z).into()],
        };
        let good = pose(0.03125);
        let id = Mat4::IDENTITY;
        collider.evaluate(good.clone(), id, true).unwrap();
        let expected = collider.read_positions().unwrap();
        let mut poses = vec![good.clone(); 12];
        // The only near-tie may be followed by many clear frames.
        poses[late as usize] = pose(1e-7);
        let err = collider
            .admit_take(poses, id, &expected, LIMIT, || false)
            .unwrap_err();
        prop_assert!(err.contains("ambiguous SHRINKWRAP"));
        prop_assert_eq!(collider.read_positions().unwrap(), expected.clone());
        let mut wrong = expected.clone();
        wrong[0][2] += 2e-6;
        prop_assert!(
            collider
                .admit_take(vec![good.clone(); 12], id, &wrong, LIMIT, || false)
                .is_err()
        );
        collider
            .admit_take(vec![good.clone(); 12], id, &expected, LIMIT, || false)
            .unwrap();
        for _ in 0..11 {
            collider.evaluate(good.clone(), id, true).unwrap();
        }
        prop_assert!(collider.evaluate(pose(0.), id, true).is_err());
        prop_assert_eq!(collider.read_positions().unwrap(), expected);
    })
    .property_id("P-COLLIDER-3")
    .title("A single ambiguous pose rejects a whole take without advancing the sweep")
    .seed(0xc011_1de3)
    .runs(16)
    .check();
}
