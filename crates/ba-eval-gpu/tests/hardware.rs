//! This test executes every pipeline on the selected hardware backend.
use ba_eval_gpu::{DEFAULT_BUDGET, Mesh, Modifier, evaluate};
use glam::Mat4;

#[test]
#[ignore = "requires a hardware compute adapter"]
fn hardware_stack() {
    let mesh = Mesh {
        positions: vec![[-1., -1., 0.], [1., -1., 0.], [1., 1., 0.], [-1., 1., 0.]],
        faces: vec![vec![0, 1, 2, 3]],
        edges: vec![[0, 1], [1, 2], [2, 3], [3, 0]],
    };
    let arm = |preserve_volume| Modifier::Armature {
        rig_to_mesh: vec![],
        weights: vec![vec![(0, 1.)]; 4],
        poses: vec![vec![Mat4::IDENTITY], vec![Mat4::from_rotation_z(0.3)]],
        preserve_volume,
    };
    let result = evaluate(
        &mesh,
        &[
            arm(false),
            arm(true),
            Modifier::Displace {
                axis: Some([0., 0., 1.]),
                distance: 0.1,
            },
            Modifier::Smooth {
                factor: 0.3,
                iterations: 2,
                axes: [true; 3],
                corrective: true,
                only_smooth: false,
            },
            Modifier::Subsurf {
                levels: 2,
                keep_corners: true,
                limit: false,
            },
            Modifier::Shrinkwrap {
                triangles: vec![[[-5., -5., 1.], [5., -5., 1.], [0., 5., 1.]]],
                offset: 0.,
            },
            Modifier::Smooth {
                factor: 0.25,
                iterations: 2,
                axes: [true; 3],
                corrective: false,
                only_smooth: false,
            },
            Modifier::Displace {
                axis: None,
                distance: 0.125,
            },
            Modifier::WeightedNormal {
                weight: 50,
                threshold: 0.01,
                mode: 2,
            },
        ],
        2,
        DEFAULT_BUDGET,
    )
    .unwrap();
    println!("{}", result.adapter);
    assert_eq!(result.positions.len(), 50);
    assert_eq!(result.faces.len(), 16);
    assert_ne!(result.positions[0], result.positions[25]);
    assert!(result.positions.iter().all(|p| (p[2] - 1.125).abs() < 1e-5));
    assert!(result.normals.iter().all(|p| (p[2] - 1.).abs() < 1e-5));
}
