use ba_cloth_gpu::{
    Point, Settings,
    softbody::{Cage, PRESETS, SoftSolver},
};
use glam::Vec3;
const REST: [Point; 4] = [[0., 0., 0.], [0.1, 0., 0.], [0., 0.1, 0.], [0., 0., 0.1]];
fn cage() -> Cage {
    Cage::explicit(REST.to_vec(), vec![[0, 1, 2, 3]])
}
fn ratio(p: &[Point]) -> f32 {
    let [a, b, c, d] = [0, 1, 2, 3].map(|i| Vec3::from(p[i]));
    (b - a).cross(c - a).dot(d - a) * 1000.
}

#[test]
fn preflight() {
    let mut m = PRESETS[0];
    m.poisson_ratio = 0.;
    assert_eq!(m.lame().unwrap(), (0., m.youngs_modulus / 2.));
    m.poisson_ratio = 0.496;
    assert!(m.lame().is_err());
    let s = Settings {
        budget_mb: 0,
        ..Default::default()
    };
    let build = |c| SoftSolver::new(c, &REST, &[0.; 4], PRESETS[0], s, &[], &[]);
    assert!(build(cage()).err().unwrap().contains("budget"));
    let mut c = cage();
    c.tets[0][0] = 4;
    assert!(build(c).err().unwrap().contains("index"));
    let mut c = cage();
    c.nodes[3] = c.nodes[0];
    assert!(build(c).err().unwrap().contains("degenerate"));
}

#[test]
#[ignore = "requires a GPU"]
fn inversion_and_collapse() {
    let settings = Settings {
        gravity: [0.; 3],
        iterations: 2,
        ..Default::default()
    };
    for z in [-0.1, 0., 0.1] {
        let mut pose = REST;
        pose[3][2] = z;
        let mut solver = SoftSolver::from_pose(
            cage(),
            &pose,
            &REST,
            &[1., 1., 1., 0.],
            PRESETS[3],
            settings,
            &[],
            &[],
        )
        .unwrap();
        println!("{} initial J {}", solver.adapter(), ratio(&pose));
        for _ in 0..10 {
            let p = solver.advance(&REST, &[]).unwrap();
            assert_eq!(&p[..3], &REST[..3]);
            assert!(ratio(&p) > 0.);
            pose.copy_from_slice(&p);
        }
        assert!((ratio(&pose) - 1.).abs() < 0.03);
    }
}
#[test]
#[ignore = "requires a GPU"]
fn moving_plane_replay() {
    let floor = |z| [[-1., -1., z], [1., -1., z], [0., 1., z]];
    let run = || {
        let mut solver = SoftSolver::new(
            cage(),
            &REST,
            &[0.; 4],
            PRESETS[1],
            Settings::default(),
            &floor(-0.1),
            &[[0, 1, 2]],
        )
        .unwrap();
        for frame in 0..12 {
            solver.enqueue(&REST, &floor(0.002 * frame as f32)).unwrap();
        }
        solver.drain().unwrap()
    };
    let frames = run();
    assert_eq!(frames, run());
    for (f, p) in frames.iter().enumerate() {
        assert!(
            p.iter().all(|v| v[2] >= 0.002 * f as f32 + 0.00299),
            "{f}: {p:?}"
        );
    }
}

#[test]
#[ignore = "requires a GPU"]
fn free_recovery_preserves_center_of_mass() {
    for pose in [REST.map(|[x, y, z]| [x, y, -z]), [[0.; 3]; 4]] {
        let mut solver = SoftSolver::from_pose(
            cage(),
            &pose,
            &REST,
            &[0.; 4],
            PRESETS[1],
            Settings {
                gravity: [0.; 3],
                iterations: 2,
                ..Default::default()
            },
            &[],
            &[],
        )
        .unwrap();
        let center = |p: &[Point]| p.iter().copied().map(Vec3::from).sum::<Vec3>() / 4.;
        for _ in 0..6 {
            let p = solver.advance(&REST, &[]).unwrap();
            assert!(center(&p).distance(center(&pose)) < 0.0001);
            assert!((ratio(&p) - 1.).abs() < 0.03);
        }
    }
}
