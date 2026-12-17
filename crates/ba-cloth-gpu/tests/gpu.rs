use ba_cloth_gpu::{PRESETS, Settings, Solver, Topology};

fn sheet() -> Topology {
    Topology::new(
        &[
            [0., 0., 0.02],
            [0.1, 0., 0.02],
            [0., 0.1, 0.02],
            [0.1, 0.1, 0.02],
        ],
        &[[0, 1, 2], [2, 1, 3]],
        &[],
        &[1., 1., 0., 0.],
        PRESETS[0],
    )
    .unwrap()
}

#[test]
fn reject_before_device() {
    assert!(
        Solver::new(
            sheet(),
            Settings {
                budget_mb: 0,
                ..Default::default()
            },
            &[],
            &[]
        )
        .err()
        .unwrap()
        .contains("budget")
    );
}

#[test]
#[ignore = "requires GPU"]
fn pins_contact_and_replay() {
    let run = || {
        let mut body = [[-1., -1., 0.], [1., -1., 0.], [0., 1., 0.]];
        let mut solver = Solver::new(
            sheet(),
            Settings {
                iterations: 2,
                ..Default::default()
            },
            &body,
            &[[0, 1, 2]],
        )
        .unwrap();
        eprintln!("{}", solver.adapter());
        let mut log = vec![];
        for k in 1..=32 {
            let x = k as f32 * 0.001;
            for v in &mut body {
                v[2] = x * 0.25;
            }
            let mut goals = [[0.; 3]; 4];
            goals[0] = [x, 0., 0.02];
            goals[1] = [x + 0.1, 0., 0.02];
            let p = solver.advance(&goals, &body).unwrap();
            assert_eq!(p[..2], goals[..2]);
            for v in &p[2..] {
                assert!(v[2] >= body[0][2] + 0.00299 && v[2] < 0.2, "{p:?}");
            }
            log.extend(p);
        }
        log
    };
    assert_eq!(run(), run());
}
#[test]
#[ignore = "requires GPU"]
fn separate_disconnected_panels() {
    let p = [
        [0., 0., 0.],
        [0.1, 0., 0.],
        [0., 0.1, 0.],
        [0., 0., 0.001],
        [0.1, 0., 0.001],
        [0., 0.1, 0.001],
    ];
    let t = Topology::new(&p, &[[0, 1, 2], [3, 4, 5]], &[], &[0.; 6], PRESETS[1]).unwrap();
    let mut solver = Solver::new(
        t,
        Settings {
            gravity: [0.; 3],
            ..Default::default()
        },
        &[],
        &[],
    )
    .unwrap();
    let q = solver.advance(&p, &[]).unwrap();
    assert!(q[3][2] - q[0][2] >= 0.00599);
}
#[test]
#[ignore = "requires GPU"]
fn interior_contact_without_close_vertex() {
    let p = [
        [-0.008, -0.006, 0.],
        [0.008, -0.006, 0.],
        [0., 0.01, 0.],
        [0., 0., 0.001],
        [0.003, 0., 0.001],
        [0., 0.003, 0.001],
    ];
    let t = Topology::new(
        &p,
        &[[0, 1, 2], [3, 4, 5]],
        &[],
        &[1., 1., 1., 0., 0., 0.],
        PRESETS[0],
    )
    .unwrap();
    let mut solver = Solver::new(
        t,
        Settings {
            gravity: [0.; 3],
            ..Default::default()
        },
        &[],
        &[],
    )
    .unwrap();
    let q = solver.advance(&p, &[]).unwrap();
    assert!(q[3][2] >= 0.00599, "{q:?}");
}

#[test]
#[ignore = "requires GPU"]
fn constrained_seam_yields_only_when_requested() {
    let mut goals = [
        [0., 0., 0.02],
        [0.1, 0., 0.02],
        [0., 0.1, 0.02],
        [0.1, 0.1, 0.02],
    ];
    let floor = [[-1., -1., 0.], [1., -1., 0.], [0., 1., 0.]];
    let mut solver = Solver::new(
        sheet(),
        Settings {
            relax_pins: true,
            ..Default::default()
        },
        &floor,
        &[[0, 1, 2]],
    )
    .unwrap();
    // A hard pair spanning 20cm cannot also respect its 10cm edge.
    goals[1][0] = 0.2;
    solver.enqueue(&goals, &floor).unwrap();
    assert_eq!(solver.playback_weight(), 1.);
    solver.enqueue(&goals, &floor).unwrap();
    assert_eq!(solver.playback_weight(), 0.25);
    let samples = solver.drain().unwrap();
    assert_eq!(samples.len(), 2);
    assert_eq!(solver.transfers, 1);
    for q in samples {
        let edge = glam::Vec3::from(q[1]).distance(q[0].into());
        assert!(edge <= 0.105, "{q:?}");
    }
}
