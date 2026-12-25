// Tilted convex bodies come to rest on a floor, wherever they land on it.
mod common;
use ba_rigid_gpu::*;
use glam::{EulerRot, Quat, Vec3};

fn block(half: Vec3) -> Shape {
    let corner = |i: usize| {
        let side = |bit: usize| if i & bit == 0 { -1.0 } else { 1.0 };
        half * Vec3::new(side(1), side(2), side(4))
    };
    Shape::Hull {
        vertices: (0..8).map(corner).collect(),
        faces: vec![
            [0, 2, 1],
            [1, 2, 3],
            [4, 5, 6],
            [5, 7, 6],
            [0, 1, 4],
            [1, 5, 4],
            [2, 6, 3],
            [3, 6, 7],
            [0, 4, 2],
            [2, 4, 6],
            [1, 3, 5],
            [3, 7, 5],
        ],
    }
}

fn tilted(shape: Shape, at: Vec3, x: f32, y: f32) -> Body {
    let mut body = Body::new(shape, at, 1.);
    body.rotation = Quat::from_euler(EulerRot::XYZ, x, y, 0.3);
    body.friction = 0.5;
    body
}

#[test]
#[ignore = "requires a hardware GPU"]
fn tilted_hulls_come_to_rest() {
    let (device, queue) = common::gpu();
    let half = Vec3::new(0.5, 0.3, 0.2);
    let slab = Shape::Box {
        half: Vec3::new(6., 6., 0.1),
    };
    let floor = Body::new(slab, Vec3::ZERO, 0.);
    let bodies = [
        floor,
        tilted(block(half), Vec3::new(0., 0., 1.5), 0.4, 0.),
        tilted(block(half), Vec3::new(4., -3., 1.5), 0.4, 0.),
        tilted(block(half), Vec3::new(-4., 3., 1.5), 0.5, -0.4),
        tilted(block(half), Vec3::new(-3., -4., 1.2), 0., 0.),
        tilted(block(half), Vec3::new(-3., -4., 1.9), 0.1, 0.1),
    ];
    let settings = Settings {
        frames: 145,
        ..Default::default()
    };
    let rows = solve(&device, &queue, &bodies, settings).unwrap();
    for (i, height) in [(1, 0.3), (2, 0.3), (3, 0.3), (4, 0.3), (5, 0.7)] {
        let (late, end) = (rows[120][i], rows[144][i]);
        assert!((end.position.z - height).abs() < 0.01, "{i}: {end:?}");
        let up = end.rotation * Vec3::Z;
        assert!(up.z.abs() > 0.9995, "{i} does not lie flat: {end:?}");
        let crept = (end.position - late.position).length();
        // Those of the stack push each other about a little.
        let still = if i < 4 { 0.002 } else { 0.05 };
        assert!(crept < still, "{i} crept {crept} in a second");
    }
}
