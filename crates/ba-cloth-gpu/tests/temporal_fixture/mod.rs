use ba_cloth_gpu::{PRESETS, Point, Settings, Solver, Topology};
use glam::Vec3;
pub fn sleeve(relax_pins: bool, amplitude: f32, lateral: bool) -> Vec<Vec<Point>> {
    cylinder::<32>(relax_pins, amplitude, lateral)
}

pub fn cylinder<const N: u32>(relax_pins: bool, amplitude: f32, lateral: bool) -> Vec<Vec<Point>> {
    const ROWS: u32 = 9;
    let mut rest = vec![];
    let mut pins = vec![];
    let mut faces = vec![];
    let mut body = vec![];
    for j in 0..ROWS {
        for i in 0..N {
            let (s, c) = (std::f32::consts::TAU * i as f32 / N as f32).sin_cos();
            let z = j as f32 * 0.003;
            rest.push([c * 0.043, s * 0.043, z]);
            body.push([c * 0.04, s * 0.04, z * 2. - 0.012]);
            pins.push(if j == ROWS - 1 { 1. } else { 0.25 });
            if j + 1 < ROWS {
                let a = j * N + i;
                let b = j * N + (i + 1) % N;
                faces.extend([[a, b, b + N], [a, b + N, a + N]]);
            }
        }
    }
    let topology = Topology::new(&rest, &faces, &[], &pins, PRESETS[1]).unwrap();
    let settings = Settings {
        relax_pins,
        substeps: 9,
        iterations: 2,
        self_distance: 0.009,
        ..Default::default()
    };
    let mut solver = Solver::new(topology, settings, &body, &faces).unwrap();
    let mut frames = vec![];
    for f in 0..10 {
        let (x, expansion) = if lateral {
            (amplitude * (f as f32 * 0.26).sin(), 0.)
        } else {
            (0., amplitude * (f as f32 * 0.17).sin())
        };
        let shift = |p: &Point| {
            let k = 1. + expansion / p[0].hypot(p[1]);
            [p[0] * k + x, p[1] * k, p[2]]
        };
        let targets = rest.iter().map(shift).collect::<Vec<_>>();
        let wall = body.iter().map(shift).collect::<Vec<_>>();
        let frame = solver.advance(&targets, &wall).unwrap();
        for p in &frame {
            assert!(
                (p[0] - x).hypot(p[1]) >= 0.04 + expansion,
                "penetration: {p:?}"
            );
        }
        frames.push(frame);
    }
    frames
}

/// RMS second difference (m/frame²) and fraction of direction reversals.
/// Ignore sub-10 µm reversals (including the yielding solver's binary grid).
pub fn jitter(frames: &[Vec<Point>]) -> (f32, f32) {
    let mut acc = 0.;
    let mut flips = 0;
    let mut n = 0;
    for w in frames[4..].windows(3) {
        for (i, _) in w[0].iter().enumerate() {
            let [a, b, c] = std::array::from_fn(|j| Vec3::from(w[j][i]));
            let x = b - a;
            let y = c - b;
            acc += (x - y).length_squared();
            flips += usize::from(x.dot(y) < 0. && x.length().min(y.length()) > 1e-5);
            n += 1;
        }
    }
    ((acc / n as f32).sqrt(), flips as f32 / n as f32)
}
