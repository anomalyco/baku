//! Scenes that cloth contact has to survive, checked for crossings exactly and
//! after every frame.
use super::measure::crossings;
use super::testing::{cotton, sheet};
use super::*;
use crate::Point;
use glam::Vec3;

fn gpu() -> bool {
    ba_fluid_gpu::gpu_context::gpu_available()
}

fn status(sim: &Simulation) -> Vec<u32> {
    let core = sim.core();
    core.ctx
        .read_buffer_typed(&core.status, sim::STATUS_WORDS)
        .unwrap()
}

struct Scene {
    sim: Simulation,
    triangles: Vec<crate::Face>,
    seconds: f64,
}

impl Scene {
    fn new(config: Config, garments: &[Garment]) -> Self {
        let mut triangles = vec![];
        let mut base = 0;
        for g in garments {
            triangles.extend(g.triangles.iter().map(|t| t.map(|i| i + base)));
            base += g.positions.len() as u32;
        }
        let sim = Simulation::new(config, garments, &[]).unwrap();
        Self {
            sim,
            triangles,
            seconds: 0.,
        }
    }

    fn advance(&mut self, targets: &[Point]) -> Vec<Point> {
        let frame = Frame {
            targets,
            ..Default::default()
        };
        let clock = std::time::Instant::now();
        let points = self.sim.advance(&frame).unwrap();
        let spent = clock.elapsed().as_secs_f64();
        self.seconds += spent;
        if std::env::var_os("CLOTH_LOG").is_some() {
            let s = status(&self.sim);
            println!(
                "frame {} pairs {} near {} pushed {} contacts {} cuts {} ties {} rounds {} searches {} runs {} touching {} passed {} tangles {} ms {:.1}",
                self.sim.frame(),
                s[40],
                s[59],
                s[58],
                s[41],
                s[46],
                s[47],
                s[48],
                s[52],
                self.sim.runs,
                s[49],
                s[50],
                s[51],
                spent * 1e3
            );
        }
        points
    }

    fn check(&self, points: &[Point]) {
        let crossed = crossings(points, &self.triangles, &[]);
        assert!(
            crossed.is_empty(),
            "frame {}: {} crossings, first {:?}",
            self.sim.frame(),
            crossed.len(),
            crossed[0]
        );
    }

    /// One frame, which must end without crossings.
    fn frame(&mut self, targets: &[Point]) -> Vec<Point> {
        let points = self.advance(targets);
        self.check(&points);
        points
    }
}

fn mean(points: &[Point]) -> Vec3 {
    points.iter().map(|p| Vec3::from(*p)).sum::<Vec3>() / points.len() as f32
}

#[test]
fn a_flat_sheet_has_no_contact_with_itself() {
    if !gpu() {
        return;
    }
    let (points, faces) = sheet(40, 40, [0.2, 0.2], 1.);
    let mut thick = cotton();
    // More than half an edge.
    thick.thickness = 0.003;
    let mut scene = Scene::new(
        Config::default(),
        &[Garment::new("sheet", points, faces, thick)],
    );
    scene.frame(&[]);
    assert_eq!(status(&scene.sim)[41], 0);
}

#[test]
fn a_sheet_lands_on_a_held_sheet_and_comes_to_rest() {
    if !gpu() {
        return;
    }
    let (low, faces) = sheet(24, 24, [0.3, 0.3], 0.);
    let (high, more) = sheet(17, 17, [0.2, 0.2], 0.01);
    let mut table = Garment::new("table", low.clone(), faces, cotton());
    table.pins = vec![1.; low.len()];
    let cloth = Garment::new("cloth", high, more, cotton());
    let mut scene = Scene::new(Config::default(), &[table, cloth]);
    let mut last = vec![];
    let mut speed = 0.;
    for _ in 0..24 {
        let points = scene.frame(&[]);
        let own = &points[low.len()..];
        if !last.is_empty() {
            speed = own
                .iter()
                .zip(&last)
                .map(|(a, b)| Vec3::from(*a).distance(Vec3::from(*b)) * 24.)
                .fold(0., f32::max);
        }
        last = own.to_vec();
    }
    let height = mean(&last).z;
    assert!((height - 0.0004).abs() < 4e-5, "rests at {height}");
    assert!(speed < 1e-3, "{speed} m/s at rest");
}
/// Turns the ends of a hanging strip against each other.
#[test]
fn a_sheet_wrung_three_turns_never_passes_through_itself() {
    if !gpu() {
        return;
    }
    let (nx, ny) = (40, 20);
    let (points, faces) = sheet(nx, ny, [0.4, 0.2], 1.);
    let end = |i: usize| [0, nx].contains(&(i % (nx + 1)));
    let mut g = Garment::new("towel", points.clone(), faces, cotton());
    g.pins = (0..points.len())
        .map(|i| if end(i) { 1. } else { 0. })
        .collect();
    let mut scene = Scene::new(Config::default(), &[g]);
    let frames = 48;
    for k in 1..=frames + 12 {
        let t = (k as f32 / frames as f32).min(1.);
        let targets: Vec<Point> = points
            .iter()
            .map(|p| {
                let side = p[0].signum();
                let (s, c) = (side * t * 3. * std::f32::consts::PI).sin_cos();
                // Ends draw nearer as the rope gets thicker.
                let x = p[0] - side * 0.06 * t;
                [x, c * p[1], 1. + s * p[1]]
            })
            .collect();
        scene.frame(&targets);
    }
}

#[test]
fn a_towel_dropped_on_its_edge_piles_up() {
    if !gpu() {
        return;
    }
    let (floor, faces) = sheet(30, 30, [0.5, 0.5], 0.);
    let (towel, more) = sheet(40, 40, [0.3, 0.3], 0.);
    let towel = towel
        .iter()
        .map(|p| [p[0], 0.002 * (p[1] * 31.).sin(), p[1] + 0.17])
        .collect();
    let mut ground = Garment::new("ground", floor.clone(), faces, cotton());
    ground.pins = vec![1.; floor.len()];
    let towel = Garment::new("towel", towel, more, cotton());
    let mut scene = Scene::new(Config::default(), &[ground, towel]);
    for _ in 0..48 {
        scene.frame(&[]);
    }
}

/// Every part of the sheet flies at the middle at several metres per second.
#[test]
fn a_sheet_crushed_into_a_ball_stays_free_of_crossings() {
    if !gpu() {
        return;
    }
    let (mut points, faces) = sheet(50, 50, [0.4, 0.4], 0.);
    for p in &mut points {
        p[2] = 0.01 * (p[0] * 40.).sin() * (p[1] * 33.).cos();
    }
    let g = Garment::new("sheet", points.clone(), faces, cotton());
    let config = Config {
        gravity: [0.; 3],
        ..Default::default()
    };
    let mut scene = Scene::new(config, &[g]);
    let velocity: Vec<_> = points
        .iter()
        .map(|p| [-20. * p[0], -20. * p[1], 60. * p[2], 0.])
        .collect();
    scene.sim.set_velocity(&velocity);
    for _ in 0..24 {
        scene.frame(&[]);
    }
}

/// Not a check: time and counts of a large sheet that folds up in a heap.
/// `CLOTH_CELLS` sets its size.
#[test]
#[ignore]
fn bench_a_large_heap() {
    let n: usize = std::env::var("CLOTH_CELLS").map_or(224, |n| n.parse().unwrap());
    let (floor, faces) = sheet(20, 20, [1.4, 1.4], 0.);
    let (cloth, more) = sheet(n, n, [1., 1.], 0.);
    let cloth = cloth
        .iter()
        .map(|p| {
            [
                p[0],
                0.01 * (p[1] * 31.).sin() + 0.02 * (p[0] * 9.).sin(),
                p[1] + 0.52,
            ]
        })
        .collect();
    let mut ground = Garment::new("ground", floor.clone(), faces, cotton());
    ground.pins = vec![1.; floor.len()];
    let cloth = Garment::new("cloth", cloth, more, cotton());
    for contact in [true, false] {
        let config = Config {
            self_collision: contact,
            substeps: std::env::var("CLOTH_SUBSTEPS")
                .ok()
                .map(|n| n.parse().unwrap()),
            ..Default::default()
        };
        let mut scene = Scene::new(config, &[ground.clone(), cloth.clone()]);
        let mut spent = vec![];
        for k in 0..48 {
            let before = scene.seconds;
            let points = scene.advance(&[]);
            spent.push((scene.seconds - before) * 1e3);
            if contact && k % 12 == 11 {
                scene.check(&points);
            }
        }
        let mean = |s: &[f64]| s.iter().sum::<f64>() / s.len() as f64;
        println!(
            "{} contact {contact}: ms per frame {:.1} {:.1} {:.1} {:.1}, runs again {}",
            scene.sim.adapter(),
            mean(&spent[..12]),
            mean(&spent[12..24]),
            mean(&spent[24..36]),
            mean(&spent[36..]),
            scene.sim.runs
        );
    }
}

/// Sheets lying on a held one, `layers` in all, under gravity tilted by `angle`.
fn stack(layers: usize, angle: f32) -> (Scene, usize) {
    let (low, faces) = sheet(30, 14, [0.6, 0.28], 0.);
    let mut table = Garment::new("table", low.clone(), faces, cotton());
    table.pins = vec![1.; low.len()];
    let mut garments = vec![table];
    for k in 1..layers {
        // Every layer has its own mesh, so that no vertices meet.
        let n = 13 + 2 * k;
        let (mut points, faces) = sheet(n, n, [0.2, 0.2], 0.0004 * k as f32);
        points.iter_mut().for_each(|p| p[0] -= 0.15);
        let mut g = Garment::new(format!("layer {k}"), points, faces, cotton());
        g.layer = k as u32;
        garments.push(g);
    }
    let config = Config {
        gravity: [9.81 * angle.sin(), 0., -9.81 * angle.cos()],
        air_density: 0.,
        ..Default::default()
    };
    (Scene::new(config, &garments), low.len())
}

/// Way along the slope of every free layer.
fn slid(scene: &Scene, start: &[Point], now: &[Point]) -> Vec<f32> {
    let ranges = &scene.sim.ranges()[1..];
    ranges
        .iter()
        .map(|r| (mean(&now[r.clone()]) - mean(&start[r.clone()])).x)
        .collect()
}

#[test]
fn layers_stick_below_the_friction_angle_and_slide_above_it() {
    if !gpu() {
        return;
    }
    let [grip, slide] = cotton().friction;
    for layers in [2, 4] {
        // 20° is below atan(0.45) = 24°.
        let (mut scene, _) = stack(layers, 20f32.to_radians());
        let mut start = vec![];
        for _ in 0..6 {
            start = scene.frame(&[]);
        }
        let mut now = vec![];
        for _ in 0..24 {
            now = scene.frame(&[]);
        }
        let creep = slid(&scene, &start, &now);
        // Metres in a second.
        assert!(creep.iter().all(|s| s.abs() < 1e-4), "{layers} {creep:?}");

        // The lowest layer slides as one with all that lies on it.
        let angle = 30f32.to_radians();
        assert!(angle.tan() > grip);
        let (mut scene, _) = stack(layers, angle);
        // Up to 1 m/s, several edges of the mesh in every frame.
        let frames = 13;
        let mut points = vec![];
        let start = scene.frame(&[]);
        for _ in 0..frames {
            points.push(scene.frame(&[]));
        }
        let t = (frames - 1) as f32 / 24.;
        // Acceleration from the way of the last frames, free of the start.
        let half = (frames - 1) / 2;
        let at = |k: usize| slid(&scene, &start, &points[k])[0];
        let h = half as f32 / 24.;
        let gained = (at(2 * half) - 2. * at(half) + at(0)) / (h * h);
        let exact = 9.81 * (angle.sin() - slide * angle.cos());
        assert!(
            (gained / exact - 1.).abs() < 0.05,
            "{layers} layers after {t} s: {gained} {exact}"
        );
    }
}

/// Two sheets fly into each other and tumble on.
#[test]
fn a_collision_keeps_momentum_and_gains_no_energy_and_repeats_to_the_bit() {
    if !gpu() {
        return;
    }
    let (one, faces) = sheet(20, 20, [0.2, 0.2], 0.);
    let (two, more) = sheet(17, 17, [0.2, 0.2], 0.);
    // The second one crosses the first at a steep angle.
    let two: Vec<Point> = two
        .iter()
        .map(|p| [p[0] + 0.03, p[1] * 0.8 + 0.02, 0.13 + 0.6 * p[1]])
        .collect();
    let garments = [
        Garment::new("one", one.clone(), faces, cotton()),
        Garment::new("two", two.clone(), more, cotton()),
    ];
    let config = Config {
        gravity: [0.; 3],
        air_density: 0.,
        ..Default::default()
    };
    let measure = measure::Cloth::new(&garments).unwrap();
    let mut results = vec![];
    for _ in 0..2 {
        let mut scene = Scene::new(config.clone(), &garments);
        let mut velocity = vec![[0.3, 0., 1., 0.]; one.len()];
        velocity.extend(vec![[-0.2, 0.1, -2., 0.]; two.len()]);
        scene.sim.set_velocity(&velocity);
        let state = |scene: &Scene, points: &[Point]| {
            let v = scene.sim.velocity().unwrap();
            let mut sums = (Vec3::ZERO, Vec3::ZERO, 0.);
            for ((p, v), &m) in points.iter().zip(&v).zip(&measure.masses) {
                let v = Vec3::new(v[0], v[1], v[2]);
                sums.0 += m * v;
                sums.1 += m * Vec3::from(*p).cross(v);
                sums.2 += 0.5 * m * v.length_squared();
            }
            sums
        };
        let (linear, angular, mut energy) = state(&scene, &[one.clone(), two.clone()].concat());
        let mut points = vec![];
        for k in 0..24 {
            points = scene.frame(&[]);
            let now = state(&scene, &points);
            if std::env::var_os("CLOTH_LOG").is_some() {
                println!(
                    "momentum {} spin {} energy {}",
                    now.0 * 1e6,
                    now.1 * 1e6,
                    now.2 * 1e6
                );
            }
            assert!(
                (now.0 - linear).length() < 2e-3 * linear.length(),
                "{k} {linear} {}",
                now.0
            );
            // The impact is over after two frames. What is lost later is lost in the
            // same way without contact: folds that swing slow the spin down.
            let most = if k < 2 { 0.012 } else { 0.04 };
            assert!(
                (now.1 - angular).length() < most * angular.length(),
                "{k} {angular} {}",
                now.1
            );
            // Folds that spring open give back what bent them, but never all that the
            // impact took.
            assert!(now.2 < energy, "{k} {energy} {}", now.2);
            if k < 2 {
                energy = now.2;
            }
            if k == 23 {
                println!(
                    "momentum {linear} {} spin {angular} {} energy {energy}",
                    now.0, now.1
                );
            }
        }
        results.push(points);
    }
    assert!(results[0] == results[1]);
}

/// A closed tube around the Z axis with its faces outward.
fn tube(sides: usize, rows: usize, radius: f32, height: f32) -> (Vec<Point>, Vec<crate::Face>) {
    let mut points = vec![];
    for j in 0..=rows {
        for i in 0..sides {
            let a = std::f32::consts::TAU * i as f32 / sides as f32;
            let z = (j as f32 / rows as f32 - 0.5) * height;
            points.push([radius * a.cos(), radius * a.sin(), z]);
        }
    }
    let at = |i: usize, j: usize| (j * sides + i % sides) as u32;
    let mut faces = vec![];
    for j in 0..rows {
        for i in 0..sides {
            let [a, b, c, d] = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)];
            faces.extend([[a, b, c], [a, c, d]]);
        }
    }
    (points, faces)
}

fn weightless() -> Config {
    Config {
        gravity: [0.; 3],
        ..Default::default()
    }
}

#[test]
fn a_garment_worn_over_another_comes_out_where_it_started_inside() {
    if !gpu() {
        return;
    }
    let (inner, faces) = tube(60, 40, 0.1, 0.4);
    let (outer, more) = tube(57, 37, 0.103, 0.38);
    // Waves reach 6 mm into the inner garment.
    let round = outer.clone();
    let outer = outer
        .iter()
        .map(|p| {
            let s = 1. + 0.09 * (p[2] * 40.).sin() * (3. * p[1].atan2(p[0])).cos();
            [p[0] * s, p[1] * s, p[2]]
        })
        .collect::<Vec<_>>();
    let ends = |points: &[Point]| -> Vec<f32> {
        let top = points.iter().fold(0f32, |z, p| z.max(p[2]));
        points
            .iter()
            .map(|p| if p[2] >= top - 1e-4 { 1. } else { 0. })
            .collect()
    };
    let mut under = Garment::new("under", inner.clone(), faces, cotton());
    under.pins = ends(&inner);
    let mut over = Garment::new("over", outer, more, cotton());
    over.layer = 1;
    over.rest = Rest::Shape {
        positions: round,
        warp: [0., 0., 1.],
    };
    let garments = [over, under];
    let mut scene = Scene::new(weightless(), &garments);
    let mut clean = None;
    let mut last: Vec<Point> = vec![];
    let mut fastest = 0f32;
    for k in 0..36 {
        let points = scene.advance(&[]);
        if !last.is_empty() {
            let far = points
                .iter()
                .zip(&last)
                .map(|(a, b)| Vec3::from(*a).distance(Vec3::from(*b)));
            fastest = far.fold(fastest, f32::max);
        }
        let left = crossings(&points, &scene.triangles, &[]).len();
        if std::env::var_os("CLOTH_LOG").is_some() {
            println!("after {} crossings {left}", k + 1);
        }
        match (left, clean) {
            (0, None) => clean = Some(k),
            (0, _) | (_, None) => {}
            _ => panic!("crossed again in frame {k}: {left}"),
        }
        last = points;
    }
    assert!(clean.unwrap() < 24, "{clean:?}");
    // No faster than 1 m/s at any time.
    assert!(fastest < 1. / 24., "{fastest} m in a frame");
    let mean_radius = |r: std::ops::Range<usize>| {
        last[r.clone()]
            .iter()
            .map(|p| p[0].hypot(p[1]))
            .sum::<f32>()
            / r.len() as f32
    };
    let [over, under] = [scene.sim.ranges()[0].clone(), scene.sim.ranges()[1].clone()];
    assert!(mean_radius(over) > mean_radius(under));
}

/// A strip folded double, with a dent in the upper layer that goes through the
/// lower one.
#[test]
fn a_sheet_that_starts_through_itself_pulls_apart() {
    if !gpu() {
        return;
    }
    let (flat, faces) = sheet(80, 20, [0.4, 0.1], 0.);
    let round = 0.004;
    let half = std::f32::consts::PI * round / 2.;
    let points: Vec<Point> = flat
        .iter()
        .map(|p| {
            if p[0].abs() < half {
                let a = p[0] / round;
                return [round * a.cos(), p[1], round * a.sin()];
            }
            let far = p[0].abs() - half;
            let dent = (-((far - 0.09).powi(2) + p[1] * p[1]) / 0.015f32.powi(2)).exp();
            let dent = if p[0] > 0. { 0.013 * dent } else { 0. };
            [-far, p[1], p[0].signum() * round - dent]
        })
        .collect();
    let mut g = Garment::new("strip", points.clone(), faces, cotton());
    g.rest = Rest::Shape {
        positions: flat,
        warp: [0., 1., 0.],
    };
    g.folds = RestFold::Flat;
    let mut scene = Scene::new(weightless(), &[g]);
    let before = crossings(&points, &scene.triangles, &[]).len();
    assert!(before > 20, "{before}");
    let mut left = before;
    for _ in 0..24 {
        let points = scene.advance(&[]);
        let now = crossings(&points, &scene.triangles, &[]).len();
        if std::env::var_os("CLOTH_LOG").is_some() {
            println!("before {before} left {now}");
        }
        assert!(left > 0 || now == 0);
        left = now;
    }
    assert_eq!(left, 0);
}

/// A sheet of 0.5 m by 1 m wrung two turns by its short ends, which come nearer
/// as the rope gets thicker. Targets by frame.
fn twisted(triangles: usize) -> (Garment, impl Fn(usize) -> Vec<Point>) {
    let size = [0.5f32, 1.];
    let edge = (2. * size[0] * size[1] / triangles as f32).sqrt();
    let [nx, ny] = size.map(|s| (s / edge).round() as usize);
    let (flat, faces) = sheet(nx, ny, size, 0.);
    let up: Vec<Point> = flat.iter().map(|p| [p[0], 0., p[1]]).collect();
    let mut g = Garment::new("sheet", up, faces, cotton());
    let row = nx + 1;
    g.pins = (0..flat.len())
        .map(|i| if [0, ny].contains(&(i / row)) { 1. } else { 0. })
        .collect();
    let targets = move |frame: usize| {
        let t = (frame as f32 / 84.).min(1.);
        let pi = std::f32::consts::PI;
        let turn = 4. * pi * t * t * (3. - 2. * t);
        let half = 0.5 * turn.min(pi);
        let reach = (1. - (0.5 * half.sin()).powi(2)).sqrt();
        let height = 0.99 * reach - 0.18 * ((turn - pi) / (3. * pi)).max(0.);
        let place = |p: &Point| {
            let side = p[1].signum();
            let (s, c) = (0.5 * side * turn).sin_cos();
            [c * p[0], s * p[0], 0.5 * side * height]
        };
        flat.iter().map(place).collect()
    };
    (g, targets)
}

/// Contact must not undo what the membrane has straightened.
#[test]
fn a_wrung_sheet_keeps_its_threads() {
    if !gpu() {
        return;
    }
    let count = std::env::var("CLOTH_TWIST").map_or(4000, |n| n.parse().unwrap());
    let (g, targets) = twisted(count);
    let cloth = measure::Cloth::new(std::slice::from_ref(&g)).unwrap();
    for contact in [true, false] {
        let config = Config {
            self_collision: contact,
            ..Default::default()
        };
        let mut scene = Scene::new(config, std::slice::from_ref(&g));
        for k in 0..96 {
            let points = scene.advance(&targets(k + 1));
            if contact {
                scene.check(&points);
            }
            let strain = measure::strain(&points, &scene.triangles, &cloth.corners);
            if k % 12 == 11 {
                println!(
                    "contact {contact} frame {} strain p99 {:.2} {:.2} %",
                    k + 1,
                    100. * strain.warp.p99_both_ways(),
                    100. * strain.weft.p99_both_ways()
                );
            }
        }
    }
}

fn contact_mut(sim: &mut Simulation) -> (&sim::Core, &mut cloth_contact::ClothContact) {
    let core = &sim.core;
    let contact = sim
        .stages
        .iter_mut()
        .find_map(|s| (&mut **s as &mut dyn std::any::Any).downcast_mut())
        .expect("no ClothContact stage");
    (core, contact)
}

#[test]
fn retry_after_tiny_initial_capacity_is_deterministic() {
    if !gpu() {
        return;
    }
    let (one, faces) = sheet(14, 14, [0.2, 0.2], 0.);
    let (two, more) = sheet(13, 13, [0.2, 0.2], 0.);
    let two: Vec<Point> = two
        .iter()
        .map(|p| [p[0] + 0.02, p[1] * 0.8 + 0.01, 0.08 + 0.6 * p[1]])
        .collect();
    let garments = [
        Garment::new("one", one.clone(), faces, cotton()),
        Garment::new("two", two.clone(), more, cotton()),
    ];
    let config = Config {
        gravity: [0.; 3],
        air_density: 0.,
        ..Default::default()
    };
    let run = |sizes: Option<[u32; 4]>| {
        let mut scene = Scene::new(config.clone(), &garments);
        if let Some(sizes) = sizes {
            let (core, contact) = contact_mut(&mut scene.sim);
            contact.set_list_sizes(core, sizes).unwrap();
        }
        let mut velocity = vec![[0.2, 0., 1., 0.]; one.len()];
        velocity.extend(vec![[-0.2, 0.1, -2., 0.]; two.len()]);
        scene.sim.set_velocity(&velocity);
        let mut last = vec![];
        for _ in 0..4 {
            last = scene.frame(&[]);
        }
        (last, scene.sim.runs)
    };
    let (expected, expected_runs) = run(None);
    let (tiny_a, runs_a) = run(Some([1, 1, 1, 1]));
    let (tiny_b, runs_b) = run(Some([1, 1, 1, 1]));
    assert!(
        runs_a > expected_runs,
        "expected overflow retries: {runs_a} vs {expected_runs}"
    );
    assert_eq!(runs_a, runs_b);
    assert!(
        tiny_a == tiny_b,
        "tiny-capacity retries were not bit-identical"
    );
    assert!(
        tiny_a == expected,
        "tiny-capacity retry diverged from un-overflowed run"
    );
}

#[test]
fn only_the_overflowing_list_buffer_grows() {
    if !gpu() {
        return;
    }
    let (low, faces) = sheet(12, 12, [0.2, 0.2], 0.);
    let (high, more) = sheet(11, 11, [0.16, 0.16], 0.0005);
    let mut table = Garment::new("table", low.clone(), faces, cotton());
    table.pins = vec![1.; low.len()];
    let cloth = Garment::new("cloth", high, more, cotton());
    let mut scene = Scene::new(Config::default(), &[table, cloth]);
    let big = 50_000;
    {
        let (core, contact) = contact_mut(&mut scene.sim);
        contact.set_list_sizes(core, [1, big, big, big]).unwrap();
    }
    scene.frame(&[]);
    let after = scene
        .sim
        .stage::<cloth_contact::ClothContact>()
        .list_sizes();
    assert!(after[0] > 1, "pairs should have grown: {after:?}");
    assert_eq!(
        &after[1..],
        &[big, big, big],
        "unrelated buffers grew: {after:?}"
    );
}

#[test]
fn large_heavy_rigid_zone_inertia_does_not_overflow() {
    if !gpu() {
        return;
    }
    // Wide (6 m) heavy sheets at large world coordinates with held vertices.
    // In the old mm-scaled i32 accumulator, a single held vertex (mass 1000)
    // 3 m from the zone root gave 4 * 1000 * 3000^2 = 3.6e10 >> i32::MAX.
    let offset = [2000., -1500., 1000.];
    let shift = |pts: Vec<Point>| -> Vec<Point> {
        pts.into_iter()
            .map(|p| [p[0] + offset[0], p[1] + offset[1], p[2] + offset[2]])
            .collect()
    };
    let mut heavy = cotton();
    heavy.kg_m2 = 5.0;
    heavy.thickness = 0.01;
    let (floor, f_faces) = sheet(2, 2, [6., 6.], 0.);
    let (mid, m_faces) = sheet(3, 3, [5., 5.], 0.015);
    let (top, t_faces) = sheet(2, 2, [5.5, 5.5], 0.03);
    let mut g_floor = Garment::new("floor", shift(floor.clone()), f_faces, heavy.clone());
    g_floor.pins = vec![1.; floor.len()];
    let g_mid = Garment::new("mid", shift(mid.clone()), m_faces, heavy.clone());
    let g_top = Garment::new("top", shift(top.clone()), t_faces, heavy);
    let config = Config {
        gravity: [0., 0., -9.81],
        air_density: 0.,
        substeps: Some(8),
        ..Default::default()
    };
    let mut scene = Scene::new(config, &[g_floor, g_mid, g_top]);
    let mut vel = vec![[0.; 4]; floor.len()];
    vel.extend(vec![[0.5, -0.3, -4., 0.]; mid.len()]);
    vel.extend(vec![[-0.4, 0.2, -12., 0.]; top.len()]);
    scene.sim.set_velocity(&vel);
    let mut total_ties = 0u32;
    for _ in 0..4 {
        let points = scene.frame(&[]);
        assert!(points.iter().flatten().all(|v| v.is_finite()));
        total_ties += status(&scene.sim)[sim::STATUS_ALL_TIES];
    }
    assert!(total_ties > 0, "expected rigid-zone ties to be exercised");
}
