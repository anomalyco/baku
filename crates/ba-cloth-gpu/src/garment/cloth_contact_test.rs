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
    core.ctx.read_buffer_typed(&core.status, 64).unwrap()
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

    /// One frame, which must end without crossings.
    fn frame(&mut self, targets: &[Point]) -> Vec<Point> {
        let frame = Frame {
            targets,
            ..Default::default()
        };
        let clock = std::time::Instant::now();
        let points = self.sim.advance(&frame).unwrap();
        self.seconds += clock.elapsed().as_secs_f64();
        if std::env::var_os("CLOTH_LOG").is_some() {
            let s = status(&self.sim);
            println!(
                "frame {} pairs {} contacts {} cuts {} ties {} searches {} runs {} touching {} ms {:.1}",
                self.sim.frame(),
                s[40],
                s[41],
                s[46],
                s[47],
                s[45],
                self.sim.runs,
                s[49],
                clock.elapsed().as_secs_f64() * 1e3
            );
        }
        let crossed = crossings(&points, &self.triangles, &[]);
        assert!(
            crossed.is_empty(),
            "frame {}: {} crossings, first {:?}",
            self.sim.frame(),
            crossed.len(),
            crossed[0]
        );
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
    let (nx, ny) = (60, 30);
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
