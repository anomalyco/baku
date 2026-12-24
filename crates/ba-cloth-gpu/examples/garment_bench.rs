//! Time per frame and strain of the garment solver on three scenes:
//! `garment_bench [hang|corners|sphere|twist|all] [frames] [thousand triangles ...]`.
//! `GARMENT_DUMP=dir` writes the points of every frame, `GARMENT_SUBSTEPS=n` fixes the substeps,
//! `GARMENT_TRACE=40` makes 40 frames of one, with one substep each,
//! `GARMENT_SEED=n` varies the unevenness of the sheet: one run says little about its worst triangle,
//! `BA_CLOTH_TIMINGS=1` splits the GPU time of the last frame by stage.
use ba_cloth_gpu::garment::{Body, Config, Frame, Garment, Material, Simulation};
use ba_cloth_gpu::{Face, Point};
use glam::{Mat2, Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};
use std::time::Instant;

fn cotton() -> Material {
    Material {
        name: "cotton".into(),
        kg_m2: 0.12,
        stretch: [4000., 3000.],
        shear: 120.,
        poisson: 0.1,
        max_stretch: [0.01, 0.012],
        bend: [6e-6, 4e-6, 3e-6],
        bend_hardening: 0.,
        crease_angle: f32::INFINITY,
        crease_rate: 0.,
        damping: [0.001, 0.002],
        thickness: 0.0004,
        friction: [0.45, 0.35],
        body_friction: [0.4, 0.3],
        drag: 1.1,
        skin_drag: 0.05,
        lift: 0.6,
    }
}

/// The fabric of `cloth_baseline`.
fn twill() -> Material {
    Material {
        name: "cotton_twill".into(),
        kg_m2: 0.24,
        stretch: [9000., 7000.],
        shear: 350.,
        bend: [1.6e-5, 1.1e-5, 0.9e-5],
        thickness: 0.0006,
        ..cotton()
    }
}

/// Sheet of cloth 1 m high, with a trace of unevenness so that it can buckle.
fn sheet(width: f32, triangles: usize, upright: bool, material: Material) -> (Garment, usize) {
    let edge = (2. * width / triangles as f32).sqrt();
    let [nx, ny] = [width, 1.].map(|s| (s / edge).round() as usize);
    let seed: usize = std::env::var("GARMENT_SEED").map_or(0, |s| s.parse().unwrap());
    let mut points = vec![];
    for j in 0..=ny {
        for i in 0..=nx {
            let [x, y] = [
                (i as f32 / nx as f32 - 0.5) * width,
                j as f32 / ny as f32 - 0.5,
            ];
            let bump =
                1e-4 * (((i * 7919 + j * 104729 + seed * (i + 31 * j)) % 101) as f32 / 101. - 0.5);
            points.push(if upright { [x, bump, y] } else { [x, y, bump] });
        }
    }
    let at = |i: usize, j: usize| (j * (nx + 1) + i) as u32;
    let mut faces: Vec<Face> = vec![];
    for j in 0..ny {
        for i in 0..nx {
            let [a, b, c, d] = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)];
            if (i + j) % 2 == 0 {
                faces.extend([[a, b, c], [a, c, d]]);
            } else {
                faces.extend([[a, b, d], [b, c, d]]);
            }
        }
    }
    let mut g = Garment::new("sheet", points, faces, material);
    let flat = |i: u32| {
        let [i, j] = [i as usize % (nx + 1), i as usize / (nx + 1)];
        [i as f32 / nx as f32 * width, j as f32 / ny as f32]
    };
    g.rest = ba_cloth_gpu::garment::Rest::Pattern {
        corners: g.triangles.iter().map(|t| t.map(flat)).collect(),
    };
    g.folds = ba_cloth_gpu::garment::RestFold::Flat;
    (g, nx + 1)
}

/// Ends of the twist after `time` frames, as in `cloth_baseline`: two turns, and
/// near enough to each other that the cloth can follow without stretching.
fn twisted(flat: Vec2, time: f32) -> Point {
    let t = (time / 84.).clamp(0., 1.);
    let turn = 2. * TAU * t * t * (3. - 2. * t);
    let half = 0.5 * turn.min(PI);
    let reach = (1. - (0.5 * half.sin()).powi(2)).sqrt();
    let height = 0.99 * reach - 0.18 * ((turn - PI) / (4. * PI - PI)).max(0.);
    let side = flat.y.signum();
    let bar = Quat::from_rotation_z(0.5 * side * turn) * (Vec3::X * flat.x);
    (bar + Vec3::Z * (0.5 * side * height)).into()
}

fn ball(radius: f32, center: Vec3) -> Body {
    let (rings, sides) = (48, 96);
    let mut positions = vec![(center + Vec3::Z * radius).to_array()];
    for r in 1..rings {
        let (z, s) = {
            let a = std::f32::consts::PI * r as f32 / rings as f32;
            (a.cos(), a.sin())
        };
        for k in 0..sides {
            let a = std::f32::consts::TAU * k as f32 / sides as f32;
            positions.push((center + radius * Vec3::new(s * a.cos(), s * a.sin(), z)).to_array());
        }
    }
    positions.push((center - Vec3::Z * radius).to_array());
    let at = |r: u32, k: u32| 1 + (r - 1) * sides + k % sides;
    let mut triangles = vec![];
    for k in 0..sides {
        triangles.push([0, at(1, k), at(1, k + 1)]);
        for r in 1..rings - 1 {
            triangles.push([at(r, k), at(r + 1, k), at(r + 1, k + 1)]);
            triangles.push([at(r, k), at(r + 1, k + 1), at(r, k + 1)]);
        }
        triangles.push([
            at(rings - 1, k),
            positions.len() as u32 - 1,
            at(rings - 1, k + 1),
        ]);
    }
    Body {
        name: "ball".into(),
        positions,
        triangles,
        friction: 1.,
        gap: 0.001,
    }
}

/// Sorted warp, weft and area strains.
fn strains(g: &Garment, points: &[Point]) -> [Vec<f32>; 3] {
    let ba_cloth_gpu::garment::Rest::Pattern { corners } = &g.rest else {
        unreachable!()
    };
    let mut out = [vec![], vec![], vec![]];
    for (face, rest) in g.triangles.iter().zip(corners) {
        let [a, b, c] = face.map(|i| Vec3::from(points[i as usize]));
        let [p, q, r] = rest.map(Vec2::from);
        let inverse = Mat2::from_cols(q - p, r - p).inverse();
        let weft = (b - a) * inverse.x_axis.x + (c - a) * inverse.x_axis.y;
        let warp = (b - a) * inverse.y_axis.x + (c - a) * inverse.y_axis.y;
        out[0].push(warp.length() - 1.);
        out[1].push(weft.length() - 1.);
        out[2].push(warp.cross(weft).length() - 1.);
    }
    for values in &mut out {
        values.sort_by(f32::total_cmp);
    }
    out
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let wanted = args.first().map_or("all", |s| s.as_str());
    let frames: usize = args.get(1).map_or(120, |s| s.parse().unwrap());
    let mut sizes: Vec<usize> = args.iter().skip(2).map(|s| s.parse().unwrap()).collect();
    if sizes.is_empty() {
        sizes = vec![10, 30, 100];
    }
    let substeps = std::env::var("GARMENT_SUBSTEPS")
        .ok()
        .map(|s| s.parse().unwrap());
    let dump = std::env::var("GARMENT_DUMP").ok();
    // Frames of one substep each, to follow every step.
    let trace: usize = std::env::var("GARMENT_TRACE").map_or(1, |s| s.parse().unwrap());
    for scene in ["hang", "corners", "sphere", "twist"] {
        if wanted != "all" && wanted != scene {
            continue;
        }
        for &size in &sizes {
            let (width, material) = match scene {
                "twist" => (0.5, twill()),
                _ => (1., cotton()),
            };
            let (mut g, row) = sheet(width, size * 1000, scene != "sphere", material);
            let count = g.positions.len();
            g.pins = vec![0.; count];
            let mut bodies = vec![];
            match scene {
                "hang" => g.pins[count - row..].fill(1.),
                "corners" => {
                    g.pins[count - row] = 1.;
                    g.pins[count - 1] = 1.;
                }
                "twist" => {
                    g.pins[..row].fill(1.);
                    g.pins[count - row..].fill(1.);
                }
                _ => {
                    for p in &mut g.positions {
                        p[2] += 0.02;
                    }
                    bodies.push(ball(0.25, Vec3::new(0., 0., -0.25)));
                }
            }
            let config = Config {
                fps: 24. * trace as f32,
                substeps: if trace > 1 { Some(1) } else { substeps },
                self_collision: std::env::var_os("GARMENT_NO_CONTACT").is_none(),
                air_density: std::env::var("AIR").map_or(1.2, |s| s.parse().unwrap()),
                ..Default::default()
            };
            let start = Instant::now();
            let mut sim = Simulation::new(config, std::slice::from_ref(&g), &bodies).unwrap();
            println!(
                "{scene} {} triangles, {} vertices on {}, built in {:.0} ms",
                g.triangles.len(),
                count,
                sim.adapter(),
                start.elapsed().as_secs_f32() * 1000.
            );
            let mut last = g.positions.clone();
            let mut targets = g.positions.clone();
            let mut times = vec![];
            let mut worst = [0f32; 4];
            let mut broken = 0;
            for frame in 1..=frames * trace {
                if scene == "twist" {
                    // Between frames the ends move in a straight line, as the solver does it.
                    let whole = ((frame - 1) / trace) as f32;
                    let part = ((frame - 1) % trace + 1) as f32 / trace as f32;
                    for (i, target) in targets.iter_mut().enumerate() {
                        if g.pins[i] == 1. {
                            let p = Vec2::new(g.positions[i][0], g.positions[i][2]);
                            let b = Vec3::from(twisted(p, whole + 1.));
                            let a = match whole {
                                0. => g.positions[i].into(),
                                _ => Vec3::from(twisted(p, whole)),
                            };
                            *target = a.lerp(b, part).into();
                        }
                    }
                }
                let start = Instant::now();
                let points = sim
                    .advance(&Frame {
                        targets: &targets,
                        ..Default::default()
                    })
                    .unwrap();
                times.push(start.elapsed().as_secs_f32() * 1000.);
                let rms = (points
                    .iter()
                    .zip(&last)
                    .map(|(a, b)| Vec3::from(*a).distance_squared(Vec3::from(*b)))
                    .sum::<f32>()
                    / count as f32)
                    .sqrt()
                    * 24.
                    * trace as f32;
                last = points;
                let every = frame % trace == 0;
                let all = if every {
                    strains(&g, &last)
                } else {
                    Default::default()
                };
                if every {
                    let ends = |s: &[f32], q: f32| {
                        let k = ((s.len() - 1) as f32 * q) as usize;
                        s[k].max(-s[s.len() - 1 - k])
                    };
                    let any = |s: &[f32]| ends(s, 1.);
                    let now = [
                        ends(&all[0], 0.99),
                        ends(&all[1], 0.99),
                        ends(&all[0], 0.999).max(ends(&all[1], 0.999)),
                        any(&all[0]).max(any(&all[1])),
                    ];
                    broken += usize::from(now[3] > 0.1);
                    for (w, n) in worst.iter_mut().zip(now) {
                        *w = w.max(100. * n);
                    }
                }
                if every && (frame % (12 * trace) == 0 || frame == frames * trace) {
                    print!("  frame {:4} rms {:8.2} mm/s", frame / trace, rms * 1000.);
                    for (name, s) in ["warp", "weft", "area"].iter().zip(&all) {
                        let at = |q: f32| 100. * s[((s.len() - 1) as f32 * q) as usize];
                        print!(
                            " | {name} % {:6.2} {:6.2} {:5.2} {:5.2} {:6.2}",
                            at(0.),
                            at(0.01),
                            at(0.5),
                            at(0.99),
                            at(1.)
                        );
                    }
                    println!();
                }
                if let Some(dir) = &dump {
                    let path = format!("{dir}/{scene}-{size}-{frame:05}.f32");
                    std::fs::write(path, bytemuck::cast_slice(&last)).unwrap();
                }
            }
            println!(
                "  worst frame: p99 warp {:.2} weft {:.2}, p99.9 {:.2}, any triangle {:.2}; frames with one past 10 %: {broken}",
                worst[0], worst[1], worst[2], worst[3]
            );
            let parts = sim.costs().unwrap();
            let steps = parts
                .iter()
                .find(|p| p.name == "Flight")
                .map_or(1, |p| p.dispatches);
            print!(
                "  last frame: {steps} substeps, recorded in {:.2} ms, GPU {:.2} ms, {:.1} dispatches per substep:",
                sim.recording(),
                parts.iter().map(|p| p.ms).sum::<f32>(),
                parts.iter().map(|p| p.dispatches).sum::<u32>() as f32 / steps as f32
            );
            for p in parts {
                print!(
                    " {} {:.1} ({:.2} ms)",
                    p.name,
                    p.dispatches as f32 / steps as f32,
                    p.ms
                );
            }
            println!();
            times.sort_by(f32::total_cmp);
            println!(
                "  ms per frame: best {:.2}, median {:.2}, p90 {:.2}",
                times[0],
                times[times.len() / 2],
                times[times.len() * 9 / 10]
            );
        }
    }
}
