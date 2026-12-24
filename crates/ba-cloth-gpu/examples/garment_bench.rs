//! Time per frame and strain of the garment solver on three scenes:
//! `garment_bench [hang|corners|sphere|twist|all] [frames] [thousand triangles ...]`.
//! `GARMENT_DUMP=dir` writes the points of every frame, `GARMENT_SUBSTEPS=n` fixes the substeps,
//! `BA_CLOTH_TIMINGS=1` splits the GPU time of the last frame by stage.
use ba_cloth_gpu::garment::{Body, Config, Frame, Garment, Material, Simulation};
use ba_cloth_gpu::{Face, Point};
use glam::{Mat2, Vec2, Vec3};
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

/// Square of cloth, 1 m wide, with a trace of unevenness so that it can buckle.
fn square(n: usize, upright: bool) -> Garment {
    let mut points = vec![];
    for j in 0..=n {
        for i in 0..=n {
            let [x, y] = [i, j].map(|k| k as f32 / n as f32 - 0.5);
            let bump = 1e-4 * (((i * 7919 + j * 104729) % 101) as f32 / 101. - 0.5);
            points.push(if upright { [x, bump, y] } else { [x, y, bump] });
        }
    }
    let at = |i: usize, j: usize| (j * (n + 1) + i) as u32;
    let mut faces: Vec<Face> = vec![];
    for j in 0..n {
        for i in 0..n {
            let [a, b, c, d] = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)];
            if (i + j) % 2 == 0 {
                faces.extend([[a, b, c], [a, c, d]]);
            } else {
                faces.extend([[a, b, d], [b, c, d]]);
            }
        }
    }
    let mut g = Garment::new("sheet", points, faces, cotton());
    let flat = |i: u32| {
        let [i, j] = [i as usize % (n + 1), i as usize / (n + 1)];
        [i as f32 / n as f32, j as f32 / n as f32]
    };
    g.rest = ba_cloth_gpu::garment::Rest::Pattern {
        corners: g.triangles.iter().map(|t| t.map(flat)).collect(),
    };
    g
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
    for scene in ["hang", "corners", "sphere", "twist"] {
        if wanted != "all" && wanted != scene {
            continue;
        }
        for &size in &sizes {
            let n = (size as f32 * 500.).sqrt().round() as usize;
            let mut g = square(n, scene != "sphere");
            let row = n + 1;
            let count = row * row;
            g.pins = vec![0.; count];
            let mut bodies = vec![];
            match scene {
                "hang" => g.pins[row * n..].fill(1.),
                "corners" => {
                    g.pins[row * n] = 1.;
                    g.pins[count - 1] = 1.;
                }
                "twist" => {
                    g.pins[..row].fill(1.);
                    g.pins[row * n..].fill(1.);
                }
                _ => {
                    for p in &mut g.positions {
                        p[2] += 0.02;
                    }
                    bodies.push(ball(0.25, Vec3::new(0., 0., -0.25)));
                }
            }
            let config = Config {
                substeps,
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
            for frame in 1..=frames {
                if scene == "twist" {
                    // Three turns, ends drawing together as twisted cloth needs.
                    let share = (frame as f32 / 96.).min(1.);
                    let angle = std::f32::consts::TAU * 1.5 * share;
                    for (i, target) in targets.iter_mut().enumerate() {
                        if g.pins[i] == 1. {
                            let p = g.positions[i];
                            let a = angle * p[2].signum();
                            *target = [
                                p[0] * a.cos() - p[1] * a.sin(),
                                p[0] * a.sin() + p[1] * a.cos(),
                                p[2] * (1. - 0.35 * share),
                            ];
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
                    * 24.;
                last = points;
                if frame % 24 == 0 || frame == frames {
                    let all = strains(&g, &last);
                    print!("  frame {frame:4} rms {:8.2} mm/s", rms * 1000.);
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
                    let path = format!("{dir}/{scene}-{size}-{frame:04}.f32");
                    std::fs::write(path, bytemuck::cast_slice(&last)).unwrap();
                }
            }
            let parts = sim.timings().unwrap();
            if !parts.is_empty() {
                print!("  GPU ms {:.2}:", parts.iter().map(|p| p.1).sum::<f32>());
                for (name, ms) in parts {
                    print!(" {name} {ms:.2}");
                }
                println!();
            }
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
