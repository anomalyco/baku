//! The same cloth scenes on both solvers, timed and measured with `measure`.
//! cargo run --release -p ba-cloth-gpu --example cloth_baseline -- [options]
//!   --solver old|new        old: `Solver`, new: `garment::Simulation`
//!   --settings default|best|yielding   of the old solver, may be repeated
//!   --scene hang|drape|twist|sweep     may be repeated, all by default
//!   --triangles 10000       may be repeated, 10k, 30k and 100k by default
//!   --save <dir>            writes every frame for rendering
use ba_cloth_gpu::garment::measure::{self, Folds, Penetration, Strain};
use ba_cloth_gpu::garment::{Body, Config, Frame, Garment, Material, Rest, RestFold, Simulation};
use ba_cloth_gpu::{Face, PRESETS, Point, Settings, Solver, Topology};
use glam::{Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};
use std::{collections::HashMap, io::Write, path::PathBuf, time::Instant};

type Result<T> = std::result::Result<T, String>;
/// Pin targets and body vertices at the end of a frame.
type Pose = Box<dyn Fn(usize) -> (Vec<Point>, Vec<Point>)>;

const FPS: f32 = 24.;
/// Distance kept between cloth and body, and between layers of the old solver.
const GAP: f32 = 0.003;

struct Scene {
    name: &'static str,
    points: Vec<Point>,
    triangles: Vec<Face>,
    /// Sides of the squares, without their diagonals.
    sides: Vec<[u32; 2]>,
    corners: Vec<[Vec2; 3]>,
    pins: Vec<f32>,
    shell: Vec<Face>,
    frames: usize,
    pose: Pose,
}

fn smooth(t: f32) -> f32 {
    let t = t.clamp(0., 1.);
    t * t * (3. - 2. * t)
}

fn sphere(rounds: usize, radius: f32) -> (Vec<Vec3>, Vec<Face>) {
    let mut points: Vec<Vec3> = [Vec3::X, Vec3::Y, Vec3::Z]
        .iter()
        .flat_map(|a| [*a, -*a])
        .collect();
    let mut faces: Vec<Face> = vec![
        [0, 2, 4],
        [2, 1, 4],
        [1, 3, 4],
        [3, 0, 4],
        [2, 0, 5],
        [1, 2, 5],
        [3, 1, 5],
        [0, 3, 5],
    ];
    for _ in 0..rounds {
        let mut middle = HashMap::new();
        faces = faces
            .iter()
            .flat_map(|&[a, b, c]| {
                let [ab, bc, ca] = [[a, b], [b, c], [c, a]].map(|[a, b]| {
                    *middle.entry([a.min(b), a.max(b)]).or_insert_with(|| {
                        points.push((points[a as usize] + points[b as usize]).normalize());
                        points.len() as u32 - 1
                    })
                });
                [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]
            })
            .collect();
    }
    (points.iter().map(|p| *p * radius).collect(), faces)
}

/// Around the X axis; `half` is the distance from the middle to each cap's centre.
fn capsule(radius: f32, half: f32) -> (Vec<Vec3>, Vec<Face>) {
    let (around, cap, along) = (64, 16, 32);
    let mut rings = vec![];
    for i in 1..=cap {
        let a = PI / 2. * i as f32 / cap as f32;
        rings.push((-half - radius * a.cos(), radius * a.sin()));
    }
    for i in 1..along {
        rings.push((-half + 2. * half * i as f32 / along as f32, radius));
    }
    for i in (1..=cap).rev() {
        let a = PI / 2. * i as f32 / cap as f32;
        rings.push((half + radius * a.cos(), radius * a.sin()));
    }
    let mut points = vec![];
    for (x, r) in &rings {
        for k in 0..around {
            let a = TAU * k as f32 / around as f32;
            points.push(Vec3::new(*x, r * a.cos(), r * a.sin()));
        }
    }
    let ends = points.len() as u32;
    points.extend([Vec3::NEG_X, Vec3::X].map(|x| x * (half + radius)));
    let last = (rings.len() - 1) as u32;
    let at = |ring: u32, k: u32| ring * around + k % around;
    let mut faces = vec![];
    for k in 0..around {
        faces.push([ends, at(0, k + 1), at(0, k)]);
        for ring in 0..last {
            let [a, b, c, d] = [
                at(ring, k),
                at(ring + 1, k),
                at(ring + 1, k + 1),
                at(ring, k + 1),
            ];
            faces.extend([[a, c, b], [a, d, c]]);
        }
        faces.push([ends + 1, at(last, k), at(last, k + 1)]);
    }
    (points, faces)
}

fn lengths(points: Vec<Vec3>) -> Vec<Point> {
    points.into_iter().map(Into::into).collect()
}

/// A sheet of `size` metres with about `triangles` triangles, `place`d in the
/// world from its flat coordinates. The warp runs along the second axis.
fn scene(name: &'static str, triangles: usize) -> Result<Scene> {
    let size = if name == "twist" {
        Vec2::new(0.5, 1.)
    } else {
        Vec2::ONE
    };
    let edge = (2. * size.x * size.y / triangles as f32).sqrt();
    let [nx, ny] = [size.x, size.y].map(|s| (s / edge).round() as usize);
    let flat: Vec<Vec2> = (0..=ny)
        .flat_map(|j| (0..=nx).map(move |i| Vec2::new(i as f32 / nx as f32, j as f32 / ny as f32)))
        .map(|p| (p - 0.5) * size)
        .collect();
    let at = |i: usize, j: usize| (j * (nx + 1) + i) as u32;
    let (mut faces, mut sides) = (vec![], vec![]);
    for j in 0..=ny {
        for i in 0..=nx {
            if i < nx {
                sides.push([at(i, j), at(i + 1, j)]);
            }
            if j < ny {
                sides.push([at(i, j), at(i, j + 1)]);
            }
            if i < nx && j < ny {
                let [a, b, c, d] = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)];
                faces.extend(if (i + j) % 2 == 0 {
                    [[a, b, c], [a, c, d]]
                } else {
                    [[a, b, d], [b, c, d]]
                });
            }
        }
    }
    let upright = |p: &Vec2| Vec3::new(p.x, 0., p.y);
    let level = |p: &Vec2| Vec3::new(p.x, p.y, 0.);
    let place = |f: &dyn Fn(&Vec2) -> Vec3| lengths(flat.iter().map(f).collect());
    let row = |j: usize| move |i: usize| f32::from(i / (nx + 1) == j);
    let top = |i: usize| row(ny)(i);
    let count = flat.len();
    let (points, pins, shell, frames, pose): (_, Vec<f32>, _, _, Pose) = match name {
        // Let go from level, held by one side: swings down and settles.
        "hang" => {
            let points = place(&level);
            let still = points.clone();
            let pins = (0..count).map(top).collect();
            (
                points,
                pins,
                vec![],
                96,
                Box::new(move |_| (still.clone(), vec![])),
            )
        }
        "drape" => {
            let radius = 0.25;
            let (ball, shell) = sphere(6, radius);
            let points = place(&|p| level(p) + Vec3::Z * (radius + 0.01));
            let still = (points.clone(), lengths(ball));
            (
                points,
                vec![0.; count],
                shell,
                96,
                Box::new(move |_| still.clone()),
            )
        }
        // Two turns between the ends. They approach just enough that the cloth
        // can follow without stretching, by gathering into a rope.
        "twist" => {
            let points = place(&upright);
            let pins = (0..count).map(|i| top(i) + row(0)(i)).collect();
            let flat = flat.clone();
            let pose = move |frame: usize| {
                let turn = 2. * TAU * smooth(frame as f32 / 84.);
                let half = 0.5 * turn.min(PI);
                let reach = (1. - (size.x * half.sin()).powi(2)).sqrt();
                let packed = 0.18 * ((turn - PI) / (4. * PI - PI)).max(0.);
                let height = 0.99 * reach - packed;
                let targets = flat.iter().map(|p| {
                    let side = p.y.signum();
                    let bar = Quat::from_rotation_z(0.5 * side * turn) * (Vec3::X * p.x);
                    bar + Vec3::Z * (0.5 * side * height)
                });
                (lengths(targets.collect()), vec![])
            };
            (points, pins, vec![], 108, Box::new(pose))
        }
        // A capsule crosses the hanging sheet at up to 1.5 m/s and comes back.
        "sweep" => {
            let points = place(&upright);
            let still = points.clone();
            let pins = (0..count).map(top).collect();
            let (body, shell) = capsule(0.09, 0.2);
            let pose = move |frame: usize| {
                let t = frame as f32 / 24.;
                let y = -0.6 * (PI * t / 1.25).cos();
                let shift = Vec3::new(0., y, -0.12);
                let body = body.iter().map(|p| *p + shift).collect();
                (still.clone(), lengths(body))
            };
            (points, pins, shell, 90, Box::new(pose))
        }
        _ => return Err(format!("no scene '{name}'")),
    };
    Ok(Scene {
        name,
        corners: faces.iter().map(|t| t.map(|v| flat[v as usize])).collect(),
        points,
        triangles: faces,
        sides,
        pins,
        shell,
        frames,
        pose,
    })
}

/// The cotton twill of the old solver's presets, as measured properties.
fn twill() -> Material {
    Material {
        name: "cotton_twill".into(),
        kg_m2: PRESETS[0].kg_m2,
        stretch: [9000., 7000.],
        shear: 350.,
        poisson: 0.1,
        max_stretch: [0.01, 0.012],
        bend: [1.6e-5, 1.1e-5, 0.9e-5],
        bend_hardening: 0.,
        crease_angle: f32::INFINITY,
        crease_rate: 0.,
        damping: [0.001, 0.002],
        thickness: 0.0006,
        friction: [0.45, 0.35],
        body_friction: [0.4, 0.3],
        drag: 1.1,
        skin_drag: 0.05,
        lift: 0.6,
    }
}

type Advance = Box<dyn FnMut(&[Point], &[Point]) -> Result<Vec<Point>>>;

fn old(scene: &Scene, body: &[Point], settings: &str) -> Result<(Advance, String)> {
    let mut s = Settings {
        thickness: GAP,
        self_distance: GAP,
        budget_mb: 2048,
        ..Settings::default()
    };
    match settings {
        "default" => {}
        "best" | "yielding" => {
            s.substeps = 20;
            s.iterations = 2;
            s.relax_pins = settings == "yielding";
        }
        _ => return Err(format!("no settings '{settings}'")),
    }
    let cloth = Topology::new(
        &scene.points,
        &scene.triangles,
        &scene.sides,
        &scene.pins,
        PRESETS[0],
    )?;
    let mut solver = Solver::new(cloth, s, body, &scene.shell)?;
    let adapter = solver.adapter();
    Ok((
        Box::new(move |pins, body| solver.advance(pins, body)),
        adapter,
    ))
}

fn new(scene: &Scene, body: &[Point]) -> Result<(Advance, String)> {
    let mut sheet = Garment::new(
        scene.name,
        scene.points.clone(),
        scene.triangles.clone(),
        twill(),
    );
    sheet.rest = Rest::Pattern {
        corners: scene.corners.iter().map(|c| c.map(Into::into)).collect(),
    };
    sheet.folds = RestFold::Flat;
    sheet.pins = scene.pins.clone();
    let bodies: Vec<_> = (!body.is_empty())
        .then(|| Body {
            name: "body".into(),
            positions: body.to_vec(),
            triangles: scene.shell.clone(),
            friction: 1.,
            gap: GAP,
        })
        .into_iter()
        .collect();
    let config = Config {
        fps: FPS,
        ..Config::default()
    };
    let mut simulation = Simulation::new(config, &[sheet], &bodies)?;
    let adapter = simulation.adapter();
    let advance = move |targets: &[Point], bodies: &[Point]| {
        simulation.advance(&Frame {
            targets,
            bodies,
            wind: None,
        })
    };
    Ok((Box::new(advance), adapter))
}

struct Sample {
    ms: f64,
    strain: Strain,
    folds: Folds,
    crossings: usize,
    body: Penetration,
}

/// Middle and largest value over all frames.
fn over(samples: &[Sample], value: impl Fn(&Sample) -> f64) -> [f64; 2] {
    let mut all: Vec<f64> = samples.iter().map(value).collect();
    all.sort_by(f64::total_cmp);
    [all[all.len() / 2], all[all.len() - 1]]
}

/// Little-endian: vertices, triangles, frames as u32, triangles, then all frames.
fn save(path: PathBuf, triangles: &[Face], frames: &[Vec<Point>]) -> Result<()> {
    let head = [frames[0].len(), triangles.len(), frames.len()].map(|n| n as u32);
    let write = || -> std::io::Result<()> {
        let mut file = std::io::BufWriter::new(std::fs::File::create(&path)?);
        file.write_all(bytemuck::cast_slice(&head))?;
        file.write_all(bytemuck::cast_slice(triangles))?;
        for frame in frames {
            file.write_all(bytemuck::cast_slice(frame))?;
        }
        file.flush()
    };
    write().map_err(|e| format!("{}: {e}", path.display()))
}

fn run(scene: &Scene, solver: &str, settings: &str, out: Option<&PathBuf>) -> Result<String> {
    let start = (scene.pose)(0).1;
    let (mut advance, adapter) = match solver {
        "old" => old(scene, &start, settings)?,
        "new" => new(scene, &start)?,
        _ => return Err(format!("no solver '{solver}'")),
    };
    let mut frames = vec![scene.points.clone()];
    let mut bodies = vec![start];
    let mut samples = vec![];
    for frame in 1..=scene.frames {
        let (targets, body) = (scene.pose)(frame);
        let now = Instant::now();
        let points = advance(&targets, &body).map_err(|e| format!("frame {frame}: {e}"))?;
        let ms = now.elapsed().as_secs_f64() * 1000.;
        samples.push(Sample {
            ms,
            strain: measure::strain(&points, &scene.triangles, &scene.corners),
            folds: measure::folds(&points, &scene.triangles),
            crossings: measure::crossings(&points, &scene.triangles, &[]).len(),
            body: measure::penetration(&points, &scene.triangles, &body, &scene.shell)?,
        });
        frames.push(points);
        bodies.push(body);
    }
    if let Some(dir) = out {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        let stem = format!(
            "{}-{}-{solver}-{settings}",
            scene.name,
            scene.triangles.len()
        );
        save(dir.join(format!("{stem}.cloth")), &scene.triangles, &frames)?;
        if !scene.shell.is_empty() {
            save(dir.join(format!("{stem}.body")), &scene.shell, &bodies)?;
        }
    }
    eprintln!("{} on {adapter}", scene.name);
    let percent = |f: &dyn Fn(&Strain) -> f32| {
        let [middle, worst] = over(&samples, |s| 100. * f64::from(f(&s.strain)));
        format!("{middle:.2} / {worst:.2}")
    };
    let count = |f: &dyn Fn(&Sample) -> usize| {
        let [_, worst] = over(&samples, |s| f(s) as f64);
        format!("{} / {worst}", f(&samples[samples.len() - 1]))
    };
    let [ms, slowest] = over(&samples[1..], |s| s.ms);
    let [_, depth] = over(&samples, |s| f64::from(s.body.depth) * 1000.);
    let [sharpness, _] = over(&samples, |s| f64::from(s.folds.sharpness));
    let cells = [
        scene.name.to_string(),
        scene.triangles.len().to_string(),
        match solver {
            "old" => format!("old, {settings}"),
            _ => solver.to_string(),
        },
        format!("{ms:.1} / {slowest:.1}"),
        percent(&|s| s.edge.p50.abs()),
        percent(&|s| s.edge.p99),
        percent(&|s| s.edge.max),
        percent(&|s| -s.edge.p01),
        percent(&|s| s.warp.p99_both_ways()),
        percent(&|s| s.weft.p99_both_ways()),
        percent(&|s| s.area.p99_both_ways()),
        count(&|s| s.crossings),
        count(&|s| s.body.vertices.len()),
        count(&|s| s.body.triangles.len()),
        format!("{depth:.2}"),
        format!("{sharpness:.2}"),
    ];
    Ok(format!("| {} |", cells.join(" | ")))
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let (mut solver, mut settings) = ("old".to_string(), vec![]);
    let (mut names, mut sizes, mut out) = (vec![], vec![], None);
    while let Some(key) = args.next() {
        let value = args.next().ok_or(format!("{key} needs a value"))?;
        match key.as_str() {
            "--solver" => solver = value,
            "--settings" => settings.push(value),
            "--scene" => names.push(value),
            "--triangles" => sizes.push(value.parse().map_err(|_| format!("{key} {value}?"))?),
            "--save" => out = Some(PathBuf::from(value)),
            _ => return Err(format!("unknown option {key}")),
        }
    }
    if names.is_empty() {
        names = ["hang", "drape", "twist", "sweep"].map(Into::into).into();
    }
    if sizes.is_empty() {
        sizes = vec![10_000, 30_000, 100_000];
    }
    if settings.is_empty() || solver == "new" {
        settings = vec!["best".into()];
    }
    let columns = [
        "scene",
        "triangles",
        "solver",
        "ms per frame",
        "edge p50 %",
        "edge p99 %",
        "edge max %",
        "edge compression p99 %",
        "warp p99 %",
        "weft p99 %",
        "area p99 %",
        "self crossings",
        "vertices in body",
        "faces through body",
        "depth mm",
        "sharpness",
    ];
    println!("| {} |", columns.join(" | "));
    println!("|{}", "---|".repeat(columns.len()));
    for name in &names {
        let name = match name.as_str() {
            "hang" => "hang",
            "drape" => "drape",
            "twist" => "twist",
            "sweep" => "sweep",
            _ => return Err(format!("no scene '{name}'")),
        };
        for &triangles in &sizes {
            let scene = scene(name, triangles)?;
            for settings in &settings {
                match run(&scene, &solver, settings, out.as_ref()) {
                    Ok(row) => println!("{row}"),
                    Err(e) => {
                        println!(
                            "| {name} | {} | {solver}, {settings} | failed: {e} |",
                            scene.triangles.len()
                        )
                    }
                }
            }
        }
    }
    Ok(())
}
