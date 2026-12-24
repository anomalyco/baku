//! Virtual textile lab: the tests that measure real fabrics, run on simulated
//! ones. `cargo test -p ba-cloth-gpu --test swatch -- --nocapture` prints the
//! tables, `SWATCH_DUMP=dir` writes the draped discs as OBJ.
use ba_cloth_gpu::garment::{Config, Frame, Garment, Material, Rest, RestFold, Simulation};
use ba_cloth_gpu::{Face, Point};
use glam::{Vec2, Vec3};
use std::f64::consts::PI;

fn gpu() -> bool {
    ba_fluid_gpu::gpu_context::gpu_available()
}

fn fabrics() -> Vec<Material> {
    Material::NAMES
        .map(|n| Material::named(n).unwrap())
        .to_vec()
}

/// Lying in the XY plane, with the warp at `bias` radians from Y.
fn swatch(points: Vec<Point>, faces: Vec<Face>, fabric: Material, bias: f32) -> Garment {
    let mut g = Garment::new(fabric.name.clone(), points.clone(), faces, fabric);
    g.rest = Rest::Shape {
        positions: points,
        warp: [bias.sin(), bias.cos(), 0.],
    };
    g.folds = RestFold::Flat;
    g
}

/// Rows along Y from `start`. All squares are split the same way, or in turns.
fn strip(
    columns: usize,
    rows: usize,
    edge: f32,
    start: f32,
    turns: bool,
) -> (Vec<Point>, Vec<Face>) {
    let width = columns as f32 * edge;
    let at = |i: usize, j: usize| (j * (columns + 1) + i) as u32;
    let mut points = vec![];
    for j in 0..=rows {
        for i in 0..=columns {
            points.push([i as f32 * edge - 0.5 * width, start + j as f32 * edge, 0.]);
        }
    }
    let mut faces = vec![];
    for j in 0..rows {
        for i in 0..columns {
            let [a, b, c, d] = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)];
            if !turns || (i + j) % 2 == 0 {
                faces.extend([[a, b, c], [a, c, d]]);
            } else {
                faces.extend([[a, b, d], [b, c, d]]);
            }
        }
    }
    (points, faces)
}

/// Slope of the chord from clamp to tip of a heavy strip that sticks out by
/// `length` / c, with c³ = bending rigidity / weight per area.
fn overhang(length: f64) -> f64 {
    let n = 2000;
    let h = length / f64::from(n);
    // The angle starts at 0 and its slope ends at 0. Shoot for the slope.
    let shoot = |slope: f64| {
        let (mut a, mut k, mut x, mut y) = (0f64, slope, 0., 0.);
        for i in 0..n {
            let turn = |a: f64, s: f64| -(length - s) * a.cos();
            let s = f64::from(i) * h;
            let half = a + 0.5 * h * k;
            let k_half = k + 0.5 * h * turn(a, s);
            x += h * half.cos();
            y += h * half.sin();
            a += h * k_half;
            k += h * turn(half, s + 0.5 * h);
        }
        (k, (y / x).atan())
    };
    let (mut low, mut high) = (0., length * length);
    for _ in 0..60 {
        let mid = 0.5 * (low + high);
        if shoot(mid).0 > 0. {
            high = mid;
        } else {
            low = mid;
        }
    }
    shoot(0.5 * (low + high)).1
}

/// Bending rigidity over weight, as ASTM D1388 finds it from an overhang.
fn bending_length(length: f64, slope: f64) -> f64 {
    let (mut low, mut high) = (0.2 * length, 5. * length);
    for _ in 0..50 {
        let mid = 0.5 * (low + high);
        if overhang(length / mid) > slope {
            low = mid;
        } else {
            high = mid;
        }
    }
    0.5 * (low + high)
}

fn settle(sim: &mut Simulation, frames: usize) -> Vec<Point> {
    let mut points = vec![];
    for _ in 0..frames {
        points = sim.advance(&Frame::default()).unwrap();
    }
    points
}

/// Bending rigidity that strips of all fabrics show, relative to the one given.
fn cantilevers(edge: f32, bias: f32, turns: bool) -> Vec<f64> {
    let columns = 6;
    let mut garments = vec![];
    let mut reach = vec![];
    for (k, fabric) in fabrics().into_iter().enumerate() {
        let rigidity = along(&fabric, bias);
        let length = (rigidity / f64::from(fabric.kg_m2 * 9.81)).cbrt();
        // Near the 41.5° of the standard. The clamp holds the first two rows, so
        // the cloth bends from midway between them.
        let rows = (2. * length / f64::from(edge)).round() as usize;
        let (mut points, faces) = strip(columns, rows + 1, edge, -edge, turns);
        for p in &mut points {
            p[0] += 0.2 * k as f32;
        }
        let mut g = swatch(points, faces, fabric, bias);
        g.pins = vec![0.; g.positions.len()];
        g.pins[..2 * (columns + 1)].fill(1.);
        reach.push((rows as f64 + 0.5) * f64::from(edge));
        garments.push((g, rigidity));
    }
    let config = Config {
        damping: 8.,
        air_density: 0.,
        ..Default::default()
    };
    let only: Vec<Garment> = garments.iter().map(|g| g.0.clone()).collect();
    let mut sim = Simulation::new(config, &only, &[]).unwrap();
    let points = settle(&mut sim, 60);
    let ranges = sim.ranges().to_vec();
    let mut out = vec![];
    for (((g, rigidity), range), length) in garments.iter().zip(ranges).zip(reach) {
        let own = &points[range];
        let tip = &own[own.len() - columns - 1..];
        let mean = |k: usize| tip.iter().map(|p| f64::from(p[k])).sum::<f64>() / tip.len() as f64;
        let slope = (-mean(2) / (mean(1) + 0.5 * f64::from(edge))).atan();
        let c = bending_length(length, slope);
        let found = f64::from(g.materials[0].kg_m2 * 9.81) * c.powi(3);
        out.push(found / rigidity);
    }
    out
}

fn along(fabric: &Material, bias: f32) -> f64 {
    let [warp, weft, diagonal] = fabric.bend.map(f64::from);
    let (s, c) = f64::from(bias).sin_cos();
    let twist = 4. * diagonal - warp - weft;
    warp * c.powi(4) + weft * s.powi(4) + twist * s * s * c * c
}

#[test]
fn an_overhanging_strip_sags_by_the_rigidity_of_its_fabric() {
    // Peirce: at 41.5° the overhang is twice the bending length.
    let slope = overhang(2.);
    assert!((slope - 41.5f64.to_radians()).abs() < 0.03, "{slope}");
    if !gpu() {
        return;
    }
    let runs = [
        (0.004, 0., false),
        (0.0025, 0., false),
        (0.004, 90., false),
        (0.004, 45., false),
        (0.004, 0., true),
    ];
    let found = runs
        .map(|(edge, bias, turns): (f32, f32, bool)| cantilevers(edge, bias.to_radians(), turns));
    println!("bending rigidity found / given: warp at 4 mm, 2.5 mm, weft, bias, warp on a cross");
    for (k, name) in Material::NAMES.iter().enumerate() {
        print!("{name:16}");
        for run in &found {
            print!(" {:6.3}", run[k]);
        }
        println!();
    }
    for (run, (.., turns)) in found.iter().zip(runs) {
        // Squares split in turns are the worst case, a little too stiff.
        let most = if turns { 0.15 } else { 0.1 };
        for (name, found) in Material::NAMES.iter().zip(run) {
            assert!((found - 1.).abs() < most, "{name}: {found}");
        }
    }
}

const DISC: f32 = 0.15;
const SUPPORT: f32 = 0.09;

/// Rings of 6, 12, 18 ... vertices around the middle.
fn disc(rings: usize) -> (Vec<Point>, Vec<Face>) {
    let mut points = vec![[0.; 3]];
    for r in 1..=rings {
        for k in 0..6 * r {
            let a = std::f32::consts::TAU * k as f32 / (6 * r) as f32;
            let radius = DISC * r as f32 / rings as f32;
            points.push([radius * a.cos(), radius * a.sin(), 0.]);
        }
    }
    let at = |r: usize, k: usize| {
        if r == 0 {
            0
        } else {
            (1 + 3 * r * (r - 1) + k % (6 * r)) as u32
        }
    };
    let mut faces = vec![];
    for r in 1..=rings {
        for side in 0..6 {
            for k in 0..r {
                let (out, inner) = (side * r + k, side * (r - 1) + k);
                faces.push([at(r, out), at(r, out + 1), at(r - 1, inner)]);
                if k + 1 < r {
                    faces.push([at(r - 1, inner), at(r, out + 1), at(r - 1, inner + 1)]);
                }
            }
        }
    }
    (points, faces)
}

/// Share of the free ring that the shadow covers, and how often its edge swings
/// in and out.
fn drape(points: &[Point], faces: &[Face], rings: usize) -> (f64, usize) {
    let n = 800;
    let scale = n as f32 / (2.1 * DISC);
    let mut shadow = vec![false; n * n];
    for face in faces {
        let [a, b, c] = face.map(|i| {
            let p = points[i as usize];
            Vec2::new(p[0], p[1]) * scale + 0.5 * n as f32
        });
        let area = (b - a).perp_dot(c - a);
        if area == 0. {
            continue;
        }
        let low = a.min(b).min(c).max(Vec2::ZERO).as_usizevec2();
        let high = a.max(b).max(c).as_usizevec2();
        for y in low.y..=high.y.min(n - 1) {
            for x in low.x..=high.x.min(n - 1) {
                let p = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
                let inside = [(a, b), (b, c), (c, a)]
                    .iter()
                    .all(|(a, b)| (*b - *a).perp_dot(p - *a) * area.signum() >= 0.);
                shadow[y * n + x] |= inside;
            }
        }
    }
    let area = shadow.iter().filter(|s| **s).count() as f64 / f64::from(scale * scale);
    let [disc, support] = [DISC, SUPPORT].map(|r| PI * f64::from(r * r));
    let edge = &points[points.len() - 6 * rings..];
    let radius: Vec<f32> = edge.iter().map(|p| p[0].hypot(p[1])).collect();
    let mean = radius.iter().sum::<f32>() / radius.len() as f32;
    let smooth = |k: usize| {
        let near = (0..5).map(|d| radius[(k + d) % radius.len()]);
        near.sum::<f32>() / 5. - mean
    };
    let turns = (0..radius.len()).filter(|&k| smooth(k) < 0. && smooth(k + 1) >= 0.);
    ((area - support) / (disc - support), turns.count())
}

fn dump(name: &str, points: &[Point], faces: &[Face]) {
    let Ok(dir) = std::env::var("SWATCH_DUMP") else {
        return;
    };
    let mut text = String::new();
    for [x, y, z] in points {
        text += &format!("v {x} {y} {z}\n");
    }
    for f in faces {
        let [a, b, c] = f.map(|i| i + 1);
        text += &format!("f {a} {b} {c}\n");
    }
    std::fs::write(format!("{dir}/{name}.obj"), text).unwrap();
}

/// Drape coefficient and folds of every fabric.
fn discs(rings: usize) -> Vec<(f64, usize)> {
    let (points, faces) = disc(rings);
    let mut garments = vec![];
    for (k, fabric) in fabrics().into_iter().enumerate() {
        let mut g = swatch(points.clone(), faces.clone(), fabric, 0.);
        g.pins = points
            .iter()
            .map(|p| f32::from(p[0].hypot(p[1]) < SUPPORT + 1e-4))
            .collect();
        for (i, p) in g.positions.iter_mut().enumerate() {
            p[0] += 0.5 * k as f32;
            if g.pins[i] == 0. {
                p[2] = 1e-4 * ((i * 7919 % 101) as f32 / 101. - 0.5);
            }
        }
        garments.push(g);
    }
    let config = Config {
        damping: 2.,
        ..Default::default()
    };
    let mut sim = Simulation::new(config, &garments, &[]).unwrap();
    let all = settle(&mut sim, 120);
    let mut out = vec![];
    for (k, range) in sim.ranges().iter().enumerate() {
        let shift = Vec3::X * 0.5 * k as f32;
        let own: Vec<Point> = all[range.clone()]
            .iter()
            .map(|p| (Vec3::from(*p) - shift).to_array())
            .collect();
        dump(&format!("{}-{rings}", Material::NAMES[k]), &own, &faces);
        out.push(drape(&own, &faces, rings));
    }
    out
}

/// Drape coefficients that published measurements give for such fabrics, %.
const DRAPE: [(f64, f64); 9] = [
    (20., 35.), // satin silk
    (32., 52.), // high-twist sheers
    (33., 55.), // shirtings
    (12., 30.), // single jersey
    (33., 55.), // brushed knits
    (62., 84.), // dress linen
    (28., 48.), // worsted suitings
    (57., 92.), // 10 to 14 ounce denim
    (70., 92.), // cow nappa
];

fn compare_discs(runs: &[Vec<(f64, usize)>]) {
    for (k, name) in Material::NAMES.iter().enumerate() {
        print!("{name:16}");
        for run in runs {
            print!("  {:5.1} {:2}", 100. * run[k].0, run[k].1);
        }
        println!();
    }
    for run in runs {
        for ((name, (low, high)), (found, _)) in Material::NAMES.iter().zip(DRAPE).zip(run) {
            assert!((low..high).contains(&(100. * found)), "{name}: {found}");
        }
        let of = |name: &str| run[Material::NAMES.iter().position(|n| *n == name).unwrap()].0;
        let order = [
            "knit_jersey",
            "silk_charmeuse",
            "wool_suiting",
            "cotton_poplin",
            "heavy_denim",
            "leather",
        ];
        for pair in order.windows(2) {
            assert!(of(pair[0]) + 0.03 < of(pair[1]), "{pair:?}");
        }
        assert!(of("linen") > of("cotton_poplin") + 0.15);
    }
}

#[test]
fn discs_drape_like_their_fabrics() {
    if !gpu() {
        return;
    }
    println!("Cusick drape coefficient % and folds, 6 mm edges");
    compare_discs(&[discs(25)]);
}

#[test]
#[ignore = "minutes on a small GPU"]
fn discs_drape_alike_on_a_finer_mesh() {
    if !gpu() {
        return;
    }
    println!("Cusick drape coefficient % and folds, 6 mm and 3 mm edges");
    let runs = [discs(25), discs(50)];
    compare_discs(&runs);
    for (k, name) in Material::NAMES.iter().enumerate() {
        let apart = (runs[0][k].0 - runs[1][k].0).abs();
        assert!(apart < 0.08, "{name}: {apart}");
    }
}

/// Extension of a hanging strip under a mean pull of 5 gf/cm, as in FAST-3. The
/// strip hangs in a tenth of the gravity that takes, which is still 6 g for silk.
fn extension(fabric: &Material, bias: f32) -> f64 {
    let (columns, rows, edge) = (10, 40, 0.005);
    let length = rows as f32 * edge;
    let (mut points, faces) = strip(columns, rows, edge, -length, true);
    for p in &mut points {
        p[2] = 0.;
    }
    let count = points.len();
    let mut g = swatch(points, faces, fabric.clone(), bias);
    g.pins = vec![0.; count];
    g.pins[count - columns - 1..].fill(1.);
    let config = Config {
        gravity: [0., -0.2 * 4.9 / (fabric.kg_m2 * length), 0.],
        substeps: Some(160),
        damping: 20.,
        air_density: 0.,
        ..Default::default()
    };
    let mut sim = Simulation::new(config, &[g], &[]).unwrap();
    let points = settle(&mut sim, 24);
    // Between the middles, away from the clamp and the free end.
    let at = |row: usize| f64::from(points[row * (columns + 1) + columns / 2][1]);
    let share = |row: usize| 1. - row as f64 / rows as f64;
    let (low, high) = (10, 34);
    let rest = f64::from(edge) * (high - low) as f64;
    // The pull grows from the free end up; scale it to the mean.
    let mean = 1. - 0.5 * (share(low) + share(high));
    10. * ((at(high) - at(low)) / rest - 1.) / (2. * mean)
}

#[test]
fn strips_give_by_their_threads_and_far_more_on_the_bias() {
    if !gpu() {
        return;
    }
    println!("extension at 5 gf/cm, %: warp, weft, bias, bias expected");
    for fabric in fabrics() {
        let [warp, weft, bias] =
            [0f32, 90., 45.].map(|a| 100. * extension(&fabric, a.to_radians()));
        let [e, f] = fabric.stretch.map(f64::from);
        let nu = f64::from(fabric.poisson);
        let give = 1. / e + 1. / f - 2. * nu / (e * f).sqrt() + 1. / f64::from(fabric.shear);
        let expected = 100. * 4.9 / 4. * give;
        println!(
            "{:16} {warp:6.3} {weft:6.3} {bias:6.3} {expected:6.3}",
            fabric.name
        );
        assert!((bias / expected - 1.).abs() < 0.15, "{}", fabric.name);
        assert!(
            (warp - 490. / e).abs() < 0.05 + 0.15 * 490. / e,
            "{}",
            fabric.name
        );
        assert!(
            (weft - 490. / f).abs() < 0.05 + 0.15 * 490. / f,
            "{}",
            fabric.name
        );
        // Knits give along their loops as well, and leather has no threads.
        if fabric.max_stretch[0] < 0.05 {
            assert!(bias > 4. * warp.max(weft), "{}", fabric.name);
        }
    }
}

#[test]
fn a_picture_frame_shears_the_cloth_without_stretching_it() {
    if !gpu() {
        return;
    }
    let n = 20;
    let (points, faces) = strip(n, n, 0.005, -0.05, true);
    println!("picture frame at 20°: largest thread strain, deviation in degrees");
    // Leather has no threads that could turn. It buckles long before.
    for fabric in fabrics().into_iter().filter(|f| f.name != "leather") {
        let mut g = swatch(points.clone(), faces.clone(), fabric, 0.);
        let on_edge = |i: usize| [i % (n + 1), i / (n + 1)].iter().any(|&k| k == 0 || k == n);
        g.pins = (0..points.len()).map(|i| f32::from(on_edge(i))).collect();
        let name = g.name.clone();
        let config = Config {
            gravity: [0.; 3],
            ..Default::default()
        };
        let mut sim = Simulation::new(config, &[g], &[]).unwrap();
        // Both threads keep their length and turn towards each other.
        let sheared = |degrees: f32| -> Vec<Point> {
            let (s, c) = (0.5 * degrees).to_radians().sin_cos();
            let turn = |p: &Point| [c * p[0] + s * p[1], s * p[0] + c * p[1], 0.];
            points.iter().map(turn).collect()
        };
        let mut out = vec![];
        for k in 1..=36 {
            let targets = sheared(20. * (k as f32 / 24.).min(1.));
            out = sim
                .advance(&Frame {
                    targets: &targets,
                    ..Default::default()
                })
                .unwrap();
        }
        let (mut strain, mut angle) = (0f32, 0f32);
        for j in 0..n {
            for i in 0..n {
                let at = |i: usize, j: usize| Vec3::from(out[j * (n + 1) + i]);
                let weft = at(i + 1, j) - at(i, j);
                let warp = at(i, j + 1) - at(i, j);
                strain = strain.max((weft.length() / 0.005 - 1.).abs());
                strain = strain.max((warp.length() / 0.005 - 1.).abs());
                angle = angle.max((weft.angle_between(warp).to_degrees() - 70.).abs());
            }
        }
        println!("{name:16} {strain:7.4} {angle:6.2}");
        assert!(strain < 0.005 && angle < 1., "{name}: {strain} {angle}");
    }
}
