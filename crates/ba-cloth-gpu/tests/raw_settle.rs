use ba_cloth_gpu::garment::folds::{BendHinge, ONSET_RAD, bend_folds, vertex_fold_delta};
use ba_cloth_gpu::garment::{Body, Config, Frame, Garment, Material, Rest, RestFold, Simulation};
use ba_cloth_gpu::{Face, Point};

fn gpu() -> bool {
    ba_fluid_gpu::gpu_context::gpu_available()
}

fn grid(nx: usize, ny: usize, size: [f32; 2], z: f32) -> (Vec<Point>, Vec<Face>) {
    let at = |i: usize, j: usize| (j * (nx + 1) + i) as u32;
    let mut points = vec![];
    for j in 0..=ny {
        for i in 0..=nx {
            points.push([
                (i as f32 / nx as f32 - 0.5) * size[0],
                (j as f32 / ny as f32 - 0.5) * size[1],
                z,
            ]);
        }
    }
    let mut faces = vec![];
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
    (points, faces)
}

#[test]
fn fabric_catalog_covers_real_cloth_without_duplicates() {
    let names: Vec<&str> = Material::NAMES.to_vec();
    let mut unique = names.clone();
    unique.sort_unstable();
    unique.dedup();
    assert_eq!(unique.len(), names.len(), "duplicate fabric name");

    // The original nine stay at the front in their original order.
    assert_eq!(
        &names[..9],
        &[
            "silk_charmeuse",
            "chiffon",
            "cotton_poplin",
            "knit_jersey",
            "heavy_fleece",
            "linen",
            "wool_suiting",
            "heavy_denim",
            "leather",
        ]
    );
    for name in &names {
        let fabric = Material::named(name).unwrap();
        assert_eq!(fabric.name, *name);
        fabric.validate().unwrap();
        assert!(fabric.kg_m2 > 0. && fabric.thickness > 0.);
    }
    for required in [
        "jersey",
        "knit",
        "linen",
        "wool",
        "fleece",
        "satin",
        "chiffon",
        "corduroy",
        "tweed",
        "canvas",
        "flannel",
        "tulle",
        "velvet",
        "suede",
        "leather",
        "poplin",
        "twill",
        "gabardine",
    ] {
        let fabric = Material::named(required).unwrap();
        assert_eq!(fabric.name, required);
        fabric.validate().unwrap();
    }
    assert!(Material::named("felt").is_err());
}

#[test]
fn bend_folds_come_and_go_smoothly_at_zero() {
    let (rest, tris) = grid(8, 8, [0.5, 0.5], 0.);
    let mut posed = rest.clone();
    for (i, p) in posed.iter_mut().enumerate() {
        p[2] += 0.02 * (i as f32 * 0.7).sin();
    }
    let base = BendHinge {
        origin: [0., 0., 0.],
        axis: [1., 0., 0.],
        limb_dir: [0., 1., 0.],
        bend_rad: 0.,
        radius: 0.12,
        span: 0.4,
        amplitude: 0.02,
        frequency: 6.,
        sharpness: 1.5,
    };
    let run = |bend: f32| {
        let h = BendHinge {
            bend_rad: bend,
            ..base
        };
        let (pos, slack) = bend_folds(&rest, &posed, &tris, &[h]).unwrap();
        assert!(pos.iter().flatten().all(|v| v.is_finite()));
        assert!(
            slack
                .iter()
                .all(|v| v.is_finite() && (0. ..=1.).contains(v))
        );
        let peak_disp = pos
            .iter()
            .zip(&posed)
            .map(|(a, b)| {
                let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
                (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
            })
            .fold(0f32, f32::max);
        let peak_slack = slack.iter().copied().fold(0f32, f32::max);
        (pos, slack, peak_disp, peak_slack)
    };
    let zero = run(0.);
    let tiny = run(0.01);
    assert_eq!(zero.2, 0.);
    assert_eq!(zero.3, 0.);
    assert_eq!(tiny.2, 0.);
    assert_eq!(tiny.3, 0.);
    let half = run(0.5);
    assert!(half.2 > 1e-4, "0.5 rad should fold: {}", half.2);
    assert!(half.3 > 0., "0.5 rad should have slack");
    let full = run(1.5);
    assert!(full.2 > 1e-4);
    assert!(full.3 >= half.3 - 1e-6);

    // Continuity and flat derivative across the dead-zone boundary: no pop.
    let eps = 1e-4;
    let below = run(ONSET_RAD - eps);
    let at = run(ONSET_RAD);
    let above = run(ONSET_RAD + eps);
    for (a, b) in [
        (below.2, at.2),
        (at.2, above.2),
        (below.3, at.3),
        (at.3, above.3),
    ] {
        assert!((a - b).abs() < 1e-6, "{a} vs {b}");
    }
    // No sudden jump stepping finely from 0 to 1.5 rad.
    let mut prev = run(0.);
    for k in 1..=150 {
        let cur = run(k as f32 * 0.01);
        assert!((cur.2 - prev.2).abs() < 5e-3);
        assert!((cur.3 - prev.3).abs() < 0.05);
        prev = cur;
    }
}

#[test]
fn vertex_fold_delta_measures_new_dihedral_bending() {
    let (rest, tris) = grid(6, 6, [0.4, 0.4], 0.);
    let same = vertex_fold_delta(&rest, &rest, &tris).unwrap();
    assert!(same.iter().all(|&v| v == 0.));
    let mut folded = rest.clone();
    for p in &mut folded {
        if p[0] > 0. {
            p[2] += 0.05;
        }
    }
    let delta = vertex_fold_delta(&rest, &folded, &tris).unwrap();
    assert!(delta.iter().all(|v| v.is_finite() && *v >= 0.));
    assert!(delta.iter().copied().fold(0f32, f32::max) > 0.05);
}

#[test]
fn settle_converges_on_gpu_with_open_seat_collider() {
    if !gpu() {
        return;
    }
    let (points, faces) = grid(6, 6, [0.2, 0.2], 0.04);
    let material = Material::named("cotton_poplin").unwrap();
    let mut g = Garment::new("settle", points.clone(), faces.clone(), material);
    g.rest = Rest::Shape {
        positions: points,
        warp: [0., 0., 1.],
    };
    g.folds = RestFold::FromShape;
    // Open flat seat quad, counter-clockwise seen from above.
    let seat_pos = vec![
        [-0.4, -0.4, 0.],
        [0.4, -0.4, 0.],
        [0.4, 0.4, 0.],
        [-0.4, 0.4, 0.],
    ];
    let seat_tris = vec![[0, 1, 2], [0, 2, 3]];
    let body = Body {
        name: "seat".into(),
        positions: seat_pos,
        triangles: seat_tris,
        friction: 1.,
        gap: 0.0005,
    };
    let config = Config {
        fps: 24.,
        gravity: [0., 0., -9.81],
        air_density: 0.,
        damping: 4.,
        substeps: Some(12),
        self_collision: false,
        ..Default::default()
    };
    let mut sim = Simulation::new(config, &[g], &[body]).unwrap();
    let frame = Frame::default();
    let (positions, steps) = sim.settle(&frame, 120, 5e-4).unwrap();
    assert!((1..=120).contains(&steps), "{steps}");
    assert_eq!(positions.len(), 49);
    assert!(positions.iter().flatten().all(|v| v.is_finite()));
    // Cloth rests above the seat and keeps its upward facing orientation.
    for p in &positions {
        assert!(p[2] >= -0.002, "cloth fell through seat: {p:?}");
        assert!(p[2] <= 0.04, "cloth rose away: {p:?}");
    }
    let mut upward = 0;
    for &[a, b, c] in &faces {
        let (pa, pb, pc) = (
            glam::Vec3::from(positions[a as usize]),
            glam::Vec3::from(positions[b as usize]),
            glam::Vec3::from(positions[c as usize]),
        );
        let n = (pb - pa).cross(pc - pa);
        if n.z > 0. {
            upward += 1;
        }
    }
    assert_eq!(upward, faces.len(), "cloth triangles inverted on open seat");

    // A second settle call with no motion stops immediately.
    let (again, steps2) = sim.settle(&frame, 10, 5e-4).unwrap();
    assert_eq!(steps2, 1);
    let peak = again
        .iter()
        .zip(&positions)
        .map(|(a, b)| {
            let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
            (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
        })
        .fold(0f32, f32::max);
    assert!(peak < 5e-4, "{peak}");
}

#[test]
fn settle_stays_above_closed_box_collider_without_inverting() {
    if !gpu() {
        return;
    }
    let (points, faces) = grid(5, 5, [0.15, 0.15], 0.45);
    let material = Material::named("cotton_poplin").unwrap();
    let mut g = Garment::new("closed", points.clone(), faces.clone(), material);
    g.rest = Rest::Shape {
        positions: points,
        warp: [0., 0., 1.],
    };
    g.folds = RestFold::FromShape;
    let (x0, x1, y0, y1, z0, z1) = (-0.25f32, 0.25f32, -0.25f32, 0.25f32, 0.15f32, 0.4f32);
    let corners = [
        [x0, y0, z0],
        [x1, y0, z0],
        [x1, y1, z0],
        [x0, y1, z0],
        [x0, y0, z1],
        [x1, y0, z1],
        [x1, y1, z1],
        [x0, y1, z1],
    ];
    let cube: Vec<Face> = vec![
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [1, 2, 6],
        [1, 6, 5],
        [2, 3, 7],
        [2, 7, 6],
        [3, 0, 4],
        [3, 4, 7],
    ];
    let body = Body {
        name: "box".into(),
        positions: corners.to_vec(),
        triangles: cube,
        friction: 1.,
        gap: 0.0005,
    };
    let config = Config {
        fps: 24.,
        gravity: [0., 0., -9.81],
        air_density: 0.,
        damping: 4.,
        substeps: Some(12),
        self_collision: false,
        ..Default::default()
    };
    let mut sim = Simulation::new(config, &[g], &[body]).unwrap();
    let (positions, _steps) = sim.settle(&Frame::default(), 120, 5e-4).unwrap();
    assert_eq!(positions.len(), 36);
    for p in &positions {
        assert!(p[2] >= z1 - 0.002, "cloth entered closed box: {p:?}");
        assert!(p[2] <= 0.45, "cloth rose: {p:?}");
    }
    for &[a, b, c] in &faces {
        let (pa, pb, pc) = (
            glam::Vec3::from(positions[a as usize]),
            glam::Vec3::from(positions[b as usize]),
            glam::Vec3::from(positions[c as usize]),
        );
        assert!(
            (pb - pa).cross(pc - pa).z > 0.,
            "triangle inverted on closed box"
        );
    }
}

fn sliver_grid(nx: usize, ny: usize, size: [f32; 2]) -> (Vec<Point>, Vec<Face>) {
    let (mut points, mut faces) = grid(nx, ny, size, 0.);
    // 40 µm needles off the bottom edge: shared with boundary triangles only.
    for i in (0..nx).step_by(5) {
        let a = i as u32;
        let b = i as u32 + 1;
        let base = points[a as usize];
        let v = points.len() as u32;
        points.push([base[0], base[1] - 40e-6, base[2]]);
        faces.push([b, a, v]);
    }
    // 1 mm skinny triangles off the top edge: past the skip threshold but
    // inside the altitude floor, so the bending regulariser is exercised too.
    let row = ny * (nx + 1);
    for i in (2..nx).step_by(7) {
        let a = (row + i) as u32;
        let b = (row + i + 1) as u32;
        let base = points[a as usize];
        let v = points.len() as u32;
        points.push([base[0], base[1] + 0.001, base[2]]);
        faces.push([a, b, v]);
    }
    (points, faces)
}

#[test]
fn sliver_triangles_with_real_bending_settle_on_gpu() {
    if !gpu() {
        return;
    }
    let (rest, faces) = sliver_grid(24, 12, [0.24, 0.12]);
    let mut initial = rest.clone();
    for p in &mut initial {
        p[2] += 0.003 * (p[0] * 80.).sin() * (p[1] * 60.).cos();
    }
    let mut material = Material::named("suiting").unwrap();
    material.kg_m2 = 0.2;
    material.bend = [1e-5; 3];
    material.damping[1] = 0.05;
    material.thickness = 0.0007;
    material.friction = [0.45, 0.3825];
    material.body_friction = [0.36, 0.315];
    let mut g = Garment::new("sliver", initial, faces, material);
    g.rest = Rest::Shape {
        positions: rest.clone(),
        warp: [0., 0., 1.],
    };
    g.folds = RestFold::Flat;
    let config = Config {
        fps: 60.,
        gravity: [0., 0., -9.81],
        damping: 0.05,
        substeps: Some(8),
        self_collision: false,
        air_density: 0.,
        ..Default::default()
    };
    let mut sim = Simulation::new(config, &[g], &[]).unwrap();
    let started = std::time::Instant::now();
    let (points, steps) = sim.settle(&Frame::default(), 12, 1e-4).unwrap();
    let costs = sim.costs().unwrap();
    let bend = costs
        .iter()
        .find(|p| p.name == "Bending")
        .expect("bending stage");
    let passes = bend.dispatches / (4 * 8);
    println!(
        "sliver settle: {steps} steps in {:.1} ms, {passes} Chebyshev passes/substep",
        started.elapsed().as_secs_f64() * 1000.
    );
    assert!((1..=12).contains(&steps), "{steps}");
    assert_eq!(points.len(), rest.len());
    assert!(points.iter().flatten().all(|v| v.is_finite()));
    assert!((1..=256).contains(&passes), "{passes}");
}

fn z_spread(points: &[Point]) -> f32 {
    let lo = points.iter().map(|p| p[2]).fold(f32::INFINITY, f32::min);
    let hi = points
        .iter()
        .map(|p| p[2])
        .fold(f32::NEG_INFINITY, f32::max);
    hi - lo
}

#[test]
fn flat_bend_drapes_a_cupped_sheet_flat() {
    if !gpu() {
        return;
    }
    let (flat, faces) = grid(12, 12, [0.24, 0.24], 0.);
    let mut cup = flat.clone();
    for p in &mut cup {
        let r2 = p[0] * p[0] + p[1] * p[1];
        p[2] = 0.02 * (1. - r2 / (0.12 * 0.12)).max(0.);
    }
    let start = z_spread(&cup);
    let material = Material::named("cotton_poplin").unwrap();
    let mut g = Garment::new("cup", cup, faces, material);
    g.rest = Rest::Shape {
        positions: flat,
        warp: [0., 0., 1.],
    };
    g.folds = RestFold::Flat;
    let config = Config {
        fps: 60.,
        gravity: [0., 0., -9.81],
        damping: 2.,
        substeps: Some(8),
        self_collision: false,
        air_density: 0.,
        ..Default::default()
    };
    let mut sim = Simulation::new(config, &[g], &[]).unwrap();
    let (points, steps) = sim.settle(&Frame::default(), 240, 5e-4).unwrap();
    let end = z_spread(&points);
    println!("cup settle: {steps} steps, z spread {start:.5} -> {end:.5}");
    assert!(points.iter().flatten().all(|v| v.is_finite()));
    assert!(end < 0.5 * start, "{start} -> {end}");
}

#[test]
fn large_body_collider_builds_quickly() {
    if !gpu() {
        return;
    }
    let (body_points, body_faces) = grid(173, 173, [1., 1.], -0.5);
    let (cloth_points, cloth_faces) = grid(4, 4, [0.1, 0.1], 0.);
    let g = Garment::new("cloth", cloth_points, cloth_faces, testing_material());
    let body = Body {
        name: "large".into(),
        positions: body_points,
        triangles: body_faces.clone(),
        friction: 1.,
        gap: 0.001,
    };
    let config = Config {
        fps: 24.,
        self_collision: false,
        substeps: Some(1),
        ..Default::default()
    };
    let g2 = g.clone();
    let body2 = body.clone();
    let started = std::time::Instant::now();
    let _sim = Simulation::new(config.clone(), &[g], &[body]).unwrap();
    let ms = started.elapsed().as_secs_f64() * 1000.;
    let started = std::time::Instant::now();
    let _sim2 = Simulation::new(config, &[g2], &[body2]).unwrap();
    let ms2 = started.elapsed().as_secs_f64() * 1000.;
    println!(
        "build large body ({} tris): first {ms:.1} ms, repeat {ms2:.1} ms",
        body_faces.len()
    );
    assert!(ms < 5000., "{ms:.1} ms");
    assert!(ms2 < 5000., "{ms2:.1} ms");
}

fn testing_material() -> Material {
    Material::named("cotton_poplin").unwrap()
}

#[test]
fn exterior_layers_recover_a_sheet_started_below_the_floor() {
    if !gpu() {
        return;
    }
    let (points, faces) = grid(6, 6, [0.24, 0.24], -0.006);
    let mut cloth = Garment::new(
        "outer",
        points.clone(),
        faces,
        Material::named("silk_charmeuse").unwrap(),
    );
    cloth.rest = Rest::Shape {
        positions: points,
        warp: [0., 1., 0.],
    };
    cloth.folds = RestFold::Flat;
    let plane = |z| {
        let (positions, triangles) = grid(1, 1, [0.8, 0.8], z);
        Body {
            name: "support".into(),
            positions,
            triangles,
            friction: 1.,
            gap: 0.001,
        }
    };
    let config = Config {
        exterior_contact: true,
        self_collision: false,
        damping: 6.,
        substeps: Some(12),
        ..Default::default()
    };
    let mut sim = Simulation::new(config, &[cloth], &[plane(0.), plane(0.004)]).unwrap();
    let (settled, _) = sim.settle(&Frame::default(), 30, 0.).unwrap();
    for point in settled {
        assert!(
            (0.0049..0.006).contains(&point[2]),
            "expected contact above both surfaces: {point:?}"
        );
    }
}

#[test]
fn sewn_woven_panels_relax_over_a_supine_support() {
    use ba_cloth_gpu::garment::{Seam, measure};
    if !gpu() {
        return;
    }
    let (left, faces) = grid(6, 12, [0.12, 0.24], 0.);
    let n = left.len() as u32;
    let rest: Vec<_> = [-0.06, 0.06]
        .into_iter()
        .flat_map(|dx| left.iter().map(move |&[x, y, z]| [x + dx, y, z]))
        .collect();
    let triangles = faces
        .iter()
        .copied()
        .chain(faces.iter().map(|f| f.map(|i| i + n)))
        .collect();
    let mut initial = rest.clone();
    for [x, y, z] in &mut initial {
        let r = ((*x).abs() - 0.05).hypot(*y);
        *z = 0.008 + 0.025 * (1. - r / 0.06).max(0.);
    }
    let mut fabric = Material::named("cotton_poplin").unwrap();
    fabric.max_stretch = [0.01, 0.02];
    let mut g = Garment::new("joined panels", initial, triangles, fabric);
    g.rest = Rest::Shape {
        positions: rest,
        warp: [0., 1., 0.],
    };
    g.folds = RestFold::Flat;
    let pairs: Vec<_> = (0..=12).map(|j| [7 * j + 6, n + 7 * j]).collect();
    g.seams.push(Seam {
        pairs: pairs.clone(),
        start_frame: 0,
        frames: 0,
    });
    let (positions, triangles) = grid(2, 2, [0.6, 0.6], 0.);
    let support = Body {
        name: "support".into(),
        positions,
        triangles,
        friction: 1.,
        gap: 0.001,
    };
    let config = Config {
        exterior_contact: true,
        damping: 8.,
        substeps: Some(16),
        self_collision: false,
        ..Default::default()
    };
    let cloth = measure::Cloth::new(std::slice::from_ref(&g)).unwrap();
    let mut sim = Simulation::new(config, &[g], &[support]).unwrap();
    let (points, _) = sim.settle(&Frame::default(), 36, 1e-5).unwrap();
    for [a, b] in pairs {
        assert_eq!(points[a as usize], points[b as usize]);
    }
    for p in &points {
        assert!((0.0009..0.005).contains(&p[2]), "drape {p:?}");
    }
    let q = cloth.quality(&points, &[]).unwrap();
    assert!(q.crossings.is_empty());
    assert!(
        q.strain.warp.p99 < 0.01 && q.strain.weft.p99 < 0.02,
        "{:?}",
        q.strain
    );
}
