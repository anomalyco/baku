use ba_blend::triangulate::triangles;
use std::f64::consts::{PI, TAU};

const AREA_EPS: f64 = 1e-4;

struct Rng(u32);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0
    }

    fn unit(&mut self) -> f64 {
        (self.next() >> 8) as f64 / 16_777_216.0
    }
}

fn seed() -> u32 {
    std::env::var("BLEND_CASE")
        .unwrap_or_default()
        .parse::<u32>()
        .unwrap_or(42)
}

fn convex_points(n: usize, phase: f64, aspect: f64) -> Vec<[f64; 3]> {
    (0..n)
        .map(|i| {
            let angle = phase + TAU * i as f64 / n as f64;
            let (sin, cos) = angle.sin_cos();
            [aspect * cos, sin, 0.0]
        })
        .collect()
}

fn star_points(n: usize, inner: f64, phase: f64) -> Vec<[f64; 3]> {
    (0..n)
        .map(|i| {
            let angle = phase + TAU * i as f64 / n as f64;
            let radius = if i % 2 == 0 { 1.0 } else { inner };
            let (sin, cos) = angle.sin_cos();
            [radius * cos, radius * sin, 0.0]
        })
        .collect()
}

fn concave_points(n: usize, rng: &mut Rng, phase: f64) -> Vec<[f64; 3]> {
    (0..n)
        .map(|i| {
            let angle = phase + TAU * i as f64 / n as f64;
            let radius = if i % 2 == 0 {
                1.0
            } else {
                0.25 + 0.35 * rng.unit()
            };
            let (sin, cos) = angle.sin_cos();
            [radius * cos, radius * sin, 0.0]
        })
        .collect()
}

fn rectangle_with_collinear(n: usize) -> Vec<[f64; 3]> {
    let corners = [[0.0, 0.0], [5.0, 0.0], [5.0, 3.0], [0.0, 3.0]];
    let extra = n - 4;
    let mut points = vec![[corners[0][0], corners[0][1], 0.0]];
    for edge in 0..4 {
        let a = corners[edge];
        let b = corners[(edge + 1) % 4];
        let count = extra / 4 + usize::from(edge < extra % 4);
        for j in 1..=count {
            let t = j as f64 / (count + 1) as f64;
            points.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, 0.0]);
        }
        if edge < 3 {
            points.push([b[0], b[1], 0.0]);
        }
    }
    points
}

fn duplicate_points(n: usize, phase: f64) -> Vec<[f64; 3]> {
    let unique = (n / 2).max(3);
    let base = convex_points(unique, phase, 0.75);
    let extra = n - unique;
    let mut points = Vec::with_capacity(n);
    for (i, point) in base.iter().enumerate() {
        let repeats = 1 + extra / unique + usize::from(i < extra % unique);
        for _ in 0..repeats {
            points.push(*point);
        }
    }
    assert_eq!(points.len(), n);
    points
}

fn collapsed_points(n: usize, scale: f64) -> Vec<[f64; 3]> {
    (0..n)
        .map(|i| {
            let t = if n == 1 {
                0.0
            } else {
                (-1.0 + 2.0 * i as f64 / (n - 1) as f64) * scale
            };
            [t, 0.0, 0.0]
        })
        .collect()
}

fn rotation(rng: &mut Rng) -> [[f64; 3]; 3] {
    let a = (rng.unit() * 2.0 - 1.0) * PI;
    let b = (rng.unit() * 2.0 - 1.0) * PI;
    let c = (rng.unit() * 2.0 - 1.0) * PI;
    let (sa, ca) = a.sin_cos();
    let (sb, cb) = b.sin_cos();
    let (sc, cc) = c.sin_cos();
    [
        [cc * cb, cc * sb * sa - sc * ca, cc * sb * ca + sc * sa],
        [sc * cb, sc * sb * sa + cc * ca, sc * sb * ca - cc * sa],
        [-sb, cb * sa, cb * ca],
    ]
}

const IDENTITY: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

fn transform(
    local: &[[f64; 3]],
    rot: &[[f64; 3]; 3],
    shift: [f64; 3],
    reverse: bool,
) -> Vec<[f32; 3]> {
    let mut points: Vec<[f32; 3]> = local
        .iter()
        .map(|p| {
            let q = [
                rot[0][0] * p[0] + rot[0][1] * p[1] + rot[0][2] * p[2] + shift[0],
                rot[1][0] * p[0] + rot[1][1] * p[1] + rot[1][2] * p[2] + shift[1],
                rot[2][0] * p[0] + rot[2][1] * p[1] + rot[2][2] * p[2] + shift[2],
            ];
            [q[0] as f32, q[1] as f32, q[2] as f32]
        })
        .collect();
    if reverse {
        points.reverse();
    }
    points
}

fn newell(points: &[[f32; 3]]) -> [f64; 3] {
    let mut normal = [0.0; 3];
    let mut prev = points[points.len() - 1];
    for &cur in points {
        let (px, py, pz) = (f64::from(prev[0]), f64::from(prev[1]), f64::from(prev[2]));
        let (cx, cy, cz) = (f64::from(cur[0]), f64::from(cur[1]), f64::from(cur[2]));
        normal[0] += py * cz - pz * cy;
        normal[1] += pz * cx - px * cz;
        normal[2] += px * cy - py * cx;
        prev = cur;
    }
    normal
}

fn project(p: [f32; 3], axis: usize) -> [f64; 2] {
    let (x, y, z) = (f64::from(p[0]), f64::from(p[1]), f64::from(p[2]));
    match axis {
        0 => [y, z],
        1 => [z, x],
        _ => [x, y],
    }
}

fn triangle_area(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
}

fn validate(label: &str, points: &[[f32; 3]], require_n_minus_2: bool) {
    let count = points.len();
    let mut out = Vec::new();
    let first = triangles(count, |i| points[i], &mut out);
    let mut again = Vec::new();
    let second = triangles(count, |i| points[i], &mut again);
    assert_eq!(
        first.is_ok(),
        second.is_ok(),
        "{label}: nondeterministic status"
    );
    assert_eq!(out, again, "{label}: nondeterministic output");
    first.unwrap_or_else(|e| panic!("{label}: {e}"));
    if require_n_minus_2 {
        assert_eq!(out.len(), count - 2, "{label}: wrong triangle count");
    }
    for tri in &out {
        assert!(
            tri.iter().all(|&index| index < count),
            "{label}: out-of-bounds triangle {tri:?}"
        );
        assert!(
            tri[0] != tri[1] && tri[1] != tri[2] && tri[0] != tri[2],
            "{label}: repeated index in triangle {tri:?}"
        );
    }

    let normal = newell(points);
    let mut axis = 0;
    for candidate in [1, 2] {
        if normal[candidate].abs() > normal[axis].abs() {
            axis = candidate;
        }
    }
    let polygon_area = 0.5 * normal[axis];
    let sign = polygon_area.signum();
    let mut total = 0.0;
    for tri in &out {
        let a = project(points[tri[0]], axis);
        let b = project(points[tri[1]], axis);
        let c = project(points[tri[2]], axis);
        let area = triangle_area(a, b, c);
        total += area;
        if polygon_area.abs() > AREA_EPS {
            assert!(
                area * sign >= -AREA_EPS,
                "{label}: inconsistent triangle orientation {area} for polygon area {polygon_area}"
            );
        }
    }
    assert!(
        (total - polygon_area).abs() < AREA_EPS,
        "{label}: area not conserved: triangles {total}, polygon {polygon_area}, axis {axis}"
    );
}

#[test]
fn polygons() {
    let mut rng = Rng(seed());
    for n in [3, 4, 5, 6 + (rng.next() % 59) as usize, 64] {
        let phase = rng.unit() * TAU;
        let aspect = 0.6 + 0.8 * rng.unit();
        let inner = 0.3 + 0.25 * rng.unit();
        let convex = convex_points(n, phase, aspect);
        let star = star_points(n, inner, phase);
        let concave = concave_points(n, &mut rng, phase);

        let rotations = [IDENTITY, rotation(&mut rng), rotation(&mut rng)];
        for (r, rot) in rotations.iter().enumerate() {
            let shift = if r == 0 {
                [0.25, -0.35, 0.15]
            } else {
                [
                    (rng.unit() * 2.0 - 1.0) * 3.0,
                    (rng.unit() * 2.0 - 1.0) * 3.0,
                    (rng.unit() * 2.0 - 1.0) * 3.0,
                ]
            };
            for reverse in [false, true] {
                let winding = if reverse { "reverse" } else { "forward" };
                let rotated = if r == 0 { "plane" } else { "rotated" };
                validate(
                    &format!("convex n={n} {rotated} {winding}"),
                    &transform(&convex, rot, shift, reverse),
                    true,
                );
                validate(
                    &format!("star n={n} {rotated} {winding}"),
                    &transform(&star, rot, shift, reverse),
                    true,
                );
                validate(
                    &format!("concave n={n} {rotated} {winding}"),
                    &transform(&concave, rot, shift, reverse),
                    true,
                );
            }
        }

        if n >= 4 {
            let collinear = rectangle_with_collinear(n);
            let duplicates = duplicate_points(n, phase);
            let random_rot = rotation(&mut rng);
            let shift = [
                (rng.unit() * 2.0 - 1.0) * 2.0,
                (rng.unit() * 2.0 - 1.0) * 2.0,
                (rng.unit() * 2.0 - 1.0) * 2.0,
            ];
            for reverse in [false, true] {
                let winding = if reverse { "reverse" } else { "forward" };
                validate(
                    &format!("collinear n={n} plane {winding}"),
                    &transform(&collinear, &IDENTITY, [0.0; 3], reverse),
                    false,
                );
                validate(
                    &format!("collinear n={n} rotated {winding}"),
                    &transform(&collinear, &random_rot, shift, reverse),
                    false,
                );
                validate(
                    &format!("duplicate n={n} plane {winding}"),
                    &transform(&duplicates, &IDENTITY, [0.0; 3], reverse),
                    false,
                );
                validate(
                    &format!("duplicate n={n} rotated {winding}"),
                    &transform(&duplicates, &random_rot, shift, reverse),
                    false,
                );
            }
        }

        let collapsed = collapsed_points(n, 0.8 + 0.2 * phase.sin().abs());
        let line_dir = rotation(&mut rng);
        for reverse in [false, true] {
            let winding = if reverse { "reverse" } else { "forward" };
            validate(
                &format!("collapsed n={n} plane {winding}"),
                &transform(&collapsed, &IDENTITY, [0.0; 3], reverse),
                false,
            );
            validate(
                &format!("collapsed n={n} rotated {winding}"),
                &transform(&collapsed, &line_dir, [0.5, -0.25, 1.0], reverse),
                false,
            );
        }
    }

    let mut limited = vec![[usize::MAX; 3]];
    assert!(triangles(0, |_| [0.0; 3], &mut limited).is_err());
    limited.fill([usize::MAX; 3]);
    assert!(triangles(1, |_| [0.0; 3], &mut limited).is_err());
    limited.fill([usize::MAX; 3]);
    assert!(triangles(2, |_| [0.0; 3], &mut limited).is_err());
}
