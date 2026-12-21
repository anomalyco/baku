//! The triangles a polygon evaluates to: the usual diagonal for a convex
//! quad, a fan for a convex ring and clipped ears for the rest. Run on rest
//! positions this is the split a mesh keeps however it is posed.
use crate::native_core_ops::geom::ears::{Inside, Ring};
use glam::{DVec2, DVec3};

/// Appends the triangles of a polygon of `count` corners as corner indices.
pub(super) fn polygon(
    count: usize,
    position: impl Fn(usize) -> DVec3,
    output: &mut Vec<[usize; 3]>,
) {
    if count < 3 {
        return;
    }
    if count == 3 {
        output.push([0, 1, 2]);
        return;
    }
    let origin = position(0);
    if count == 4 {
        // The two triangle normals across diagonal 0-2 decide; projecting
        // a folded quad first can turn it into a bow tie.
        let [b, c, d] = [1, 2, 3].map(|i| position(i) - origin);
        let left = b.cross(c);
        let right = c.cross(d);
        let flip = left.dot(right) < 0.
            || ((left == DVec3::ZERO || right == DVec3::ZERO)
                && b.cross(d).dot((c - b).cross(d - b)) > 0.);
        output.extend(if flip {
            [[0, 1, 3], [1, 2, 3]]
        } else {
            [[0, 1, 2], [0, 2, 3]]
        });
        return;
    }
    let fan = |output: &mut Vec<[usize; 3]>| output.extend((1..count - 1).map(|i| [0, i, i + 1]));
    // Translation-invariant Newell vector.
    let area = (1..count - 1)
        .map(|i| (position(i) - origin).cross(position(i + 1) - origin))
        .sum::<DVec3>();
    let [a, b, c] = area.abs().to_array();
    let axis = if a >= b && a >= c {
        0
    } else if b >= c {
        1
    } else {
        2
    };
    // No preferred projection: the loop triangles.
    if area[axis] == 0. || !area[axis].is_finite() {
        return fan(output);
    }
    let projected: Vec<DVec2> = (0..count)
        .map(|i| {
            let [x, y, z] = position(i).to_array();
            match axis {
                0 => DVec2::new(y, z),
                1 => DVec2::new(z, x),
                _ => DVec2::new(x, y),
            }
        })
        .collect();
    let orientation = area[axis].signum();
    let turn = |a: usize, b: usize, c: usize| {
        (projected[b] - projected[a]).perp_dot(projected[c] - projected[a]) * orientation
    };
    // A consistent local turn alone does not exclude double winding.
    let convex = (0..count).all(|i| turn(i, (i + 1) % count, (i + 2) % count) > 0.)
        && (2..count).all(|i| turn(0, 1, i) > 0.)
        && (1..count - 1).all(|i| turn(0, i, i + 1) > 0.);
    if convex {
        return fan(output);
    }
    let mut ring = Ring::new(&projected, orientation, Inside::Any);
    let mut cursor = 0;
    while ring.len() > 3 {
        // Only after trying every positive-area ear may a flat boundary
        // corner go. A ring with no simple interior finishes in boundary
        // order: each step still consumes one corner.
        let corner = ring
            .ear_from(cursor)
            .or_else(|| ring.flat_from(cursor))
            .unwrap_or(cursor);
        let triangle = ring.cut(corner);
        cursor = triangle[2];
        output.push(triangle);
    }
    let mut last: Vec<usize> = ring.around(cursor).collect();
    last.sort_unstable();
    output.push([last[0], last[1], last[2]]);
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_core_ops::geom::{author, capture};
    use crate::native_core_ops::testkit::Harness;

    fn split(points: &[[f32; 3]]) -> Vec<[usize; 3]> {
        let mut out = vec![];
        polygon(
            points.len(),
            |i| DVec3::from(points[i].map(f64::from)),
            &mut out,
        );
        out
    }

    #[test]
    fn triangles_and_quads_split_as_the_scene_evaluates_them() {
        let rings: [&[[f32; 3]]; 4] = [
            &[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
            &[[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]],
            // Folded over its first diagonal, and with a reflex corner on it.
            &[[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [1.1, -0.1, 0.]],
            &[[0., 4., 0.], [0., 0., 0.], [4., 0., 0.], [2., 2., 0.]],
        ];
        for ring in rings {
            let mut h = Harness::empty();
            let face: Vec<u32> = (0..ring.len() as u32).collect();
            let mesh = author::from_polygons(ring, &[face]);
            author::create_mesh_object(&mut h.engine, "Ring", &mesh, None).unwrap();
            let evaluated: Vec<_> = capture::surface(&h.engine, "Ring")
                .unwrap()
                .triangles
                .iter()
                .map(|t| t.map(|v| v as usize))
                .collect();
            assert_eq!(split(ring), evaluated, "{ring:?}");
        }
    }

    #[test]
    fn longer_rings_are_covered_once() {
        let rings: [(&[[f32; 3]], f64); 3] = [
            (
                &[
                    [0., 0., 1.],
                    [2., 0., 1.],
                    [3., 1., 1.],
                    [1., 3., 1.],
                    [-1., 1., 1.],
                ],
                7.,
            ),
            // An L and a comb: ears have to be found.
            (
                &[
                    [0., 0., 0.],
                    [4., 0., 0.],
                    [4., 4., 0.],
                    [3., 4., 0.],
                    [3., 1., 0.],
                    [0., 1., 0.],
                ],
                7.,
            ),
            (
                &[
                    [0., 0., 0.],
                    [5., 0., 0.],
                    [5., 3., 0.],
                    [4., 1., 0.],
                    [3., 3., 0.],
                    [2., 1., 0.],
                    [1., 3., 0.],
                    [0., 1., 0.],
                ],
                10.,
            ),
        ];
        for (ring, area) in rings {
            let triangles = split(ring);
            assert_eq!(triangles.len(), ring.len() - 2, "{ring:?}");
            let point = |corner: usize| DVec3::from(ring[corner].map(f64::from));
            // Every triangle keeps the ring's winding, so none covers a notch.
            let covered: f64 = triangles
                .iter()
                .map(|&[a, b, c]| (point(b) - point(a)).cross(point(c) - point(a)).z / 2.)
                .inspect(|&signed| assert!(signed > 0., "{ring:?}: {triangles:?}"))
                .sum();
            assert!((covered - area).abs() < 1e-9, "{ring:?}: {covered}");
        }
    }
    #[test]
    fn degenerate_rings_still_give_every_triangle() {
        let nan = f32::NAN;
        for ring in [
            vec![[0.; 3]; 6],
            vec![[nan; 3]; 7],
            vec![
                [0., 0., 0.],
                [1., 0., 0.],
                [0., 1., 0.],
                [1., 1., 0.],
                [0.5, 2., 0.],
            ],
        ] {
            let triangles = split(&ring);
            assert_eq!(triangles.len(), ring.len() - 2);
            assert!(
                triangles
                    .iter()
                    .flatten()
                    .all(|&corner| corner < ring.len())
            );
        }
        assert!(split(&[[0.; 3]; 2]).is_empty());
    }

    /// Ear clipping that tests every candidate against every corner left on the ring.
    fn scanned(points: &[[f32; 3]], orientation: f64) -> Vec<[usize; 3]> {
        let projected: Vec<DVec2> = points
            .iter()
            .map(|p| DVec2::new(f64::from(p[0]), f64::from(p[1])))
            .collect();
        let turn = |a: usize, b: usize, c: usize| {
            (projected[b] - projected[a]).perp_dot(projected[c] - projected[a]) * orientation
        };
        let mut output = vec![];
        let mut ring: Vec<_> = (0..points.len()).collect();
        let mut cursor = 0;
        while ring.len() > 3 {
            let n = ring.len();
            let mut ear = None;
            let mut flat = None;
            for offset in 0..n {
                let index = (cursor + offset) % n;
                let a = ring[(index + n - 1) % n];
                let b = ring[index];
                let c = ring[(index + 1) % n];
                let winding = turn(a, b, c);
                if winding <= 0. {
                    if winding == 0. && flat.is_none() {
                        flat = Some(index);
                    }
                    continue;
                }
                if ring.iter().any(|&p| {
                    projected[p] != projected[a]
                        && projected[p] != projected[b]
                        && projected[p] != projected[c]
                        && turn(a, b, p) >= 0.
                        && turn(b, c, p) >= 0.
                        && turn(c, a, p) >= 0.
                }) {
                    continue;
                }
                ear = Some(index);
                break;
            }
            let i = ear.or(flat).unwrap_or(cursor);
            output.push([ring[(i + n - 1) % n], ring[i], ring[(i + 1) % n]]);
            ring.remove(i);
            cursor = i % (n - 1);
        }
        output.push([ring[0], ring[1], ring[2]]);
        output
    }

    #[test]
    fn ears_are_the_ones_a_scan_of_every_corner_finds() {
        let mut seed = 3u64;
        let mut random = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 40) as f32 / (1u32 << 24) as f32
        };
        let mut clipped = 0;
        for round in 0..400 {
            let count = 5 + (random() * 50.) as usize;
            // Rings around a centre, which do not cross themselves, and corners
            // thrown on a coarse lattice, which cross, repeat and line up.
            let ring: Vec<[f32; 3]> = if round % 2 == 0 {
                (0..count)
                    .map(|i| {
                        let (sin, cos) =
                            (std::f32::consts::TAU * i as f32 / count as f32).sin_cos();
                        let radius = 0.2 + random();
                        [radius * cos, radius * sin, 0.]
                    })
                    .collect()
            } else {
                (0..count)
                    .map(|_| [(random() * 6.).floor(), (random() * 6.).floor(), 0.])
                    .collect()
            };
            let area: f64 = (1..count - 1)
                .map(|i| {
                    let point = |k: usize| {
                        DVec3::from(ring[k].map(f64::from)) - DVec3::from(ring[0].map(f64::from))
                    };
                    point(i).cross(point(i + 1)).z
                })
                .sum();
            let triangles = split(&ring);
            assert_eq!(triangles.len(), count - 2);
            // A ring that is convex or has no area is fanned without clipping.
            let fan: Vec<_> = (1..count - 1).map(|i| [0, i, i + 1]).collect();
            if area != 0. && triangles != fan {
                assert_eq!(triangles, scanned(&ring, area.signum()), "{ring:?}");
                clipped += 1;
            }
        }
        assert!(clipped > 300, "{clipped}");
    }

    #[test]
    fn a_ring_of_many_corners_is_clipped_like_a_short_one() {
        // A comb: every other corner turns inwards.
        let teeth = 150_000;
        let mut comb = vec![[teeth as f32, -1., 0.], [0., -1., 0.]];
        for tooth in 0..teeth {
            comb.push([tooth as f32, 1., 0.]);
            comb.push([tooth as f32 + 0.5, 0., 0.]);
        }
        comb.reverse();
        let started = std::time::Instant::now();
        let triangles = split(&comb);
        assert!(started.elapsed().as_secs() < 60, "{:?}", started.elapsed());
        assert_eq!(triangles.len(), comb.len() - 2);
        let point = |corner: usize| DVec3::from(comb[corner].map(f64::from));
        let covered: f64 = triangles
            .iter()
            .map(|&[a, b, c]| (point(b) - point(a)).cross(point(c) - point(a)).z / 2.)
            .inspect(|&signed| assert!(signed > 0.))
            .sum();
        assert!(
            (covered - (1.5 * teeth as f64 - 0.5)).abs() < 1e-6,
            "{covered}"
        );
    }
}
