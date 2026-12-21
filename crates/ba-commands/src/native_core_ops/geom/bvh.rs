//! Triangle bounding-volume hierarchy: closest points, intersections and rays.
//!
//! The kernel lives in `ba_core::dom::geom::bvh`, where the in-process CLI host measures
//! with it too. Its tests against authored geometry stay here.

pub use ba_core::dom::geom::bvh::*;

#[cfg(test)]
use super::math::{V3, add, cross, dot, normalize, scale, sub};

#[cfg(test)]
mod tests {
    use super::super::author;
    use super::super::math::{
        M4, distance, identity, length, transform_point, v3, with_translation,
    };
    use super::*;

    /// SplitMix64 as a uniform value in -1..1.
    fn next(state: &mut u64) -> f64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }

    fn point(state: &mut u64, size: f64, offset: V3) -> V3 {
        add(
            offset,
            [next(state) * size, next(state) * size, next(state) * size],
        )
    }

    fn triangle(state: &mut u64, size: f64, offset: V3) -> [V3; 3] {
        let centre = point(state, 1.0, offset);
        [0; 3].map(|_| point(state, size, centre))
    }

    /// Fan triangles of polygon geometry placed by `m`.
    fn soup(geometry: &author::MeshGeometry, m: &M4) -> (Vec<V3>, Vec<[u32; 3]>) {
        let positions = geometry
            .positions
            .iter()
            .map(|&p| transform_point(m, v3(p)))
            .collect();
        let triangles = author::polygons(geometry)
            .iter()
            .flat_map(|face| {
                face[1..]
                    .windows(2)
                    .map(|pair| [face[0], pair[0], pair[1]])
                    .collect::<Vec<_>>()
            })
            .collect();
        (positions, triangles)
    }

    fn bvh_of(geometry: &author::MeshGeometry, m: &M4) -> TriBvh {
        let (positions, triangles) = soup(geometry, m);
        TriBvh::build(&positions, &triangles)
    }

    fn cube_at(half: f32, centre: V3) -> TriBvh {
        bvh_of(&author::cube(half), &with_translation(&identity(), centre))
    }

    fn rotation_z(angle: f64, centre: V3) -> M4 {
        let (s, c) = angle.sin_cos();
        let mut m = identity();
        m[0][0] = c;
        m[0][1] = -s;
        m[1][0] = s;
        m[1][1] = c;
        with_translation(&m, centre)
    }

    /// The distance by the definition: zero when an edge of one passes through the other,
    /// else the least corner-triangle or edge-edge distance.
    fn reference_distance(a: [V3; 3], b: [V3; 3]) -> f64 {
        let pierces = |tri: [V3; 3], other: [V3; 3]| {
            (0..3).any(|i| {
                let (p, q) = (other[i], other[(i + 1) % 3]);
                ray_triangle(p, sub(q, p), tri).is_some_and(|(t, _, _)| t <= 1.0)
            })
        };
        if pierces(a, b) || pierces(b, a) {
            return 0.0;
        }
        let mut best = f64::INFINITY;
        for i in 0..3 {
            best = best.min(distance(a[i], closest_point_on_triangle(a[i], b)));
            best = best.min(distance(b[i], closest_point_on_triangle(b[i], a)));
            for j in 0..3 {
                let (p, q) = segment_segment_closest(a[i], a[(i + 1) % 3], b[j], b[(j + 1) % 3]);
                best = best.min(distance(p, q));
            }
        }
        best
    }

    fn distance_to_triangle(p: V3, tri: [V3; 3]) -> f64 {
        distance(p, closest_point_on_triangle(p, tri))
    }

    #[test]
    fn closest_point_on_triangle_covers_every_region() {
        let tri = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]];
        for (p, expected) in [
            ([0.5, 0.5, 3.0], [0.5, 0.5, 0.0]),
            ([-1.0, -1.0, 1.0], [0.0, 0.0, 0.0]),
            ([3.0, -1.0, 0.0], [2.0, 0.0, 0.0]),
            ([-1.0, 3.0, 0.0], [0.0, 2.0, 0.0]),
            ([1.0, -2.0, 0.5], [1.0, 0.0, 0.0]),
            ([-2.0, 1.0, 0.5], [0.0, 1.0, 0.0]),
            ([2.0, 2.0, 1.0], [1.0, 1.0, 0.0]),
        ] {
            assert!(
                distance(closest_point_on_triangle(p, tri), expected) < 1e-12,
                "{p:?}"
            );
        }
        // A triangle without area behaves as its longest edge.
        let flat = [[0.0; 3], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0]];
        assert!(
            distance(
                closest_point_on_triangle([2.0, 1.0, 0.0], flat),
                [2.0, 0.0, 0.0]
            ) < 1e-12
        );
        let dot_tri = [[1.0; 3]; 3];
        assert_eq!(
            closest_point_on_triangle([4.0, 1.0, 1.0], dot_tri),
            [1.0; 3]
        );
        assert_eq!(
            closest_point_on_segment([0.5, 1.0, 0.0], [0.0; 3], [1.0, 0.0, 0.0]),
            [0.5, 0.0, 0.0]
        );
    }

    #[test]
    fn segment_pairs() {
        let x = ([0.0; 3], [1.0, 0.0, 0.0]);
        for (p2, q2, expected) in [
            ([0.5, -1.0, 1.0], [0.5, 1.0, 1.0], 1.0),
            ([2.0, 0.0, 0.0], [3.0, 0.0, 0.0], 1.0),
            ([0.0, 2.0, 0.0], [1.0, 2.0, 0.0], 2.0),
            ([0.25, 0.0, 0.0], [0.75, 0.0, 0.0], 0.0),
            ([2.0, 1.0, 0.0], [2.0, 1.0, 0.0], 2.0f64.sqrt()),
            ([0.5, 1.0, -1.0], [0.5, -1.0, 1.0], 0.0),
        ] {
            let (a, b) = segment_segment_closest(x.0, x.1, p2, q2);
            assert!((distance(a, b) - expected).abs() < 1e-12, "{p2:?} {q2:?}");
            let (b2, a2) = segment_segment_closest(p2, q2, x.0, x.1);
            assert!((distance(a2, b2) - expected).abs() < 1e-12);
        }
        assert_eq!(
            segment_segment_closest([1.0; 3], [1.0; 3], [2.0; 3], [2.0; 3]),
            ([1.0; 3], [2.0; 3])
        );
    }

    #[test]
    fn triangle_distance_matches_its_definition_on_random_pairs() {
        let mut seed = 2024;
        let (mut meeting, mut apart) = (0, 0);
        for round in 0..3000 {
            let spread = [0.0, 0.5, 1.5][round % 3];
            let a = triangle(&mut seed, 1.5, [0.0; 3]);
            let b = triangle(&mut seed, 1.5, [spread, 0.0, 0.0]);
            let (d, pa, pb) = tri_tri_distance(a, b);
            let reference = reference_distance(a, b);
            assert!(
                (d - reference).abs() < 1e-9,
                "round {round}: {d} != {reference}"
            );
            assert!((distance(pa, pb) - d).abs() < 1e-9);
            // The witnesses lie on their triangles and neither has a closer point on the
            // other triangle, which makes the pair the closest one.
            assert!(distance_to_triangle(pa, a) < 1e-9 && distance_to_triangle(pb, b) < 1e-9);
            assert!(
                distance_to_triangle(pa, b) > d - 1e-9 && distance_to_triangle(pb, a) > d - 1e-9
            );
            let (flipped, _, _) = tri_tri_distance(b, a);
            assert!((flipped - d).abs() < 1e-9);
            if d == 0.0 {
                meeting += 1;
                assert!(tri_tri_crossing(a, b).is_some());
            } else {
                apart += 1;
                assert!(tri_tri_intersection(a, b).is_none());
                // No sampled pair of points is closer.
                for _ in 0..8 {
                    let weights = |s: &mut u64| {
                        let (u, v) = (next(s).abs(), next(s).abs());
                        if u + v > 1.0 {
                            (1.0 - u, 1.0 - v)
                        } else {
                            (u, v)
                        }
                    };
                    let on = |t: [V3; 3], (u, v): (f64, f64)| {
                        add(
                            t[0],
                            add(scale(sub(t[1], t[0]), u), scale(sub(t[2], t[0]), v)),
                        )
                    };
                    let (qa, qb) = (on(a, weights(&mut seed)), on(b, weights(&mut seed)));
                    assert!(distance(qa, qb) > d - 1e-9);
                }
            }
        }
        assert!(
            meeting > 200 && apart > 200,
            "{meeting} meeting, {apart} apart"
        );
    }

    #[test]
    fn closest_pair_matches_brute_force_on_random_soups() {
        let mut seed = 99;
        let (mut meeting, mut apart) = (0, 0);
        for round in 0..400 {
            let build = |seed: &mut u64, count: usize, offset: V3| {
                let tris: Vec<[V3; 3]> = (0..count).map(|_| triangle(seed, 0.4, offset)).collect();
                let positions: Vec<V3> = tris.iter().flatten().copied().collect();
                let indices: Vec<[u32; 3]> = (0..count as u32)
                    .map(|i| [3 * i, 3 * i + 1, 3 * i + 2])
                    .collect();
                (TriBvh::build(&positions, &indices), tris)
            };
            let gap = [0.0, 1.0, 2.5, 4.0][round % 4];
            let (count_a, count_b) = (3 + round % 37, 2 + (round * 7) % 41);
            let (a, tris_a) = build(&mut seed, count_a, [0.0; 3]);
            let (b, tris_b) = build(&mut seed, count_b, [gap, 0.3 * gap, 0.0]);
            assert_eq!((a.len(), b.len()), (count_a, count_b));
            let mut brute = f64::INFINITY;
            for ta in &tris_a {
                for tb in &tris_b {
                    brute = brute.min(tri_tri_distance(*ta, *tb).0);
                }
            }
            let hit = closest_pair(&a, &b).unwrap();
            assert!(
                (hit.distance - brute).abs() < 1e-9,
                "round {round}: {} != {brute}",
                hit.distance
            );
            assert!((distance(hit.point_a, hit.point_b) - hit.distance).abs() < 1e-9);
            let (ta, tb) = (tris_a[hit.tri_a as usize], tris_b[hit.tri_b as usize]);
            assert_eq!(a.triangle(hit.tri_a), Some(ta));
            assert!(distance_to_triangle(hit.point_a, ta) < 1e-9);
            assert!(distance_to_triangle(hit.point_b, tb) < 1e-9);
            assert!((tri_tri_distance(ta, tb).0 - hit.distance).abs() < 1e-12);
            let swapped = closest_pair(&b, &a).unwrap();
            assert!((swapped.distance - brute).abs() < 1e-9);

            let crossing: Vec<(u32, u32)> = (0..count_a as u32)
                .flat_map(|i| (0..count_b as u32).map(move |j| (i, j)))
                .filter(|&(i, j)| {
                    tri_tri_crossing(tris_a[i as usize], tris_b[j as usize]).is_some()
                })
                .collect();
            assert_eq!(intersecting_pairs(&a, &b, usize::MAX), crossing);
            assert_eq!(intersects(&a, &b), !crossing.is_empty());
            assert_eq!(intersection_segments(&a, &b).len(), crossing.len());
            if brute == 0.0 {
                meeting += 1
            } else {
                apart += 1
            }

            // Closest points and rays agree with a scan of every triangle.
            let p = point(&mut seed, 2.0, [0.0; 3]);
            let nearest = a.closest_point(p).unwrap();
            let scan = tris_a
                .iter()
                .map(|t| distance_to_triangle(p, *t))
                .fold(f64::INFINITY, f64::min);
            assert!((nearest.distance - scan).abs() < 1e-9);
            assert!((distance(p, nearest.point) - scan).abs() < 1e-9);
            let dir = normalize(point(&mut seed, 1.0, [0.0; 3]));
            let scan = tris_a
                .iter()
                .filter_map(|t| ray_triangle(p, dir, *t))
                .map(|(t, _, _)| t)
                .fold(f64::INFINITY, f64::min);
            match a.raycast(p, dir, f64::INFINITY) {
                Some(hit) => assert!((hit.t - scan).abs() < 1e-9),
                None => assert!(scan.is_infinite()),
            }
            let all = a.raycast_all(p, dir, f64::INFINITY);
            assert_eq!(
                all.len(),
                tris_a
                    .iter()
                    .filter(|t| ray_triangle(p, dir, **t).is_some())
                    .count()
            );
            assert!(all.windows(2).all(|pair| pair[0].t <= pair[1].t));
        }
        assert!(
            meeting > 50 && apart > 50,
            "{meeting} meeting, {apart} apart"
        );
    }

    #[test]
    fn cubes_at_a_gap() {
        let a = cube_at(1.0, [0.0; 3]);
        assert_eq!(a.len(), 12);
        assert_eq!(a.bounds(), Some(([-1.0; 3], [1.0; 3])));
        for gap in [0.125, 0.5, 1.0, 3.0, 64.0] {
            for axis in 0..3 {
                let mut centre = [0.0; 3];
                centre[axis] = 2.0 + gap;
                let b = cube_at(1.0, centre);
                let hit = closest_pair(&a, &b).unwrap();
                assert_eq!(hit.distance, gap, "axis {axis}");
                assert_eq!(hit.point_a[axis], 1.0);
                assert_eq!(hit.point_b[axis], 1.0 + gap);
                assert_eq!(distance(hit.point_a, hit.point_b), gap);
                assert!(!intersects(&a, &b));
            }
        }
        let hit = closest_pair(&a, &cube_at(1.0, [2.1, 0.0, 0.0])).unwrap();
        assert!((hit.distance - 0.1).abs() < 1e-12);
        // Diagonal neighbours are closest at their corners.
        let hit = closest_pair(&a, &cube_at(1.0, [3.0, 3.0, 3.0])).unwrap();
        assert!((hit.distance - 3.0f64.sqrt()).abs() < 1e-12);
        assert_eq!((hit.point_a, hit.point_b), ([1.0; 3], [2.0; 3]));
    }

    #[test]
    fn overlapping_touching_and_nested_cubes() {
        let a = cube_at(1.0, [0.0; 3]);
        let overlapping = cube_at(1.0, [1.5, 0.5, 0.25]);
        let hit = closest_pair(&a, &overlapping).unwrap();
        assert_eq!(hit.distance, 0.0);
        assert_eq!(hit.point_a, hit.point_b);
        assert!(a.closest_point(hit.point_a).unwrap().distance < 1e-12);
        assert!(overlapping.closest_point(hit.point_a).unwrap().distance < 1e-12);
        assert!(intersects(&a, &overlapping));

        // Face to face: the surfaces meet but do not cross.
        let touching = cube_at(1.0, [2.0, 0.0, 0.0]);
        assert!(closest_pair(&a, &touching).unwrap().distance < 1e-12);
        assert!(!intersects(&a, &touching));
        assert!(intersection_segments(&a, &touching).is_empty());
        let resting = cube_at(0.5, [0.25, 0.25, 1.5]);
        assert!(closest_pair(&a, &resting).unwrap().distance < 1e-12);
        assert!(!intersects(&a, &resting));

        let inner = cube_at(0.5, [0.25, 0.0, 0.0]);
        let hit = closest_pair(&a, &inner).unwrap();
        assert_eq!(hit.distance, 0.25);
        assert_eq!((hit.point_a[0], hit.point_b[0]), (1.0, 0.75));
        assert!(!intersects(&a, &inner));
        let (corners, _) = soup(
            &author::cube(0.5),
            &with_translation(&identity(), [0.25, 0.0, 0.0]),
        );
        assert!(corners.iter().all(|&p| a.contains(p)));
        let (corners, _) = soup(&author::cube(1.0), &identity());
        assert!(corners.iter().all(|&p| !inner.contains(p)));
    }

    #[test]
    fn rotated_cubes() {
        let a = cube_at(1.0, [0.0; 3]);
        let quarter = std::f64::consts::FRAC_PI_4;
        // An edge of the turned cube faces the other's side.
        let b = bvh_of(&author::cube(1.0), &rotation_z(quarter, [4.0, 0.0, 0.0]));
        let hit = closest_pair(&a, &b).unwrap();
        assert!(
            (hit.distance - (3.0 - 2.0f64.sqrt())).abs() < 1e-12,
            "{}",
            hit.distance
        );
        assert!(
            (hit.point_a[0] - 1.0).abs() < 1e-12
                && (hit.point_b[0] - (4.0 - 2.0f64.sqrt())).abs() < 1e-12
        );
        // Both turned: edge against edge along the diagonal.
        let c = bvh_of(&author::cube(1.0), &rotation_z(quarter, [0.0; 3]));
        let hit = closest_pair(&c, &b).unwrap();
        assert!((hit.distance - (4.0 - 2.0 * 2.0f64.sqrt())).abs() < 1e-12);
        let near = bvh_of(&author::cube(1.0), &rotation_z(quarter, [2.2, 0.0, 0.0]));
        assert_eq!(closest_pair(&a, &near).unwrap().distance, 0.0);
        assert!(intersects(&a, &near));
        for angle in [0.1, 0.7, 1.3, 2.9] {
            let turned = bvh_of(&author::cube(1.0), &rotation_z(angle, [0.0, 5.0, 0.0]));
            let reach = (angle.sin().abs() + angle.cos().abs()) * 1.0;
            let hit = closest_pair(&a, &turned).unwrap();
            assert!(
                (hit.distance - (4.0 - reach)).abs() < 1e-12,
                "angle {angle}: {}",
                hit.distance
            );
        }
    }

    #[test]
    fn spheres_within_the_tessellation_bound() {
        let (segments, rings) = (32u32, 16u32);
        let sphere = author::uv_sphere(1.0, segments, rings);
        let facet = 0.5
            * (std::f64::consts::PI / f64::from(rings))
                .hypot(std::f64::consts::TAU / f64::from(segments));
        let sag = 1.0 - facet.cos();
        let a = bvh_of(&sphere, &identity());
        assert_eq!(
            a.len(),
            (segments * 2 + segments * (rings - 2) * 2) as usize
        );
        for centre in [
            [3.0, 0.0, 0.0],
            [0.0, 0.0, 2.5],
            [1.7, -2.1, 0.9],
            [-2.0, 2.0, -2.0],
            [0.4, 0.3, 2.2],
        ] {
            let b = bvh_of(&sphere, &with_translation(&identity(), centre));
            let gap = length(centre) - 2.0;
            let hit = closest_pair(&a, &b).unwrap();
            assert!(
                hit.distance > gap - 1e-6 && hit.distance < gap + 2.0 * sag + 1e-6,
                "{centre:?}: {}",
                hit.distance
            );
            assert!(!intersects(&a, &b));
        }
        let overlapping = bvh_of(&sphere, &with_translation(&identity(), [1.2, 0.5, 0.1]));
        assert_eq!(closest_pair(&a, &overlapping).unwrap().distance, 0.0);
        let segments = intersection_segments(&a, &overlapping);
        // The spheres meet in a circle of radius sqrt(1 - (d / 2)^2).
        let half = 0.5 * length([1.2, 0.5, 0.1]);
        let circle = std::f64::consts::TAU * (1.0 - half * half).sqrt();
        let traced: f64 = segments.iter().map(|[p, q]| distance(*p, *q)).sum();
        assert!(
            traced > 0.97 * circle && traced < circle,
            "{traced} of {circle}"
        );

        let mut seed = 5;
        for _ in 0..400 {
            let p = point(&mut seed, 1.3, [0.0; 3]);
            let r = length(p);
            if r < 1.0 - sag - 1e-6 {
                assert!(a.contains(p), "{p:?}");
            } else if r > 1.0 + 1e-6 {
                assert!(!a.contains(p), "{p:?}");
            }
            let nearest = a.closest_point(p).unwrap().distance;
            assert!(
                nearest > (r - 1.0).abs() - sag - 1e-6 && nearest < (r - 1.0).abs() + sag + 1e-6
            );
        }
        // Rays through the poles and the seam pass corners and edges shared by many faces.
        for p in [
            [0.0; 3],
            [0.0, 0.0, 0.5],
            [0.5, 0.0, 0.0],
            [0.0, 0.0, -0.99],
        ] {
            assert!(a.contains(p), "{p:?}");
        }
        for p in [
            [0.0, 0.0, 1.01],
            [1.01, 0.0, 0.0],
            [0.0, 0.0, -3.0],
            [0.9, 0.9, 0.0],
        ] {
            assert!(!a.contains(p), "{p:?}");
        }
    }

    #[test]
    fn rays_against_a_cube() {
        let cube = cube_at(1.0, [0.0; 3]);
        let x = [1.0, 0.0, 0.0];
        let outside = cube.raycast([-5.0, 0.2, 0.3], x, f64::INFINITY).unwrap();
        assert_eq!(outside.t, 4.0);
        assert_eq!(outside.point, [-1.0, 0.2, 0.3]);
        assert_eq!(outside.normal, [-1.0, 0.0, 0.0]);
        assert_eq!(
            cube.triangle(outside.triangle).unwrap().map(|p| p[0]),
            [-1.0; 3]
        );
        let inside = cube.raycast([0.0, 0.2, 0.3], x, f64::INFINITY).unwrap();
        assert_eq!((inside.t, inside.normal), (1.0, [1.0, 0.0, 0.0]));
        assert_eq!(cube.raycast([-5.0, 0.2, 0.3], x, 3.0), None);
        assert_eq!(
            cube.raycast([-5.0, 0.2, 0.3], x, 4.0).map(|hit| hit.t),
            Some(4.0)
        );
        assert_eq!(
            cube.raycast([-5.0, 0.2, 0.3], [0.0, 1.0, 0.0], f64::INFINITY),
            None
        );
        assert_eq!(
            cube.raycast([-5.0, 0.2, 0.3], [-1.0, 0.0, 0.0], f64::INFINITY),
            None
        );
        // The parameter is in units of the direction's length.
        assert_eq!(
            cube.raycast([-5.0, 0.2, 0.3], [2.0, 0.0, 0.0], f64::INFINITY)
                .unwrap()
                .t,
            2.0
        );
        let through: Vec<f64> = cube
            .raycast_all([-5.0, 0.2, 0.3], x, f64::INFINITY)
            .iter()
            .map(|h| h.t)
            .collect();
        assert_eq!(through, [4.0, 6.0]);
        assert_eq!(cube.raycast_all([-5.0, 0.2, 0.3], x, 5.0).len(), 1);
        // Along a face diagonal both triangles of the face are met; one hit is reported.
        let diagonal = cube.raycast([-5.0, 0.0, 0.0], x, f64::INFINITY).unwrap();
        assert_eq!(diagonal.t, 4.0);
        let slanted = normalize([1.0, 0.5, 0.25]);
        let hit = cube
            .raycast([-3.0, -1.0, -0.5], slanted, f64::INFINITY)
            .unwrap();
        assert!((hit.point[0] + 1.0).abs() < 1e-12 && (hit.t - 2.0 / slanted[0]).abs() < 1e-12);

        assert!(cube.contains([0.0; 3]) && cube.contains([0.9, -0.9, 0.9]));
        assert!(!cube.contains([1.1, 0.0, 0.0]) && !cube.contains([0.0, 0.0, -7.0]));
    }

    #[test]
    fn half_offset_cubes_cross_along_three_units() {
        let a = cube_at(0.5, [0.5; 3]);
        let b = cube_at(0.5, [1.0; 3]);
        let segments = intersection_segments(&a, &b);
        let total: f64 = segments.iter().map(|[p, q]| distance(*p, *q)).sum();
        assert!((total - 3.0).abs() < 1e-12, "{total}");
        for [p, q] in &segments {
            for end in [p, q] {
                assert!(a.closest_point(*end).unwrap().distance < 1e-12);
                assert!(b.closest_point(*end).unwrap().distance < 1e-12);
            }
        }
        let pairs = intersecting_pairs(&a, &b, usize::MAX);
        assert_eq!(pairs.len(), segments.len());
        assert!(pairs.windows(2).all(|pair| pair[0] < pair[1]));
        assert_eq!(intersecting_pairs(&a, &b, 2).len(), 2);
        assert!(intersecting_pairs(&a, &b, 0).is_empty());
        assert!(intersects(&a, &b) && intersects(&b, &a));
        assert_eq!(closest_pair(&a, &b).unwrap().distance, 0.0);
        assert!(a.contains([0.75; 3]) && b.contains([0.75; 3]) && !a.contains([1.25; 3]));
    }

    #[test]
    fn triangle_contacts() {
        let floor = [[-2.0, -2.0, 0.0], [2.0, -2.0, 0.0], [0.0, 2.0, 0.0]];
        let through = [[0.0, 0.0, -1.0], [0.0, 0.0, 1.0], [1.0, 0.0, 1.0]];
        let [p, q] = tri_tri_crossing(floor, through).unwrap();
        assert!((distance(p, q) - 0.5).abs() < 1e-12 && p[2].abs() < 1e-12 && q[2].abs() < 1e-12);
        assert_eq!(tri_tri_distance(floor, through).0, 0.0);
        // Standing on the plane with an edge, or with a corner: a meeting, not a crossing.
        let standing = [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, 1.0]];
        assert_eq!(
            tri_tri_intersection(floor, standing),
            Some([[0.0; 3], [0.5, 0.0, 0.0]])
        );
        assert_eq!(tri_tri_crossing(floor, standing), None);
        let tip = [[0.0, 0.0, 0.0], [0.5, 0.0, 1.0], [0.0, 0.5, 1.0]];
        assert_eq!(tri_tri_intersection(floor, tip), Some([[0.0; 3], [0.0; 3]]));
        assert_eq!(tri_tri_crossing(floor, tip), None);
        assert_eq!(tri_tri_distance(floor, tip), (0.0, [0.0; 3], [0.0; 3]));
        // Coplanar triangles share no segment, yet are at distance zero when they overlap.
        let coplanar = [[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 5.0, 0.0]];
        assert_eq!(tri_tri_intersection(floor, coplanar), None);
        assert_eq!(tri_tri_distance(floor, coplanar).0, 0.0);
        assert_eq!(tri_tri_intersection(floor, floor), None);
        assert_eq!(tri_tri_distance(floor, floor).0, 0.0);
        let lifted = coplanar.map(|p| add(p, [0.0, 0.0, 0.75]));
        assert_eq!(tri_tri_intersection(floor, lifted), None);
        assert_eq!(tri_tri_distance(floor, lifted).0, 0.75);
        // The planes cross but the triangles are apart along the shared line.
        let aside = through.map(|p| add(p, [5.0, 0.0, 0.0]));
        assert_eq!(tri_tri_intersection(floor, aside), None);
        assert!((tri_tri_distance(floor, aside).0 - 16.0 / 20.0f64.sqrt()).abs() < 1e-12);
        assert_eq!(
            ray_triangle([0.2, 0.2, 1.0], [0.0, 0.0, -1.0], floor).map(|hit| hit.0),
            Some(1.0)
        );
        assert_eq!(ray_triangle([0.2, 0.2, 1.0], [0.0, 0.0, 1.0], floor), None);
        assert_eq!(ray_triangle([0.2, 0.2, 1.0], [1.0, 0.0, 0.0], floor), None);
    }

    #[test]
    fn a_surface_does_not_cross_itself_along_shared_edges() {
        for geometry in [author::cube(1.0), author::uv_sphere(1.0, 24, 12)] {
            let m = rotation_z(0.37, [0.3, -1.1, 0.7]);
            let (a, b) = (bvh_of(&geometry, &m), bvh_of(&geometry, &m));
            assert!(!intersects(&a, &b));
            assert!(intersecting_pairs(&a, &a, usize::MAX).is_empty());
            assert_eq!(closest_pair(&a, &b).unwrap().distance, 0.0);
        }
        // Two fins through each other do cross, and each pair is reported both ways round.
        let positions = [
            [-1.0, 0.0, -1.0],
            [1.0, 0.0, -1.0],
            [0.0, 0.0, 1.0],
            [0.0, -1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 3.0],
            [1.0, -1.0, 4.0],
            [1.0, 1.0, 4.0],
        ];
        let fins = TriBvh::build(&positions, &[[0, 1, 2], [3, 4, 5], [5, 6, 7]]);
        assert_eq!(
            intersecting_pairs(&fins, &fins, usize::MAX),
            [(0, 1), (1, 0)]
        );
        let neighbours = (fins.triangle(1).unwrap(), fins.triangle(2).unwrap());
        assert_eq!(
            tri_tri_distance(neighbours.0, neighbours.1),
            (0.0, positions[5], positions[5])
        );
        assert_eq!(tri_tri_crossing(neighbours.0, neighbours.1), None);
    }

    #[test]
    fn unusable_triangles_are_left_out() {
        let positions = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [2.0, 0.0, 0.0],
            [f64::NAN, 0.0, 0.0],
            [0.0, 0.0, 5.0],
        ];
        let triangles = [
            [0, 1, 3],
            [0, 1, 99],
            [0, 1, 4],
            [1, 1, 2],
            [0, 1, 2],
            [0, 2, 5],
        ];
        let bvh = TriBvh::build(&positions, &triangles);
        assert_eq!(bvh.len(), 2);
        assert!(!bvh.is_empty());
        for skipped in [0, 1, 2, 3, 6, 77] {
            assert_eq!(bvh.triangle(skipped), None);
        }
        assert_eq!(
            bvh.triangle(4),
            Some([positions[0], positions[1], positions[2]])
        );
        assert_eq!(bvh.closest_point([0.2, 0.2, -3.0]).unwrap().triangle, 4);
        assert_eq!(
            bvh.raycast([-1.0, 0.5, 2.0], [1.0, 0.0, 0.0], 10.0)
                .unwrap()
                .triangle,
            5
        );

        let empty = TriBvh::build(&positions, &[[0, 1, 3]]);
        assert!(empty.is_empty() && empty.bounds().is_none());
        assert_eq!(empty.closest_point([0.0; 3]), None);
        assert_eq!(empty.raycast([0.0; 3], [1.0, 0.0, 0.0], 1.0), None);
        assert!(empty.raycast_all([0.0; 3], [1.0, 0.0, 0.0], 1.0).is_empty());
        assert!(!empty.contains([0.0; 3]));
        assert_eq!(closest_pair(&empty, &bvh), None);
        assert_eq!(closest_pair(&bvh, &empty), None);
        assert!(!intersects(&bvh, &empty) && intersection_segments(&empty, &bvh).is_empty());
    }

    #[test]
    fn large_surfaces_stay_exact() {
        let sphere = author::uv_sphere(1.0, 96, 48);
        let a = bvh_of(&sphere, &identity());
        let b = bvh_of(&sphere, &with_translation(&identity(), [2.5, 0.4, -0.3]));
        assert_eq!(a.len(), 96 * 2 + 96 * 46 * 2);
        let hit = closest_pair(&a, &b).unwrap();
        let (mut scan, mut slots) = (f64::INFINITY, (0, 0));
        // The closest pair lies between the facing caps; scan those.
        let facing = |bvh: &TriBvh, towards: V3| -> Vec<(u32, [V3; 3])> {
            (0..bvh.len() as u32)
                .filter_map(|i| Some((i, bvh.triangle(i)?)))
                .filter(|(_, t)| dot(sub(t[0], towards), sub(t[0], towards)) < 1.0)
                .collect()
        };
        let direction = normalize([2.5, 0.4, -0.3]);
        for (i, ta) in facing(&a, direction) {
            for (j, tb) in facing(&b, sub([2.5, 0.4, -0.3], direction)) {
                let d = tri_tri_distance(ta, tb).0;
                if d < scan {
                    (scan, slots) = (d, (i, j));
                }
            }
        }
        assert!(
            (hit.distance - scan).abs() < 1e-12,
            "{} != {scan} at {slots:?}",
            hit.distance
        );
        assert!(hit.distance > length([2.5, 0.4, -0.3]) - 2.0);
    }

    /// The closest point of a triangle's three edges, which is all of a triangle without
    /// width.
    fn closest_on_edges(p: V3, tri: [V3; 3]) -> V3 {
        let mut best = (f64::INFINITY, tri[0]);
        for i in 0..3 {
            let q = closest_point_on_segment(p, tri[i], tri[(i + 1) % 3]);
            if distance(p, q) < best.0 {
                best = (distance(p, q), q);
            }
        }
        best.1
    }

    #[test]
    fn a_sliver_is_measured_as_its_edges() {
        // Corners within rounding of one line, yet with an area above zero.
        let tri = [
            [0.1, 0.9, 0.1],
            [0.2, 0.20000000000000007, 1.2000000000000002],
            [0.4, -1.1999999999999997, 3.4000000000000004],
        ];
        let p = [1.0, 1.0, 1.0];
        let q = closest_point_on_triangle(p, tri);
        assert!(distance(q, closest_on_edges(p, tri)) < 1e-12, "{q:?}");
        assert!(distance(q, [0.1591, 0.4865, 0.7497]) < 1e-4, "{q:?}");
        assert!((distance(p, q) - 1.0166).abs() < 1e-4, "{q:?}");

        let bvh = TriBvh::build(&tri, &[[0, 1, 2]]);
        assert_eq!(bvh.len(), 1);
        let hit = bvh.closest_point(p).unwrap();
        assert!((hit.distance - distance(p, q)).abs() < 1e-12);
        let (d, on_sliver, _) = tri_tri_distance(tri, [p, [1.0, 2.0, 1.0], [1.0, 1.0, 2.0]]);
        assert!((d - distance(p, q)).abs() < 1e-9 && distance(on_sliver, q) < 1e-9);
    }

    #[test]
    fn near_collinear_triangles_match_their_edges() {
        let mut seed = 77;
        let widths = [0.0, 1e-16, 1e-14, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4];
        let mut rounds = 0;
        for round in 0..4000 {
            let width = widths[round % widths.len()];
            let a = point(&mut seed, 1.0, [0.0; 3]);
            let along = normalize(point(&mut seed, 1.0, [0.0; 3]));
            let across = normalize(cross(along, point(&mut seed, 1.0, [0.0; 3])));
            if (length(along) - 1.0).abs() > 1e-9 || (length(across) - 1.0).abs() > 1e-9 {
                continue;
            }
            // Either sign: `a` is an end of the sliver or lies between the other corners.
            let reach = |s: &mut u64| {
                let x = next(s);
                x.signum() * (0.2 + x.abs())
            };
            let b = add(a, scale(along, reach(&mut seed)));
            let c = add(add(a, scale(along, reach(&mut seed))), scale(across, width));
            let p = point(&mut seed, 2.0, a);
            for tri in [[a, b, c], [b, c, a], [c, a, b], [a, c, b]] {
                let q = closest_point_on_triangle(p, tri);
                let on_edges = closest_on_edges(p, tri);
                let what = format!("round {round}, width {width}: {p:?} {tri:?} gave {q:?}");
                // On the triangle, never farther than its edges and closer by no more than
                // the sliver is wide.
                assert!(
                    distance(q, closest_on_edges(q, tri)) <= width + 1e-12,
                    "{what}"
                );
                let (d, edge) = (distance(p, q), distance(p, on_edges));
                assert!(d <= edge + 1e-12 && d >= edge - width - 1e-12, "{what}");
                // No corner is on the far side of the closest point.
                for corner in tri {
                    assert!(dot(sub(p, q), sub(corner, q)) <= 1e-7, "{what}");
                }
            }
            rounds += 1;
        }
        assert!(rounds > 3900, "{rounds}");
    }

    #[test]
    fn distances_survive_squares_that_leave_the_range() {
        // A point farther than a square can hold.
        let cube = cube_at(1.0, [0.0; 3]);
        let hit = cube.closest_point([1e155, 0.0, 0.0]).expect("a far point");
        assert!((hit.distance / 1e155 - 1.0).abs() < 1e-12, "{hit:?}");
        assert!(hit.point.iter().all(|x| x.abs() <= 1.0 + 1e-9), "{hit:?}");
        let hit = cube
            .closest_point([-3e200, 4e200, 0.0])
            .expect("a far point");
        assert!((hit.distance / 5e200 - 1.0).abs() < 1e-12, "{hit:?}");

        // Two surfaces that far apart.
        let far = bvh_of(
            &author::cube(1.0),
            &with_translation(&identity(), [1e160, 0.0, 0.0]),
        );
        let pair = closest_pair(&cube, &far).expect("far surfaces");
        assert!((pair.distance / 1e160 - 1.0).abs() < 1e-12, "{pair:?}");
        assert!((closest_pair(&far, &cube).unwrap().distance / 1e160 - 1.0).abs() < 1e-12);

        // Whole scenes at a magnitude whose squares overflow or underflow: a unit cube and
        // one three units beside it, scaled.
        for size in [1e160, 1e80, 1.0, 1e-80, 1e-170, 1e-300] {
            let scaled = |centre: V3| {
                let mut m = with_translation(&identity(), scale(centre, size));
                for (i, row) in m.iter_mut().enumerate().take(3) {
                    row[i] = size;
                }
                bvh_of(&author::cube(1.0), &m)
            };
            let (a, b) = (scaled([0.0; 3]), scaled([5.0, 0.5, 0.0]));
            assert_eq!((a.len(), b.len()), (12, 12), "size {size}");
            let pair = closest_pair(&a, &b).expect("surfaces");
            assert!(
                (pair.distance / size - 3.0).abs() < 1e-9,
                "size {size}: {pair:?}"
            );
            assert!((distance(pair.point_a, pair.point_b) / size - 3.0).abs() < 1e-9);
            // Over a face, over an edge and beyond a corner.
            for (p, expected) in [
                ([0.25, -0.5, 4.0], 3.0),
                ([3.0, 3.0, 0.5], 8.0f64.sqrt()),
                ([2.0, 3.0, -3.0], 3.0),
            ] {
                let hit = a.closest_point(scale(p, size)).expect("a point");
                assert!(
                    (hit.distance / size - expected).abs() < 1e-9,
                    "size {size}, {p:?}: {hit:?}"
                );
                assert!((distance(hit.point, scale(p, size)) / size - expected).abs() < 1e-9);
            }
        }
    }

    /// Folds the bits of `values` into `digest` (FNV-1a).
    fn fold(digest: &mut u64, values: &[f64]) {
        for value in values {
            for byte in value.to_bits().to_le_bytes() {
                *digest = (*digest ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
    }

    fn flag(value: bool) -> f64 {
        f64::from(u8::from(value))
    }

    /// A random soup of `count` triangles around `centre`.
    fn random_soup(seed: &mut u64, count: u32, centre: V3) -> TriBvh {
        let positions: Vec<V3> = (0..count)
            .flat_map(|_| triangle(seed, 0.6, centre))
            .collect();
        let triangles: Vec<[u32; 3]> = (0..count).map(|i| [3 * i, 3 * i + 1, 3 * i + 2]).collect();
        TriBvh::build(&positions, &triangles)
    }

    /// The bits of everything a fixed battery of queries returns at ordinary scale, folded
    /// by family: distances, contacts, rays and the queries of a hierarchy. The geometry is
    /// made with exact arithmetic only, so the digests are the same on every machine.
    fn ordinary_digests() -> [u64; 4] {
        let mut out = [0xcbf2_9ce4_8422_2325u64; 4];
        let mut seed = 4242;
        for round in 0..2000 {
            let spread = [0.0, 0.5, 1.5][round % 3];
            let a = triangle(&mut seed, 1.5, [0.0; 3]);
            let b = triangle(&mut seed, 1.5, [spread, 0.0, 0.0]);
            let p = point(&mut seed, 3.0, [0.0; 3]);
            let dir = point(&mut seed, 1.0, [0.0; 3]);

            fold(&mut out[0], &closest_point_on_segment(p, a[0], a[1]));
            fold(&mut out[0], &closest_point_on_triangle(p, a));
            let (on_a, on_b) = segment_segment_closest(a[0], a[1], b[0], b[1]);
            fold(&mut out[0], &on_a);
            fold(&mut out[0], &on_b);
            let (d, on_a, on_b) = tri_tri_distance(a, b);
            fold(&mut out[0], &[d]);
            fold(&mut out[0], &on_a);
            fold(&mut out[0], &on_b);

            for found in [tri_tri_intersection(a, b), tri_tri_crossing(a, b)] {
                match found {
                    Some([lo, hi]) => {
                        fold(&mut out[1], &lo);
                        fold(&mut out[1], &hi);
                    }
                    None => fold(&mut out[1], &[-1.0]),
                }
            }

            match ray_triangle(p, dir, a) {
                Some((t, u, v)) => fold(&mut out[2], &[t, u, v]),
                None => fold(&mut out[2], &[-1.0]),
            }
        }

        let soup = random_soup(&mut seed, 400, [0.2, -0.1, 0.4]);
        let cube = cube_at(0.75, [0.5, 0.25, 0.125]);
        let digest = &mut out[3];
        for _ in 0..300 {
            let p = point(&mut seed, 2.0, [0.0; 3]);
            let dir = normalize(point(&mut seed, 1.0, [0.0; 3]));
            for surface in [&soup, &cube] {
                let hit = surface.closest_point(p).unwrap();
                fold(digest, &hit.point);
                fold(digest, &[hit.distance, f64::from(hit.triangle)]);
                fold(digest, &[flag(surface.contains(p))]);
                match surface.raycast(p, dir, 10.0) {
                    Some(hit) => {
                        fold(digest, &[hit.t, f64::from(hit.triangle)]);
                        fold(digest, &hit.point);
                        fold(digest, &hit.normal);
                    }
                    None => fold(digest, &[-1.0]),
                }
                for hit in surface.raycast_all(p, dir, 10.0) {
                    fold(digest, &[hit.t, f64::from(hit.triangle)]);
                    fold(digest, &hit.normal);
                }
            }
        }
        for offset in [
            [0.5, 0.25, 0.125],
            [3.0, 0.0, 0.0],
            [1.5, 1.5, 1.5],
            [0.0, 0.0, 0.25],
        ] {
            let other = cube_at(0.75, offset);
            for surface in [&soup, &cube] {
                let pair = closest_pair(surface, &other).unwrap();
                fold(digest, &[pair.distance]);
                fold(digest, &[f64::from(pair.tri_a), f64::from(pair.tri_b)]);
                fold(digest, &pair.point_a);
                fold(digest, &pair.point_b);
                fold(digest, &[flag(intersects(surface, &other))]);
                for (i, j) in intersecting_pairs(surface, &other, 10_000) {
                    fold(digest, &[f64::from(i), f64::from(j)]);
                }
                for [lo, hi] in intersection_segments(surface, &other) {
                    fold(digest, &lo);
                    fold(digest, &hi);
                }
            }
        }
        out
    }

    #[test]
    fn ordinary_coordinates_are_measured_bit_for_bit_as_before() {
        // What the battery returned when no entry point scaled anything.
        assert_eq!(
            ordinary_digests(),
            [
                0x4683_7b07_4145_eb10,
                0xace2_3c30_46bb_75c9,
                0x32d7_d0d2_8602_8c1a,
                0xb797_bd7b_405d_4735,
            ]
        );
    }

    /// Sizes whose products leave the range of a float, and one that needs no care: about
    /// 1e60, 1e100 and 1e200 and their inverses, as powers of two, which scale the corners
    /// without rounding them.
    fn sizes() -> [f64; 7] {
        [0, 200, 332, 664, -200, -332, -664].map(|exponent| 2f64.powi(exponent))
    }

    fn sized(tri: [V3; 3], size: f64) -> [V3; 3] {
        tri.map(|p| scale(p, size))
    }

    /// `geometry` at `size` times its size, moved by `centre` times `size`.
    fn sized_bvh(geometry: &author::MeshGeometry, centre: V3, size: f64) -> TriBvh {
        let mut m = with_translation(&identity(), scale(centre, size));
        for (i, row) in m.iter_mut().enumerate().take(3) {
            row[i] = size;
        }
        bvh_of(geometry, &m)
    }

    /// Whether `found` is `expected` times `size`, to nine digits of the size.
    fn near(found: V3, expected: V3, size: f64) -> bool {
        distance(scale(found, 1.0 / size), expected) < 1e-9
    }

    const FLOOR: [V3; 3] = [[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]];
    const BLADE: [V3; 3] = [[0.0, -0.5, -1.0], [0.0, 0.5, -1.0], [0.0, 0.0, 1.0]];

    #[test]
    fn crossings_are_found_at_any_size() {
        for size in sizes() {
            let (floor, blade) = (sized(FLOOR, size), sized(BLADE, size));
            for found in [
                tri_tri_crossing(floor, blade),
                tri_tri_intersection(blade, floor),
            ] {
                let [lo, hi] = found.unwrap_or_else(|| panic!("size {size}: no crossing"));
                let (lo, hi) = if lo[1] <= hi[1] { (lo, hi) } else { (hi, lo) };
                assert!(
                    near(lo, [0.0, -0.25, 0.0], size) && near(hi, [0.0, 0.25, 0.0], size),
                    "size {size}: {lo:?} {hi:?}"
                );
            }
            // Beside the floor, in a plane that is not parallel to it.
            let beside = sized(BLADE.map(|p| add(p, [0.0, 5.0, 0.0])), size);
            assert_eq!(tri_tri_intersection(floor, beside), None, "size {size}");
            assert_eq!(tri_tri_crossing(beside, floor), None, "size {size}");
            // Touching in one corner is a meeting, not a crossing.
            let touching = sized(BLADE.map(|p| add(p, [0.0, 0.0, 1.0])), size);
            assert!(
                tri_tri_intersection(floor, touching).is_some(),
                "size {size}"
            );
            assert_eq!(tri_tri_crossing(floor, touching), None, "size {size}");

            let cube = author::cube(1.0);
            let unit = (
                sized_bvh(&cube, [0.0; 3], 1.0),
                sized_bvh(&cube, [1.25, 0.75, 0.5], 1.0),
            );
            let (a, b) = (
                sized_bvh(&cube, [0.0; 3], size),
                sized_bvh(&cube, [1.25, 0.75, 0.5], size),
            );
            assert!(intersects(&a, &b) && intersects(&b, &a), "size {size}");
            let pairs = intersecting_pairs(&a, &b, usize::MAX);
            assert!(!pairs.is_empty(), "size {size}");
            assert_eq!(pairs, intersecting_pairs(&unit.0, &unit.1, usize::MAX));
            let segments = intersection_segments(&a, &b);
            let expected = intersection_segments(&unit.0, &unit.1);
            assert_eq!(segments.len(), expected.len(), "size {size}");
            for (found, expected) in segments.iter().zip(&expected) {
                assert!(
                    near(found[0], expected[0], size) && near(found[1], expected[1], size),
                    "size {size}: {found:?} is not {expected:?}"
                );
            }
            let apart = sized_bvh(&cube, [5.0, 0.0, 0.0], size);
            assert!(!intersects(&a, &apart), "size {size}");
            assert!(intersection_segments(&a, &apart).is_empty());
        }
    }

    #[test]
    fn rays_and_containment_hold_at_any_size() {
        let ball = author::uv_sphere(1.0, 16, 8);
        for size in sizes() {
            // Through the floor from above; the weights do not depend on the size.
            let origin = scale([0.25, -0.5, 5.0], size);
            let (t, u, v) = ray_triangle(origin, [0.0, 0.0, -1.0], sized(FLOOR, size))
                .unwrap_or_else(|| panic!("size {size}: the ray misses"));
            assert!((t / size - 5.0).abs() < 1e-9, "size {size}: {t}");
            assert!((u - 0.5).abs() < 1e-9 && (v - 0.25).abs() < 1e-9, "{u} {v}");
            // A direction of that length reaches it at a parameter of five.
            let (t, _, _) = ray_triangle(origin, [0.0, 0.0, -size], sized(FLOOR, size))
                .unwrap_or_else(|| panic!("size {size}: the long ray misses"));
            assert!((t - 5.0).abs() < 1e-9, "size {size}: {t}");
            assert_eq!(
                ray_triangle(origin, [0.0, 0.0, 1.0], sized(FLOOR, size)),
                None
            );
            let beside = scale([3.0, 3.0, 5.0], size);
            assert_eq!(
                ray_triangle(beside, [0.0, 0.0, -1.0], sized(FLOOR, size)),
                None
            );

            let solid = sized_bvh(&ball, [2.0, 0.0, 0.0], size);
            assert_eq!(solid.len(), 16 * 2 + 16 * 6 * 2, "size {size}");
            let above = scale([2.0, 0.0, 5.0], size);
            let hit = solid
                .raycast(above, [0.0, 0.0, -1.0], f64::INFINITY)
                .unwrap_or_else(|| panic!("size {size}: the ray misses the ball"));
            assert!((hit.t / size - 4.0).abs() < 1e-6, "size {size}: {}", hit.t);
            assert!(near(hit.point, [2.0, 0.0, 1.0], size), "size {size}");
            assert!((length(hit.normal) - 1.0).abs() < 1e-12, "{:?}", hit.normal);
            assert!(hit.normal[2] > 0.9, "size {size}: {:?}", hit.normal);
            // The ray enters at the pole and leaves at the other, through every triangle
            // of both fans.
            let through = solid.raycast_all(above, [0.0, 0.0, -1.0], f64::INFINITY);
            assert_eq!(through.len(), 32, "size {size}");
            assert!((through[0].t / size - 4.0).abs() < 1e-6);
            assert!((through[31].t / size - 6.0).abs() < 1e-6);
            assert!(
                solid.raycast(above, [0.0, 0.0, -1.0], 3.0 * size).is_none(),
                "size {size}"
            );
            assert!(
                solid
                    .raycast(above, [0.0, 0.0, 1.0], f64::INFINITY)
                    .is_none()
            );

            for (p, inside) in [
                ([2.0, 0.0, 0.0], true),
                ([2.5, 0.25, -0.375], true),
                ([1.25, 0.125, 0.25], true),
                // Within the box of the ball, outside the ball.
                ([2.875, 0.875, 0.875], false),
                ([1.125, -0.875, 0.75], false),
                ([4.0, 0.0, 0.0], false),
            ] {
                assert_eq!(solid.contains(scale(p, size)), inside, "size {size}: {p:?}");
            }
        }
    }

    #[test]
    fn distances_hold_at_any_size() {
        for size in sizes() {
            let at = |p: V3| scale(p, size);
            assert!(
                near(
                    closest_point_on_segment(
                        at([0.5, 2.0, 0.0]),
                        at([0.0; 3]),
                        at([1.0, 0.0, 0.0])
                    ),
                    [0.5, 0.0, 0.0],
                    size
                ),
                "size {size}"
            );
            assert!(near(
                closest_point_on_segment(at([4.0, 2.0, 0.0]), at([0.0; 3]), at([1.0, 0.0, 0.0])),
                [1.0, 0.0, 0.0],
                size
            ));
            for (p, expected) in [
                ([0.25, -0.5, 3.0], [0.25, -0.5, 0.0]),
                ([0.0, -3.0, 1.0], [0.0, -1.0, 0.0]),
                ([-4.0, -4.0, 0.5], [-1.0, -1.0, 0.0]),
                ([2.0, 1.0, 0.0], [0.4, 0.2, 0.0]),
            ] {
                let q = closest_point_on_triangle(at(p), sized(FLOOR, size));
                assert!(near(q, expected, size), "size {size}, {p:?}: {q:?}");
            }
            let (on_x, on_y) = segment_segment_closest(
                at([0.0; 3]),
                at([1.0, 0.0, 0.0]),
                at([0.5, -1.0, 2.0]),
                at([0.5, 1.0, 2.0]),
            );
            assert!(
                near(on_x, [0.5, 0.0, 0.0], size) && near(on_y, [0.5, 0.0, 2.0], size),
                "size {size}: {on_x:?} {on_y:?}"
            );
            // Parallel triangles three apart, and crossing ones.
            let lifted = sized(FLOOR.map(|p| add(p, [0.25, 0.0, 3.0])), size);
            let (d, on_floor, on_lifted) = tri_tri_distance(sized(FLOOR, size), lifted);
            assert!((d / size - 3.0).abs() < 1e-9, "size {size}: {d}");
            assert!((distance(on_floor, on_lifted) / size - 3.0).abs() < 1e-9);
            let (d, shared, same) = tri_tri_distance(sized(FLOOR, size), sized(BLADE, size));
            assert_eq!(d, 0.0, "size {size}");
            assert!(
                shared == same && near(shared, [0.0; 3], size),
                "size {size}"
            );

            let cube = author::cube(1.0);
            let (a, b) = (
                sized_bvh(&cube, [0.0; 3], size),
                sized_bvh(&cube, [5.0, 0.5, 0.0], size),
            );
            let pair = closest_pair(&a, &b).expect("surfaces");
            assert!((pair.distance / size - 3.0).abs() < 1e-9, "size {size}");
            let hit = a.closest_point(at([3.0, 3.0, 0.5])).expect("a point");
            assert!(
                (hit.distance / size - 8.0f64.sqrt()).abs() < 1e-9,
                "size {size}"
            );
            assert!(near(hit.point, [1.0, 1.0, 0.5], size), "size {size}");
        }
    }
}
