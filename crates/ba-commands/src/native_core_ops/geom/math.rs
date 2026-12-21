//! Double-precision vectors and 4x4 matrices: `ba_core::dom::geom::math`, with its tests
//! against the transforms of authored objects.

pub use ba_core::dom::geom::math::*;

#[cfg(test)]
mod tests {
    use super::super::author;
    use super::*;
    use crate::native_core_ops::testkit::Harness;

    /// SplitMix64 as a uniform value in -1..1.
    fn next(state: &mut u64) -> f64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }

    fn euler_xyz(r: V3) -> M4 {
        let (sx, cx) = r[0].sin_cos();
        let (sy, cy) = r[1].sin_cos();
        let (sz, cz) = r[2].sin_cos();
        let rx = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, cx, -sx, 0.0],
            [0.0, sx, cx, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let ry = [
            [cy, 0.0, sy, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [-sy, 0.0, cy, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let rz = [
            [cz, -sz, 0.0, 0.0],
            [sz, cz, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        mat_mul(&rz, &mat_mul(&ry, &rx))
    }

    fn trs(location: V3, rotation: V3, size: V3) -> M4 {
        let mut s = identity();
        for i in 0..3 {
            s[i][i] = size[i];
        }
        with_translation(&mat_mul(&euler_xyz(rotation), &s), location)
    }

    #[test]
    fn inverse_times_matrix_is_identity() {
        let mut seed = 7;
        for _ in 0..500 {
            let location = [
                next(&mut seed) * 10.0,
                next(&mut seed) * 10.0,
                next(&mut seed),
            ];
            let rotation = [
                next(&mut seed) * 3.0,
                next(&mut seed) * 3.0,
                next(&mut seed) * 3.0,
            ];
            let size = [
                0.2 + next(&mut seed).abs() * 3.0,
                -(0.2 + next(&mut seed).abs() * 3.0),
                0.2 + next(&mut seed).abs() * 3.0,
            ];
            let m = trs(location, rotation, size);
            let inverse = invert(&m).expect("affine matrix inverts");
            for product in [mat_mul(&inverse, &m), mat_mul(&m, &inverse)] {
                for r in 0..4 {
                    for c in 0..4 {
                        let expected = if r == c { 1.0 } else { 0.0 };
                        assert!((product[r][c] - expected).abs() < 1e-11, "{product:?}");
                    }
                }
            }
            let p = [next(&mut seed), next(&mut seed), next(&mut seed)];
            let back = transform_point(&inverse, transform_point(&m, p));
            assert!(distance(p, back) < 1e-11);
        }
        assert!(invert(&[[0.0; 4]; 4]).is_none());
        let mut flat = identity();
        flat[2][2] = 0.0;
        assert!(invert(&flat).is_none());
    }

    #[test]
    fn vector_helpers() {
        let (x, y) = ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
        assert_eq!(cross(x, y), [0.0, 0.0, 1.0]);
        assert_eq!(dot(add(x, y), sub(x, y)), 0.0);
        assert_eq!(normalize([0.0, 3.0, 4.0]), [0.0, 0.6, 0.8]);
        assert_eq!(normalize([0.0; 3]), [0.0; 3]);
        assert_eq!(lerp(x, y, 0.25), [0.75, 0.25, 0.0]);
        assert_eq!(distance([1.0, 2.0, 3.0], [1.0, 5.0, 7.0]), 5.0);
        assert_eq!(aabb_of(&[]), None);
        assert_eq!(
            aabb_of(&[[1.0, -2.0, 0.0], [-1.0, 4.0, 0.5]]),
            Some(([-1.0, -2.0, 0.0], [1.0, 4.0, 0.5]))
        );
        let m = trs([1.0, 2.0, 3.0], [0.0; 3], [2.0, 2.0, 2.0]);
        assert_eq!(transform_point(&m, [1.0, 1.0, 1.0]), [3.0, 4.0, 5.0]);
        assert_eq!(transform_dir(&m, [1.0, 1.0, 1.0]), [2.0, 2.0, 2.0]);
        assert_eq!(translation(&m), [1.0, 2.0, 3.0]);
        assert_eq!(transpose(&transpose(&m)), m);
        assert_eq!(
            normalized_axes(&m),
            with_translation(&identity(), [1.0, 2.0, 3.0])
        );
        assert_eq!(box_corners([0.0; 3], [1.0; 3])[5], [1.0, 0.0, 1.0]);
    }

    #[test]
    fn affine_layout_matches_the_evaluated_object() {
        let mut h = Harness::empty();
        let name =
            author::create_mesh_object(&mut h.engine, "Probe", &author::cube(1.0), None).unwrap();
        let (location, rotation, size) = ([1.0, 2.0, 3.0], [0.3, -0.5, 1.1], [2.0, 0.5, 1.5]);
        author::set_transform(
            &mut h.engine,
            &name,
            Some(location),
            Some(rotation),
            Some(size),
        )
        .unwrap();
        let snapshot = h.engine.snapshot();
        let mesh = ba_core::dom::eval::evaluated_mesh_named(&snapshot, &name).unwrap();
        let world = from_affine(&mesh.transform);
        let expected = trs(location, rotation, size);
        for r in 0..4 {
            for c in 0..4 {
                assert!(
                    (world[r][c] - expected[r][c]).abs() < 1e-5,
                    "row {r} col {c}: {world:?} != {expected:?}"
                );
            }
        }
        // The engine reports the same matrix column by column.
        let object = author::object_handle(&h.engine, &name).unwrap();
        let flat = h.engine.get_json(object, "matrix_world").unwrap();
        for c in 0..4 {
            for r in 0..4 {
                let cell = flat[c * 4 + r].as_f64().unwrap();
                assert!((cell - world[r][c]).abs() < 1e-6, "column {c} row {r}");
            }
        }
        let corner = transform_point(&world, [1.0, 1.0, 1.0]);
        assert!(distance(corner, transform_point(&expected, [1.0, 1.0, 1.0])) < 1e-5);
    }

    #[test]
    fn lengths_survive_squares_that_leave_the_range() {
        for size in [1e200, 1e154, 1.0, 1e-162, 1e-200, 5e-324] {
            let a = [3.0 * size, -4.0 * size, 0.0];
            if size > 1e-300 {
                assert!(
                    (length(a) / size - 5.0).abs() < 1e-12,
                    "{size}: {}",
                    length(a)
                );
                assert!((distance(a, [0.0; 3]) / size - 5.0).abs() < 1e-12);
            }
            let unit = normalize(a);
            assert!((dot(unit, unit) - 1.0).abs() < 1e-12, "{size}: {unit:?}");
            assert!(unit[0] > 0.0 && unit[1] < 0.0 && unit[2] == 0.0, "{size}");
        }
        // Longer than a number can say, yet with a direction.
        let longest = normalize([f64::MAX, f64::MAX, f64::MAX]);
        assert!(
            (longest[0] - 1.0 / 3.0f64.sqrt()).abs() < 1e-12,
            "{longest:?}"
        );
        // Ordinary vectors are measured as before.
        assert_eq!(length([3.0, 4.0, 12.0]), 13.0);
        assert_eq!(normalize([0.0, 0.0, 2.0]), [0.0, 0.0, 1.0]);
        // Nothing to normalise.
        assert_eq!(normalize([0.0; 3]), [0.0; 3]);
        assert_eq!(length([0.0; 3]), 0.0);
        let endless = normalize([f64::INFINITY, 1.0, 0.0]);
        assert_eq!(endless, [f64::INFINITY, 1.0, 0.0]);
        assert!(normalize([f64::NAN, 1.0, 0.0])[0].is_nan());
    }
}
