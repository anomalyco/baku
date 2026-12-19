//! Triangulate in corner space: two loops referencing the same vertex can
//! carry different UVs and normals. Keep the usual diagonal for convex quads.
use anyhow::{Result, ensure};
use glam::{DVec2, DVec3};

pub(super) fn triangles(
    count: usize,
    point: impl Fn(usize) -> [f32; 3],
    output: &mut Vec<[usize; 3]>,
) -> Result<()> {
    output.clear();
    ensure!(count >= 3, "invalid polygon");
    if count == 3 {
        output.push([0, 1, 2]);
        return Ok(());
    }
    let position = |i| DVec3::from_array(point(i).map(f64::from));
    let origin = position(0);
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
    let projected = |i| {
        let [x, y, z] = position(i).to_array();
        match axis {
            0 => DVec2::new(y, z),
            1 => DVec2::new(z, x),
            _ => DVec2::new(x, y),
        }
    };
    ensure!(area[axis] != 0., "degenerate polygon");
    let orientation = area[axis].signum();
    let turn =
        |a, b, c| (projected(b) - projected(a)).perp_dot(projected(c) - projected(a)) * orientation;
    if (0..count).all(|i| turn(i, (i + 1) % count, (i + 2) % count) > 0.)
        && (2..count).all(|i| turn(0, 1, i) > 0.)
        && (1..count - 1).all(|i| turn(0, i, i + 1) > 0.)
    {
        output.extend((1..count - 1).map(|i| [0, i, i + 1]));
        return Ok(());
    }
    // A consistent local turn alone does not exclude double winding.
    // Reject proper crossings before clipping non-convex rings.
    ensure!(count <= 8192, "non-convex polygon exceeds clipping budget");
    for a in 0..count {
        let b = (a + 1) % count;
        for c in a + 2..count {
            let d = (c + 1) % count;
            ensure!(
                !(turn(a, b, c) * turn(a, b, d) < 0. && turn(c, d, a) * turn(c, d, b) < 0.),
                "self-intersecting polygon"
            );
        }
    }
    let mut ring: Vec<_> = (0..count).collect();
    let mut budget = 32_000_000usize;
    while ring.len() > 3 {
        let n = ring.len();
        let mut clipped = false;
        for index in 0..n {
            let a = ring[(index + n - 1) % n];
            let b = ring[index];
            let c = ring[(index + 1) % n];
            if turn(a, b, c) <= 0. {
                continue;
            }
            ensure!(
                budget >= n,
                "concave polygon triangulation budget exhausted"
            );
            budget -= n;
            if ring.iter().any(|&p| {
                projected(p) != projected(a)
                    && projected(p) != projected(b)
                    && projected(p) != projected(c)
                    && turn(a, b, p) >= 0.
                    && turn(b, c, p) >= 0.
                    && turn(c, a, p) >= 0.
            }) {
                continue;
            }
            output.push([a, b, c]);
            ring.remove(index);
            clipped = true;
            break;
        }
        ensure!(clipped, "self-intersecting polygon");
    }
    ensure!(
        turn(ring[0], ring[1], ring[2]) > 0.,
        "degenerate polygon remainder"
    );
    output.push([ring[0], ring[1], ring[2]]);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn crossing_rings_and_collinear_diagonals() {
        let mut result = Vec::new();
        let bow = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [1., 1., 0.]];
        assert!(triangles(4, |i| bow[i], &mut result).is_err());
        assert!(
            triangles(
                5,
                |i| {
                    let (s, c) = (i as f32 * std::f32::consts::TAU * 0.4).sin_cos();
                    [c, s, 0.]
                },
                &mut result
            )
            .is_err()
        );
        let ring = [[0., 4., 0.], [0., 0., 0.], [4., 0., 0.], [2., 2., 0.]];
        triangles(4, |i| ring[i], &mut result).unwrap();
        assert!(result.iter().all(|t| t.contains(&1) && t.contains(&3)));
    }

    #[test]
    fn reflex_corner_does_not_fill_the_notch() {
        let mut points = [
            [0., 0., 0.],
            [4., 0., 0.],
            [4., 4., 0.],
            [3., 4., 0.],
            [3., 1., 0.],
            [0., 1., 0.],
        ];
        for winding in [1., -1.] {
            let mut result = vec![];
            triangles(points.len(), |i| points[i], &mut result).unwrap();
            let mut total = 0.;
            for tri in result {
                let [a, b, c] = tri.map(|i| glam::Vec3::from_array(points[i]));
                let area = (b - a).cross(c - a).z * winding * 0.5;
                assert!(area >= 0.);
                total += area;
            }
            assert_eq!(total, 7.);
            points.reverse();
        }
    }
}
