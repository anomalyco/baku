//! Near gaps between solids. The exact kernel finds the closest pair of
//! triangles; a pair counts only when the surfaces are apart and neither
//! encloses a shell of the other.
use super::{Bounds, Point, Surface};
use crate::native_core_ops::geom::{TriBvh, bvh::closest_pair};

type Indexed<'a> = (&'a [Point], &'a [[usize; 3]]);

// When the surfaces have a positive separation, containment is constant
// over each connected component. One vertex per component is sufficient,
// including when only a tiny disconnected island lies inside the solid.
fn contained((points, faces): Indexed<'_>, solid: &Surface, hierarchy: &TriBvh) -> bool {
    if !solid.closed {
        return false;
    }
    let mut parents = vec![usize::MAX; points.len()];
    fn root(parents: &mut [usize], mut i: usize) -> usize {
        if parents[i] == usize::MAX {
            parents[i] = i;
        }
        while parents[i] != i {
            parents[i] = parents[parents[i]];
            i = parents[i];
        }
        i
    }
    for &[a, b, c] in faces {
        let mut r = root(&mut parents, a);
        for i in [b, c] {
            let t = root(&mut parents, i);
            parents[r.max(t)] = r.min(t);
            r = r.min(t);
        }
    }
    parents.into_iter().enumerate().any(|(i, parent)| {
        let p = points[i];
        parent == i && solid.bounds.overlaps(Bounds(p, p)) && hierarchy.contains(p.to_array())
    })
}

impl Surface {
    // Lint needs no penetration depth: discard contacts, intersections and
    // contained shells before returning a positive clearance within the
    // expanded sweep radius.
    pub(in super::super) fn near_gap(
        &self,
        other: &Self,
        hierarchies: [&TriBvh; 2],
        meshes: [Indexed<'_>; 2],
        radius: f64,
    ) -> Option<(f64, Point, Point)> {
        let bound = (radius * radius * (1. + 64. * f64::EPSILON)).next_up();
        let hit = closest_pair(hierarchies[0], hierarchies[1])?;
        let gap = hit.distance;
        let eps = 64.
            * f64::EPSILON
            * (self.bounds.1 - self.bounds.0)
                .max_element()
                .max((other.bounds.1 - other.bounds.0).max_element());
        if gap * gap >= bound || gap <= eps {
            return None;
        }
        if self.bounds.overlaps(other.bounds)
            && (contained(meshes[0], other, hierarchies[1])
                || contained(meshes[1], self, hierarchies[0]))
        {
            return None;
        }
        Some((
            gap,
            Point::from_array(hit.point_a),
            Point::from_array(hit.point_b),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type Solid = (Vec<Point>, Vec<[usize; 3]>, Surface, TriBvh);

    fn cube(lo: Point, hi: Point) -> Solid {
        let points: Vec<_> = [lo.z, hi.z]
            .into_iter()
            .flat_map(|z| {
                [(lo.x, lo.y), (hi.x, lo.y), (hi.x, hi.y), (lo.x, hi.y)]
                    .map(|(x, y)| Point::new(x, y, z))
            })
            .collect();
        let faces: Vec<_> = [
            [0, 3, 2, 1],
            [4, 5, 6, 7],
            [0, 1, 5, 4],
            [5, 1, 2, 6],
            [2, 3, 7, 6],
            [3, 0, 4, 7],
        ]
        .into_iter()
        .flat_map(|[a, b, c, d]| [[a, b, c], [a, c, d]])
        .collect();
        let surface = Surface::new(&points, &faces);
        let hierarchy = TriBvh::build(
            &points.iter().map(|p| p.to_array()).collect::<Vec<_>>(),
            &faces
                .iter()
                .map(|f| f.map(|i| i as u32))
                .collect::<Vec<_>>(),
        );
        (points, faces, surface, hierarchy)
    }

    fn gap(a: &Solid, b: &Solid, radius: f64) -> Option<(f64, Point, Point)> {
        a.2.near_gap(&b.2, [&a.3, &b.3], [(&a.0, &a.1), (&b.0, &b.1)], radius)
    }

    #[test]
    fn near_gap_accepts_positive_gaps_and_rejects_contact_and_containment() {
        let a = cube(-Point::ONE, Point::ONE);
        let at = |x: f64| cube(Point::new(x, -1., -1.), Point::new(x + 1., 1., 1.));
        for (x, expected) in [(1.0001, 0.0001), (1.002, 0.002)] {
            let b = at(x);
            for hit in [gap(&a, &b, 0.02), gap(&b, &a, 0.02)] {
                let (d, _, _) = hit.unwrap_or_else(|| panic!("missing gap at {x}"));
                assert!((d - expected).abs() < 1e-12, "{d}");
            }
        }
        // Inclusive threshold: the radius equals the measured separation.
        let hit = gap(&a, &at(1.0001), 0.0001).unwrap();
        assert!((hit.0 - 0.0001).abs() < 1e-12);
        // Exact touch, intersections and pairs beyond the radius do not warn.
        for x in [1., 0.999, 1.021] {
            let b = at(x);
            assert!(
                gap(&a, &b, 0.02).is_none() && gap(&b, &a, 0.02).is_none(),
                "x={x}"
            );
        }
        let inner = cube(Point::splat(-0.5), Point::splat(0.5));
        assert!(gap(&a, &inner, 2.).is_none() && gap(&inner, &a, 2.).is_none());
    }
}
