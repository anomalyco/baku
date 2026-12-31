//! Bind the welded skin to the original *corner* UVs. UV seams never
//! split the physical mesh; both islands read the same welded samples.
use super::*;
use crate::session::FluidSession;

#[derive(Clone, Copy, Default)]
struct Texel {
    indices: [u32; 3],
    weights: [f32; 3],
}

// Bounding boxes have already overlapped in X and Y. The remaining
// separating axes are the three edge normals. For a partial texel use
// the nearest point on the triangle, not extrapolated (negative) weights.
fn coverage(tri: [Vec2; 3], center: Vec2, det: f32) -> Option<(f32, Vec3)> {
    let mut weights = Vec3::ZERO;
    let mut nearest = (f32::INFINITY, Vec3::ZERO);
    for i in 0..3 {
        let j = (i + 1) % 3;
        let e = tri[j] - tri[i];
        let d = center - tri[i];
        let cross = e.perp_dot(d);
        if cross * det.signum() < -0.5 * (e.x.abs() + e.y.abs()) {
            return None;
        }
        weights[(i + 2) % 3] = cross / det;
        let t = (e.dot(d) / e.length_squared()).clamp(0., 1.);
        let distance = (d - e * t).length_squared();
        if distance < nearest.0 {
            nearest = (distance, Vec3::ZERO);
            nearest.1[i] = 1. - t;
            nearest.1[j] = t;
        }
    }
    if weights.min_element() >= 0. {
        Some((0., weights / weights.element_sum()))
    } else {
        Some(nearest)
    }
}

/// Precomputed UV raster in top-to-bottom image order, including an
/// eight-texel nearest-interior gutter. The lookup is pose independent.
pub struct UvBake {
    texels: Vec<Texel>,
    required: usize,
}

impl UvBake {
    pub fn new(
        session: &FluidSession,
        collider: &str,
        corners: &[[[f32; 2]; 3]],
        resolution: u32,
    ) -> FluidResult<Self> {
        let fail =
            |why: &str| FluidError::InvalidConfig(format!("wetting.bake_uv '{collider}': {why}"));
        if resolution < 8
            || u64::from(resolution) * u64::from(resolution) > u64::from(u32::MAX)
        {
            return Err(fail(
                "resolution must be at least 8 and fit u32 texel addresses",
            ));
        }
        let mut sources = session
            .obstacles()
            .iter()
            .filter(|c| c.enabled && c.sticky && c.id == collider);
        let Some(Collider {
            shape: ColliderShape::TriangleMesh(source),
            ..
        }) = sources.next()
        else {
            return Err(fail("expected a sticky triangle mesh"));
        };
        if sources.next().is_some()
            || corners.len() != source.triangles.len()
            || !corners
                .iter()
                .flatten()
                .flatten()
                .all(|x| (0.0..=1.).contains(x))
        {
            return Err(fail(
                "need one unambiguous mesh and three finite UVs in [0,1] per triangle",
            ));
        }
        let charts = session.receiver_charts()?;
        let mut offset = 0;
        let chart = charts
            .iter()
            .find(|c| {
                if c.owner.id == collider && c.mesh().is_some() {
                    true
                } else {
                    offset += c.cells();
                    false
                }
            })
            .ok_or_else(|| fail("no automatic skin in the domain"))?;
        let mesh = chart.mesh().unwrap();
        let size = resolution as usize;
        let cells = size * size;
        let mut texels = vec![Texel::default(); cells];
        let mut owner = vec![u32::MAX; cells];
        for (&indices, &face) in mesh.triangles.iter().zip(&chart.source_faces) {
            // Project the clipped/refined vertices back into this particular
            // input face. Use double precision for long, narrow triangles.
            let [a, b, c] = source.triangles[face as usize]
                .map(|i| Vec3::from(source.vertices[i as usize]).as_dvec3());
            let (e, f) = (b - a, c - a);
            let normal = e.cross(f);
            let [u, v, w] = corners[face as usize].map(Vec2::from);
            let [p, q, r] = indices.map(|i| {
                let d = Vec3::from(mesh.vertices[i as usize]).as_dvec3() - a;
                let y = d.cross(f).dot(normal) / normal.length_squared();
                let z = e.cross(d).dot(normal) / normal.length_squared();
                let uv = u + (v - u) * y as f32 + (w - u) * z as f32;
                Vec2::new(uv.x, 1. - uv.y) * resolution as f32
            });
            let det = (q - p).perp_dot(r - p);
            if det == 0. {
                continue;
            }
            let lo = p.min(q).min(r).floor().as_uvec2();
            let hi = p.max(q).max(r).ceil().as_uvec2();
            for y in lo.y..hi.y.min(resolution) {
                for x in lo.x..hi.x.min(resolution) {
                    let i = y as usize * size + x as usize;
                    if owner[i] == 0 {
                        continue;
                    }
                    let center = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
                    let Some((distance, weights)) = coverage([p, q, r], center, det) else {
                        continue;
                    };
                    if owner[i] <= distance.to_bits() {
                        continue;
                    }
                    owner[i] = distance.to_bits();
                    texels[i] = Texel {
                        indices: indices.map(|j| j + offset as u32),
                        weights: weights.to_array(),
                    };
                }
            }
        }
        // Reuse the minimum-distance buffer as a seed-index map. A seed
        // owns its exact coverage permanently, even for a dry subpixel
        // island. Resolve equal BFS depths by Euclidean seed distance.
        for (i, v) in owner.iter_mut().enumerate() {
            if *v != u32::MAX {
                *v = i as u32;
            }
        }
        let mut frontier = Vec::new();
        let mut next = Vec::new();
        for i in 0..owner.len() {
            if owner[i] == u32::MAX {
                continue;
            }
            let (x, y) = (i % size, i / size);
            if (x > 0 && owner[i - 1] == u32::MAX)
                || (x + 1 < size && owner[i + 1] == u32::MAX)
                || (y > 0 && owner[i - size] == u32::MAX)
                || (y + 1 < size && owner[i + size] == u32::MAX)
            {
                frontier.push(i as u32);
            }
        }
        if !owner.iter().any(|i| *i != u32::MAX) {
            return Err(fail("UVs cover no texels"));
        }
        for _ in 0..8 {
            if frontier.is_empty() {
                break;
            }
            for &i in &frontier {
                let i = i as usize;
                let (x, y) = (i % size, i / size);
                let seed = owner[i];
                for b in y.saturating_sub(1)..=(y + 1).min(size - 1) {
                    for a in x.saturating_sub(1)..=(x + 1).min(size - 1) {
                        let j = b * size + a;
                        if owner[j] == j as u32 {
                            continue;
                        }
                        let distance = |id: u32| {
                            (id as usize % size).abs_diff(a).pow(2)
                                + (id as usize / size).abs_diff(b).pow(2)
                        };
                        if owner[j] == u32::MAX || distance(seed) < distance(owner[j]) {
                            owner[j] = seed;
                            next.push(j as u32);
                        }
                    }
                }
            }
            std::mem::swap(&mut frontier, &mut next);
            next.clear();
        }
        for (i, &seed) in owner.iter().enumerate() {
            if seed != u32::MAX && seed != i as u32 {
                texels[i] = texels[seed as usize];
            }
        }

        Ok(Self {
            texels,
            required: offset + mesh.vertices.len(),
        })
    }

    /// RGB = wet mask, thickness (m), realized tangential runoff speed (m/s).
    pub fn sample(&self, cells: &[[f32; 4]]) -> FluidResult<Vec<[f32; 3]>> {
        if cells.len() < self.required {
            return Err(FluidError::InvalidState(
                "missing wetting skin samples".into(),
            ));
        }
        Ok(self
            .texels
            .iter()
            .map(|t| {
                let mut rgb = Vec3::ZERO;
                for (&index, &w) in t.indices.iter().zip(&t.weights) {
                    let [h, flow, _, mask] = cells[index as usize];
                    rgb += Vec3::new(mask, h, flow) * w;
                }
                [rgb.x.clamp(0., 1.), rgb.y.max(0.), rgb.z.max(0.)]
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subpixel_island_keeps_its_samples_beside_another_gutter() {
        let mut session = FluidSession::new();
        session.init_domain(DomainConfig::default()).unwrap();
        session.add_obstacle(serde_json::from_value(serde_json::json!({
            "id":"split","shape":{"TriangleMesh":{
            "vertices":[[0,0,1],[0.004,0,1],[0,0.004,1],[0.02,0,1],[0.024,0,1],[0.02,0.004,1]],
            "triangles":[[0,1,2],[3,4,5]]}},
            "enabled":true,"sticky":true,"linear_velocity":[0,0,0],"angular_velocity":[0,0,0]
        })).unwrap()).unwrap();
        let uv = UvBake::new(
            &session,
            "split",
            &[
                [[0.26, 0.25], [0.263, 0.25], [0.26, 0.75]],
                [[0.33, 0.25], [0.44, 0.25], [0.33, 0.75]],
            ],
            32,
        )
        .unwrap();
        let mut cells = [[0.; 4]; 6];
        cells[..3].fill([0.001, 0.25, 0., 1.]);
        let out = uv.sample(&cells).unwrap();
        assert_eq!(out[16 * 32 + 8][0], 1.);
        assert_eq!(out[16 * 32 + 11][0], 0.);
        assert_eq!(out[16 * 32][0], 1.);
    }
}
