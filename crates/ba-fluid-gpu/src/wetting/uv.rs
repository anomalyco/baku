//! Bind the welded skin to the original *corner* UVs. UV seams never
//! split the physical mesh; both islands read the same welded samples.
use super::*;
use crate::session::FluidSession;

#[derive(Clone, Copy, Default)]
struct Texel {
    indices: [u32; 3],
    weights: [f32; 3],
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
        if !(8..=4096).contains(&resolution) {
            return Err(fail("resolution must be in 8..=4096"));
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
        let mut texels = vec![Texel::default(); size * size];
        let mut covered = vec![false; size * size];
        let mut frontier = Vec::new();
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
            if det.abs() < 1e-12 {
                continue;
            }
            let lo = p.min(q).min(r).floor().as_uvec2();
            let hi = p.max(q).max(r).ceil().as_uvec2();
            for y in lo.y..hi.y.min(resolution) {
                for x in lo.x..hi.x.min(resolution) {
                    let d = Vec2::new(x as f32 + 0.5, y as f32 + 0.5) - p;
                    let b = d.perp_dot(r - p) / det;
                    let c = (q - p).perp_dot(d) / det;
                    let bary = Vec3::new(1. - b - c, b, c);
                    if bary.min_element() < -1e-5 {
                        continue;
                    }
                    let i = y as usize * size + x as usize;
                    if covered[i] {
                        continue;
                    }
                    covered[i] = true;
                    frontier.push(i as u32);
                    let weights = bary.max(Vec3::ZERO);
                    texels[i] = Texel {
                        indices: indices.map(|j| j + offset as u32),
                        weights: (weights / weights.element_sum()).to_array(),
                    };
                }
            }
        }
        if frontier.is_empty() {
            return Err(fail("UVs cover no texel centres"));
        }
        // Dilate coverage, not the wet mask: dry interior texels must
        // never be overwritten by a wet neighbour on another island.
        for _ in 0..8 {
            let mut next = Vec::new();
            for i in frontier {
                let i = i as usize;
                let (x, y) = (i % size, i / size);
                for b in y.saturating_sub(1)..=(y + 1).min(size - 1) {
                    for a in x.saturating_sub(1)..=(x + 1).min(size - 1) {
                        let j = b * size + a;
                        if !covered[j] {
                            covered[j] = true;
                            texels[j] = texels[i];
                            next.push(j as u32);
                        }
                    }
                }
            }
            frontier = next;
            if frontier.is_empty() {
                break;
            }
        }
        Ok(Self {
            texels,
            required: offset + mesh.vertices.len(),
        })
    }

    /// RGB = wet mask, thickness (m), outgoing runoff depth rate (m/s).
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
