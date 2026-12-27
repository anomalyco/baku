//! Receiver coordinates live in the collider's bind space. Keep the old
//! +/-axis representation for boxes so V3 manifests reserialize identically.
use super::{Chart, Face, GpuChart, skin};
use crate::{
    DomainConfig, FluidError, FluidResult,
    collider::{Collider, ColliderShape},
};
use glam::{Vec2, Vec3};
use serde::{Deserialize, Serialize};
use std::f32::consts::{PI, TAU};

pub(super) const MAX_CELLS: usize = 4_194_304;
pub(super) const MAX_CHARTS: usize = u16::MAX as usize;
const PITCH: f32 = 0.0065;

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub(super) enum Layout {
    Plane {
        origin: [f32; 3],
        size: [f32; 2],
    },
    /// One texel chart per triangle: caches written before 0.7.3.
    Triangle,
    /// One state per vertex of a refined, welded copy of a mesh in its bind pose.
    Skin,
    Mantle,
    Disk {
        top: bool,
    },
    #[serde(untagged)]
    Box(Face),
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Patch {
    pub origin: Vec3,
    pub u: Vec3,
    pub v: Vec3,
    pub size: Vec2,
    // Fraction of the longest edge under the third triangle vertex.
    pub tip: f32,
}

fn tangent(n: Vec3) -> Vec3 {
    let axis = if n.z.abs() < 0.9 { Vec3::Z } else { Vec3::Y };
    axis.cross(n).normalize()
}

// Project the physical domain onto the outward half-space. Translation
// extrema occur at keys. For spinning planes enclose the sweep about the
// pivot rather than missing the positions between two widely spaced keys.
fn plane(c: &Collider, d: &DomainConfig, normal: Vec3, offset: f32) -> Option<Layout> {
    let n = normal.normalize();
    let u = tangent(n);
    let v = n.cross(u);
    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = -lo;
    let mut radius = 0.0_f32;
    let spinning = c
        .keyframes
        .windows(2)
        .any(|w| w[0].rotation != w[1].rotation);
    let keys = c.keyframes.iter().map(|k| f64::from(k.frame)).chain([0.]);
    for time in keys {
        let pose = c.pose(time, d.frame_dt());
        for corner in 0..8 {
            let p = Vec3::from(std::array::from_fn(|a| {
                if corner & (1 << a) == 0 {
                    d.domain_min[a]
                } else {
                    d.domain_max[a]
                }
            }));
            let p = pose.local(p);
            radius = radius.max((p - pose.pivot).length());
            let coords = Vec3::new(p.dot(u), p.dot(v), p.dot(n));
            lo = lo.min(coords);
            hi = hi.max(coords);
        }
    }
    if spinning {
        let p = c.pose(0., d.frame_dt()).pivot;
        let centre = Vec3::new(p.dot(u), p.dot(v), p.dot(n));
        lo = centre - radius;
        hi = centre + radius;
    }
    if lo.z > offset + 1e-5 || hi.z < offset - 1e-5 {
        return None;
    }
    Some(Layout::Plane {
        origin: (u * lo.x + v * lo.y + n * offset).to_array(),
        size: (hi - lo).truncate().to_array(),
    })
}

fn triangle(c: &Collider) -> Option<[Vec3; 3]> {
    let ColliderShape::TriangleMesh(m) = &c.shape else {
        return None;
    };
    let [a, b, c] = m.vertices.as_slice() else {
        return None;
    };
    Some([*a, *b, *c].map(Vec3::from))
}

impl Chart {
    pub(super) fn patch(&self) -> FluidResult<Patch> {
        use ColliderShape as S;
        let bad =
            || FluidError::InvalidConfig(format!("invalid wetting chart on '{}'", self.owner.id));
        let (origin, u, v, size, tip) = match (&self.owner.shape, self.face) {
            (
                S::Box {
                    center,
                    half_extents,
                },
                Layout::Box(face),
            ) => {
                let (u, v) = face.basis();
                let h = Vec3::from(*half_extents);
                let origin = Vec3::from(*center) + (u.cross(v) - u - v) * h;
                (
                    origin,
                    u,
                    v,
                    2. * Vec2::new(u.abs().dot(h), v.abs().dot(h)),
                    0.,
                )
            }
            (S::Plane { normal, .. }, Layout::Plane { origin, size }) => {
                let n = Vec3::from(*normal).normalize();
                let u = tangent(n);
                (origin.into(), u, n.cross(u), size.into(), 0.)
            }
            // A skin has no parametrisation; its vertices are the samples.
            (S::TriangleMesh(_), Layout::Skin) => (Vec3::ZERO, Vec3::X, Vec3::Y, Vec2::ONE, 0.),
            (S::TriangleMesh(_), Layout::Triangle) => {
                let [a, b, c] = triangle(&self.owner).ok_or_else(bad)?;
                let u = (b - a).normalize();
                let v = u.cross(c - a).normalize().cross(u);
                let w = (b - a).length();
                (a, u, v, Vec2::new(w, v.dot(c - a)), u.dot(c - a) / w)
            }
            (
                S::Cylinder {
                    center,
                    radius,
                    half_height,
                },
                Layout::Disk { top },
            ) => {
                let u = Vec3::X;
                let v = if top { Vec3::Y } else { Vec3::NEG_Y };
                let o = Vec3::from(*center) + u.cross(v) * *half_height - (u + v) * *radius;
                (o, u, v, Vec2::splat(*radius * 2.), 0.)
            }
            (S::Sphere { center, radius }, Layout::Mantle) => (
                Vec3::from(*center),
                Vec3::X,
                Vec3::Z,
                Vec2::new(TAU * radius, PI * radius),
                0.,
            ),
            (S::Capsule { a, b, radius }, Layout::Mantle) => {
                let axis = Vec3::from(*b) - Vec3::from(*a);
                let v = axis.try_normalize().unwrap_or(Vec3::Z);
                (
                    Vec3::from(*a),
                    tangent(v),
                    v,
                    Vec2::new(TAU * radius, axis.length() + PI * radius),
                    0.,
                )
            }
            (
                S::Cylinder {
                    center,
                    half_height,
                    radius,
                },
                Layout::Mantle,
            ) => (
                Vec3::from(*center) - Vec3::Z * *half_height,
                Vec3::X,
                Vec3::Z,
                Vec2::new(TAU * radius, 2. * half_height),
                0.,
            ),
            _ => return Err(bad()),
        };
        if !origin.is_finite()
            || !u.is_finite()
            || !v.is_finite()
            || !size.is_finite()
            || size.min_element() <= 0.
            || !tip.is_finite()
        {
            return Err(bad());
        }
        Ok(Patch {
            origin,
            u,
            v,
            size,
            tip,
        })
    }
}

pub(super) fn too_many() -> FluidError {
    FluidError::InvalidConfig("wetting atlas exceeds 65535 patches or 4M texels; simplify sticky meshes or select fewer receivers".into())
}

fn skin_resolution(vertices: usize) -> [u32; 2] {
    let w = ((vertices as f64).sqrt().ceil() as u32).clamp(8, 4096);
    [w, (vertices as u32).div_ceil(w).clamp(8, 4096)]
}

// One chart per sticky mesh. `scale` coarsens the refined copy with the
// rest of the atlas when the budget is short.
fn skins(domain: &DomainConfig, colliders: &[Collider], scale: f32) -> Vec<Chart> {
    colliders
        .iter()
        .filter(|c| c.enabled)
        .scan(0u32, |next, c| {
            let index = *next;
            *next += u32::from(c.has_descriptor());
            Some((index, c))
        })
        .filter(|(_, c)| c.sticky)
        .filter_map(|(index, c)| {
            let ColliderShape::TriangleMesh(mesh) = &c.shape else {
                return None;
            };
            // A keyed surface can enter from outside the bind domain.
            // Bound the inverse sweep by a sphere about its pivot; the
            // distance to a linearly interpolated pivot peaks at a key.
            let mut clip = domain.clone();
            if !c.keyframes.is_empty() {
                let pivot = Vec3::from(c.pivot.unwrap_or_default());
                let radius = c
                    .keyframes
                    .iter()
                    .map(|key| {
                        let p = pivot + Vec3::from(key.translation);
                        (Vec3::from(domain.domain_min) - p)
                            .abs()
                            .max((Vec3::from(domain.domain_max) - p).abs())
                            .length()
                    })
                    .fold(0.0_f32, f32::max);
                clip.domain_min = (pivot - radius).to_array();
                clip.domain_max = (pivot + radius).to_array();
            }
            let refined = skin::refine(mesh, &clip, PITCH * skin::EDGE_PER_PITCH * scale)?;
            let mut chart = Chart::new(
                if c.keyframes.is_empty() {
                    u32::MAX
                } else {
                    index
                },
                Layout::Skin,
                Collider {
                    shape: ColliderShape::TriangleMesh(refined.mesh),
                    sticky: true,
                    enabled: true,
                    ..c.clone()
                },
            );
            chart.normals = refined.normals;
            chart.source_faces = refined.source_faces;
            chart.resolution = skin_resolution(chart.mesh()?.vertices.len());
            Some(chart)
        })
        .collect()
}

pub(super) fn automatic(
    domain: &DomainConfig,
    colliders: &[Collider],
    other_bytes: u64,
) -> FluidResult<Vec<Chart>> {
    use ColliderShape as S;
    use Face::*;
    let mut charts = Vec::new();
    let mut primitive = 0;
    for c in colliders.iter().filter(|c| c.enabled) {
        let index = primitive;
        primitive += u32::from(c.has_descriptor());
        if !c.sticky {
            continue;
        }
        let mut push = |face| charts.push(Chart::new(index, face, c.clone()));
        match &c.shape {
            S::Box { .. } => {
                for face in [
                    PositiveX, NegativeX, PositiveY, NegativeY, PositiveZ, NegativeZ,
                ] {
                    push(Layout::Box(face));
                }
            }
            S::Plane { normal, offset } => {
                if let Some(face) = plane(c, domain, Vec3::from(*normal), *offset) {
                    push(face);
                }
            }
            S::TriangleMesh(_) | S::DeformingMesh(_) => {}
            S::Cylinder { .. } => {
                push(Layout::Mantle);
                push(Layout::Disk { top: true });
                push(Layout::Disk { top: false });
            }
            S::Capsule { .. } | S::Sphere { .. } => push(Layout::Mantle),
        }
    }
    let mut scale = 1.0_f32;
    let mut meshes = skins(domain, colliders, scale);
    if charts.len() + meshes.len() > MAX_CHARTS {
        return Err(too_many());
    }
    if charts.is_empty() && meshes.is_empty() {
        return Ok(charts);
    }
    let sizes = charts
        .iter()
        .map(|c| c.patch().map(|p| p.size))
        .collect::<FluidResult<Vec<_>>>()?;
    // Keep a single pitch across all faces. Include staging, two packed
    // states, hit words, chart descriptors and other resident solvers.
    let count = charts.len() + meshes.len();
    let fixed = domain
        .estimate_vram_bytes()
        .saturating_add(other_bytes)
        .saturating_add((count * size_of::<GpuChart>()) as u64);
    let budget = if domain.memory_budget.is_auto() {
        u64::MAX
    } else {
        domain.memory_budget.max_vram_bytes
    };
    let triangles = |meshes: &[Chart]| {
        meshes
            .iter()
            .map(|c| c.mesh().map_or(0, |m| m.triangles.len() as u64))
            .sum::<u64>()
            * size_of::<GpuChart>() as u64
    };
    let texels = |meshes: &[Chart]| meshes.iter().map(Chart::cells).sum::<usize>();
    let room = |meshes: &[Chart]| {
        ((budget.saturating_sub(fixed.saturating_add(triangles(meshes))) / 52)
            .min(MAX_CELLS as u64)) as usize
    };
    // A skin may take most of the atlas, never all of it.
    for _ in 0..8 {
        let (used, limit) = (texels(&meshes), room(&meshes) * 3 / 4);
        if used <= limit || meshes.is_empty() {
            break;
        }
        scale *= (used as f32 / limit.max(1) as f32).sqrt().max(1.25);
        meshes = skins(domain, colliders, scale);
    }
    let available = room(&meshes).saturating_sub(texels(&meshes));
    if available < charts.len() * 64 || texels(&meshes) > room(&meshes) {
        return Err(FluidError::MemoryBudgetExceeded {
            requested_bytes: fixed
                .saturating_add(triangles(&meshes))
                .saturating_add(((charts.len() * 64 + texels(&meshes)) * 52) as u64),
            budget_bytes: budget,
            context: "automatic wetting (8×8 minimum per face)".into(),
        });
    }
    let resolution = |size: Vec2, pitch: f32| {
        (size / pitch)
            .ceil()
            .clamp(Vec2::splat(8.), Vec2::splat(4096.))
            .as_uvec2()
            .to_array()
    };
    let count = |pitch| {
        sizes
            .iter()
            .map(|&size| {
                let [w, h] = resolution(size, pitch);
                u64::from(w) * u64::from(h)
            })
            .sum::<u64>()
    };
    let mut pitch = PITCH * scale;
    if count(pitch) > available as u64 {
        let mut lower = pitch;
        while count(pitch) > available as u64 {
            pitch *= 2.;
        }
        for _ in 0..20 {
            let mid = (lower + pitch) * 0.5;
            if count(mid) > available as u64 {
                lower = mid;
            } else {
                pitch = mid;
            }
        }
    }
    for (chart, size) in charts.iter_mut().zip(sizes) {
        chart.resolution = resolution(size, pitch);
    }
    charts.extend(meshes);
    Ok(charts)
}
