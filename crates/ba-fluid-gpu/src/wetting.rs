//! One-way receiver-local wetting. Unlike the optional, mass-transferring
//! `thin_film` solver this is a contact-history shading layer. No primary
//! particle is removed or counted again as additional fluid mass.
use crate::{
    DomainConfig, FluidError, FluidResult,
    collider::{Collider, ColliderShape, TriangleMeshData},
    sequence::Surface,
    thin_film::ThinFilmConfig,
};
use bytemuck::{Pod, Zeroable};
use glam::{Vec2, Vec3};
mod atlas;
mod skin;
mod uv;
use atlas::Layout;
use serde::{Deserialize, Serialize};
use std::sync::{Arc, OnceLock};
pub use uv::UvBake;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Face {
    #[serde(rename = "+x")]
    PositiveX,
    #[serde(rename = "-x")]
    NegativeX,
    #[serde(rename = "+y")]
    PositiveY,
    #[serde(rename = "-y")]
    NegativeY,
    #[serde(rename = "+z")]
    PositiveZ,
    #[serde(rename = "-z")]
    NegativeZ,
}

impl Face {
    fn basis(self) -> (Vec3, Vec3) {
        match self {
            Self::PositiveX => (Vec3::Y, Vec3::Z),
            Self::NegativeX => (-Vec3::Y, Vec3::Z),
            Self::PositiveY => (-Vec3::X, Vec3::Z),
            Self::NegativeY => (Vec3::X, Vec3::Z),
            Self::PositiveZ => (Vec3::X, Vec3::Y),
            Self::NegativeZ => (-Vec3::X, Vec3::Y),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Receiver {
    pub collider: String,
    pub face: Face,
    #[serde(default = "default_resolution")]
    pub resolution: [u32; 2],
}

fn default_resolution() -> [u32; 2] {
    [128, 128]
}

/// Bind pose and trajectory accompany the cache for arbitrary-order seeks.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct Chart {
    primitive: u32,
    face: Layout,
    owner: Collider,
    pub(crate) resolution: [u32; 2],
    /// Shading normals of a skin, one per vertex of its refined mesh.
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        with = "crate::collider::packed"
    )]
    normals: Vec<[f32; 3]>,
    #[serde(skip)]
    topology: OnceLock<Arc<skin::Topology>>,
    #[serde(skip)]
    source_faces: Vec<u32>,
}

impl Chart {
    fn new(primitive: u32, face: Layout, owner: Collider) -> Self {
        Self {
            primitive,
            face,
            owner,
            resolution: [8; 2],
            normals: Vec::new(),
            topology: OnceLock::new(),
            source_faces: vec![],
        }
    }

    /// The refined mesh of a skin chart.
    fn mesh(&self) -> Option<&TriangleMeshData> {
        match (&self.owner.shape, self.face) {
            (ColliderShape::TriangleMesh(m), Layout::Skin) => Some(m),
            _ => None,
        }
    }

    fn skin(&self) -> Option<(&TriangleMeshData, &skin::Topology)> {
        let mesh = self.mesh()?;
        let topology = self
            .topology
            .get_or_init(|| Arc::new(skin::Topology::new(mesh, &self.normals)));
        Some((mesh, topology))
    }

    pub(crate) fn cells(&self) -> usize {
        (self.resolution[0] as usize).saturating_mul(self.resolution[1] as usize)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct GpuChart {
    span: [u32; 4],
    origin: [f32; 4],
    u: [f32; 4],
    v: [f32; 4],
    flow: [f32; 4],
    lo: [f32; 4],
    hi: [f32; 4],
}

pub(crate) fn bind(receivers: &[Receiver], colliders: &[Collider]) -> FluidResult<Vec<Chart>> {
    let mut charts = Vec::new();
    for entry in receivers {
        let mut available = colliders
            .iter()
            .filter(|c| c.has_descriptor())
            .enumerate()
            .filter(|(_, c)| c.id == entry.collider);
        let Some((index, c)) = available.next() else {
            return Err(FluidError::InvalidConfig(format!(
                "missing wetting collider '{}'; name an enabled Box",
                entry.collider
            )));
        };
        if available.next().is_some()
            || charts.iter().any(|other: &Chart| {
                other.owner.id == entry.collider
                    && matches!(other.face,Layout::Box(f) if f==entry.face)
            })
        {
            return Err(FluidError::InvalidConfig(format!(
                "ambiguous or repeated wetting face on '{}'",
                entry.collider
            )));
        }
        let mut chart = Chart::new(index as u32, Layout::Box(entry.face), c.clone());
        chart.resolution = entry.resolution;
        charts.push(chart);
    }
    validate(&charts)?;
    Ok(charts)
}

pub(crate) fn automatic(
    domain: &DomainConfig,
    colliders: &[Collider],
    film: Option<&ThinFilmConfig>,
) -> FluidResult<Vec<Chart>> {
    if domain.mode == crate::SolverMode::Gas {
        return Ok(vec![]);
    }
    let mut reserve = film.map_or(0, |f| {
        u64::from(f.resolution[0]) * u64::from(f.resolution[1]) * 56
    });
    // A moving mesh needs one immutable BVH, not a full frozen grid.
    reserve += colliders
        .iter()
        .filter_map(Collider::keyed_mesh)
        .map(|mesh| mesh.triangles.len() as u64 * size_of::<crate::GpuColliderPrim>() as u64)
        .sum::<u64>();
    if colliders
        .iter()
        .any(|c| c.enabled && !c.shape.is_analytic() && c.keyframes.is_empty())
        && colliders.iter().any(|c| c.enabled && c.keyframes.len() > 1)
    {
        reserve += domain.total_cells().unwrap_or(0) * 32;
    }
    atlas::automatic(domain, colliders, reserve)
}

pub(crate) fn validate(charts: &[Chart]) -> FluidResult<usize> {
    let mut total = 0usize;
    for chart in charts {
        if !chart.resolution.iter().all(|&r| r >= 8) {
            return Err(FluidError::InvalidConfig(
                "receiver resolution must be at least 8 on each axis".into(),
            ));
        }
        let cells = u64::from(chart.resolution[0])
            .checked_mul(u64::from(chart.resolution[1]))
            .filter(|&n| n <= u64::from(u32::MAX))
            .ok_or_else(atlas::too_many)?;
        let cells = usize::try_from(cells).map_err(|_| atlas::too_many())?;
        total = total
            .checked_add(cells)
            .filter(|&n| n <= u32::MAX as usize)
            .ok_or_else(atlas::too_many)?;
        if charts.len() > atlas::MAX_CHARTS {
            return Err(atlas::too_many());
        }
        if chart
            .mesh()
            .is_some_and(|m| m.vertices.len() > chart.cells())
        {
            return Err(FluidError::InvalidConfig(format!(
                "wetting skin on '{}' has more vertices than samples",
                chart.owner.id
            )));
        }
        chart.owner.validate()?;
        chart.patch()?;
    }
    Ok(total)
}

/// Offset and exclusive end within the analytic prefix. An explicit
/// list may interleave faces; the shader still checks ownership.
pub(crate) fn assign_ranges(charts: &[Chart], prims: &mut [crate::GpuColliderPrim]) {
    for (i, c) in charts
        .iter()
        .enumerate()
        .take_while(|(_, c)| c.mesh().is_none())
    {
        let range = &mut prims[c.primitive as usize].kind_flags[3];
        let start = if *range == 0 { i as u32 } else { *range >> 16 };
        *range = (start << 16) | (i as u32 + 1);
    }
}

/// First skin triangle in the descriptor buffer, and whether any follow.
pub(crate) fn split(charts: &[Chart]) -> u32 {
    let meshes = charts.iter().any(|c| c.mesh().is_some());
    ((charts.len() as u32) << 16) | u32::from(meshes)
}

/// Contact entries for the skins: one preorder BVH per mesh, after every
/// descriptor that owns samples. They never change, so upload them once.
pub(crate) fn triangles(charts: &[Chart], domain: &DomainConfig) -> Vec<GpuChart> {
    let mut out = Vec::new();
    let mut offset = 0;
    for chart in charts {
        if let Some((mesh, topology)) = chart.skin() {
            let base = (charts.len() + out.len()) as u32;
            let p = |i: u32| Vec3::from(mesh.vertices[i as usize]);
            out.extend(topology.bvh(mesh).iter().map(|node| {
                let [a, b, c] = mesh.triangles[node.tri as usize];
                GpuChart {
                    // No sample is at u32::MAX: the search in
                    // advance_wetting stays among the charts before these.
                    span: [chart.primitive, u32::MAX, offset + a, offset + b],
                    origin: p(a).extend(0.).to_array(),
                    u: (p(b) - p(a)).extend(0.).to_array(),
                    v: (p(c) - p(a)).extend(0.).to_array(),
                    flow: [
                        f32::from_bits(offset + c),
                        0.,
                        domain.frame_dt(),
                        domain.voxel_size(),
                    ],
                    lo: node.lo.extend((base + node.end) as f32).to_array(),
                    hi: node.hi.extend(3.).to_array(),
                }
            }));
        }
        offset += chart.cells() as u32;
    }
    out
}

pub(crate) use skin::Film;

/// Advance every skin film to `frame` and replace the contact samples the
/// GPU keeps for them by [thickness, runoff speed, 0, wet mask].
pub(crate) fn advance_skins(
    charts: &[Chart],
    film: &mut Film,
    cells: &mut [[f32; 4]],
    frame: u32,
    domain: &DomainConfig,
) -> FluidResult<()> {
    let mut offset = 0;
    let mut skins = Vec::new();
    for chart in charts {
        if let Some((mesh, topology)) = chart.skin() {
            let pose = chart.owner.pose(frame.into(), domain.frame_dt());
            let gravity = pose.rotation.conjugate() * Vec3::from(domain.gravity);
            skins.push((offset, mesh, topology, gravity));
        }
        offset += chart.cells();
    }
    if !skins.is_empty() && cells.len() >= offset {
        film.advance(&skins, cells, frame, domain.frame_dt(), &domain.liquid)?;
    }
    Ok(())
}

pub(crate) fn descriptors(
    charts: &[Chart],
    domain: &DomainConfig,
    frame: u32,
) -> FluidResult<Vec<GpuChart>> {
    let mut offset = 0;
    charts
        .iter()
        .map(|chart| {
            let p = chart.patch()?;
            let dt = domain.frame_dt();
            let pose = chart.owner.pose(frame.into(), dt);
            let g = pose.rotation.conjugate() * Vec3::from(domain.gravity);
            let [w, h] = chart.resolution;
            let kind = match chart.face {
                Layout::Mantle => 1.,
                Layout::Disk { .. } => 2.,
                Layout::Skin => 3.,
                _ => 0.,
            };
            let gu = if matches!(chart.face, Layout::Mantle) {
                0.0
            } else {
                g.dot(p.u)
            };
            let gpu = GpuChart {
                span: [chart.primitive, offset, w, h],
                origin: p.origin.extend(p.tip).to_array(),
                u: p.u.extend(w as f32 / p.size.x).to_array(),
                v: p.v.extend(h as f32 / p.size.y).to_array(),
                flow: [gu, g.dot(p.v), dt, domain.voxel_size()],
                lo: [0.; 4],
                hi: [0., 0., 0., kind],
            };
            offset += w * h;
            Ok(gpu)
        })
        .collect()
}

impl Chart {
    /// Inverse of the contact maps in collider_sdf.wgsl. Triangle rows
    /// narrow towards the apex; square disk coordinates follow radial rays.
    fn frame(&self, p: &atlas::Patch, mut uv: Vec2) -> (Vec3, Vec3, Vec3) {
        match self.face {
            Layout::Triangle => {
                let a = uv.y / p.size.y;
                uv.x = uv.x * (1. - a) + a * p.tip * p.size.x;
            }
            Layout::Disk { .. } => {
                let d = uv - p.size * 0.5;
                uv = p.size * 0.5 + d.normalize_or_zero() * d.abs().max_element();
            }
            Layout::Mantle => {
                let r = p.size.x / std::f32::consts::TAU;
                let (sin, cos) = (uv.x / r).sin_cos();
                let radial = p.u * cos + p.v.cross(p.u) * sin;
                let u = p.v.cross(radial);
                let cap = if matches!(self.owner.shape, ColliderShape::Cylinder { .. }) {
                    0.
                } else {
                    r * std::f32::consts::FRAC_PI_2
                };
                let axial = (uv.y - cap).clamp(0., (p.size.y - 2. * cap).max(0.));
                let (s, c) = ((uv.y - cap - axial) / r).sin_cos();
                let n = radial * c + p.v * s;
                return (p.origin + p.v * axial + n * r, u, n.cross(u));
            }
            _ => {}
        }
        (p.origin + p.u * uv.x + p.v * uv.y, p.u, p.v)
    }
}

pub(crate) fn surface(
    charts: &[Chart],
    cells: &[[f32; 4]],
    frame: u32,
    dt: f32,
) -> FluidResult<Surface> {
    if cells.len() != validate(charts)? || !crate::export::all_finite(cells.as_flattened()) {
        return Err(FluidError::InvalidGeometry("invalid wetting atlas".into()));
    }
    let mut out = Surface {
        mesh: Default::default(),
        scalars: vec![
            ("thickness", vec![]),
            ("wet_mask", vec![]),
            ("receiver", vec![]),
        ],
    };
    let mut offset = 0;
    for (id, chart) in charts.iter().enumerate() {
        let pose = chart.owner.pose(frame.into(), dt);
        let end = offset + chart.cells();
        if let Some((mesh, topology)) = chart.skin() {
            skin::surface(mesh, topology, &cells[offset..end], &pose, &mut out);
            out.scalars[2].1.resize(out.mesh.vertex_count(), id as f32);
            offset = end;
            continue;
        }
        let p = chart.patch()?;
        let patch = ThinFilmConfig {
            resolution: chart.resolution,
            origin: [0.; 3],
            tangent_u: Vec3::X.to_array(),
            tangent_v: Vec3::Y.to_array(),
            width_m: p.size.x,
            height_m: p.size.y,
            ..Default::default()
        };
        let layer = patch.surface(&cells[offset..end], 1e-6, 1.);
        let base = out.mesh.vertex_count() as u32;
        for (([x, y, z], normal), velocity) in layer
            .mesh
            .positions
            .into_iter()
            .zip(layer.mesh.normals)
            .zip(layer.mesh.velocities)
        {
            let (wall, u, v) = chart.frame(&p, Vec2::new(x, y));
            let n = u.cross(v);
            let world = pose.world(wall + n * (z + 0.00004));
            let rotate = |[a, b, c]: [f32; 3]| pose.rotation * (a * u + b * v + c * n);
            out.mesh.positions.push(world.to_array());
            out.mesh.normals.push(rotate(normal).to_array());
            out.mesh
                .velocities
                .push((pose.velocity(world) + rotate(velocity)).to_array());
        }
        out.mesh
            .indices
            .extend(layer.mesh.indices.into_iter().map(|i| i + base));
        out.mesh.active_cells += layer.mesh.active_cells;
        for ((_, target), (_, column)) in out.scalars.iter_mut().zip(layer.scalars) {
            target.extend(column);
        }
        out.scalars[2].1.resize(out.mesh.vertex_count(), id as f32);
        offset = end;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collider::ColliderShape;
    use serde_json::json;

    fn slab(id: &str) -> Collider {
        serde_json::from_value(json!({
          "id":id,"shape":{"Box":{"center":[0.,0.,1.],"half_extents":[0.52,0.13,0.78]}},
          "linear_velocity":[0,0,0],"angular_velocity":[0,0,0],"enabled":true,"sticky":true
        }))
        .unwrap()
    }

    #[test]
    fn automatic_box_charts_have_outward_normals_and_constant_metric_pitch() {
        let mut skipped = slab("off");
        skipped.enabled = false;
        let mut dry = slab("polished");
        dry.sticky = false;
        let colliders = [skipped, dry, slab("door")];
        let charts = automatic(&DomainConfig::default(), &colliders, None).unwrap();
        assert_eq!(charts.len(), 6);
        let mut seen = [false; 6];
        for c in &charts {
            assert_eq!(c.owner.id, "door");
            assert_eq!(c.primitive, 1);
            let p = c.patch().unwrap();
            let n = p.u.cross(p.v);
            let mid = p.origin + 0.5 * (p.u * p.size.x + p.v * p.size.y);
            let [x, y, z] = n.to_array();
            assert!((mid - Vec3::Z - Vec3::new(x * 0.52, y * 0.13, z * 0.78)).length() < 1e-5);
            let axis = n
                .to_array()
                .into_iter()
                .position(|v| v.abs() == 1.)
                .unwrap();
            seen[2 * axis + usize::from(n[axis] < 0.)] = true;
            let size = p.size.to_array();
            for (extent, res) in size.into_iter().zip(c.resolution) {
                assert!((0.006..=0.006501).contains(&(extent / res as f32)));
            }
        }
        assert_eq!(seen, [true; 6]);
        let s = serde_json::to_string(&charts).unwrap();
        assert!(s.contains(r#""face":"+x""#));
        assert_eq!(
            s,
            serde_json::to_string(&serde_json::from_str::<Vec<Chart>>(&s).unwrap()).unwrap()
        );
    }

    #[test]
    fn large_atlas_coarsens_all_faces_together_and_never_drops_a_door() {
        let mut d = DomainConfig::default();
        let spare = 4 * 1024 * 1024;
        d.memory_budget.max_vram_bytes = d.estimate_vram_bytes() + spare;
        let rig = (0..20)
            .map(|i| slab(&format!("leaf-{i}")))
            .collect::<Vec<_>>();
        let charts = automatic(&d, &rig, None).unwrap();
        assert_eq!(charts.len(), 120);
        assert!(validate(&charts).unwrap() as u64 * 52 <= spare);
        for pair in charts.iter().zip(charts.iter().skip(6)) {
            assert_eq!(pair.0.resolution, pair.1.resolution);
        }
        d.memory_budget.max_vram_bytes = d.estimate_vram_bytes() + 1024;
        assert!(matches!(
            automatic(&d, &rig, None),
            Err(FluidError::MemoryBudgetExceeded { .. })
        ));
    }

    #[test]
    fn planes_respect_domain_and_keep_their_local_outward_basis() {
        let mut plane = slab("slope");
        plane.shape = ColliderShape::Plane {
            normal: [0., -1., 1.],
            offset: 0.,
        };
        let d = DomainConfig::default();
        let charts = automatic(&d, &[plane.clone()], None).unwrap();
        assert_eq!(charts.len(), 1);
        let p = charts[0].patch().unwrap();
        let n = Vec3::new(0., -1., 1.).normalize();
        assert!(p.u.cross(p.v).dot(n) > 0.99999);
        assert!(p.origin.dot(n).abs() < 1e-5);
        plane.shape = ColliderShape::Plane {
            normal: [0., 0., 1.],
            offset: -3.,
        };
        assert!(automatic(&d, &[plane], None).unwrap().is_empty());
    }

    #[test]
    fn explicit_receiver_resolution_above_the_old_cap_is_accepted() {
        let charts = bind(
            &[Receiver {
                collider: "door".into(),
                face: Face::PositiveY,
                resolution: [5000, 8],
            }],
            &[slab("door")],
        )
        .unwrap();
        assert_eq!(charts.len(), 1);
        assert_eq!(charts[0].resolution, [5000, 8]);
        assert!(validate(&charts).is_ok());
        let overflow = bind(
            &[Receiver {
                collider: "door".into(),
                face: Face::PositiveY,
                resolution: [u32::MAX, u32::MAX],
            }],
            &[slab("door")],
        );
        assert!(overflow.is_err());
    }

    #[test]
    fn explicit_list_overrides_auto_including_disabled_and_nonsticky_cases() {
        let mut s = crate::session::FluidSession::new();
        s.init_domain(DomainConfig::default()).unwrap();
        s.add_obstacle(slab("door")).unwrap();
        let mut dry = slab("dry");
        dry.sticky = false;
        s.add_obstacle(dry).unwrap();
        assert_eq!(s.receiver_charts().unwrap().len(), 6);
        s.set_receivers(&[Receiver {
            collider: "dry".into(),
            face: Face::PositiveY,
            resolution: [24, 48],
        }])
        .unwrap();
        assert_eq!(s.receiver_charts().unwrap().len(), 1);
        assert_eq!(s.receiver_charts().unwrap()[0].owner.id, "dry");
        s.set_receivers(&[]).unwrap();
        assert!(s.receiver_charts().unwrap().is_empty());
        s.set_auto_receivers().unwrap();
        assert_eq!(s.receiver_charts().unwrap().len(), 6);
    }
}
