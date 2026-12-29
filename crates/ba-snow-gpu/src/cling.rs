//! Barycentric-bound adherent snow micro-clumps carried by deforming and
//! rigid triangle-mesh colliders.
//!
//! Every clump is locked to a fixed triangle and barycentric coordinate of
//! the collider's rest topology, so as contact feedback grows or the mesh
//! deforms the existing clumps stay put instead of sliding around. A slot is
//! only emitted once local `snow_pack` exceeds [`CLING_PACK_THRESHOLD`], and
//! grows from nothing past it. The lattice of candidate slots is deterministic
//! per collider/triangle/index, so a clump never pops into a
//! different location between frames.

use ba_fluid_gpu::collider::{ColliderShape, DeformingMeshData, TriangleMeshData};
use glam::Vec3;
use rayon::prelude::*;

use crate::{ClingPoint, SnowConfig, SolidContactFrame};

/// Minimum local packed-snow coverage before any clump may appear.
pub const CLING_PACK_THRESHOLD: f32 = 0.08;

/// Share of the keep margin over which a clump grows to full size, so it
/// settles in and melts away instead of appearing whole between two frames.
const CLING_GROWTH: f32 = 0.35;
/// Clumps below this radius (metres) are far smaller than a pixel.
const CLING_MIN_RADIUS: f32 = 0.00005;

/// Candidate clump slots per square metre of rest surface at `cling = 1`.
pub const CLING_DENSITY_PER_M2: f32 = 48_000.0;

/// Triangle slot data captured once at construction.
#[derive(Debug, Clone)]
struct TriSlot {
    tri_index: u32,
    indices: [u32; 3],
    rest: [[f32; 3]; 3],
    slot_count: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TrackShape {
    Triangle,
    Deforming,
}

#[derive(Debug, Clone)]
struct TrackedCollider {
    collider_index: u32,
    shape: TrackShape,
    vertex_count: usize,
    triangles: Vec<TriSlot>,
}

/// Precomputed clump lattice for every enabled collider with `cling > 0`.
#[derive(Debug, Clone, Default)]
pub struct ClingTracker {
    colliders: Vec<TrackedCollider>,
}

/// Barycentric point on triangle `(a, b, c)`.
#[inline]
pub fn barycentric_point(a: [f32; 3], b: [f32; 3], c: [f32; 3], u: f32, v: f32) -> [f32; 3] {
    let w = 1.0 - u - v;
    [
        w * a[0] + u * b[0] + v * c[0],
        w * a[1] + u * b[1] + v * c[1],
        w * a[2] + u * b[2] + v * c[2],
    ]
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Deterministic 64-bit hash of a slot identity and salt.
#[inline]
fn slot_hash(collider: u32, tri: u32, k: u32, salt: u64) -> u64 {
    let mut x = (u64::from(collider) << 32) ^ u64::from(tri);
    x = splitmix64(x);
    x = splitmix64(x ^ ((u64::from(k) << 8) | salt));
    x
}

#[inline]
fn unit_f32(h: u64) -> f32 {
    ((h >> 11) as f32) * (1.0 / ((1u64 << 53) as f32))
}

/// Stochastic rounding of `value` using a deterministic slot hash.
fn slot_count_for(collider: u32, tri: u32, value: f32) -> u32 {
    if !value.is_finite() || value <= 0.0 {
        return 0;
    }
    let value = value.min(u32::MAX as f32);
    let whole = value.floor();
    let frac = value - whole;
    let round_up = unit_f32(slot_hash(collider, tri, 0, 99)) < frac;
    let count = whole + if round_up { 1.0 } else { 0.0 };
    if !count.is_finite() || count <= 0.0 {
        0
    } else {
        (count as u64).min(u64::from(u32::MAX)) as u32
    }
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn lattice_value(x: i32, y: i32, z: i32) -> f32 {
    let mut h = (x as u32 as u64) | ((y as u32 as u64) << 21) | ((z as u32 as u64) << 42);
    h = splitmix64(h ^ 0xC1_1D_5E_ED_5A_7E_11);
    unit_f32(h)
}

/// Smooth 3D value noise in `[0, 1]` sampled at a vector.
fn value_noise_3d(p: Vec3) -> f32 {
    value_noise(p.to_array())
}

/// Smooth 3D value noise in `[0, 1]`.
fn value_noise(p: [f32; 3]) -> f32 {
    let i = [
        p[0].floor() as i32,
        p[1].floor() as i32,
        p[2].floor() as i32,
    ];
    let f = [p[0] - i[0] as f32, p[1] - i[1] as f32, p[2] - i[2] as f32];
    let s = [
        smoothstep(0.0, 1.0, f[0]),
        smoothstep(0.0, 1.0, f[1]),
        smoothstep(0.0, 1.0, f[2]),
    ];
    let mut acc = 0.0;
    for dz in 0..=1 {
        let wz = if dz == 0 { 1.0 - s[2] } else { s[2] };
        for dy in 0..=1 {
            let wy = if dy == 0 { 1.0 - s[1] } else { s[1] };
            for dx in 0..=1 {
                let wx = if dx == 0 { 1.0 - s[0] } else { s[0] };
                let w = wx * wy * wz;
                acc += w * lattice_value(i[0] + dx, i[1] + dy, i[2] + dz);
            }
        }
    }
    acc.clamp(0.0, 1.0)
}

#[inline]
fn build_triangle_slots(
    collider_index: u32,
    cling: f32,
    vertices: &[[f32; 3]],
    triangles: &[[u32; 3]],
) -> Vec<TriSlot> {
    let mut slots = Vec::with_capacity(triangles.len());
    for (ti, tri) in triangles.iter().enumerate() {
        let [ia, ib, ic] = *tri;
        let (Some(a), Some(b), Some(c)) = (
            vertices.get(ia as usize),
            vertices.get(ib as usize),
            vertices.get(ic as usize),
        ) else {
            continue;
        };
        let a = Vec3::from(*a);
        let b = Vec3::from(*b);
        let c = Vec3::from(*c);
        let area = 0.5 * (b - a).cross(c - a).length();
        if !area.is_finite() || area <= 1e-10 {
            continue;
        }
        let count = slot_count_for(
            collider_index,
            ti as u32,
            area * CLING_DENSITY_PER_M2 * cling,
        );
        if count == 0 {
            continue;
        }
        slots.push(TriSlot {
            tri_index: ti as u32,
            indices: *tri,
            rest: [a.to_array(), b.to_array(), c.to_array()],
            slot_count: count,
        });
    }
    slots
}

impl ClingTracker {
    /// Builds the clump lattice from a configuration's enabled colliders.
    pub fn new(config: &SnowConfig) -> Self {
        let mut colliders = Vec::new();
        for (ci, col) in config.colliders.iter().enumerate() {
            if !col.solid.enabled || !col.cling.is_finite() || col.cling <= 0.0 {
                continue;
            }
            let collider_index = ci as u32;
            match &col.solid.shape {
                ColliderShape::DeformingMesh(DeformingMeshData { triangles, frames }) => {
                    let Some(first) = frames.first() else {
                        continue;
                    };
                    let slots =
                        build_triangle_slots(collider_index, col.cling, &first.vertices, triangles);
                    if !slots.is_empty() {
                        colliders.push(TrackedCollider {
                            collider_index,
                            shape: TrackShape::Deforming,
                            vertex_count: first.vertices.len(),
                            triangles: slots,
                        });
                    }
                }
                ColliderShape::TriangleMesh(TriangleMeshData {
                    vertices,
                    triangles,
                }) => {
                    let slots =
                        build_triangle_slots(collider_index, col.cling, vertices, triangles);
                    if !slots.is_empty() {
                        colliders.push(TrackedCollider {
                            collider_index,
                            shape: TrackShape::Triangle,
                            vertex_count: vertices.len(),
                            triangles: slots,
                        });
                    }
                }
                _ => {}
            }
        }
        Self { colliders }
    }

    /// True when no collider can emit clumps.
    pub fn is_empty(&self) -> bool {
        self.colliders.is_empty()
    }

    /// Evaluates the current frame's clumps from contact feedback.
    pub fn evaluate(
        &self,
        config: &SnowConfig,
        frame: u32,
        contacts: &[SolidContactFrame],
    ) -> Vec<ClingPoint> {
        if self.colliders.is_empty() {
            return Vec::new();
        }
        let frame_dt = 1.0 / config.fps;
        let t_cur = frame as f64;
        let t_prev = frame.saturating_sub(1) as f64;

        let mut out = Vec::new();
        let mut pos_cur: Vec<[f32; 3]> = Vec::new();
        let mut pos_prev: Vec<[f32; 3]> = Vec::new();

        for tracked in &self.colliders {
            let Some(contact) = contacts
                .iter()
                .find(|c| c.collider_index == tracked.collider_index)
            else {
                continue;
            };
            if contact.vertices.is_empty() || contact.vertices.len() != tracked.vertex_count {
                continue;
            }
            let Some(col) = config.colliders.get(tracked.collider_index as usize) else {
                continue;
            };

            let mesh_triangles: &[[u32; 3]] = match (&col.solid.shape, tracked.shape) {
                (ColliderShape::DeformingMesh(mesh), TrackShape::Deforming) => {
                    mesh.sample_positions_into(t_cur, &mut pos_cur);
                    mesh.sample_positions_into(t_prev, &mut pos_prev);
                    if pos_cur.len() != tracked.vertex_count
                        || pos_prev.len() != tracked.vertex_count
                    {
                        continue;
                    }
                    &mesh.triangles
                }
                (ColliderShape::TriangleMesh(mesh), TrackShape::Triangle) => {
                    let pose_cur = col.pose(t_cur, frame_dt);
                    let pose_prev = col.pose(t_prev, frame_dt);
                    pos_cur.clear();
                    pos_prev.clear();
                    pos_cur.reserve(tracked.vertex_count);
                    pos_prev.reserve(tracked.vertex_count);
                    for v in &mesh.vertices {
                        let local = Vec3::from(*v);
                        pos_cur.push(pose_cur.world(local).to_array());
                        pos_prev.push(pose_prev.world(local).to_array());
                    }
                    &mesh.triangles
                }
                _ => continue,
            };

            let vertices = &contact.vertices;
            let fps = config.fps;

            let emitted: Vec<ClingPoint> = tracked
                .triangles
                .par_iter()
                .flat_map_iter(|slot| {
                    let [ia, ib, ic] = slot.indices;
                    let (Some(ca), Some(cb), Some(cc)) = (
                        vertices.get(ia as usize),
                        vertices.get(ib as usize),
                        vertices.get(ic as usize),
                    ) else {
                        return Vec::new();
                    };
                    if ca.snow_pack.max(cb.snow_pack).max(cc.snow_pack) <= CLING_PACK_THRESHOLD {
                        return Vec::new();
                    }
                    let (Some(a), Some(b), Some(c)) = (
                        pos_cur.get(ia as usize),
                        pos_cur.get(ib as usize),
                        pos_cur.get(ic as usize),
                    ) else {
                        return Vec::new();
                    };
                    let (Some(pa), Some(pb), Some(pc)) = (
                        pos_prev.get(ia as usize),
                        pos_prev.get(ib as usize),
                        pos_prev.get(ic as usize),
                    ) else {
                        return Vec::new();
                    };
                    if mesh_triangles.get(slot.tri_index as usize) != Some(&slot.indices) {
                        return Vec::new();
                    }
                    let (a_arr, b_arr, c_arr) = (*a, *b, *c);
                    let a = Vec3::from(a_arr);
                    let b = Vec3::from(b_arr);
                    let c = Vec3::from(c_arr);
                    let cross = (b - a).cross(c - a);
                    let len = cross.length();
                    if !len.is_finite() || len <= 1e-12 {
                        return Vec::new();
                    }
                    let n_face = cross / len;
                    // Judged in the rest pose: a limb turning over must not
                    // drop and regrow its snow.
                    let [ra, rb, rc] = slot.rest.map(Vec3::from);
                    let n_rest = (rb - ra).cross(rc - ra).normalize_or_zero();
                    let up_bias = 0.72 + 0.45 * smoothstep(-0.5, 0.5, n_rest.z);

                    let mut points: Vec<ClingPoint> =
                        Vec::with_capacity(slot.slot_count.min(64) as usize);
                    for k in 0..slot.slot_count {
                        let r1 = unit_f32(slot_hash(tracked.collider_index, slot.tri_index, k, 1));
                        let r2 = unit_f32(slot_hash(tracked.collider_index, slot.tri_index, k, 2));
                        let su = r1.sqrt();
                        let u = su * (1.0 - r2);
                        let v = su * r2;
                        let w = 1.0 - u - v;

                        let pack = (w * ca.snow_pack + u * cb.snow_pack + v * cc.snow_pack)
                            .clamp(0.0, 1.0);
                        let wet =
                            (w * ca.snow_wet + u * cb.snow_wet + v * cc.snow_wet).clamp(0.0, 1.0);

                        let rest_p =
                            barycentric_point(slot.rest[0], slot.rest[1], slot.rest[2], u, v);
                        let rest_vec = Vec3::from(rest_p);
                        let n_macro = value_noise_3d(rest_vec * 22.0);
                        let n_meso =
                            value_noise_3d(rest_vec * 68.0 + Vec3::splat(17.3));
                        let patch_raw = 0.65 * n_macro + 0.35 * n_meso;
                        let patch = smoothstep(0.36, 0.66, patch_raw);
                        let edge = smoothstep(CLING_PACK_THRESHOLD, 0.60, pack);
                        let keep_prob =
                            (edge * (0.08 + 1.25 * patch) * up_bias).clamp(0.0, 1.0);
                        let r_keep =
                            unit_f32(slot_hash(tracked.collider_index, slot.tri_index, k, 3));
                        if r_keep >= keep_prob {
                            continue;
                        }
                        let grown = smoothstep(0.0, CLING_GROWTH, keep_prob - r_keep);
                        let r_size =
                            unit_f32(slot_hash(tracked.collider_index, slot.tri_index, k, 4));
                        let r_off =
                            unit_f32(slot_hash(tracked.collider_index, slot.tri_index, k, 5));
                        let r_rand =
                            unit_f32(slot_hash(tracked.collider_index, slot.tri_index, k, 6));
                        let size_t = r_size.powf(2.6);
                        let max_r =
                            0.0014 + 0.0014 * (0.45 * edge + 0.55 * patch);
                        let base_r = 0.00055 + (max_r - 0.00055) * size_t;
                        let taper = 0.50 + 0.50 * (0.5 * edge + 0.5 * patch);
                        let radius = (base_r * taper).clamp(0.0005, 0.0030) * grown;
                        if radius < CLING_MIN_RADIUS {
                            continue;
                        }
                        let normal_offset =
                            (-radius * (0.22 + 0.25 * r_off)).max(-0.0008);
                        let p_bary = barycentric_point(a_arr, b_arr, c_arr, u, v);
                        let p_pos = (Vec3::from(p_bary) + n_face * normal_offset).to_array();
                        let velocity = if frame == 0 {
                            [0.0; 3]
                        } else {
                            let p_prev = barycentric_point(*pa, *pb, *pc, u, v);
                            [
                                (p_bary[0] - p_prev[0]) * fps,
                                (p_bary[1] - p_prev[1]) * fps,
                                (p_bary[2] - p_prev[2]) * fps,
                            ]
                        };
                        if !p_pos.iter().all(|x| x.is_finite())
                            || !velocity.iter().all(|x| x.is_finite())
                            || !radius.is_finite()
                            || !normal_offset.is_finite()
                        {
                            continue;
                        }
                        points.push(ClingPoint {
                            position: p_pos,
                            radius,
                            velocity,
                            collider_index: tracked.collider_index,
                            tri_index: slot.tri_index,
                            bary_u: u,
                            bary_v: v,
                            normal_offset,
                            pack,
                            wet,
                            random: r_rand,
                            id: (slot_hash(tracked.collider_index, slot.tri_index, k, 7)
                                & 0xFFFF_FFFF) as u32,
                        });
                    }
                    points
                })
                .collect();
            out.extend(emitted);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use crate::{SnowCollider, SolidVertexContact};
    use ba_fluid_gpu::collider::DeformingMeshFrame;

    fn quad_mesh(frames: Vec<DeformingMeshFrame>) -> DeformingMeshData {
        DeformingMeshData::new(vec![[0, 1, 2], [0, 2, 3]], frames)
    }

    fn quad_vertices(offset: [f32; 3], size: f32) -> Vec<[f32; 3]> {
        vec![
            [offset[0], offset[1], offset[2]],
            [size + offset[0], offset[1], offset[2]],
            [size + offset[0], size + offset[1], offset[2]],
            [offset[0], size + offset[1], offset[2]],
        ]
    }

    fn config_for(mesh: DeformingMeshData, cling: f32) -> SnowConfig {
        SnowConfig {
            colliders: vec![
                SnowCollider::new("cloth", ColliderShape::DeformingMesh(mesh)).cling(cling),
            ],
            ..SnowConfig::default()
        }
    }

    fn contacts(collider_index: u32, pack: f32, wet: f32, count: usize) -> Vec<SolidContactFrame> {
        vec![SolidContactFrame {
            collider_index,
            vertices: vec![
                SolidVertexContact {
                    snow_pack: pack,
                    snow_wet: wet,
                    ..Default::default()
                };
                count
            ],
        }]
    }

    #[test]
    fn deterministic_lock_and_embedding_across_deforming_frames() {
        let mesh = quad_mesh(vec![
            DeformingMeshFrame {
                frame: 0,
                vertices: quad_vertices([0.0, 0.0, 0.0], 0.1),
            },
            DeformingMeshFrame {
                frame: 1,
                vertices: quad_vertices([0.0, 0.0, 0.02], 0.1),
            },
            DeformingMeshFrame {
                frame: 2,
                vertices: quad_vertices([0.003, 0.002, 0.04], 0.1),
            },
        ]);
        let config = config_for(mesh.clone(), 1.0);
        let tracker = ClingTracker::new(&config);
        assert!(!tracker.is_empty());
        let contact = contacts(0, 1.0, 0.2, 4);
        let a = tracker.evaluate(&config, 1, &contact);
        let b = tracker.evaluate(&config, 2, &contact);
        assert!(!a.is_empty());
        assert_eq!(a.len(), b.len());

        let mut pos_cur = Vec::new();
        for (p1, p2) in a.iter().zip(b.iter()) {
            assert_eq!(p1.tri_index, p2.tri_index);
            assert!((p1.bary_u - p2.bary_u).abs() < 1e-7);
            assert!((p1.bary_v - p2.bary_v).abs() < 1e-7);
            assert_eq!(p1.id, p2.id);
            assert!(p1.radius >= CLING_MIN_RADIUS && p1.radius <= 0.0030);
            assert!(p1.normal_offset < 0.001);
            let tri = mesh.triangles[p1.tri_index as usize];
            mesh.sample_positions_into(1.0, &mut pos_cur);
            let va = pos_cur[tri[0] as usize];
            let vb = pos_cur[tri[1] as usize];
            let vc = pos_cur[tri[2] as usize];
            let pb = barycentric_point(va, vb, vc, p1.bary_u, p1.bary_v);
            let n = (Vec3::from(vb) - Vec3::from(va))
                .cross(Vec3::from(vc) - Vec3::from(va))
                .normalize();
            let expected = Vec3::from(pb) + n * p1.normal_offset;
            let actual = Vec3::from(p1.position);
            assert!((actual - expected).length() < 1e-5);
            let dist = actual.distance(Vec3::from(pb));
            assert!(dist < 0.001);
            assert!((dist - p1.normal_offset.abs()).abs() < 1e-6);
        }
        // Velocities are non-zero on the moving mesh; frame 0 is zero.
        assert!(b.iter().any(|p| Vec3::from(p.velocity).length() > 1e-4));
        let c = tracker.evaluate(&config, 0, &contact);
        assert!(c.iter().all(|p| p.velocity == [0.0; 3]));
    }

    #[test]
    fn zero_clumps_when_pack_is_zero() {
        let mesh = quad_mesh(vec![DeformingMeshFrame {
            frame: 0,
            vertices: quad_vertices([0.0, 0.0, 0.0], 0.1),
        }]);
        let config = config_for(mesh, 1.0);
        let tracker = ClingTracker::new(&config);
        let contact = contacts(0, 0.0, 0.0, 4);
        assert!(tracker.evaluate(&config, 0, &contact).is_empty());
    }

    #[test]
    fn radius_bounds_and_edge_tapering() {
        let mesh = quad_mesh(vec![DeformingMeshFrame {
            frame: 0,
            vertices: quad_vertices([0.0, 0.0, 0.0], 0.5),
        }]);
        let config = config_for(mesh, 1.0);
        let tracker = ClingTracker::new(&config);
        let low = tracker.evaluate(&config, 0, &contacts(0, 0.20, 0.0, 4));
        let high = tracker.evaluate(&config, 0, &contacts(0, 1.0, 0.0, 4));
        assert!(!low.is_empty() && !high.is_empty());
        for p in low.iter().chain(high.iter()) {
            assert!(p.radius >= CLING_MIN_RADIUS && p.radius <= 0.0030);
        }
        let mean = |v: &[ClingPoint]| v.iter().map(|p| p.radius).sum::<f32>() / v.len() as f32;
        assert!(mean(&low) < mean(&high));
    }

    #[test]
    fn clumps_grow_in_and_melt_away_without_popping() {
        let mesh = quad_mesh(vec![DeformingMeshFrame {
            frame: 0,
            vertices: quad_vertices([0.0, 0.0, 0.0], 0.5),
        }]);
        let config = config_for(mesh, 1.0);
        let tracker = ClingTracker::new(&config);
        let radii = |pack: f32| -> HashMap<u32, f32> {
            tracker
                .evaluate(&config, 0, &contacts(0, pack, 0.0, 4))
                .iter()
                .map(|p| (p.id, p.radius))
                .collect()
        };
        // Snow settles over about 100 frames; no clump may jump in size.
        let mut last = radii(0.0);
        let mut seen = 0;
        for step in 1..=100 {
            let now = radii(step as f32 / 100.0);
            for id in last.keys().chain(now.keys()) {
                let (a, b) = (last.get(id).unwrap_or(&0.0), now.get(id).unwrap_or(&0.0));
                let most = if a.min(*b) == 0.0 { 0.0003 } else { 0.0006 };
                assert!((a - b).abs() < most, "clump {id} jumped {a} -> {b} m");
            }
            seen = seen.max(now.len());
            last = now;
        }
        assert!(seen > 100, "only {seen} clumps");
    }

    #[test]
    fn a_limb_turning_over_keeps_its_clumps() {
        let flat = quad_vertices([0.0, 0.0, 0.0], 0.3);
        let over = flat.iter().map(|p| [p[0], -p[1], -p[2]]).collect();
        let mesh = quad_mesh(vec![
            DeformingMeshFrame { frame: 0, vertices: flat },
            DeformingMeshFrame { frame: 1, vertices: over },
        ]);
        let config = config_for(mesh, 1.0);
        let tracker = ClingTracker::new(&config);
        let contact = contacts(0, 0.6, 0.0, 4);
        let up = tracker.evaluate(&config, 0, &contact);
        let down = tracker.evaluate(&config, 1, &contact);
        assert!(!up.is_empty());
        assert_eq!(up.len(), down.len());
        for (a, b) in up.iter().zip(&down) {
            assert_eq!((a.id, a.radius), (b.id, b.radius));
        }
    }

    #[test]
    fn barycentric_point_matches_corners() {
        let a = [1.0, 2.0, 3.0];
        let b = [4.0, 5.0, 6.0];
        let c = [7.0, 8.0, 9.0];
        assert_eq!(barycentric_point(a, b, c, 0.0, 0.0), a);
        assert_eq!(barycentric_point(a, b, c, 1.0, 0.0), b);
        assert_eq!(barycentric_point(a, b, c, 0.0, 1.0), c);
    }
}
