//! Blender 5.3 `MOD_datatransfer.cc` live evaluator (`DataTransferModifierData`).
//!
//! Transfers vertex-group weights, face-corner UV layers, face-corner custom
//! split normals, polygon smooth/sharp flags, and polygon material indices
//! from a source mesh object using Blender's spatial remapping, coordinate
//! transforms, distance cutoffs, vertex-group masking, and mix modes.

use super::charge;
use crate::dom::geom::{PointHit, RayHit, TriBvh};
use ba_data_abi::blend::{
    Blend, Value,
    mesh::{CustomNormals, Float2Attribute, Mesh, MeshDomain},
    scene::{Object, ObjectType},
};
use glam::{Mat3, Mat4, Vec2, Vec3};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

// DataTransferModifierFlag (DNA_modifier_types.h)
const MOD_DATATRANSFER_OBSRC_TRANSFORM: i64 = 1 << 0;
const MOD_DATATRANSFER_MAP_MAXDIST: i64 = 1 << 1;
const MOD_DATATRANSFER_INVERT_VGROUP: i64 = 1 << 2;
const MOD_DATATRANSFER_UI_MASK: i64 = (1 << 28) | (1 << 29) | (1 << 30) | (1i64 << 31);
const KNOWN_FLAGS_MASK: i64 = MOD_DATATRANSFER_OBSRC_TRANSFORM
    | MOD_DATATRANSFER_MAP_MAXDIST
    | MOD_DATATRANSFER_INVERT_VGROUP
    | MOD_DATATRANSFER_UI_MASK;

// eDTType (DNA_modifier_enums.h)
const DT_TYPE_MDEFORMVERT: u32 = 1 << 0;
const DT_TYPE_LNOR: u32 = 1 << 17;
const DT_TYPE_UV: u32 = 1 << 24;
const DT_TYPE_SHARP_FACE: u32 = 1 << 25;
const DT_TYPE_MPOLY: u32 = 1 << 30;
const SUPPORTED_DT_TYPES: u32 =
    DT_TYPE_MDEFORMVERT | DT_TYPE_LNOR | DT_TYPE_UV | DT_TYPE_SHARP_FACE | DT_TYPE_MPOLY;

// eDTMultilayerIndex
const DT_MULTILAYER_INDEX_MDEFORMVERT: usize = 0;
const DT_MULTILAYER_INDEX_UV: usize = 3;

// eDTLayersSrc / eDTLayersDst
const DT_LAYERS_ACTIVE_SRC: i32 = -1;
const DT_LAYERS_ALL_SRC: i32 = -2;
const DT_LAYERS_VGROUP_SRC_BONE_SELECT: i32 = -((1 << 8) | 1); // -257
const DT_LAYERS_VGROUP_SRC_BONE_DEFORM: i32 = -((1 << 8) | 2); // -258

const DT_LAYERS_ACTIVE_DST: i32 = -1;
const DT_LAYERS_NAME_DST: i32 = -2;
const DT_LAYERS_INDEX_DST: i32 = -3;

// eMRemapMode (DNA_modifier_enums.h)
const MREMAP_MODE_TOPOLOGY: i64 = (1 << 24) | (1 << 25) | (1 << 26) | (1 << 27); // 0x0F00_0000

const MREMAP_MODE_VERT_NEAREST: i64 = (1 << 24) | (1 << 4) | (1 << 8); // 0x0100_0110
const MREMAP_MODE_VERT_EDGE_NEAREST: i64 = (1 << 24) | (1 << 5) | (1 << 8); // 0x0100_0120
const MREMAP_MODE_VERT_EDGEINTERP_NEAREST: i64 = (1 << 24) | (1 << 5) | (1 << 8) | (1 << 10); // 0x0100_0520
const MREMAP_MODE_VERT_FACE_NEAREST: i64 = (1 << 24) | (1 << 7) | (1 << 8); // 0x0100_0180
const MREMAP_MODE_VERT_POLYINTERP_NEAREST: i64 = (1 << 24) | (1 << 7) | (1 << 8) | (1 << 10); // 0x0100_0580
const MREMAP_MODE_VERT_POLYINTERP_VNORPROJ: i64 = (1 << 24) | (1 << 7) | (1 << 9) | (1 << 10); // 0x0100_0680

const MREMAP_MODE_LOOP_NEAREST_LOOPNOR: i64 =
    (1 << 26) | (1 << 6) | (1 << 4) | (1 << 8) | (1 << 11); // 0x0400_0950
const MREMAP_MODE_LOOP_NEAREST_POLYNOR: i64 =
    (1 << 26) | (1 << 7) | (1 << 4) | (1 << 8) | (1 << 11); // 0x0400_0990
const MREMAP_MODE_LOOP_POLY_NEAREST: i64 = (1 << 26) | (1 << 7) | (1 << 8); // 0x0400_0180
const MREMAP_MODE_LOOP_POLYINTERP_NEAREST: i64 = (1 << 26) | (1 << 7) | (1 << 8) | (1 << 10); // 0x0400_0580
const MREMAP_MODE_LOOP_POLYINTERP_LNORPROJ: i64 = (1 << 26) | (1 << 7) | (1 << 9) | (1 << 10); // 0x0400_0680

const MREMAP_MODE_POLY_NEAREST: i64 = (1 << 27) | (1 << 7) | (1 << 8); // 0x0800_0180
const MREMAP_MODE_POLY_NOR: i64 = (1 << 27) | (1 << 7) | (1 << 11); // 0x0800_0880
const MREMAP_MODE_POLY_POLYINTERP_PNORPROJ: i64 = (1 << 27) | (1 << 7) | (1 << 9) | (1 << 10); // 0x0800_0680

// eCDTMixMode (DNA_modifier_enums.h)
const CDT_MIX_NOMIX: i64 = -1;
const CDT_MIX_TRANSFER: i64 = 0;
const CDT_MIX_REPLACE_ABOVE_THRESHOLD: i64 = 1;
const CDT_MIX_REPLACE_BELOW_THRESHOLD: i64 = 2;
const CDT_MIX_MIX: i64 = 16;
const CDT_MIX_ADD: i64 = 17;
const CDT_MIX_SUB: i64 = 18;
const CDT_MIX_MUL: i64 = 19;

const BONE_SELECTED: i32 = 1 << 0;
const BONE_NO_DEFORM: i32 = 1 << 12;
const POSE_SELECTED: i64 = 1 << 6;

#[derive(Clone, Debug)]
struct Settings {
    source_old: u64,
    data_types: u32,
    vmap_mode: i64,
    lmap_mode: i64,
    pmap_mode: i64,
    max_distance: Option<f64>,
    layers_select_src: [i32; 5],
    layers_select_dst: [i32; 5],
    mix_mode: i64,
    mix_factor: f32,
    defgrp_name: String,
    use_object_transform: bool,
    invert_vgroup: bool,
}

fn decode(raw: Value<'_>) -> Option<Settings> {
    if raw.ty() != "DataTransferModifierData" {
        return None;
    }
    let data_types = raw.int("data_types") as i32 as u32;
    if data_types & !SUPPORTED_DT_TYPES != 0 {
        return None;
    }
    let flags_u32 = raw.int("flags") as i32 as u32;
    if i64::from(flags_u32) & !KNOWN_FLAGS_MASK != 0 {
        return None;
    }
    let map_max_distance = raw.float("map_max_distance");
    let map_ray_radius = raw.float("map_ray_radius");
    let islands_precision = raw.float("islands_precision");
    let mix_factor = raw.float("mix_factor");
    if !map_max_distance.is_finite()
        || !map_ray_radius.is_finite()
        || !islands_precision.is_finite()
        || !mix_factor.is_finite()
    {
        return None;
    }
    let use_max_distance = i64::from(flags_u32) & MOD_DATATRANSFER_MAP_MAXDIST != 0;
    if use_max_distance && map_max_distance < 0.0 {
        return None;
    }
    let mix_mode = raw.int("mix_mode");
    if !matches!(
        mix_mode,
        CDT_MIX_NOMIX
            | CDT_MIX_TRANSFER
            | CDT_MIX_REPLACE_ABOVE_THRESHOLD
            | CDT_MIX_REPLACE_BELOW_THRESHOLD
            | CDT_MIX_MIX
            | CDT_MIX_ADD
            | CDT_MIX_SUB
            | CDT_MIX_MUL
    ) {
        return None;
    }
    let read_arr5 = |name: &str, default: i32| -> [i32; 5] {
        let mut arr = [default; 5];
        if let Some(f) = raw.field(name) {
            for (slot, dst) in arr.iter_mut().enumerate() {
                if let Some(elem) = f.at(slot) {
                    *dst = elem.int("") as i32;
                }
            }
        }
        arr
    };
    let vmap_mode = raw.int("vmap_mode");
    let lmap_mode = raw.int("lmap_mode");
    let pmap_mode = raw.int("pmap_mode");
    if data_types & DT_TYPE_MDEFORMVERT != 0
        && !matches!(
            vmap_mode,
            MREMAP_MODE_TOPOLOGY
                | MREMAP_MODE_VERT_NEAREST
                | MREMAP_MODE_VERT_EDGE_NEAREST
                | MREMAP_MODE_VERT_EDGEINTERP_NEAREST
                | MREMAP_MODE_VERT_FACE_NEAREST
                | MREMAP_MODE_VERT_POLYINTERP_NEAREST
                | MREMAP_MODE_VERT_POLYINTERP_VNORPROJ
        )
    {
        return None;
    }
    if data_types & (DT_TYPE_UV | DT_TYPE_LNOR) != 0
        && !matches!(
            lmap_mode,
            MREMAP_MODE_TOPOLOGY
                | MREMAP_MODE_LOOP_NEAREST_LOOPNOR
                | MREMAP_MODE_LOOP_NEAREST_POLYNOR
                | MREMAP_MODE_LOOP_POLY_NEAREST
                | MREMAP_MODE_LOOP_POLYINTERP_NEAREST
                | MREMAP_MODE_LOOP_POLYINTERP_LNORPROJ
        )
    {
        return None;
    }
    if data_types & (DT_TYPE_SHARP_FACE | DT_TYPE_MPOLY) != 0
        && !matches!(
            pmap_mode,
            MREMAP_MODE_TOPOLOGY
                | MREMAP_MODE_POLY_NEAREST
                | MREMAP_MODE_POLY_NOR
                | MREMAP_MODE_POLY_POLYINTERP_PNORPROJ
        )
    {
        return None;
    }
    Some(Settings {
        source_old: raw.ptr("ob_source"),
        data_types,
        vmap_mode,
        lmap_mode,
        pmap_mode,
        max_distance: use_max_distance.then(|| f64::from(map_max_distance)),
        layers_select_src: read_arr5("layers_select_src", DT_LAYERS_ALL_SRC),
        layers_select_dst: read_arr5("layers_select_dst", DT_LAYERS_NAME_DST),
        mix_mode,
        mix_factor: mix_factor.clamp(0.0, 1.0),
        defgrp_name: raw.string("defgrp_name").to_owned(),
        use_object_transform: i64::from(flags_u32) & MOD_DATATRANSFER_OBSRC_TRANSFORM != 0,
        invert_vgroup: i64::from(flags_u32) & MOD_DATATRANSFER_INVERT_VGROUP != 0,
    })
}

/// SpaceTransform matching Blender's `BLI_SPACE_TRANSFORM_SETUP(&data, ob_dst, ob_src)`.
#[derive(Clone, Copy)]
struct SpaceXform {
    enabled: bool,
    local2target: Mat4,
    dir2target: Mat3,
    normal2local: Mat3,
}

impl SpaceXform {
    fn identity() -> Self {
        Self {
            enabled: false,
            local2target: Mat4::IDENTITY,
            dir2target: Mat3::IDENTITY,
            normal2local: Mat3::IDENTITY,
        }
    }

    fn from_worlds(owner_world: Mat4, target_world: Mat4) -> Option<Self> {
        if !owner_world.is_finite() || !target_world.is_finite() {
            return None;
        }
        if owner_world.determinant() == 0.0 || target_world.determinant() == 0.0 {
            return None;
        }
        let local2target = target_world.inverse() * owner_world;
        if !local2target.is_finite() {
            return None;
        }
        let dir2target = Mat3::from_mat4(local2target);
        // BLI_space_transform_invert_normal multiplies by (Mat3(local2target))^T,
        // which equals ((Mat3(target2local))^-1)^T (exact covector transform).
        let normal2local = dir2target.transpose();
        Some(Self {
            enabled: true,
            local2target,
            dir2target,
            normal2local,
        })
    }

    #[inline]
    fn point_to_src(&self, p: [f32; 3]) -> [f64; 3] {
        let v = if self.enabled {
            self.local2target.transform_point3(Vec3::from(p))
        } else {
            Vec3::from(p)
        };
        [f64::from(v.x), f64::from(v.y), f64::from(v.z)]
    }

    #[inline]
    fn dir_to_src(&self, n: [f32; 3]) -> [f64; 3] {
        let v = if self.enabled {
            (self.dir2target * Vec3::from(n)).normalize_or_zero()
        } else {
            Vec3::from(n).normalize_or_zero()
        };
        [f64::from(v.x), f64::from(v.y), f64::from(v.z)]
    }

    #[inline]
    fn normal_to_dst(&self, n_src: Vec3) -> Vec3 {
        if self.enabled {
            (self.normal2local * n_src).normalize_or_zero()
        } else {
            n_src.normalize_or_zero()
        }
    }
}

fn validate_mesh(m: &Mesh) -> bool {
    if m.positions.iter().flatten().any(|x| !x.is_finite()) {
        return false;
    }
    if m.face_offsets.is_empty() {
        if !m.corner_verts.is_empty() {
            return false;
        }
    } else {
        if m.face_offsets[0] != 0 {
            return false;
        }
        let Some(&last) = m.face_offsets.last() else {
            return false;
        };
        if last < 0 || last as usize != m.corner_verts.len() {
            return false;
        }
        for w in m.face_offsets.windows(2) {
            if w[0] < 0 || w[1] < w[0] || (w[1] - w[0]) < 3 {
                return false;
            }
        }
    }
    let nverts = m.positions.len();
    if m.corner_verts.iter().any(|&v| v < 0 || v as usize >= nverts) {
        return false;
    }
    if m.edges
        .iter()
        .any(|&[a, b]| a < 0 || b < 0 || a as usize >= nverts || b as usize >= nverts)
    {
        return false;
    }
    true
}

/// Remapped source elements for one destination element.
/// Most modes map to 1..=3 elements; inline storage avoids heap allocation per element.
#[derive(Clone, Copy)]
enum RemapEntry {
    None,
    One(usize),
    Two([usize; 2], [f32; 2]),
    Three([usize; 3], [f32; 3]),
}

impl RemapEntry {
    fn as_slices(&self) -> (&[usize], &[f32]) {
        const ONE_W: [f32; 1] = [1.0];
        match self {
            Self::None => (&[], &[]),
            Self::One(idx) => (std::slice::from_ref(idx), &ONE_W),
            Self::Two(idx, w) => (idx, w),
            Self::Three(idx, w) => (idx, w),
        }
    }
}

#[derive(Clone, Copy)]
struct SrcTri {
    verts: [usize; 3],
    corners: [usize; 3],
    face: usize,
}

struct SrcSurface {
    positions_f64: Vec<[f64; 3]>,
    tris: Vec<SrcTri>,
    bvh: TriBvh,
}

impl SrcSurface {
    fn build(mesh: &Mesh) -> Option<Self> {
        let positions_f64: Vec<[f64; 3]> = mesh
            .positions
            .iter()
            .map(|&p| [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])])
            .collect();
        let mut tris = Vec::new();
        let mut tri_indices = Vec::new();
        let mut local = Vec::new();
        let mut exact = true;
        for face in 0..mesh.face_count() {
            let start = mesh.face_offsets[face] as usize;
            let end = mesh.face_offsets[face + 1] as usize;
            let verts = &mesh.corner_verts[start..end];
            local.clear();
            let mut done = false;
            if exact {
                if super::super::geometry::corner_tris::corner_tris(
                    verts.len(),
                    |i| mesh.positions[verts[i] as usize],
                    &mut local,
                ) {
                    done = true;
                } else {
                    exact = false;
                }
            }
            if !done {
                crate::triangulate::triangles(
                    verts.len(),
                    |i| mesh.positions[verts[i] as usize],
                    &mut local,
                )
                .ok()?;
            }
            for t in &local {
                let v0 = verts[t[0]] as usize;
                let v1 = verts[t[1]] as usize;
                let v2 = verts[t[2]] as usize;
                if v0 == v1 || v1 == v2 || v0 == v2 {
                    continue;
                }
                tris.push(SrcTri {
                    verts: [v0, v1, v2],
                    corners: [start + t[0], start + t[1], start + t[2]],
                    face,
                });
                tri_indices.push([v0 as u32, v1 as u32, v2 as u32]);
            }
        }
        let bvh = TriBvh::build(&positions_f64, &tri_indices);
        Some(Self {
            positions_f64,
            tris,
            bvh,
        })
    }

    fn closest(&self, p: [f64; 3], max_dist: Option<f64>) -> Option<(SrcTri, PointHit)> {
        let hit = self.bvh.closest_point(p)?;
        if let Some(limit) = max_dist
            && hit.distance > limit
        {
            return None;
        }
        let tri = *self.tris.get(hit.triangle as usize)?;
        Some((tri, hit))
    }

    /// Bidirectional raycast (`+dir` and `-dir`) matching `mesh_remap_bvhtree_query_raycast`.
    fn raycast_bidir(
        &self,
        origin: [f64; 3],
        dir: [f64; 3],
        max_dist: Option<f64>,
    ) -> Option<(SrcTri, RayHit)> {
        let len_sq = dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2];
        if !len_sq.is_finite() || len_sq <= 1e-24 {
            return None;
        }
        let inv_len = 1.0 / len_sq.sqrt();
        let unit = [dir[0] * inv_len, dir[1] * inv_len, dir[2] * inv_len];
        let limit = max_dist.unwrap_or(f64::INFINITY);
        let pos_hit = self.bvh.raycast(origin, unit, limit);
        let neg_limit = pos_hit.map_or(limit, |h| h.t);
        let neg_hit = self
            .bvh
            .raycast(origin, [-unit[0], -unit[1], -unit[2]], neg_limit);
        let chosen = match (pos_hit, neg_hit) {
            (Some(p), Some(n)) => {
                if n.t < p.t {
                    n
                } else {
                    p
                }
            }
            (Some(p), None) => p,
            (None, Some(n)) => n,
            (None, None) => return None,
        };
        if chosen.t > limit {
            return None;
        }
        let tri = *self.tris.get(chosen.triangle as usize)?;
        Some((tri, chosen))
    }

    fn barycentric(&self, tri: &SrcTri, p: [f64; 3]) -> [f32; 3] {
        clamped_barycentric(
            p,
            self.positions_f64[tri.verts[0]],
            self.positions_f64[tri.verts[1]],
            self.positions_f64[tri.verts[2]],
        )
    }
}

/// Exact clamped barycentric coordinates `(w0, w1, w2)` in `[0, 1]` with `w0 + w1 + w2 == 1`.
fn clamped_barycentric(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> [f32; 3] {
    let sub3 = |u: [f64; 3], v: [f64; 3]| [u[0] - v[0], u[1] - v[1], u[2] - v[2]];
    let dot3 = |u: [f64; 3], v: [f64; 3]| u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    let cross3 = |u: [f64; 3], v: [f64; 3]| {
        [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ]
    };

    let ab = sub3(b, a);
    let ac = sub3(c, a);
    let ap = sub3(p, a);
    let n = cross3(ab, ac);
    let nn = dot3(n, n);
    let wide = nn > 1e-12 * dot3(ab, ab) * dot3(ac, ac);

    if wide {
        let d1 = dot3(ab, ap);
        let d2 = dot3(ac, ap);
        if d1 <= 0.0 && d2 <= 0.0 {
            return [1.0, 0.0, 0.0];
        }
        let bp = sub3(p, b);
        let d3 = dot3(ab, bp);
        let d4 = dot3(ac, bp);
        if d3 >= 0.0 && d4 <= d3 {
            return [0.0, 1.0, 0.0];
        }
        let cp = sub3(p, c);
        let d5 = dot3(ab, cp);
        let d6 = dot3(ac, cp);
        if d6 >= 0.0 && d5 <= d6 {
            return [0.0, 0.0, 1.0];
        }
        let vc = d1 * d4 - d3 * d2;
        if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 && (d1 - d3) > 0.0 {
            let v = (d1 / (d1 - d3)).clamp(0.0, 1.0) as f32;
            return [1.0 - v, v, 0.0];
        }
        let vb = d5 * d2 - d1 * d6;
        if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 && (d2 - d6) > 0.0 {
            let w = (d2 / (d2 - d6)).clamp(0.0, 1.0) as f32;
            return [1.0 - w, 0.0, w];
        }
        let va = d3 * d6 - d5 * d4;
        let edge_bc = (d4 - d3) + (d5 - d6);
        if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 && edge_bc > 0.0 {
            let w = ((d4 - d3) / edge_bc).clamp(0.0, 1.0) as f32;
            return [0.0, 1.0 - w, w];
        }
        let denom = va + vb + vc;
        if denom > 0.0 && denom.is_finite() {
            let mut v = (vb / denom).clamp(0.0, 1.0);
            let mut w = (vc / denom).clamp(0.0, 1.0);
            if v + w > 1.0 {
                let s = v + w;
                v /= s;
                w /= s;
            }
            let u = (1.0 - v - w).clamp(0.0, 1.0);
            return [u as f32, v as f32, w as f32];
        }
    }

    // Thin or collinear triangle fallback: project onto the closest edge.
    let seg_proj = |s: [f64; 3], e: [f64; 3]| -> (f64, f64) {
        let se = sub3(e, s);
        let l2 = dot3(se, se);
        let t = if l2 > 0.0 {
            (dot3(sub3(p, s), se) / l2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let q = [s[0] + se[0] * t, s[1] + se[1] * t, s[2] + se[2] * t];
        let dq = sub3(p, q);
        (dot3(dq, dq), t)
    };
    let (dab, tab) = seg_proj(a, b);
    let (dbc, tbc) = seg_proj(b, c);
    let (dca, tca) = seg_proj(c, a);
    if dab <= dbc && dab <= dca {
        let t = tab as f32;
        [1.0 - t, t, 0.0]
    } else if dbc <= dca {
        let t = tbc as f32;
        [0.0, 1.0 - t, t]
    } else {
        let t = tca as f32;
        [t, 0.0, 1.0 - t]
    }
}

// Fast AABB BVH over 3D points for O(log V) nearest-vertex lookups.
const POINT_LEAF: usize = 8;

#[derive(Clone, Copy)]
struct BoxNode {
    min: [f64; 3],
    max: [f64; 3],
    first: u32,
    second: u32,
    leaf: bool,
}

struct PointBvh {
    order: Vec<usize>,
    pts: Vec<[f64; 3]>,
    nodes: Vec<BoxNode>,
}

impl PointBvh {
    fn build(positions: &[[f32; 3]]) -> Self {
        let pts: Vec<[f64; 3]> = positions
            .iter()
            .map(|&p| [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])])
            .collect();
        let mut order: Vec<usize> = (0..pts.len()).collect();
        let mut nodes = Vec::new();
        if !pts.is_empty() {
            Self::split_node(&mut nodes, &mut order, 0, pts.len(), &pts);
        }
        Self { order, pts, nodes }
    }

    fn split_node(
        nodes: &mut Vec<BoxNode>,
        order: &mut [usize],
        start: usize,
        end: usize,
        pts: &[[f64; 3]],
    ) -> u32 {
        let mut min = [f64::INFINITY; 3];
        let mut max = [f64::NEG_INFINITY; 3];
        for &idx in &order[start..end] {
            let p = pts[idx];
            for k in 0..3 {
                min[k] = min[k].min(p[k]);
                max[k] = max[k].max(p[k]);
            }
        }
        let slot = nodes.len() as u32;
        nodes.push(BoxNode {
            min,
            max,
            first: start as u32,
            second: end as u32,
            leaf: true,
        });
        if end - start > POINT_LEAF {
            let ext = [max[0] - min[0], max[1] - min[1], max[2] - min[2]];
            let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
                0
            } else if ext[1] >= ext[2] {
                1
            } else {
                2
            };
            let mid = start + (end - start) / 2;
            order[start..end].select_nth_unstable_by(mid - start, |&a, &b| {
                pts[a][axis]
                    .total_cmp(&pts[b][axis])
                    .then_with(|| a.cmp(&b))
            });
            let left = Self::split_node(nodes, order, start, mid, pts);
            let right = Self::split_node(nodes, order, mid, end, pts);
            nodes[slot as usize].first = left;
            nodes[slot as usize].second = right;
            nodes[slot as usize].leaf = false;
        }
        slot
    }

    fn nearest(&self, query: [f64; 3], max_dist: Option<f64>) -> Option<(usize, f64)> {
        let root = self.nodes.first()?;
        let mut best_d2 = max_dist.map_or(f64::INFINITY, |d| d * d);
        let mut best_idx = usize::MAX;
        let root_d2 = aabb_dist2(query, root.min, root.max);
        if root_d2 > best_d2 {
            return None;
        }
        let mut stack = vec![(0u32, root_d2)];
        while let Some((node_idx, bound_d2)) = stack.pop() {
            if bound_d2 > best_d2 {
                continue;
            }
            let node = &self.nodes[node_idx as usize];
            if node.leaf {
                for &v_idx in &self.order[node.first as usize..node.second as usize] {
                    let p = self.pts[v_idx];
                    let dx = query[0] - p[0];
                    let dy = query[1] - p[1];
                    let dz = query[2] - p[2];
                    let d2 = dx * dx + dy * dy + dz * dz;
                    if d2 < best_d2 || (d2 == best_d2 && v_idx < best_idx) {
                        best_d2 = d2;
                        best_idx = v_idx;
                    }
                }
            } else {
                let c0 = node.first;
                let c1 = node.second;
                let d0 = aabb_dist2(query, self.nodes[c0 as usize].min, self.nodes[c0 as usize].max);
                let d1 = aabb_dist2(query, self.nodes[c1 as usize].min, self.nodes[c1 as usize].max);
                if d0 <= d1 {
                    if d1 <= best_d2 {
                        stack.push((c1, d1));
                    }
                    if d0 <= best_d2 {
                        stack.push((c0, d0));
                    }
                } else {
                    if d0 <= best_d2 {
                        stack.push((c0, d0));
                    }
                    if d1 <= best_d2 {
                        stack.push((c1, d1));
                    }
                }
            }
        }
        (best_idx != usize::MAX).then(|| (best_idx, best_d2.sqrt()))
    }
}

struct EdgeBvh {
    edges: Vec<[usize; 2]>,
    pts: Vec<[f64; 3]>,
    order: Vec<usize>,
    nodes: Vec<BoxNode>,
}

impl EdgeBvh {
    fn build(mesh: &Mesh) -> Self {
        let pts: Vec<[f64; 3]> = mesh
            .positions
            .iter()
            .map(|&p| [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])])
            .collect();
        let edges: Vec<[usize; 2]> = if !mesh.edges.is_empty() {
            mesh.edges
                .iter()
                .map(|&[a, b]| [a as usize, b as usize])
                .collect()
        } else {
            let mut seen = HashSet::new();
            let mut out = Vec::new();
            for w in mesh.face_offsets.windows(2) {
                let (s, e) = (w[0] as usize, w[1] as usize);
                for c in s..e {
                    let a = mesh.corner_verts[c] as usize;
                    let b = mesh.corner_verts[if c + 1 == e { s } else { c + 1 }] as usize;
                    let key = (a.min(b), a.max(b));
                    if seen.insert(key) {
                        out.push([a, b]);
                    }
                }
            }
            out
        };
        let mut order: Vec<usize> = (0..edges.len()).collect();
        let mut nodes = Vec::new();
        if !edges.is_empty() {
            Self::split_node(&mut nodes, &mut order, 0, edges.len(), &edges, &pts);
        }
        Self {
            edges,
            pts,
            order,
            nodes,
        }
    }

    fn split_node(
        nodes: &mut Vec<BoxNode>,
        order: &mut [usize],
        start: usize,
        end: usize,
        edges: &[[usize; 2]],
        pts: &[[f64; 3]],
    ) -> u32 {
        let mut min = [f64::INFINITY; 3];
        let mut max = [f64::NEG_INFINITY; 3];
        let mut cmin = [f64::INFINITY; 3];
        let mut cmax = [f64::NEG_INFINITY; 3];
        for &eidx in &order[start..end] {
            let [a, b] = edges[eidx];
            let (pa, pb) = (pts[a], pts[b]);
            for k in 0..3 {
                min[k] = min[k].min(pa[k].min(pb[k]));
                max[k] = max[k].max(pa[k].max(pb[k]));
                let mid_k = 0.5 * (pa[k] + pb[k]);
                cmin[k] = cmin[k].min(mid_k);
                cmax[k] = cmax[k].max(mid_k);
            }
        }
        let slot = nodes.len() as u32;
        nodes.push(BoxNode {
            min,
            max,
            first: start as u32,
            second: end as u32,
            leaf: true,
        });
        if end - start > POINT_LEAF {
            let ext = [cmax[0] - cmin[0], cmax[1] - cmin[1], cmax[2] - cmin[2]];
            let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
                0
            } else if ext[1] >= ext[2] {
                1
            } else {
                2
            };
            let mid = start + (end - start) / 2;
            order[start..end].select_nth_unstable_by(mid - start, |&a, &b| {
                let ma = 0.5 * (pts[edges[a][0]][axis] + pts[edges[a][1]][axis]);
                let mb = 0.5 * (pts[edges[b][0]][axis] + pts[edges[b][1]][axis]);
                ma.total_cmp(&mb).then_with(|| a.cmp(&b))
            });
            let left = Self::split_node(nodes, order, start, mid, edges, pts);
            let right = Self::split_node(nodes, order, mid, end, edges, pts);
            nodes[slot as usize].first = left;
            nodes[slot as usize].second = right;
            nodes[slot as usize].leaf = false;
        }
        slot
    }

    fn nearest(&self, query: [f64; 3], max_dist: Option<f64>) -> Option<([usize; 2], f32)> {
        let root = self.nodes.first()?;
        let mut best_d2 = max_dist.map_or(f64::INFINITY, |d| d * d);
        let mut best_e = usize::MAX;
        let mut best_t = 0.0f64;
        let root_d2 = aabb_dist2(query, root.min, root.max);
        if root_d2 > best_d2 {
            return None;
        }
        let mut stack = vec![(0u32, root_d2)];
        while let Some((node_idx, bound_d2)) = stack.pop() {
            if bound_d2 > best_d2 {
                continue;
            }
            let node = &self.nodes[node_idx as usize];
            if node.leaf {
                for &e_idx in &self.order[node.first as usize..node.second as usize] {
                    let [a, b] = self.edges[e_idx];
                    let (pa, pb) = (self.pts[a], self.pts[b]);
                    let ab = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
                    let l2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
                    let t = if l2 > 0.0 {
                        (((query[0] - pa[0]) * ab[0]
                            + (query[1] - pa[1]) * ab[1]
                            + (query[2] - pa[2]) * ab[2])
                            / l2)
                            .clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let dx = query[0] - (pa[0] + ab[0] * t);
                    let dy = query[1] - (pa[1] + ab[1] * t);
                    let dz = query[2] - (pa[2] + ab[2] * t);
                    let d2 = dx * dx + dy * dy + dz * dz;
                    if d2 < best_d2 || (d2 == best_d2 && e_idx < best_e) {
                        best_d2 = d2;
                        best_e = e_idx;
                        best_t = t;
                    }
                }
            } else {
                let c0 = node.first;
                let c1 = node.second;
                let d0 = aabb_dist2(query, self.nodes[c0 as usize].min, self.nodes[c0 as usize].max);
                let d1 = aabb_dist2(query, self.nodes[c1 as usize].min, self.nodes[c1 as usize].max);
                if d0 <= d1 {
                    if d1 <= best_d2 {
                        stack.push((c1, d1));
                    }
                    if d0 <= best_d2 {
                        stack.push((c0, d0));
                    }
                } else {
                    if d0 <= best_d2 {
                        stack.push((c0, d0));
                    }
                    if d1 <= best_d2 {
                        stack.push((c1, d1));
                    }
                }
            }
        }
        (best_e != usize::MAX).then(|| (self.edges[best_e], best_t as f32))
    }
}

#[inline]
fn aabb_dist2(p: [f64; 3], min: [f64; 3], max: [f64; 3]) -> f64 {
    let mut sum = 0.0;
    for k in 0..3 {
        let d = (min[k] - p[k]).max(p[k] - max[k]).max(0.0);
        sum += d * d;
    }
    sum
}

fn corner_angle(dot: f32) -> f32 {
    use std::f32::consts::{FRAC_PI_2, PI};
    let m = 1.0 - (1.0 - dot.abs().min(1.0));
    let angle =
        (1.0 - m).sqrt() * (FRAC_PI_2 + m * (-0.213_300_99 + m * (0.077_980_48 - m * 0.021_640_95)));
    if dot < 0.0 { PI - angle } else { angle }
}

fn compute_vertex_normals(mesh: &Mesh, face_normals: &[[f32; 3]]) -> Vec<[f32; 3]> {
    if mesh.normals.len() == mesh.positions.len() {
        return mesh.normals.clone();
    }
    let mut sums = vec![Vec3::ZERO; mesh.positions.len()];
    let mut used = vec![false; mesh.positions.len()];
    for (face, pair) in mesh.face_offsets.windows(2).enumerate() {
        let start = pair[0] as usize;
        let end = pair[1] as usize;
        let verts = &mesh.corner_verts[start..end];
        let fnor = Vec3::from(face_normals[face]);
        for (i, &vertex) in verts.iter().enumerate() {
            let idx = vertex as usize;
            let p = Vec3::from(mesh.positions[idx]);
            let prev = Vec3::from(mesh.positions[verts[(i + verts.len() - 1) % verts.len()] as usize]);
            let next = Vec3::from(mesh.positions[verts[(i + 1) % verts.len()] as usize]);
            let d_prev = (prev - p).normalize_or_zero();
            let d_next = (next - p).normalize_or_zero();
            let angle = corner_angle(d_prev.dot(d_next));
            used[idx] = true;
            sums[idx] += fnor * angle;
        }
    }
    sums.into_iter()
        .zip(used)
        .enumerate()
        .map(|(idx, (sum, is_used))| {
            let n = if is_used {
                sum.normalize_or_zero()
            } else {
                Vec3::from(mesh.positions[idx]).normalize_or_zero()
            };
            if n.length_squared() > 0.0 {
                n.to_array()
            } else {
                [0.0, 0.0, 1.0]
            }
        })
        .collect()
}

/// Resolve accurate face-corner normals for a mesh, respecting custom normals,
/// `sharp_face`, and `sharp_edge` fans.
fn compute_corner_normals(mesh: &Mesh, face_normals: &[[f32; 3]]) -> Option<Vec<[f32; 3]>> {
    let corners = mesh.corner_verts.len();
    let faces = mesh.face_count();
    if corners == 0 {
        return Some(Vec::new());
    }
    if let Some(custom) = mesh.custom_normals.as_ref() {
        match custom {
            CustomNormals::Float(MeshDomain::Corner, values) if values.len() == corners => {
                let mut out = Vec::with_capacity(corners);
                for (f, w) in mesh.face_offsets.windows(2).enumerate() {
                    let fallback = Vec3::from(face_normals[f]);
                    for &raw_n in &values[(w[0] as usize)..(w[1] as usize)] {
                        let v = Vec3::from(raw_n).normalize_or_zero();
                        out.push(if v.length_squared() > 0.0 {
                            v.to_array()
                        } else {
                            fallback.to_array()
                        });
                    }
                }
                return Some(out);
            }
            CustomNormals::Float(MeshDomain::Face, values) if values.len() == faces => {
                let mut out = vec![[0.0; 3]; corners];
                for (f, w) in mesh.face_offsets.windows(2).enumerate() {
                    let v = Vec3::from(values[f]).normalize_or_zero();
                    let n = if v.length_squared() > 0.0 {
                        v.to_array()
                    } else {
                        face_normals[f]
                    };
                    out[(w[0] as usize)..(w[1] as usize)].fill(n);
                }
                return Some(out);
            }
            CustomNormals::Float(MeshDomain::Point, values)
                if values.len() == mesh.positions.len() =>
            {
                let mut out = Vec::with_capacity(corners);
                for &v_idx in &mesh.corner_verts {
                    let v = Vec3::from(values[v_idx as usize]).normalize_or_zero();
                    out.push(if v.length_squared() > 0.0 {
                        v.to_array()
                    } else {
                        [0.0, 0.0, 1.0]
                    });
                }
                return Some(out);
            }
            CustomNormals::Encoded(MeshDomain::Corner, pairs) if pairs.len() == corners => {
                if pairs.iter().any(|p| *p != [0, 0]) {
                    return fan_normals_ensured(mesh, face_normals, Some(pairs));
                }
            }
            CustomNormals::Encoded(_, pairs) if pairs.iter().all(|p| *p == [0, 0]) => {}
            _ => return None,
        }
    }

    let any_flat = (0..faces).any(|f| mesh.sharp_face.get(f).copied().unwrap_or(false));
    let any_smooth = (0..faces).any(|f| !mesh.sharp_face.get(f).copied().unwrap_or(false));
    if any_flat && !any_smooth {
        let mut out = vec![[0.0; 3]; corners];
        for (f, w) in mesh.face_offsets.windows(2).enumerate() {
            out[(w[0] as usize)..(w[1] as usize)].fill(face_normals[f]);
        }
        return Some(out);
    }
    if mesh.sharp_edge.contains(&true) || any_flat {
        return fan_normals_ensured(mesh, face_normals, None);
    }
    let vnormals = compute_vertex_normals(mesh, face_normals);
    Some(
        mesh.corner_verts
            .iter()
            .map(|&v| vnormals[v as usize])
            .collect(),
    )
}

fn fan_normals_ensured(
    mesh: &Mesh,
    face_normals: &[[f32; 3]],
    pairs: Option<&[[i16; 2]]>,
) -> Option<Vec<[f32; 3]>> {
    if mesh.corner_edges.len() == mesh.corner_verts.len() {
        return super::super::geometry::fan_normals(mesh, face_normals, pairs).ok();
    }
    let mut tmp = Mesh {
        positions: mesh.positions.clone(),
        edges: mesh.edges.clone(),
        corner_verts: mesh.corner_verts.clone(),
        corner_edges: mesh.corner_edges.clone(),
        face_offsets: mesh.face_offsets.clone(),
        sharp_face: mesh.sharp_face.clone(),
        sharp_edge: mesh.sharp_edge.clone(),
        ..Mesh::default()
    };
    super::stack_geometry::edges(&mut tmp).ok()?;
    super::super::geometry::fan_normals(&tmp, face_normals, pairs).ok()
}

fn face_center(positions: &[[f32; 3]], verts: &[i32]) -> [f32; 3] {
    if verts.is_empty() {
        return [0.0; 3];
    }
    let mut sum = Vec3::ZERO;
    for &v in verts {
        sum += Vec3::from(positions[v as usize]);
    }
    (sum / (verts.len() as f32)).to_array()
}

// Build vertex remap table (`BKE_mesh_remap_calc_verts_from_mesh`).
fn remap_vertices(
    mode: i64,
    xform: &SpaceXform,
    max_dist: Option<f64>,
    dst: &Mesh,
    src: &Mesh,
    src_surface: Option<&SrcSurface>,
) -> Vec<RemapEntry> {
    let dst_n = dst.positions.len();
    let src_n = src.positions.len();
    let mut out = vec![RemapEntry::None; dst_n];
    if dst_n == 0 || src_n == 0 {
        return out;
    }
    match mode {
        MREMAP_MODE_TOPOLOGY => {
            if dst_n == src_n {
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = RemapEntry::One(i);
                }
            }
        }
        MREMAP_MODE_VERT_NEAREST => {
            let bvh = PointBvh::build(&src.positions);
            for (i, &p) in dst.positions.iter().enumerate() {
                let q = xform.point_to_src(p);
                if let Some((idx, _)) = bvh.nearest(q, max_dist) {
                    out[i] = RemapEntry::One(idx);
                }
            }
        }
        MREMAP_MODE_VERT_EDGE_NEAREST | MREMAP_MODE_VERT_EDGEINTERP_NEAREST => {
            let ebvh = EdgeBvh::build(src);
            if ebvh.edges.is_empty() {
                return out;
            }
            for (i, &p) in dst.positions.iter().enumerate() {
                let q = xform.point_to_src(p);
                if let Some(([v0, v1], t)) = ebvh.nearest(q, max_dist) {
                    if mode == MREMAP_MODE_VERT_EDGE_NEAREST {
                        out[i] = RemapEntry::One(if t > 0.5 { v1 } else { v0 });
                    } else {
                        out[i] = RemapEntry::Two([v0, v1], [1.0 - t, t]);
                    }
                }
            }
        }
        MREMAP_MODE_VERT_FACE_NEAREST => {
            let Some(surface) = src_surface else {
                return out;
            };
            if src.face_count() == 0 {
                return out;
            }
            for (i, &p) in dst.positions.iter().enumerate() {
                let q = xform.point_to_src(p);
                if let Some((tri, hit)) = surface.closest(q, max_dist) {
                    let start = src.face_offsets[tri.face] as usize;
                    let end = src.face_offsets[tri.face + 1] as usize;
                    let mut best_v = tri.verts[0];
                    let mut best_d2 = f64::INFINITY;
                    for &cv in &src.corner_verts[start..end] {
                        let vp = surface.positions_f64[cv as usize];
                        let dx = hit.point[0] - vp[0];
                        let dy = hit.point[1] - vp[1];
                        let dz = hit.point[2] - vp[2];
                        let d2 = dx * dx + dy * dy + dz * dz;
                        if d2 < best_d2 {
                            best_d2 = d2;
                            best_v = cv as usize;
                        }
                    }
                    out[i] = RemapEntry::One(best_v);
                }
            }
        }
        MREMAP_MODE_VERT_POLYINTERP_NEAREST => {
            let Some(surface) = src_surface else {
                return out;
            };
            if src.face_count() == 0 {
                return out;
            }
            for (i, &p) in dst.positions.iter().enumerate() {
                let q = xform.point_to_src(p);
                if let Some((tri, hit)) = surface.closest(q, max_dist) {
                    let w = surface.barycentric(&tri, hit.point);
                    out[i] = RemapEntry::Three(tri.verts, w);
                }
            }
        }
        MREMAP_MODE_VERT_POLYINTERP_VNORPROJ => {
            let Some(surface) = src_surface else {
                return out;
            };
            if src.face_count() == 0 {
                return out;
            }
            let dst_fnors = super::super::geometry::face_normals(dst, 1);
            let dst_vnors = compute_vertex_normals(dst, &dst_fnors);
            for (i, &p) in dst.positions.iter().enumerate() {
                let origin = xform.point_to_src(p);
                let dir = xform.dir_to_src(dst_vnors[i]);
                if let Some((tri, hit)) = surface.raycast_bidir(origin, dir, max_dist) {
                    let w = surface.barycentric(&tri, hit.point);
                    out[i] = RemapEntry::Three(tri.verts, w);
                }
            }
        }
        _ => {}
    }
    out
}

// Build loop/corner remap table (`BKE_mesh_remap_calc_loops_from_mesh`).
#[allow(clippy::too_many_arguments)]
fn remap_loops(
    mode: i64,
    xform: &SpaceXform,
    max_dist: Option<f64>,
    dst: &Mesh,
    src: &Mesh,
    src_surface: Option<&SrcSurface>,
    src_fnors: &[[f32; 3]],
    src_lnors: Option<&[[f32; 3]]>,
    dst_fnors: &[[f32; 3]],
    dst_lnors: Option<&[[f32; 3]]>,
) -> Vec<RemapEntry> {
    let dst_n = dst.corner_verts.len();
    let src_n = src.corner_verts.len();
    let mut out = vec![RemapEntry::None; dst_n];
    if dst_n == 0 || src_n == 0 {
        return out;
    }
    match mode {
        MREMAP_MODE_TOPOLOGY => {
            if dst_n == src_n {
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = RemapEntry::One(i);
                }
            }
        }
        MREMAP_MODE_LOOP_NEAREST_POLYNOR | MREMAP_MODE_LOOP_NEAREST_LOOPNOR => {
            let pbvh = PointBvh::build(&src.positions);
            let src_faces = src.face_count();
            let mut src_face_of_corner = vec![0usize; src_n];
            let mut vert_to_corners = vec![Vec::<usize>::new(); src.positions.len()];
            let mut vert_to_faces = vec![Vec::<usize>::new(); src.positions.len()];
            let mut src_face_centers = Vec::with_capacity(src_faces);
            for f in 0..src_faces {
                let s = src.face_offsets[f] as usize;
                let e = src.face_offsets[f + 1] as usize;
                src_face_of_corner[s..e].fill(f);
                src_face_centers.push(face_center(&src.positions, &src.corner_verts[s..e]));
                for (c, &cv) in src.corner_verts.iter().enumerate().take(e).skip(s) {
                    let v = cv as usize;
                    vert_to_corners[v].push(c);
                    if vert_to_faces[v].last().copied() != Some(f) {
                        vert_to_faces[v].push(f);
                    }
                }
            }
            for (f_dst, &dst_fnor) in dst_fnors.iter().enumerate().take(dst.face_count()) {
                let s_dst = dst.face_offsets[f_dst] as usize;
                let e_dst = dst.face_offsets[f_dst + 1] as usize;
                let pnor_dst_src = {
                    let d = xform.dir_to_src(dst_fnor);
                    Vec3::new(d[0] as f32, d[1] as f32, d[2] as f32)
                };
                let mut pcent_dst_in_src: Option<Vec3> = None;
                for c_dst in s_dst..e_dst {
                    let v_dst = dst.corner_verts[c_dst] as usize;
                    let q = xform.point_to_src(dst.positions[v_dst]);
                    let Some((v_src, _)) = pbvh.nearest(q, max_dist) else {
                        continue;
                    };
                    if mode == MREMAP_MODE_LOOP_NEAREST_LOOPNOR {
                        let Some(slnors) = src_lnors else {
                            continue;
                        };
                        let Some(dlnors) = dst_lnors else {
                            continue;
                        };
                        let d = xform.dir_to_src(dlnors[c_dst]);
                        let lnor_dst_src = Vec3::new(d[0] as f32, d[1] as f32, d[2] as f32);
                        let mut best_dot = -2.0f32;
                        let mut best_d2 = f32::INFINITY;
                        let mut best_c = None;
                        for &c_src in &vert_to_corners[v_src] {
                            let dot = Vec3::from(slnors[c_src]).dot(lnor_dst_src);
                            if dot > best_dot - 1e-6 {
                                let pcent = *pcent_dst_in_src.get_or_insert_with(|| {
                                    let fc =
                                        face_center(&dst.positions, &dst.corner_verts[s_dst..e_dst]);
                                    let p64 = xform.point_to_src(fc);
                                    Vec3::new(p64[0] as f32, p64[1] as f32, p64[2] as f32)
                                });
                                let f_src = src_face_of_corner[c_src];
                                let d2 = pcent.distance_squared(Vec3::from(src_face_centers[f_src]));
                                if dot > best_dot + 1e-6 || d2 < best_d2 {
                                    best_dot = dot;
                                    best_d2 = d2;
                                    best_c = Some(c_src);
                                }
                            }
                        }
                        if let Some(chosen) = best_c {
                            out[c_dst] = RemapEntry::One(chosen);
                        }
                    } else {
                        let mut best_dot = -2.0f32;
                        let mut best_d2 = f32::INFINITY;
                        let mut best_f = None;
                        for &f_src in &vert_to_faces[v_src] {
                            let dot = Vec3::from(src_fnors[f_src]).dot(pnor_dst_src);
                            if dot > best_dot - 1e-6 {
                                let pcent = *pcent_dst_in_src.get_or_insert_with(|| {
                                    let fc =
                                        face_center(&dst.positions, &dst.corner_verts[s_dst..e_dst]);
                                    let p64 = xform.point_to_src(fc);
                                    Vec3::new(p64[0] as f32, p64[1] as f32, p64[2] as f32)
                                });
                                let d2 = pcent.distance_squared(Vec3::from(src_face_centers[f_src]));
                                if dot > best_dot + 1e-6 || d2 < best_d2 {
                                    best_dot = dot;
                                    best_d2 = d2;
                                    best_f = Some(f_src);
                                }
                            }
                        }
                        if let Some(f_src) = best_f {
                            let fs = src.face_offsets[f_src] as usize;
                            let fe = src.face_offsets[f_src + 1] as usize;
                            if let Some(c_src) =
                                (fs..fe).find(|&c| src.corner_verts[c] as usize == v_src)
                            {
                                out[c_dst] = RemapEntry::One(c_src);
                            }
                        }
                    }
                }
            }
        }
        MREMAP_MODE_LOOP_POLY_NEAREST => {
            let Some(surface) = src_surface else {
                return out;
            };
            for (c_dst, &v_dst) in dst.corner_verts.iter().enumerate() {
                let q = xform.point_to_src(dst.positions[v_dst as usize]);
                if let Some((tri, hit)) = surface.closest(q, max_dist) {
                    let fs = src.face_offsets[tri.face] as usize;
                    let fe = src.face_offsets[tri.face + 1] as usize;
                    let mut best_c = tri.corners[0];
                    let mut best_d2 = f64::INFINITY;
                    for c_src in fs..fe {
                        let vp = surface.positions_f64[src.corner_verts[c_src] as usize];
                        let dx = hit.point[0] - vp[0];
                        let dy = hit.point[1] - vp[1];
                        let dz = hit.point[2] - vp[2];
                        let d2 = dx * dx + dy * dy + dz * dz;
                        if d2 < best_d2 {
                            best_d2 = d2;
                            best_c = c_src;
                        }
                    }
                    out[c_dst] = RemapEntry::One(best_c);
                }
            }
        }
        MREMAP_MODE_LOOP_POLYINTERP_NEAREST => {
            let Some(surface) = src_surface else {
                return out;
            };
            for (c_dst, &v_dst) in dst.corner_verts.iter().enumerate() {
                let q = xform.point_to_src(dst.positions[v_dst as usize]);
                if let Some((tri, hit)) = surface.closest(q, max_dist) {
                    let w = surface.barycentric(&tri, hit.point);
                    out[c_dst] = RemapEntry::Three(tri.corners, w);
                }
            }
        }
        MREMAP_MODE_LOOP_POLYINTERP_LNORPROJ => {
            let Some(surface) = src_surface else {
                return out;
            };
            let Some(dlnors) = dst_lnors else {
                return out;
            };
            for (c_dst, &v_dst) in dst.corner_verts.iter().enumerate() {
                let origin = xform.point_to_src(dst.positions[v_dst as usize]);
                let dir = xform.dir_to_src(dlnors[c_dst]);
                if let Some((tri, hit)) = surface.raycast_bidir(origin, dir, max_dist) {
                    let w = surface.barycentric(&tri, hit.point);
                    out[c_dst] = RemapEntry::Three(tri.corners, w);
                }
            }
        }
        _ => {}
    }
    out
}

// Build polygon/face remap table (`BKE_mesh_remap_calc_faces_from_mesh`).
fn remap_polys(
    mode: i64,
    xform: &SpaceXform,
    max_dist: Option<f64>,
    dst: &Mesh,
    src: &Mesh,
    src_surface: Option<&SrcSurface>,
    dst_fnors: &[[f32; 3]],
) -> Vec<RemapEntry> {
    let dst_faces = dst.face_count();
    let src_faces = src.face_count();
    let mut out = vec![RemapEntry::None; dst_faces];
    if dst_faces == 0 || src_faces == 0 {
        return out;
    }
    match mode {
        MREMAP_MODE_TOPOLOGY => {
            if dst_faces == src_faces {
                for (f, slot) in out.iter_mut().enumerate() {
                    *slot = RemapEntry::One(f);
                }
            }
        }
        MREMAP_MODE_POLY_NEAREST => {
            let Some(surface) = src_surface else {
                return out;
            };
            for (f_dst, slot) in out.iter_mut().enumerate() {
                let s = dst.face_offsets[f_dst] as usize;
                let e = dst.face_offsets[f_dst + 1] as usize;
                let fc = face_center(&dst.positions, &dst.corner_verts[s..e]);
                let q = xform.point_to_src(fc);
                if let Some((tri, _)) = surface.closest(q, max_dist) {
                    *slot = RemapEntry::One(tri.face);
                }
            }
        }
        MREMAP_MODE_POLY_NOR | MREMAP_MODE_POLY_POLYINTERP_PNORPROJ => {
            let Some(surface) = src_surface else {
                return out;
            };
            for (f_dst, slot) in out.iter_mut().enumerate() {
                let s = dst.face_offsets[f_dst] as usize;
                let e = dst.face_offsets[f_dst + 1] as usize;
                let fc = face_center(&dst.positions, &dst.corner_verts[s..e]);
                let origin = xform.point_to_src(fc);
                let dir = xform.dir_to_src(dst_fnors[f_dst]);
                if let Some((tri, _)) = surface.raycast_bidir(origin, dir, max_dist) {
                    *slot = RemapEntry::One(tri.face);
                }
            }
        }
        _ => {}
    }
    out
}

/// Blender `data_transfer_interp_float_do` (`data_transfer.cc`).
#[inline]
fn interp_float_do(mix_mode: i64, val_dst: f32, val_src: f32, mix_factor: f32) -> f32 {
    if mix_mode == CDT_MIX_NOMIX {
        return val_src;
    }
    if (mix_mode == CDT_MIX_REPLACE_ABOVE_THRESHOLD && val_dst < mix_factor)
        || (mix_mode == CDT_MIX_REPLACE_BELOW_THRESHOLD && val_dst > mix_factor)
    {
        return val_dst;
    }
    let val_ret = match mix_mode {
        CDT_MIX_REPLACE_ABOVE_THRESHOLD | CDT_MIX_REPLACE_BELOW_THRESHOLD => return val_src,
        CDT_MIX_MIX => (val_dst + val_src) * 0.5,
        CDT_MIX_ADD => val_dst + val_src,
        CDT_MIX_SUB => val_dst - val_src,
        CDT_MIX_MUL => val_dst * val_src,
        _ => val_src,
    };
    val_dst + (val_ret - val_dst) * mix_factor
}

/// Blender `interp_v3_v3v3_slerp_safe` (`math_vector.cc`).
fn slerp_unit_safe(a: Vec3, b: Vec3, t: f32) -> Vec3 {
    if t <= 0.0 {
        return a;
    }
    if t >= 1.0 {
        return b;
    }
    let slerp_pair = |u: Vec3, v: Vec3, f: f32| -> Option<Vec3> {
        let cosom = u.dot(v).clamp(-1.0, 1.0);
        if cosom < -1.0 + f32::EPSILON {
            return None;
        }
        let (w0, w1) = if cosom < 0.9999 {
            let omega = cosom.acos();
            let sinom = omega.sin();
            if sinom.abs() <= 1e-12 {
                (1.0 - f, f)
            } else {
                (((1.0 - f) * omega).sin() / sinom, (f * omega).sin() / sinom)
            }
        } else {
            (1.0 - f, f)
        };
        let out = (u * w0 + v * w1).normalize_or_zero();
        (out.length_squared() > 0.0).then_some(out)
    };
    if let Some(res) = slerp_pair(a, b, t) {
        return res;
    }
    let ortho = a.any_orthonormal_vector();
    if t < 0.5 {
        slerp_pair(a, ortho, t * 2.0).unwrap_or(a)
    } else {
        slerp_pair(ortho, b, (t - 0.5) * 2.0).unwrap_or(b)
    }
}

/// Blender `layerCopyValue_normal` (`customdata.cc`).
fn mix_normal(dst: Vec3, src: Vec3, mix_mode: i64, mix_factor: f32) -> Vec3 {
    if matches!(
        mix_mode,
        CDT_MIX_NOMIX | CDT_MIX_REPLACE_ABOVE_THRESHOLD | CDT_MIX_REPLACE_BELOW_THRESHOLD
    ) {
        if mix_factor <= 0.0 && mix_mode != CDT_MIX_NOMIX {
            return dst;
        }
        return src;
    }
    let candidate = match mix_mode {
        CDT_MIX_MIX | CDT_MIX_ADD => (dst + src).normalize_or_zero(),
        CDT_MIX_SUB => (dst - src).normalize_or_zero(),
        CDT_MIX_MUL => (dst * src).normalize_or_zero(),
        _ => src,
    };
    let target = if candidate.length_squared() > 0.0 {
        candidate
    } else {
        dst
    };
    slerp_unit_safe(dst, target, mix_factor)
}

/// Extract per-vertex mask weights (`BKE_defvert_extract_vgroup_to_vertweights`).
fn extract_vert_mask(mesh: &Mesh, defgrp_name: &str, invert: bool) -> Option<Vec<f32>> {
    if defgrp_name.is_empty() {
        return None;
    }
    let vg_idx = mesh.vertex_groups.iter().position(|g| g == defgrp_name)? as u32;
    let n = mesh.positions.len();
    let mut out = Vec::with_capacity(n);
    for v in 0..n {
        let w = mesh
            .weights
            .get(v)
            .and_then(|list| list.iter().find(|&&(g, _)| g == vg_idx).map(|&(_, w)| w))
            .unwrap_or(0.0);
        out.push(if invert { 1.0 - w } else { w });
    }
    Some(out)
}

fn unique_layer_name(existing: &[String], base: &str) -> String {
    let base = if base.is_empty() { "Group" } else { base };
    if !existing.iter().any(|n| n == base) {
        return base.to_owned();
    }
    for i in 1..100_000 {
        let candidate = format!("{base}.{i:03}");
        if !existing.iter().any(|n| n == &candidate) {
            return candidate;
        }
    }
    base.to_owned()
}

fn object_vgroup_names(file: &Blend<'_>, obj_old: u64, mesh: &Mesh) -> Vec<String> {
    if !mesh.vertex_groups.is_empty() {
        return mesh.vertex_groups.clone();
    }
    file.get(obj_old)
        .map(|o| {
            o.list("defbase")
                .map(|g| g.string("name").to_owned())
                .collect()
        })
        .unwrap_or_default()
}

fn active_vgroup_index(file: &Blend<'_>, obj_old: u64, mesh_old: u64, count: usize) -> Option<usize> {
    if count == 0 {
        return None;
    }
    let mesh_act = file
        .get(mesh_old)
        .map_or(0, |m| m.int("vertex_group_active_index"));
    if mesh_act > 0 && (mesh_act as usize) <= count {
        return Some((mesh_act - 1) as usize);
    }
    let obj_act = file.get(obj_old).map_or(0, |o| o.int("actdef"));
    if obj_act > 0 && (obj_act as usize) <= count {
        return Some((obj_act - 1) as usize);
    }
    Some(0)
}

/// Collect deform or selected bone names for `BONE_DEFORM` / `BONE_SELECT` on `ob_src`.
fn source_bone_vgroup_set(file: &Blend<'_>, src_obj: &Object, selected_only: bool) -> HashSet<String> {
    let mut arm_olds = Vec::new();
    for m in &src_obj.modifiers {
        if m.kind == "ARMATURE"
            && let Some(raw) = file.get(m.old)
        {
            if raw.int("modifier.mode") & 1 == 0 && !m.show_render {
                continue;
            }
            let arm_ob = raw.ptr("object");
            if arm_ob != 0 && !arm_olds.contains(&arm_ob) {
                arm_olds.push(arm_ob);
            }
        }
    }
    if src_obj.parent_old != 0
        && let Some(raw_ob) = file.get(src_obj.old)
        && raw_ob.int("partype") & 15 == 4
        && !arm_olds.contains(&src_obj.parent_old)
    {
        arm_olds.push(src_obj.parent_old);
    }

    let armatures: HashMap<u64, _> = file.armatures().map(|a| (a.old, a)).collect();
    let mut names = HashSet::new();
    for arm_ob_old in arm_olds {
        let Some(arm_ob) = file.get(arm_ob_old).filter(|v| v.ty() == "Object") else {
            continue;
        };
        let arm_data_old = arm_ob.ptr("data");
        let Some(arm) = armatures.get(&arm_data_old) else {
            continue;
        };
        if selected_only {
            let mut pose_selected = HashMap::<String, bool>::new();
            if let Some(pose) = arm_ob.follow("pose") {
                for pchan in pose.list("chanbase") {
                    let pname = pchan.string("name");
                    let is_sel = pchan.int("flag") & POSE_SELECTED != 0
                        || (pchan.field("selectflag").is_some() && pchan.int("selectflag") != 0);
                    if is_sel {
                        pose_selected.insert(pname.to_owned(), true);
                    }
                }
            }
            for bone in &arm.bones {
                if bone.flag & BONE_SELECTED != 0
                    || pose_selected.get(&bone.name).copied().unwrap_or(false)
                {
                    names.insert(bone.name.clone());
                }
            }
            // In Blender `BKE_object_pose_armature_get` uses the first pose armature only.
            break;
        } else {
            for bone in &arm.bones {
                if bone.flag & BONE_NO_DEFORM == 0 {
                    names.insert(bone.name.clone());
                }
            }
        }
    }
    names
}

#[allow(clippy::too_many_arguments)]
fn transfer_vgroups(
    file: &Blend<'_>,
    owner: &Object,
    target: &Object,
    src_mesh: &Mesh,
    out: &mut Mesh,
    vmap: &[RemapEntry],
    vert_mask: Option<&[f32]>,
    settings: &Settings,
) {
    let src_groups = object_vgroup_names(file, target.old, src_mesh);
    if src_groups.is_empty() || out.positions.is_empty() {
        return;
    }
    let fromlayers = settings.layers_select_src[DT_MULTILAYER_INDEX_MDEFORMVERT];
    let tolayers = settings.layers_select_dst[DT_MULTILAYER_INDEX_MDEFORMVERT];

    let selected_src: Vec<usize> = match fromlayers {
        DT_LAYERS_ALL_SRC => (0..src_groups.len()).collect(),
        DT_LAYERS_ACTIVE_SRC => active_vgroup_index(file, target.old, src_mesh.old, src_groups.len())
            .into_iter()
            .collect(),
        DT_LAYERS_VGROUP_SRC_BONE_SELECT => {
            let bones = source_bone_vgroup_set(file, target, true);
            (0..src_groups.len())
                .filter(|&i| bones.contains(&src_groups[i]))
                .collect()
        }
        DT_LAYERS_VGROUP_SRC_BONE_DEFORM => {
            let bones = source_bone_vgroup_set(file, target, false);
            (0..src_groups.len())
                .filter(|&i| bones.contains(&src_groups[i]))
                .collect()
        }
        idx if idx >= 0 => {
            let idx = idx as usize;
            if idx < src_groups.len() {
                vec![idx]
            } else {
                return;
            }
        }
        _ => return,
    };

    if out.weights.len() != out.positions.len() {
        out.weights.resize(out.positions.len(), Vec::new());
    }
    if selected_src.is_empty() {
        return;
    }

    let single_src = fromlayers == DT_LAYERS_ACTIVE_SRC || fromlayers >= 0;
    let mut layer_pairs = Vec::<(u32, u32)>::with_capacity(selected_src.len());

    if single_src {
        let idx_src = selected_src[0];
        let idx_dst = match tolayers {
            DT_LAYERS_NAME_DST => {
                let name = &src_groups[idx_src];
                if let Some(pos) = out.vertex_groups.iter().position(|g| g == name) {
                    pos
                } else {
                    out.vertex_groups.push(name.clone());
                    out.vertex_groups.len() - 1
                }
            }
            DT_LAYERS_INDEX_DST => {
                while out.vertex_groups.len() <= idx_src {
                    let k = out.vertex_groups.len();
                    let name = unique_layer_name(
                        &out.vertex_groups,
                        src_groups.get(k).map_or("Group", String::as_str),
                    );
                    out.vertex_groups.push(name);
                }
                idx_src
            }
            DT_LAYERS_ACTIVE_DST => {
                if let Some(act) =
                    active_vgroup_index(file, owner.old, out.old, out.vertex_groups.len())
                {
                    act
                } else {
                    out.vertex_groups.push(src_groups[idx_src].clone());
                    out.vertex_groups.len() - 1
                }
            }
            dst_idx if dst_idx >= 0 => {
                let dst_idx = dst_idx as usize;
                while out.vertex_groups.len() <= dst_idx {
                    let k = out.vertex_groups.len();
                    let name = unique_layer_name(
                        &out.vertex_groups,
                        src_groups.get(k).map_or("Group", String::as_str),
                    );
                    out.vertex_groups.push(name);
                }
                dst_idx
            }
            _ => return,
        };
        if let (Ok(s), Ok(d)) = (u32::try_from(idx_src), u32::try_from(idx_dst)) {
            layer_pairs.push((s, d));
        }
    } else {
        match tolayers {
            DT_LAYERS_NAME_DST => {
                for &idx_src in &selected_src {
                    let name = &src_groups[idx_src];
                    let idx_dst =
                        if let Some(pos) = out.vertex_groups.iter().position(|g| g == name) {
                            pos
                        } else {
                            out.vertex_groups.push(name.clone());
                            out.vertex_groups.len() - 1
                        };
                    if let (Ok(s), Ok(d)) = (u32::try_from(idx_src), u32::try_from(idx_dst)) {
                        layer_pairs.push((s, d));
                    }
                }
            }
            DT_LAYERS_INDEX_DST => {
                let max_src = *selected_src.iter().max().unwrap();
                while out.vertex_groups.len() <= max_src {
                    let k = out.vertex_groups.len();
                    let name = unique_layer_name(
                        &out.vertex_groups,
                        src_groups.get(k).map_or("Group", String::as_str),
                    );
                    out.vertex_groups.push(name);
                }
                for &idx_src in &selected_src {
                    if let Ok(s) = u32::try_from(idx_src) {
                        layer_pairs.push((s, s));
                    }
                }
            }
            _ => return,
        }
    }

    // Transfer weights per mapped layer pair (`vgroups_datatransfer_interp`).
    for (idx_src, idx_dst) in layer_pairs {
        for (v_dst, entry) in vmap.iter().enumerate() {
            let (indices, weights) = entry.as_slices();
            if indices.is_empty() {
                continue;
            }
            let factor = settings.mix_factor * vert_mask.map_or(1.0, |m| m[v_dst]);
            let mut weight_src = 0.0f32;
            let mut has_dw_sources = false;
            for (&v_src, &w_interp) in indices.iter().zip(weights) {
                if let Some(list) = src_mesh.weights.get(v_src)
                    && let Some(&(_, w)) = list.iter().find(|&&(g, _)| g == idx_src)
                {
                    weight_src += w * w_interp;
                    has_dw_sources = true;
                }
            }

            let dst_list = &mut out.weights[v_dst];
            let dst_pos = dst_list.iter().position(|&(g, _)| g == idx_dst);
            let weight_dst = if let Some(pos) = dst_pos {
                dst_list[pos].1
            } else if settings.mix_mode == CDT_MIX_REPLACE_ABOVE_THRESHOLD {
                continue;
            } else {
                0.0
            };

            let mixed =
                interp_float_do(settings.mix_mode, weight_dst, weight_src, factor).clamp(0.0, 1.0);
            if !has_dw_sources {
                if let Some(pos) = dst_pos {
                    dst_list[pos].1 = mixed;
                }
            } else if let Some(pos) = dst_pos {
                dst_list[pos].1 = mixed;
            } else {
                dst_list.push((idx_dst, mixed));
            }
        }
    }
}

struct UvLayer {
    name: String,
    values: Vec<[f32; 2]>,
}

fn collect_uv_layers(file: &Blend<'_>, mesh: &Mesh) -> (Vec<UvLayer>, Option<usize>) {
    let corners = mesh.corner_verts.len();
    let mut layers = Vec::new();
    let mut active = None;
    for attr in &mesh.uv_maps {
        if attr.domain == MeshDomain::Corner && attr.values.len() == corners {
            if active.is_none() && Arc::ptr_eq(&mesh.uvs, &attr.values) {
                active = Some(layers.len());
            }
            layers.push(UvLayer {
                name: attr.name.clone(),
                values: attr.values.to_vec(),
            });
        }
    }
    if layers.is_empty() && mesh.uvs.len() == corners && corners > 0 {
        active = Some(0);
        layers.push(UvLayer {
            name: "UVMap".to_owned(),
            values: mesh.uvs.to_vec(),
        });
    }
    if active.is_none() && !layers.is_empty() {
        if let Some(id) = file.get(mesh.old).filter(|v| v.ty() == "Mesh") {
            let act_name = id.string("active_uv_map_attribute");
            let def_name = id.string("default_uv_map_attribute");
            active = layers
                .iter()
                .position(|l| !act_name.is_empty() && l.name == act_name)
                .or_else(|| {
                    layers
                        .iter()
                        .position(|l| !def_name.is_empty() && l.name == def_name)
                });
        }
        if active.is_none() {
            active = layers.iter().position(|l| l.name == "UVMap").or(Some(0));
        }
    }
    (layers, active)
}

fn transfer_uvs(
    file: &Blend<'_>,
    src_mesh: &Mesh,
    out: &mut Mesh,
    lmap: &[RemapEntry],
    loop_mask: Option<&[f32]>,
    settings: &Settings,
) {
    let dst_corners = out.corner_verts.len();
    if dst_corners == 0 || src_mesh.corner_verts.is_empty() {
        return;
    }
    let (src_layers, src_active) = collect_uv_layers(file, src_mesh);
    if src_layers.is_empty() {
        return;
    }
    let (mut dst_layers, mut dst_active) = collect_uv_layers(file, out);
    let fromlayers = settings.layers_select_src[DT_MULTILAYER_INDEX_UV];
    let tolayers = settings.layers_select_dst[DT_MULTILAYER_INDEX_UV];

    let selected_src: Vec<usize> = match fromlayers {
        DT_LAYERS_ALL_SRC => (0..src_layers.len()).collect(),
        DT_LAYERS_ACTIVE_SRC => src_active.into_iter().collect(),
        idx if idx >= 0 => {
            let idx = idx as usize;
            if idx < src_layers.len() {
                vec![idx]
            } else {
                return;
            }
        }
        _ => return,
    };
    if selected_src.is_empty() {
        return;
    }

    let single_src = fromlayers == DT_LAYERS_ACTIVE_SRC || fromlayers >= 0;
    let mut pairs = Vec::<(usize, usize)>::new();

    if single_src {
        let idx_src = selected_src[0];
        let idx_dst = match tolayers {
            DT_LAYERS_NAME_DST => {
                let name = &src_layers[idx_src].name;
                if let Some(pos) = dst_layers.iter().position(|l| &l.name == name) {
                    pos
                } else {
                    dst_layers.push(UvLayer {
                        name: name.clone(),
                        values: vec![[0.0, 0.0]; dst_corners],
                    });
                    dst_layers.len() - 1
                }
            }
            DT_LAYERS_INDEX_DST => {
                while dst_layers.len() <= idx_src {
                    let k = dst_layers.len();
                    let existing: Vec<String> = dst_layers.iter().map(|l| l.name.clone()).collect();
                    let base = src_layers.get(k).map_or("UVMap", |l| l.name.as_str());
                    dst_layers.push(UvLayer {
                        name: unique_layer_name(&existing, base),
                        values: vec![[0.0, 0.0]; dst_corners],
                    });
                }
                idx_src
            }
            DT_LAYERS_ACTIVE_DST => {
                if let Some(act) = dst_active {
                    act
                } else {
                    dst_layers.push(UvLayer {
                        name: src_layers[idx_src].name.clone(),
                        values: vec![[0.0, 0.0]; dst_corners],
                    });
                    let pos = dst_layers.len() - 1;
                    dst_active = Some(pos);
                    pos
                }
            }
            dst_idx if dst_idx >= 0 => {
                let dst_idx = dst_idx as usize;
                while dst_layers.len() <= dst_idx {
                    let k = dst_layers.len();
                    let existing: Vec<String> = dst_layers.iter().map(|l| l.name.clone()).collect();
                    let base = src_layers.get(k).map_or("UVMap", |l| l.name.as_str());
                    dst_layers.push(UvLayer {
                        name: unique_layer_name(&existing, base),
                        values: vec![[0.0, 0.0]; dst_corners],
                    });
                }
                dst_idx
            }
            _ => return,
        };
        pairs.push((idx_src, idx_dst));
    } else {
        match tolayers {
            DT_LAYERS_NAME_DST => {
                for &idx_src in &selected_src {
                    let name = &src_layers[idx_src].name;
                    let idx_dst =
                        if let Some(pos) = dst_layers.iter().position(|l| &l.name == name) {
                            pos
                        } else {
                            dst_layers.push(UvLayer {
                                name: name.clone(),
                                values: vec![[0.0, 0.0]; dst_corners],
                            });
                            dst_layers.len() - 1
                        };
                    pairs.push((idx_src, idx_dst));
                }
            }
            DT_LAYERS_INDEX_DST => {
                let max_src = *selected_src.iter().max().unwrap();
                while dst_layers.len() <= max_src {
                    let k = dst_layers.len();
                    let existing: Vec<String> = dst_layers.iter().map(|l| l.name.clone()).collect();
                    let base = src_layers.get(k).map_or("UVMap", |l| l.name.as_str());
                    dst_layers.push(UvLayer {
                        name: unique_layer_name(&existing, base),
                        values: vec![[0.0, 0.0]; dst_corners],
                    });
                }
                for &idx_src in &selected_src {
                    pairs.push((idx_src, idx_src));
                }
            }
            _ => return,
        }
    }

    for (idx_src, idx_dst) in pairs {
        let src_vals = &src_layers[idx_src].values;
        let dst_vals = &mut dst_layers[idx_dst].values;
        for (c_dst, entry) in lmap.iter().enumerate() {
            let (indices, weights) = entry.as_slices();
            if indices.is_empty() {
                continue;
            }
            let factor = settings.mix_factor * loop_mask.map_or(1.0, |m| m[c_dst]);
            let mut uv_src = Vec2::ZERO;
            for (&c_src, &w) in indices.iter().zip(weights) {
                uv_src += Vec2::from(src_vals[c_src]) * w;
            }
            let uv_dst = Vec2::from(dst_vals[c_dst]);
            let mixed = if settings.mix_mode == CDT_MIX_NOMIX {
                uv_src
            } else if matches!(
                settings.mix_mode,
                CDT_MIX_MIX
                    | CDT_MIX_ADD
                    | CDT_MIX_SUB
                    | CDT_MIX_MUL
                    | CDT_MIX_REPLACE_ABOVE_THRESHOLD
                    | CDT_MIX_REPLACE_BELOW_THRESHOLD
            ) {
                Vec2::new(
                    interp_float_do(settings.mix_mode, uv_dst.x, uv_src.x, factor),
                    interp_float_do(settings.mix_mode, uv_dst.y, uv_src.y, factor),
                )
            } else {
                uv_dst.lerp(uv_src, factor)
            };
            dst_vals[c_dst] = mixed.to_array();
        }
    }

    // `transfer_active_uv_map_string`: when destination had no active UV map,
    // match source's active UV map name if present, else pick the first UV map.
    if dst_active.is_none() && !dst_layers.is_empty() {
        dst_active = src_active
            .and_then(|sa| {
                let sname = &src_layers[sa].name;
                dst_layers.iter().position(|l| &l.name == sname)
            })
            .or(Some(0));
    }

    // Commit updated UV maps back to `out.uv_maps`, `out.float2_attributes`, and `out.uvs`.
    let non_corner_f2: Vec<Float2Attribute> = out
        .float2_attributes
        .iter()
        .filter(|a| a.domain != MeshDomain::Corner)
        .cloned()
        .collect();
    out.uv_maps.clear();
    out.float2_attributes = non_corner_f2;
    for layer in dst_layers {
        let arc: Arc<[[f32; 2]]> = layer.values.into();
        let attr = Float2Attribute {
            name: layer.name,
            domain: MeshDomain::Corner,
            values: arc,
        };
        out.uv_maps.push(attr.clone());
        out.float2_attributes.push(attr);
    }
    if let Some(act) = dst_active
        && let Some(active_layer) = out.uv_maps.get(act)
    {
        out.uvs = active_layer.values.clone();
    }
}

fn transfer_custom_normals(
    xform: &SpaceXform,
    src_lnors: &[[f32; 3]],
    dst_lnors_init: &[[f32; 3]],
    out: &mut Mesh,
    lmap: &[RemapEntry],
    loop_mask: Option<&[f32]>,
    settings: &Settings,
) {
    let corners = out.corner_verts.len();
    if corners == 0 || src_lnors.is_empty() || dst_lnors_init.len() != corners {
        return;
    }
    let mut dst_normals: Vec<[f32; 3]> = dst_lnors_init.to_vec();
    for (c_dst, entry) in lmap.iter().enumerate() {
        let (indices, weights) = entry.as_slices();
        if indices.is_empty() {
            continue;
        }
        let factor = settings.mix_factor * loop_mask.map_or(1.0, |m| m[c_dst]);
        let mut accum = Vec3::ZERO;
        for (&c_src, &w) in indices.iter().zip(weights) {
            accum += Vec3::from(src_lnors[c_src]) * w;
        }
        let src_unit = accum.normalize_or_zero();
        if src_unit.length_squared() == 0.0 {
            continue;
        }
        let in_dst = xform.normal_to_dst(src_unit);
        if in_dst.length_squared() == 0.0 {
            continue;
        }
        let cur_dst = Vec3::from(dst_normals[c_dst]).normalize_or_zero();
        let base_dst = if cur_dst.length_squared() > 0.0 {
            cur_dst
        } else {
            in_dst
        };
        let mixed = mix_normal(base_dst, in_dst, settings.mix_mode, factor).normalize_or_zero();
        if mixed.length_squared() > 0.0 {
            dst_normals[c_dst] = mixed.to_array();
        }
    }
    out.custom_normals = Some(CustomNormals::Float(MeshDomain::Corner, dst_normals));
}

fn mix_bool(mix_mode: i64, dst_val: bool, src_val: bool, factor: f32, masked_out: bool) -> bool {
    if masked_out {
        return dst_val;
    }
    match mix_mode {
        CDT_MIX_NOMIX => src_val,
        CDT_MIX_REPLACE_ABOVE_THRESHOLD => {
            if dst_val {
                src_val
            } else {
                dst_val
            }
        }
        CDT_MIX_REPLACE_BELOW_THRESHOLD => {
            if !dst_val {
                src_val
            } else {
                dst_val
            }
        }
        _ => {
            let d = if dst_val { 1.0 } else { 0.0 };
            let s = if src_val { 1.0 } else { 0.0 };
            interp_float_do(mix_mode, d, s, factor) >= 0.5
        }
    }
}

fn transfer_sharp_face(
    src_mesh: &Mesh,
    out: &mut Mesh,
    pmap: &[RemapEntry],
    face_mask: Option<&[f32]>,
    settings: &Settings,
) {
    let dst_faces = out.face_count();
    if dst_faces == 0 || src_mesh.face_count() == 0 {
        return;
    }
    if out.sharp_face.len() != dst_faces {
        out.sharp_face.resize(dst_faces, false);
    }
    for (f_dst, entry) in pmap.iter().enumerate() {
        let (indices, weights) = entry.as_slices();
        if indices.is_empty() {
            continue;
        }
        let mask_w = face_mask.map_or(1.0, |m| m[f_dst]);
        let factor = settings.mix_factor * mask_w;
        let masked_out = face_mask.is_some() && mask_w <= 0.0;
        let mut src_sharp = false;
        for (&f_src, &w) in indices.iter().zip(weights) {
            if w > 0.0 && src_mesh.sharp_face.get(f_src).copied().unwrap_or(false) {
                src_sharp = true;
            }
        }
        let cur = out.sharp_face[f_dst];
        out.sharp_face[f_dst] = mix_bool(settings.mix_mode, cur, src_sharp, factor, masked_out);
    }
}

fn transfer_materials(
    src_mesh: &Mesh,
    out: &mut Mesh,
    pmap: &[RemapEntry],
    face_mask: Option<&[f32]>,
    settings: &Settings,
) {
    let dst_faces = out.face_count();
    if dst_faces == 0 || src_mesh.face_count() == 0 {
        return;
    }
    if out.material_indices.len() != dst_faces {
        out.material_indices.resize(dst_faces, 0);
    }
    for (f_dst, entry) in pmap.iter().enumerate() {
        let (indices, weights) = entry.as_slices();
        if indices.is_empty() {
            continue;
        }
        let mask_w = face_mask.map_or(1.0, |m| m[f_dst]);
        let factor = settings.mix_factor * mask_w;
        if face_mask.is_some() && mask_w <= 0.0 {
            continue;
        }
        // Generic non-interpolated data picks highest-weighted source polygon.
        let mut best_idx = indices[0];
        let mut best_w = weights[0];
        for (&f_src, &w) in indices.iter().zip(weights).skip(1) {
            if w > best_w {
                best_w = w;
                best_idx = f_src;
            }
        }
        let src_mat = src_mesh
            .material_indices
            .get(best_idx)
            .copied()
            .unwrap_or(0)
            .max(0);
        let dst_mat = out.material_indices[f_dst].max(0);
        let next_mat = match settings.mix_mode {
            CDT_MIX_NOMIX => src_mat,
            CDT_MIX_TRANSFER => {
                if factor >= 0.5 {
                    src_mat
                } else {
                    dst_mat
                }
            }
            CDT_MIX_REPLACE_ABOVE_THRESHOLD => {
                if (dst_mat as f32) >= factor {
                    src_mat
                } else {
                    dst_mat
                }
            }
            CDT_MIX_REPLACE_BELOW_THRESHOLD => {
                if (dst_mat as f32) <= factor {
                    src_mat
                } else {
                    dst_mat
                }
            }
            _ => interp_float_do(settings.mix_mode, dst_mat as f32, src_mat as f32, factor)
                .round()
                .max(0.0) as i32,
        };
        out.material_indices[f_dst] = next_mat;
    }
}

/// Evaluate a `DATA_TRANSFER` modifier on `mesh`.
pub(super) fn apply(
    file: &Blend<'_>,
    owner: &Object,
    old: u64,
    mesh: &Mesh,
    remaining: &mut usize,
    nodes: &super::nodes_mesh::NodesContext,
) -> Option<Mesh> {
    let raw = file.get(old)?;
    let settings = decode(raw)?;
    if settings.source_old == 0 {
        // Unset source object: modifier is disabled in Blender (`is_disabled`).
        return Some(mesh.clone());
    }
    if settings.source_old == owner.old {
        return None;
    }
    let target = file.object(settings.source_old)?;
    if target.ty != ObjectType::Mesh {
        return Some(mesh.clone());
    }
    if settings.data_types == 0 {
        return Some(mesh.clone());
    }
    if !validate_mesh(mesh) {
        return None;
    }

    let xform = if settings.use_object_transform {
        let owner_world = nodes
            .worlds
            .get(&owner.old)
            .copied()
            .or_else(|| file.object_world(owner.old).map(|m| Mat4::from_cols_array_2d(&m)))?;
        let target_world = nodes
            .worlds
            .get(&target.old)
            .copied()
            .or_else(|| file.object_world(target.old).map(|m| Mat4::from_cols_array_2d(&m)))?;
        SpaceXform::from_worlds(owner_world, target_world)?
    } else {
        SpaceXform::identity()
    };

    let target_data = file.get(target.data).filter(|v| v.ty() == "Mesh")?;
    let src_has_stack = target
        .modifiers
        .iter()
        .any(|m| m.show_render && !super::skip_in_stack(&m.kind))
        || target_data.ptr("key") != 0;
    let src_mesh = if src_has_stack {
        super::target_mesh(file, settings.source_old, remaining, nodes).ok()?
    } else {
        let points =
            usize::try_from(target_data.int("verts_num").max(target_data.int("totvert"))).ok()?;
        let corners = usize::try_from(
            target_data
                .int("corners_num")
                .max(target_data.int("totloop")),
        )
        .ok()?;
        let dst_work = mesh.positions.len().max(mesh.corner_verts.len());
        let work = points.checked_add(corners)?.checked_add(dst_work)?;
        charge(remaining, work).ok()?;
        file.mesh(target.data).ok()?
    };

    if !validate_mesh(&src_mesh) {
        return None;
    }

    let want_vgroups = settings.data_types & DT_TYPE_MDEFORMVERT != 0;
    let want_uv = settings.data_types & DT_TYPE_UV != 0;
    let want_lnor = settings.data_types & DT_TYPE_LNOR != 0;
    let want_sharp = settings.data_types & DT_TYPE_SHARP_FACE != 0;
    let want_mat = settings.data_types & DT_TYPE_MPOLY != 0;

    let need_surface = (want_vgroups
        && matches!(
            settings.vmap_mode,
            MREMAP_MODE_VERT_FACE_NEAREST
                | MREMAP_MODE_VERT_POLYINTERP_NEAREST
                | MREMAP_MODE_VERT_POLYINTERP_VNORPROJ
        ))
        || ((want_uv || want_lnor)
            && matches!(
                settings.lmap_mode,
                MREMAP_MODE_LOOP_POLY_NEAREST
                    | MREMAP_MODE_LOOP_POLYINTERP_NEAREST
                    | MREMAP_MODE_LOOP_POLYINTERP_LNORPROJ
            ))
        || ((want_sharp || want_mat) && settings.pmap_mode != MREMAP_MODE_TOPOLOGY);

    let src_surface = if need_surface && src_mesh.face_count() > 0 {
        Some(SrcSurface::build(&src_mesh)?)
    } else {
        None
    };

    // Extract per-vertex mask weights BEFORE mutating `out.weights` so transferring
    // into the masking vertex group itself uses the pre-transfer mask weights, matching Blender.
    let vert_mask = extract_vert_mask(mesh, &settings.defgrp_name, settings.invert_vgroup);
    let loop_mask = if (want_uv || want_lnor)
        && let Some(vm) = vert_mask.as_deref()
    {
        Some(
            mesh.corner_verts
                .iter()
                .map(|&v| vm[v as usize])
                .collect::<Vec<f32>>(),
        )
    } else {
        None
    };
    let face_mask = if (want_sharp || want_mat)
        && let Some(vm) = vert_mask.as_deref()
    {
        let mut fm = Vec::with_capacity(mesh.face_count());
        for w in mesh.face_offsets.windows(2) {
            let s = w[0] as usize;
            let e = w[1] as usize;
            let sum: f32 = mesh.corner_verts[s..e]
                .iter()
                .map(|&v| vm[v as usize])
                .sum();
            fm.push(sum / ((e - s) as f32));
        }
        Some(fm)
    } else {
        None
    };

    let mut out = mesh.clone();

    if want_vgroups {
        let vmap = remap_vertices(
            settings.vmap_mode,
            &xform,
            settings.max_distance,
            mesh,
            &src_mesh,
            src_surface.as_ref(),
        );
        transfer_vgroups(
            file,
            owner,
            &target,
            &src_mesh,
            &mut out,
            &vmap,
            vert_mask.as_deref(),
            &settings,
        );
    }

    if want_uv || want_lnor {
        let need_fnors = matches!(
            settings.lmap_mode,
            MREMAP_MODE_LOOP_NEAREST_POLYNOR | MREMAP_MODE_LOOP_NEAREST_LOOPNOR
        ) || want_lnor
            || settings.lmap_mode == MREMAP_MODE_LOOP_POLYINTERP_LNORPROJ;
        let src_fnors = if need_fnors {
            super::super::geometry::face_normals(&src_mesh, 1)
        } else {
            Vec::new()
        };
        let dst_fnors = if need_fnors {
            super::super::geometry::face_normals(mesh, 1)
        } else {
            Vec::new()
        };
        let src_lnors = if want_lnor || settings.lmap_mode == MREMAP_MODE_LOOP_NEAREST_LOOPNOR {
            Some(compute_corner_normals(&src_mesh, &src_fnors)?)
        } else {
            None
        };
        let dst_lnors = if want_lnor
            || matches!(
                settings.lmap_mode,
                MREMAP_MODE_LOOP_NEAREST_LOOPNOR | MREMAP_MODE_LOOP_POLYINTERP_LNORPROJ
            ) {
            Some(compute_corner_normals(mesh, &dst_fnors)?)
        } else {
            None
        };

        let lmap = remap_loops(
            settings.lmap_mode,
            &xform,
            settings.max_distance,
            mesh,
            &src_mesh,
            src_surface.as_ref(),
            &src_fnors,
            src_lnors.as_deref(),
            &dst_fnors,
            dst_lnors.as_deref(),
        );

        if want_lnor
            && let (Some(slnors), Some(dlnors)) = (src_lnors.as_deref(), dst_lnors.as_deref())
        {
            transfer_custom_normals(
                &xform,
                slnors,
                dlnors,
                &mut out,
                &lmap,
                loop_mask.as_deref(),
                &settings,
            );
        }
        if want_uv {
            transfer_uvs(
                file,
                &src_mesh,
                &mut out,
                &lmap,
                loop_mask.as_deref(),
                &settings,
            );
        }
    }

    if want_sharp || want_mat {
        // If `out` carries tangent-space encoded custom normals that were not replaced by
        // `DT_TYPE_LNOR`, resolve them into explicit corner float normals before mutating
        // `sharp_face` so changing face smoothness does not corrupt existing split fans.
        if want_sharp
            && !want_lnor
            && matches!(
                &out.custom_normals,
                Some(CustomNormals::Encoded(MeshDomain::Corner, pairs))
                    if pairs.iter().any(|p| *p != [0, 0])
            )
        {
            let fnors = super::super::geometry::face_normals(&out, 1);
            let resolved = compute_corner_normals(&out, &fnors)?;
            out.custom_normals = Some(CustomNormals::Float(MeshDomain::Corner, resolved));
        }

        let dst_fnors = if matches!(
            settings.pmap_mode,
            MREMAP_MODE_POLY_NOR | MREMAP_MODE_POLY_POLYINTERP_PNORPROJ
        ) {
            super::super::geometry::face_normals(mesh, 1)
        } else {
            Vec::new()
        };
        let pmap = remap_polys(
            settings.pmap_mode,
            &xform,
            settings.max_distance,
            mesh,
            &src_mesh,
            src_surface.as_ref(),
            &dst_fnors,
        );
        if want_sharp {
            transfer_sharp_face(&src_mesh, &mut out, &pmap, face_mask.as_deref(), &settings);
        }
        if want_mat {
            transfer_materials(&src_mesh, &mut out, &pmap, face_mask.as_deref(), &settings);
        }
    }

    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn barycentric_clamps_to_vertices_edges_and_interior() {
        let a = [0.0, 0.0, 0.0];
        let b = [2.0, 0.0, 0.0];
        let c = [0.0, 2.0, 0.0];

        assert_eq!(clamped_barycentric([-1.0, -1.0, 0.0], a, b, c), [1.0, 0.0, 0.0]);
        assert_eq!(clamped_barycentric([3.0, -0.5, 0.0], a, b, c), [0.0, 1.0, 0.0]);
        assert_eq!(clamped_barycentric([-0.5, 4.0, 0.0], a, b, c), [0.0, 0.0, 1.0]);

        let edge = clamped_barycentric([1.0, 0.0, 0.0], a, b, c);
        assert!((edge[0] - 0.5).abs() < 1e-6);
        assert!((edge[1] - 0.5).abs() < 1e-6);
        assert!(edge[2].abs() < 1e-6);

        let inside = clamped_barycentric([0.5, 0.5, 0.0], a, b, c);
        assert!((inside[0] - 0.5).abs() < 1e-6);
        assert!((inside[1] - 0.25).abs() < 1e-6);
        assert!((inside[2] - 0.25).abs() < 1e-6);
    }

    #[test]
    fn point_bvh_matches_exact_nearest_and_distance_cutoff() {
        let mut pts = Vec::new();
        for ix in 0..12 {
            for iy in 0..12 {
                pts.push([ix as f32 * 0.5, iy as f32 * 0.5, 0.0]);
            }
        }
        let bvh = PointBvh::build(&pts);
        let q = [2.1, 3.4, 0.2];
        let (got_idx, got_dist) = bvh.nearest(q, None).unwrap();
        let (exp_idx, exp_d2) = pts
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let dx = q[0] - f64::from(p[0]);
                let dy = q[1] - f64::from(p[1]);
                let dz = q[2] - f64::from(p[2]);
                (i, dx * dx + dy * dy + dz * dz)
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        assert_eq!(got_idx, exp_idx);
        assert!((got_dist - exp_d2.sqrt()).abs() < 1e-9);
        assert!(bvh.nearest(q, Some(0.15)).is_none());
        assert_eq!(bvh.nearest(q, Some(0.35)).unwrap().0, exp_idx);
    }

    #[test]
    fn float_mix_modes_match_blender_formulas() {
        assert!((interp_float_do(CDT_MIX_TRANSFER, 0.2, 0.8, 0.5) - 0.5).abs() < 1e-6);
        assert!((interp_float_do(CDT_MIX_MIX, 0.2, 0.8, 1.0) - 0.5).abs() < 1e-6);
        assert!((interp_float_do(CDT_MIX_ADD, 0.2, 0.5, 0.5) - 0.45).abs() < 1e-6);
        assert!((interp_float_do(CDT_MIX_SUB, 0.8, 0.2, 0.5) - 0.7).abs() < 1e-6);
        assert!((interp_float_do(CDT_MIX_MUL, 0.8, 0.25, 1.0) - 0.2).abs() < 1e-6);
        assert!((interp_float_do(CDT_MIX_REPLACE_ABOVE_THRESHOLD, 0.3, 0.9, 0.5) - 0.3).abs() < 1e-6);
        assert!((interp_float_do(CDT_MIX_REPLACE_ABOVE_THRESHOLD, 0.6, 0.9, 0.5) - 0.9).abs() < 1e-6);
        assert!((interp_float_do(CDT_MIX_REPLACE_BELOW_THRESHOLD, 0.3, 0.9, 0.5) - 0.9).abs() < 1e-6);
        assert!((interp_float_do(CDT_MIX_REPLACE_BELOW_THRESHOLD, 0.6, 0.9, 0.5) - 0.6).abs() < 1e-6);
    }

    #[test]
    fn slerp_unit_safe_handles_collinear_and_antipodal_normals() {
        let mid = slerp_unit_safe(Vec3::X, Vec3::Y, 0.5);
        assert!((mid.length() - 1.0).abs() < 1e-5);
        assert!((mid.x - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-5);
        assert!((mid.y - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-5);

        let opp = slerp_unit_safe(Vec3::Z, Vec3::NEG_Z, 0.5);
        assert!((opp.length() - 1.0).abs() < 1e-5);
        assert!(opp.z.abs() < 1e-5);
    }
}