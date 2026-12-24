//! Blender 5.3 particle PATH hair evaluation: saved parent keys, render-step
//! interpolation, SIMPLE and INTERPOLATED children, child modifiers, vertex
//! groups, shape/radius and Cycles curve attributes.
#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]

mod curve;
mod kdtree;
mod math;
mod noise;
mod noise_tables;
mod rng;

pub use noise::turbulence as bli_turbulence;

use crate::Value;
use crate::mesh::Mesh;
use curve::Curve;
use kdtree::KdTree3;
use math::*;
use rayon::prelude::*;
use rng::{Rng, psys_frand, psys_frand_vec};
use std::collections::BTreeMap;

const VG_DENSITY: usize = 0;
const VG_LENGTH: usize = 2;
const VG_CLUMP: usize = 3;
const VG_KINK: usize = 4;
const VG_ROUGH1: usize = 5;
const VG_ROUGH2: usize = 6;
const VG_ROUGHE: usize = 7;
const VG_EFFECTOR: usize = 11;
const VG_TWIST: usize = 12;

const PART_HAIR_BSPLINE: i64 = 1 << 10;
const PART_TRAND: i64 = 1 << 7;
const PART_EDISTR: i64 = 1 << 8;
const PART_CHILD_EFFECT: i64 = 1 << 27;
const PART_CHILD_LONG_HAIR: i64 = 1 << 28;
const PART_CHILD_USE_CLUMP_NOISE: i64 = 1 << 0;
const PART_CHILD_USE_CLUMP_CURVE: i64 = 1 << 1;
const PART_CHILD_USE_ROUGH_CURVE: i64 = 1 << 2;
const PART_CHILD_USE_TWIST_CURVE: i64 = 1 << 3;
const PART_SHAPE_CLOSE_TIP: i64 = 1 << 0;

const KINK_NO: i64 = 0;
const KINK_CURL: i64 = 1;
const KINK_RADIAL: i64 = 2;
const KINK_WAVE: i64 = 3;
const KINK_BRAID: i64 = 4;
const KINK_SPIRAL: i64 = 5;

const PART_FROM_VERT: i64 = 0;
const PART_FROM_FACE: i64 = 1;
const PART_FROM_VOLUME: i64 = 2;
const PART_DRAW_PARENT: i64 = 1 << 8;

const PSYS_GLOBAL_HAIR: i64 = 1 << 1;
const PSYS_HAIR_DYNAMICS: i64 = 1 << 2;
const PSYS_DISABLED: i64 = 1 << 13;

#[derive(Clone, Copy)]
struct Face {
    v: [usize; 4],
    corners: [u32; 4],
    poly: usize,
    n: usize,
}

#[derive(Clone)]
struct Key {
    co: V3,
    time: f32,
    vel: V3,
    rot: Q4,
}

struct ParentData {
    keys: Vec<([f32; 3], f32)>,
    face: usize,
    vert: usize,
    fuv: [f32; 4],
    flag: i64,
    size: f32,
}

#[derive(Clone, Copy)]
struct ChildModParams {
    length: f32,
    clump: f32,
    kink_amp: f32,
    kink_freq: f32,
    rough1: f32,
    rough2: f32,
    roughe: f32,
    twist: f32,
}

struct Settings {
    from: i64,
    shape: f32,
    root: f32,
    tip: f32,
    close_tip: bool,
    bspline: bool,
    childtype: i64,
    child_num: i64,
    child_percent: i64,
    child_render_percent: i64,
    virtual_parents: f32,
    hair_length: f32,
    hair_step: usize,
    distr: i64,
    jitfac: f32,
    userjit: usize,
    randfac: f32,
    timetweak: f32,
    size: f32,
    randsize: f32,
    childrad: f32,
    childflat: f32,
    clumpfac: f32,
    clumppow: f32,
    clump_curve: Option<Curve>,
    clump_noise: bool,
    clump_noise_size: f32,
    kink: i64,
    kink_axis: usize,
    kink_amp: f32,
    kink_freq: f32,
    kink_shape: f32,
    kink_flat: f32,
    kink_amp_clump: f32,
    kink_extra_steps: usize,
    kink_amp_random: f32,
    kink_axis_random: f32,
    rough1: f32,
    rough1_size: f32,
    rough2: f32,
    rough2_size: f32,
    rough2_thres: f32,
    rough_end: f32,
    rough_end_shape: f32,
    rough_curve: Option<Curve>,
    twist: f32,
    twist_curve: Option<Curve>,
    randlength: f32,
    clength: f32,
    clength_thres: f32,
    parting_fac: f32,
    parting_min: f32,
    parting_max: f32,
    long_hair: bool,
    part_flag: i64,
    mat_slot: usize,
}

fn int_or(v: Value<'_>, name: &str, default: i64) -> i64 {
    if v.field(name).is_some() {
        v.int(name)
    } else {
        default
    }
}
fn float_or(v: Value<'_>, name: &str, default: f32) -> f32 {
    if v.field(name).is_some() {
        v.float(name)
    } else {
        default
    }
}

fn cycles_float(part: Value<'_>, name: &str) -> Option<f32> {
    let root = ["id.system_properties", "id.properties"]
        .into_iter()
        .filter_map(|f| part.follow(f))
        .find(|r| r.ty() == "IDProperty" && r.int("type") == 6)?;
    let group = root
        .list("data.group")
        .find(|p| p.ty() == "IDProperty" && p.int("type") == 6 && p.string("name") == "cycles")?;
    let p = group
        .list("data.group")
        .find(|p| p.string("name") == name)?;
    match p.int("type") {
        1 | 10 => Some(p.int("data.val") as f32),
        2 => Some(p.float("data.val")),
        _ => None,
    }
}
fn cycles_bool(part: Value<'_>, name: &str, default: bool) -> bool {
    cycles_float(part, name).map_or(default, |v| v != 0.)
}

fn parse_settings(
    part: Value<'_>,
    simplify_child: f32,
    use_simplify: bool,
    for_dupli: bool,
    use_render_params: bool,
) -> Option<Settings> {
    let ren_ok = if for_dupli {
        matches!(part.int("ren_as"), 6..=8)
    } else {
        part.int("ren_as") == 6
    };
    if part.ty() != "ParticleSettings" || part.int("type") != 2 || !ren_ok {
        return None;
    }
    let from = part.int("from");
    if !matches!(from, PART_FROM_VERT | PART_FROM_FACE | PART_FROM_VOLUME) {
        return None;
    }
    let legacy = part.field("shape").is_none();
    let (shape, root, tip, scale, close_tip) = if legacy {
        (
            cycles_float(part, "shape").unwrap_or(0.),
            cycles_float(part, "root_width").unwrap_or(1.),
            cycles_float(part, "tip_width").unwrap_or(0.),
            cycles_float(part, "radius_scale").unwrap_or(0.01),
            cycles_bool(part, "use_closetip", true),
        )
    } else {
        (
            part.float("shape"),
            part.float("rad_root"),
            part.float("rad_tip"),
            part.float("rad_scale"),
            part.int("shape_flag") & PART_SHAPE_CLOSE_TIP != 0,
        )
    };
    let rad = scale.max(0.) * 0.5;
    let childtype = part.int("childtype");
    if !(0..=2).contains(&childtype) {
        return None;
    }
    let child_render_percent = if part.field("child_render_percent").is_some() {
        part.int("child_render_percent")
    } else if part.field("ren_child_nbr").is_some() {
        part.int("ren_child_nbr")
    } else {
        100
    };
    let child_percent = if part.field("child_percent").is_some() {
        part.int("child_percent")
    } else if part.field("child_nbr").is_some() {
        part.int("child_nbr")
    } else {
        10
    };
    let raw_child = if use_render_params {
        child_render_percent
    } else {
        child_percent
    };
    let child_num = if childtype == 0 {
        0
    } else if use_simplify {
        (simplify_child * raw_child as f32) as i64
    } else {
        raw_child
    };
    let part_flag = part.int("flag");
    let _ = PART_CHILD_EFFECT;
    let kink = part.int("kink");
    if !matches!(
        kink,
        KINK_NO | KINK_CURL | KINK_RADIAL | KINK_WAVE | KINK_BRAID | KINK_SPIRAL
    ) {
        return None;
    }
    let child_flag = part.int("child_flag");
    let read_curve = |flag: i64, field: &str| -> Option<Curve> {
        if child_flag & flag == 0 {
            return None;
        }
        part.follow(field).and_then(curve::read)
    };
    let clump_curve = read_curve(PART_CHILD_USE_CLUMP_CURVE, "clumpcurve");
    let rough_curve = read_curve(PART_CHILD_USE_ROUGH_CURVE, "roughcurve");
    let twist_curve = read_curve(PART_CHILD_USE_TWIST_CURVE, "twistcurve");
    Some(Settings {
        from,
        shape,
        root: (rad * root).max(0.),
        tip: (rad * tip).max(0.),
        close_tip,
        bspline: part_flag & PART_HAIR_BSPLINE != 0,
        childtype,
        child_num,
        child_percent,
        child_render_percent,
        virtual_parents: float_or(part, "parents", 0.).max(0.),
        // Blender stores hair_length as normfac * 4.0 (lifetime=100 * timestep=0.04 * timetweak).
        hair_length: float_or(part, "normfac", 1.0).max(0.)
            * 4.0
            * float_or(part, "timetweak", 1.0).max(0.),
        hair_step: int_or(part, "hair_step", 5).max(1) as usize,
        distr: int_or(part, "distr", 0),
        jitfac: float_or(part, "jitfac", 1.0).max(0.),
        userjit: usize::try_from(int_or(part, "userjit", 0).max(0)).unwrap_or(0),
        randfac: float_or(part, "randfac", 0.0),
        timetweak: float_or(part, "timetweak", 1.0).max(0.),
        size: float_or(part, "size", 0.05).max(0.),
        randsize: float_or(part, "randsize", 0.0).clamp(0., 1.),
        childrad: float_or(part, "childrad", 0.2),
        childflat: float_or(part, "childflat", 0.),
        clumpfac: float_or(part, "clumpfac", 0.),
        clumppow: float_or(part, "clumppow", 0.),
        clump_curve,
        clump_noise: child_flag & PART_CHILD_USE_CLUMP_NOISE != 0,
        clump_noise_size: float_or(part, "clump_noise_size", 1.),
        kink,
        kink_axis: part.int("kink_axis").clamp(0, 2) as usize,
        kink_amp: float_or(part, "kink_amp", 0.2),
        kink_freq: float_or(part, "kink_freq", 2.),
        kink_shape: float_or(part, "kink_shape", 0.),
        kink_flat: float_or(part, "kink_flat", 0.),
        kink_amp_clump: float_or(part, "kink_amp_clump", 1.),
        kink_extra_steps: usize::try_from(int_or(part, "kink_extra_steps", 4).max(1)).ok()?,
        kink_amp_random: float_or(part, "kink_amp_random", 0.),
        kink_axis_random: float_or(part, "kink_axis_random", 0.),
        rough1: float_or(part, "rough1", 0.),
        rough1_size: float_or(part, "rough1_size", 1.),
        rough2: float_or(part, "rough2", 0.),
        rough2_size: float_or(part, "rough2_size", 1.),
        rough2_thres: float_or(part, "rough2_thres", 0.5),
        rough_end: float_or(part, "rough_end", 0.),
        rough_end_shape: float_or(part, "rough_end_shape", 1.),
        rough_curve,
        twist: float_or(part, "twist", 0.),
        twist_curve,
        randlength: float_or(part, "randlength", 0.),
        clength: float_or(part, "clength", 1.),
        clength_thres: float_or(part, "clength_thres", 0.),
        parting_fac: float_or(part, "parting_fac", 0.),
        parting_min: float_or(part, "parting_min", 0.),
        parting_max: float_or(part, "parting_max", 0.),
        long_hair: part_flag & PART_CHILD_LONG_HAIR != 0,
        part_flag,
        mat_slot: usize::try_from(part.int("omat").max(1) - 1).ok()?,
    })
}

fn faces(mesh: &Mesh) -> Option<Vec<Face>> {
    let count = mesh.face_count();
    if mesh.face_offsets.len() != count + 1 {
        return None;
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let start = usize::try_from(mesh.face_offsets[i]).ok()?;
        let verts = mesh.face_verts(i)?;
        match verts.len() {
            0..=2 => continue,
            3 | 4 => {
                let mut v = [0usize; 4];
                let mut corners = [u32::MAX; 4];
                for (k, &idx) in verts.iter().enumerate() {
                    let idx = usize::try_from(idx).ok()?;
                    if idx >= mesh.positions.len() {
                        return None;
                    }
                    v[k] = idx;
                    corners[k] = u32::try_from(start + k).ok()?;
                }
                out.push(Face {
                    v,
                    corners,
                    poly: i,
                    n: verts.len(),
                });
            }
            len => {
                // Fan-triangulate n-gons in polygon order to approximate MFace tessfaces.
                let v0 = usize::try_from(verts[0]).ok()?;
                if v0 >= mesh.positions.len() {
                    return None;
                }
                let c0 = u32::try_from(start).ok()?;
                for k in 1..len - 1 {
                    let v1 = usize::try_from(verts[k]).ok()?;
                    let v2 = usize::try_from(verts[k + 1]).ok()?;
                    if v1 >= mesh.positions.len() || v2 >= mesh.positions.len() {
                        return None;
                    }
                    out.push(Face {
                        v: [v0, v1, v2, 0],
                        corners: [
                            c0,
                            u32::try_from(start + k).ok()?,
                            u32::try_from(start + k + 1).ok()?,
                            u32::MAX,
                        ],
                        poly: i,
                        n: 3,
                    });
                }
            }
        }
    }
    Some(out)
}

fn compute_vertex_normals(mesh: &Mesh, faces: &[Face]) -> Vec<V3> {
    if mesh.normals.len() == mesh.positions.len() {
        return mesh.normals.clone();
    }
    let mut acc = vec![[0.0f32; 3]; mesh.positions.len()];
    let pos = &mesh.positions;
    for f in faces {
        let v0 = pos[f.v[0]];
        let v1 = pos[f.v[1]];
        let v2 = pos[f.v[2]];
        let n = cross(sub(v1, v0), sub(v2, v0));
        for &vi in &f.v[..f.n] {
            acc[vi] = add(acc[vi], n);
        }
    }
    for n in &mut acc {
        let (nn, l) = normalize_len(*n);
        *n = if l > 0.0 { nn } else { [0.0, 0.0, 1.0] };
    }
    acc
}

fn vert_frame(normal: V3) -> [V3; 3] {
    let (z, l) = normalize_len(normal);
    let z = if l > 0.0 { z } else { [0.0, 0.0, 1.0] };
    let up = if z[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let y = normalize(cross(z, up));
    let x = cross(y, z);
    [x, y, z]
}

fn transform_point_m4(m: &[[f32; 4]; 4], p: V3) -> V3 {
    [
        m[0][0] * p[0] + m[1][0] * p[1] + m[2][0] * p[2] + m[3][0],
        m[0][1] * p[0] + m[1][1] * p[1] + m[2][1] * p[2] + m[3][1],
        m[0][2] * p[0] + m[1][2] * p[1] + m[2][2] * p[2] + m[3][2],
    ]
}

fn face_mat(pos: &[[f32; 3]], f: &Face) -> ([V3; 3], V3) {
    let v0 = pos[f.v[0]];
    let v1 = pos[f.v[1]];
    let v2 = pos[f.v[2]];
    let z = normalize(cross(sub(v0, v1), sub(v1, v2)));
    let y = normalize(sub(v1, v0));
    let x = cross(y, z);
    ([x, y, z], [0.; 3])
}

fn face_point(pos: &[[f32; 3]], f: &Face, w: &[f32; 4]) -> V3 {
    let p = |i: usize| pos[f.v[i]];
    if f.n == 3 {
        interp3(p(0), p(1), p(2), [w[0], w[1], w[2]])
    } else {
        interp4(p(0), p(1), p(2), p(3), *w)
    }
}

fn emission_mat(pos: &[[f32; 3]], f: &Face, fuv: &[f32; 4]) -> ([V3; 3], V3) {
    let (axes, _) = face_mat(pos, f);
    let origin = face_point(pos, f, fuv);
    (axes, origin)
}

fn map_hair(axes: &[V3; 3], origin: V3, co: V3) -> V3 {
    add(
        add(add(origin, mul(axes[0], co[0])), mul(axes[1], co[1])),
        mul(axes[2], co[2]),
    )
}

fn vgroup_index(psys: Value<'_>, index: usize) -> usize {
    psys.field("vgroup")
        .and_then(|v| v.at(index))
        .map(|v| v.int(""))
        .unwrap_or(0)
        .max(0) as usize
}

fn group_weights(mesh: &Mesh, psys: Value<'_>, index: usize, neg: i64) -> Option<Vec<f32>> {
    let group = vgroup_index(psys, index);
    if group == 0 {
        return None;
    }
    let target = u32::try_from(group - 1).ok()?;
    let flip = neg & (1 << index) != 0;
    let mut out = Vec::with_capacity(mesh.positions.len());
    for w in &mesh.weights {
        let value = w.iter().find(|(g, _)| *g == target).map_or(0., |(_, w)| *w);
        out.push(if flip { 1. - value } else { value });
    }
    if out.len() != mesh.positions.len() {
        return None;
    }
    Some(out)
}

fn interp_value(face: &Face, values: &[f32], w: &[f32; 4]) -> f32 {
    let v = |i: usize| values[face.v[i]];
    let mut value = w[0] * v(0) + w[1] * v(1) + w[2] * v(2);
    if face.n == 4 {
        value += w[3] * v(3);
    }
    value.clamp(0., 1.)
}

fn interp_group(face: &Face, values: &[f32], w: &[f32; 4]) -> f32 {
    interp_value(face, values, w)
}

fn parent_path(
    keys: &[([f32; 3], f32)],
    axes: &[V3; 3],
    origin: V3,
    bspline: bool,
    segments: usize,
) -> Option<Vec<Key>> {
    if keys.len() < 2 {
        return None;
    }
    let birthtime = keys[0].1;
    let dietime = keys[keys.len() - 1].1;
    if !(birthtime.is_finite() && dietime.is_finite()) || birthtime >= dietime {
        return None;
    }
    let n = keys.len();
    let mut path = Vec::with_capacity(segments + 1);
    let mut hi = 1usize;
    for k in 0..=segments {
        let t = k as f32 / segments as f32;
        let real_t = birthtime + t * (dietime - birthtime);
        while hi + 1 < n && keys[hi].1 < real_t {
            hi += 1;
        }
        let lo = hi - 1;
        let k0 = if lo > 0 { keys[lo - 1].0 } else { keys[lo].0 };
        let k1 = keys[lo].0;
        let k2 = keys[hi].0;
        let k3 = if hi + 1 < n {
            keys[hi + 1].0
        } else {
            keys[hi].0
        };
        let dfra = keys[hi].1 - keys[lo].1;
        let kt = if dfra != 0. {
            (real_t - keys[lo].1) / dfra
        } else {
            0.
        };
        let local = interpolate_particle(&[k0, k1, k2, k3], kt, bspline);
        let co = map_hair(axes, origin, local);
        if !co.iter().all(|v| v.is_finite()) {
            return None;
        }
        path.push(Key {
            co,
            time: t,
            vel: [0.; 3],
            rot: unit_qt(),
        });
    }
    finish_parent_rotations(&mut path, axes);
    Some(path)
}

fn finish_parent_rotations(path: &mut [Key], axes: &[V3; 3]) {
    let segments = path.len() - 1;
    let rotmat = [axes[2], axes[1], axes[0]];
    let base = mat3_to_quat_legacy(rotmat);
    let mut prev_tangent = [0.; 3];
    for k in 1..=segments {
        if k == 1 {
            prev_tangent = normalize(sub(path[1].co, path[0].co));
            path[0].rot = unit_qt();
        } else {
            let tangent = normalize(sub(path[k].co, path[k - 1].co));
            let cosangle = dot(tangent, prev_tangent);
            if cosangle > 0.999999 {
                path[k - 1].rot = path[k - 2].rot;
            } else {
                let angle = safe_acos(cosangle);
                let normal = cross(prev_tangent, tangent);
                let q = axis_angle_to_quat(normal, angle);
                path[k - 1].rot = mul_qt_qtqt(q, path[k - 2].rot);
            }
            prev_tangent = tangent;
        }
        path[k].vel = sub(path[k].co, path[k - 1].co);
        if k == 1 {
            path[0].vel = path[k].vel;
        }
        path[k].time = k as f32 / segments as f32;
    }
    if segments > 0 {
        path[segments].rot = path[segments - 1].rot;
    }
    path[0].rot = base;
    path[0].time = 0.;
}

#[inline]
fn shaperadius(shape: f32, root: f32, tip: f32, time: f32) -> f32 {
    let mut radius = (1. - time).clamp(0., 1.);
    if shape != 0. {
        let s = shape.clamp(-0.999_999, 0.999_999);
        if s < 0. {
            radius = radius.powf(1. + s);
        } else {
            radius = radius.powf(1. / (1. - s));
        }
    }
    radius * (root - tip) + tip
}

struct Child {
    parent: usize,
    num: usize,
    pa: [i32; 4],
    w: [f32; 4],
    fuv: [f32; 4],
}

fn sphere_child(rng: &mut Rng) -> [f32; 4] {
    loop {
        let x = 2. * rng.get_float() - 1.;
        let y = 2. * rng.get_float() - 1.;
        let z = 2. * rng.get_float() - 1.;
        if x * x + y * y + z * z < 1. {
            return [x, y, z, 0.];
        }
    }
}

fn simple_children(psys: Value<'_>, parents: usize, num: usize) -> Option<Vec<Child>> {
    if num == 0 || parents == 0 {
        return None;
    }
    let mut rng = Rng::from_random(
        (31415926u32)
            .wrapping_add(psys.int("seed") as u32)
            .wrapping_add(int_or(psys, "child_seed", 0) as u32),
    );
    let mut out = Vec::with_capacity(parents.checked_mul(num)?);
    for _ in 0..num {
        for p in 0..parents {
            out.push(Child {
                parent: p,
                num: 0,
                pa: [0; 4],
                w: [0.; 4],
                fuv: sphere_child(&mut rng),
            });
        }
    }
    Some(out)
}

fn face_area(pos: &[[f32; 3]], f: &Face) -> f32 {
    let a = pos[f.v[0]];
    let b = pos[f.v[1]];
    let c = pos[f.v[2]];
    if f.n == 3 {
        len(cross(sub(b, a), sub(c, a))) * 0.5
    } else {
        let d = pos[f.v[3]];
        len(cross(sub(b, a), sub(c, a))) * 0.5 + len(cross(sub(c, a), sub(d, a))) * 0.5
    }
}

fn clamp_texspace_size(mut size: [f32; 3]) -> [f32; 3] {
    // Matches BKE_mesh_texspace_calc so flat emitters (e.g. planes with size.z == 0) work.
    for s in &mut size {
        if !s.is_finite() || *s == 0.0 {
            *s = 1.0;
        } else if *s > 0.0 && *s < 0.00001 {
            *s = 0.00001;
        } else if *s < 0.0 && *s > -0.00001 {
            *s = -0.00001;
        }
    }
    size
}

fn texspace(mesh_old: u64, file: &crate::Blend<'_>, rest_pos: &[[f32; 3]]) -> ([f32; 3], [f32; 3]) {
    if let Some(id) = (mesh_old != 0).then(|| file.get(mesh_old)).flatten() {
        let loc = if id.field("texspace_location").is_some() {
            id.floats::<3>("texspace_location")
        } else {
            id.floats::<3>("loc")
        };
        let size = if id.field("texspace_size").is_some() {
            id.floats::<3>("texspace_size")
        } else {
            id.floats::<3>("size")
        };
        let flag = int_or(id, "texspace_flag", 0);
        let auto_uneval = (flag & 1 != 0) && (flag & (1 << 2) == 0);
        if !auto_uneval && loc.iter().all(|v| v.is_finite()) && size.iter().any(|&s| s != 0.) {
            return (loc, clamp_texspace_size(size));
        }
    }
    if let Some(&first) = rest_pos.first() {
        let mut mn = first;
        let mut mx = first;
        for &p in &rest_pos[1..] {
            for a in 0..3 {
                mn[a] = mn[a].min(p[a]);
                mx[a] = mx[a].max(p[a]);
            }
        }
        let loc = [
            0.5 * (mn[0] + mx[0]),
            0.5 * (mn[1] + mx[1]),
            0.5 * (mn[2] + mx[2]),
        ];
        let size = [
            0.5 * (mx[0] - mn[0]),
            0.5 * (mx[1] - mn[1]),
            0.5 * (mx[2] - mn[2]),
        ];
        return (loc, clamp_texspace_size(size));
    }
    ([0.0; 3], [1.0; 3])
}

fn interpolated_children(
    psys: Value<'_>,
    rest_pos: &[[f32; 3]],
    faces: &[Face],
    parents: &[ParentData],
    num: usize,
    settings: &Settings,
    vg_density: Option<&[f32]>,
    space: ([f32; 3], [f32; 3]),
) -> Option<Vec<Child>> {
    let parent_n = parents.len();
    let tot = parent_n.checked_mul(num)?;
    if tot == 0 || faces.is_empty() {
        return None;
    }
    // Weight faces by rest-pose area so children stay anchored when the emitter deforms.
    let mut weights = Vec::with_capacity(faces.len());
    let mut totw = 0f32;
    for f in faces {
        let mut w = face_area(rest_pos, f);
        if let Some(vg) = vg_density {
            let mut tw = vg[f.v[0]] + vg[f.v[1]] + vg[f.v[2]];
            if f.n == 4 {
                tw = (tw + vg[f.v[3]]) * 0.25;
            } else {
                tw /= 3.;
            }
            w *= tw;
        }
        weights.push(w);
        totw += w;
    }
    if totw.is_nan() || totw <= 0. {
        return None;
    }
    let inv = 1. / totw;
    let mut sum = Vec::with_capacity(faces.len());
    let mut map = Vec::with_capacity(faces.len());
    let mut acc = 0f32;
    for (i, w) in weights.iter().enumerate() {
        if *w > 0. {
            let prev = acc;
            acc += *w * inv;
            if acc > prev {
                sum.push(acc);
                map.push(i);
            }
        }
    }
    let mapped = sum.len();
    if mapped == 0 {
        return None;
    }
    let mut elements = Vec::with_capacity(tot);
    if settings.part_flag & PART_TRAND != 0 {
        let mut rng = Rng::from_random(
            (31415926u32)
                .wrapping_add(psys.int("seed") as u32)
                .wrapping_add(int_or(psys, "child_seed", 0) as u32),
        );
        let last = sum[mapped - 1];
        for _ in 0..tot {
            let p = rng.get_float() * last;
            let idx = binary_search(&sum, p);
            elements.push(map[idx]);
        }
    } else {
        let step = if tot < 2 { 0.5 } else { 1.0 / tot as f64 };
        let mut p = if tot < mapped {
            0.5 / mapped as f64
        } else {
            step * 0.5
        };
        let mut i = 0usize;
        for _ in 0..tot {
            while i < mapped - 1 && p > f64::from(sum[i]) {
                i += 1;
            }
            elements.push(map[i]);
            p += step;
        }
    }
    if settings.virtual_parents == 0.0 {
        elements.sort_unstable();
    }
    // Generate deterministic (randu, randv) draws in exact Blender RNG order,
    // then run barycentric weight computation and KD-tree queries in parallel.
    let mut rng = Rng::new((31415926u32).wrapping_add(psys.int("seed") as u32));
    let mut uvs = Vec::with_capacity(tot);
    for _ in 0..tot {
        let randu = rng.get_float();
        let randv = rng.get_float();
        rng.step();
        uvs.push((randu, randv));
    }
    // The parent tree uses orco transformed by the object's texspace (one
    // extra BKE_mesh_orco_verts_transform outside psys_particle_on_dm).
    let lo = space.0;
    let sz = space.1;
    let space_p = |p: V3| {
        [
            lo[0] + p[0] * sz[0],
            lo[1] + p[1] * sz[1],
            lo[2] + p[2] * sz[2],
        ]
    };
    let parent_items: Vec<(V3, u32)> = parents
        .iter()
        .enumerate()
        .map(|(idx, pa)| {
            let rp = if settings.from == PART_FROM_VERT {
                rest_pos[pa.vert]
            } else {
                face_point(rest_pos, &faces[pa.face], &pa.fuv)
            };
            (space_p(rp), idx as u32)
        })
        .collect();
    let tree = KdTree3::build(&parent_items);
    let build_one = |(face_i, (randu, randv)): (&usize, &(f32, f32))| -> Child {
        let face_i = *face_i;
        let f = &faces[face_i];
        let fuv = uv_to_w(*randu, *randv, f.n == 4);
        let point = face_point(rest_pos, f, &fuv);
        let q = space_p(point);
        // Up to three nearest parents; weights 2^(-6 d / maxd).
        let (maxw, best) = tree.find_nearest_3(q);
        let mut cpa = Child {
            parent: 0,
            num: face_i,
            pa: [-1; 4],
            w: [0.; 4],
            fuv,
        };
        if maxw > 0 {
            let maxd = best[maxw - 1].0;
            let mut wsum = 0f32;
            for (k, &(d, p)) in best[..maxw].iter().enumerate() {
                let w = if maxd > 0. {
                    2f64.powf(f64::from(-6. * d / maxd)) as f32
                } else {
                    1.
                };
                cpa.pa[k] = p as i32;
                cpa.w[k] = w;
                wsum += w;
            }
            if wsum > 0. {
                let inv_w = 1.0 / wsum;
                for w in &mut cpa.w {
                    *w *= inv_w;
                }
            }
            cpa.parent = cpa.pa[0].max(0) as usize;
        }
        cpa
    };
    let out = if tot >= 2048 {
        elements
            .par_iter()
            .zip(uvs.par_iter())
            .map(build_one)
            .collect()
    } else {
        elements.iter().zip(uvs.iter()).map(build_one).collect()
    };
    Some(out)
}

fn binary_search(sum: &[f32], value: f32) -> usize {
    let n = sum.len();
    if n == 1 {
        return 0;
    }
    if sum[0] >= value {
        return 0;
    }
    if sum[n - 2] < value {
        return n - 1;
    }
    let (mut low, mut high) = (0usize, n - 1);
    while low < high {
        let mid = (low + high) / 2;
        if sum[mid] >= value && sum[mid - 1] < value {
            return mid;
        }
        if sum[mid] > value {
            high = mid - 1;
        } else {
            low = mid + 1;
        }
    }
    low
}

#[inline]
fn uv_to_w(mut u: f32, mut v: f32, quad: bool) -> [f32; 4] {
    if !quad {
        if u + v > 1. {
            v = 1. - v;
        } else {
            u = 1. - u;
        }
        poly_weights_4(&[[0., 0.], [1., 0.], [1., 1.]], [u, v])
    } else {
        poly_weights_4(&[[0., 0.], [1., 0.], [1., 1.], [0., 1.]], [u, v])
    }
}

fn child_offset(fuv: &[f32; 4], parent: &Key, par_rot: Q4, flat: f32, radius: f32) -> Key {
    let mut co = [fuv[0] * radius, fuv[1] * radius, fuv[2] * radius];
    co[0] *= flat;
    let co = mul_qt_v3(par_rot, co);
    Key {
        co: add(co, parent.co),
        time: 0.,
        vel: parent.vel,
        rot: par_rot,
    }
}

fn do_clump_level(
    state: &mut V3,
    co: V3,
    par_co: V3,
    time: f32,
    clumpfac: f32,
    clumppow: f32,
    pa_clump: f32,
    clumpcurve: Option<&Curve>,
) -> f32 {
    if let Some(curve) = clumpcurve {
        let c = pa_clump * (1. - curve.eval(time).clamp(0., 1.));
        *state = interp(co, par_co, c);
        c
    } else if clumpfac != 0. {
        let cpow = if clumppow < 0. {
            1. + clumppow
        } else {
            1. + 9. * clumppow
        };
        let c = if clumpfac < 0. {
            -clumpfac * pa_clump * (1. - f64::from(time)).powf(f64::from(cpow)) as f32
        } else {
            clumpfac * pa_clump * f64::from(time).powf(f64::from(cpow)) as f32
        };
        *state = interp(co, par_co, c);
        c
    } else {
        0.
    }
}

fn do_clump(
    state: &mut V3,
    par_co: V3,
    time: f32,
    orco_offset: V3,
    ptex_clump: f32,
    s: &Settings,
) -> f32 {
    if s.clump_noise && s.clump_noise_size != 0. {
        let noisevec = mul(orco_offset, 1. / s.clump_noise_size);
        let (_, pa) = noise::voronoi(noisevec[0], noisevec[1], noisevec[2]);
        let center = add(par_co, mul([pa[0], pa[1], pa[2]], s.clump_noise_size));
        do_clump_level(
            state,
            *state,
            center,
            time,
            s.clumpfac,
            s.clumppow,
            ptex_clump,
            s.clump_curve.as_ref(),
        );
    }
    do_clump_level(
        state,
        *state,
        par_co,
        time,
        s.clumpfac,
        s.clumppow,
        ptex_clump,
        s.clump_curve.as_ref(),
    )
}

fn do_kink(
    state: &mut V3,
    par_co: V3,
    par_vel: V3,
    par_rot: Q4,
    time: f32,
    freq: f32,
    shape: f32,
    amplitude: f32,
    flat: f32,
    kind: i64,
    axis: usize,
    smooth_start: bool,
) {
    if matches!(kind, KINK_NO | KINK_SPIRAL) {
        return;
    }
    let mut time = time.clamp(0., 1.);
    if shape != 0. && kind != KINK_BRAID {
        let s = shape.clamp(-0.999_999, 0.999_999);
        if s < 0. {
            time = time.powf(1. + s);
        } else {
            time = time.powf(1. / (1. - s));
        }
    }
    let t = time * freq * std::f32::consts::PI;
    let dt = if smooth_start {
        let d = t.abs().clamp(0., std::f32::consts::PI);
        (d / 2.).sin()
    } else {
        1.
    };
    let mut kink = [1f32, 0., 0.];
    if kind != KINK_RADIAL {
        kink[axis] = 1.;
        kink = mul_qt_v3(par_rot, kink);
        kink = sub(kink, project(kink, par_vel));
        kink = normalize(kink);
    }
    let mut result = *state;
    let par_vec = sub(par_co, *state);
    match kind {
        KINK_CURL => {
            let mut curl = mul(kink, amplitude);
            let q = axis_angle_to_quat(par_vel, t);
            curl = mul_qt_v3(q, curl);
            let pv = interp(*state, par_co, flat);
            result = add(pv, curl);
        }
        KINK_RADIAL => {
            let mut out = result;
            if flat > 0. {
                let p = project(par_vec, par_vel);
                out = madd(out, p, flat);
            }
            out = madd(out, par_vec, -amplitude * t.sin());
            result = out;
        }
        KINK_WAVE => {
            let mut out = madd(result, kink, amplitude * t.sin());
            if flat > 0. {
                let p = project(par_vec, kink);
                out = madd(out, p, flat);
                let p = project(par_vec, par_vel);
                out = madd(out, p, flat);
            }
            result = out;
        }
        KINK_BRAID => {
            let mut y_vec = mul_qt_v3(par_rot, [0., 1., 0.]);
            let mut z_vec = mul_qt_v3(par_rot, [0., 0., 1.]);
            let neg_par = mul(par_vec, -1.);
            let vec_one = normalize(neg_par);
            let inp_y = dot(y_vec, vec_one);
            let inp_z = dot(z_vec, vec_one);
            let pi_3 = std::f32::consts::FRAC_PI_3;
            let pi_6 = std::f32::consts::FRAC_PI_6;
            let mut state_co = if inp_y > 0.5 {
                let sc = y_vec;
                y_vec = mul(y_vec, amplitude * t.cos());
                z_vec = mul(z_vec, amplitude * 0.5 * (2. * t).sin());
                sc
            } else if inp_z > 0. {
                let sc = madd(mul(z_vec, pi_3.sin()), y_vec, -0.5);
                y_vec = mul(y_vec, -amplitude * (t + pi_3).cos());
                z_vec = mul(z_vec, amplitude * 0.5 * (2. * t + pi_6).cos());
                sc
            } else {
                let sc = madd(mul(z_vec, -pi_3.sin()), y_vec, -0.5);
                y_vec = mul(y_vec, amplitude * -(t + pi_6).sin());
                z_vec = mul(z_vec, amplitude * 0.5 * -(2. * t + pi_3).sin());
                sc
            };
            state_co = add(mul(state_co, amplitude), par_co);
            let (pv_dir, pv_len) = normalize_len(sub(*state, state_co));
            let clamped_pv = mul(pv_dir, pv_len.min(amplitude * 0.5));
            state_co = add(add(add(par_co, y_vec), z_vec), clamped_pv);
            let blend_end = 2. * std::f32::consts::PI * (1. + shape);
            if t < blend_end && blend_end > 0. {
                let fac = f64::from(t / blend_end).max(0.).sqrt() as f32;
                result = interp(result, state_co, fac);
            } else {
                result = state_co;
            }
        }
        _ => {}
    }
    if dt < 1. {
        *state = interp(*state, result, dt);
    } else {
        *state = result;
    }
}

fn do_rough(loc: V3, mat: &[V3; 3], t: f32, fac: f32, size: f32, thres: f32, state: &mut V3) {
    if thres != 0. && (-1.5 + loc[0] + loc[1] + loc[2]).abs() < 1.5 * thres {
        return;
    }
    let rco = mul(loc, t);
    let rough = [
        -1. + 2. * noise::turbulence(size, rco[0], rco[1], rco[2], 2),
        -1. + 2. * noise::turbulence(size, rco[1], rco[2], rco[0], 2),
        -1. + 2. * noise::turbulence(size, rco[2], rco[0], rco[1], 2),
    ];
    *state = madd(*state, mat[0], fac * rough[0]);
    *state = madd(*state, mat[1], fac * rough[1]);
    *state = madd(*state, mat[2], fac * rough[2]);
}

fn do_rough_end(loc: V3, mat: &[V3; 3], t: f32, fac: f32, shape: f32, state: &mut V3) {
    let roughfac = fac * f64::from(t).powf(f64::from(shape)) as f32;
    let r = [
        (-1. + 2. * loc[0]) * roughfac,
        (-1. + 2. * loc[1]) * roughfac,
    ];
    *state = madd(*state, mat[0], r[0]);
    *state = madd(*state, mat[1], r[1]);
}

// Returns per-child modifier multipliers matching Blender's
// get_child_modifier_parameters (and culls when exist < frand).
#[inline]
fn modifier_parameters(
    s: &Settings,
    psys_seed: i64,
    child_index: usize,
    face: Option<&Face>,
    vert: usize,
    fuv: &[f32; 4],
    vg: &BTreeMap<usize, Vec<f32>>,
    ptex_exist: f32,
    ptex_length: f32,
) -> Option<ChildModParams> {
    let i = child_index;
    if ptex_exist < psys_frand(psys_seed, (i + 24) as u32) {
        return None;
    }
    let mut length = ptex_length * (1. - s.randlength * psys_frand(psys_seed, (i + 26) as u32));
    if s.clength_thres < psys_frand(psys_seed, (i + 27) as u32) {
        length *= s.clength;
    }
    let sample_vg = |idx: usize| -> f32 {
        let Some(w) = vg.get(&idx) else {
            return 1.0;
        };
        match face {
            Some(f) => interp_group(f, w, fuv),
            None => w.get(vert).copied().unwrap_or(1.0).clamp(0., 1.),
        }
    };
    length *= sample_vg(VG_LENGTH);
    Some(ChildModParams {
        length,
        clump: sample_vg(VG_CLUMP),
        kink_amp: 1.0,
        kink_freq: sample_vg(VG_KINK),
        rough1: sample_vg(VG_ROUGH1),
        rough2: sample_vg(VG_ROUGH2),
        roughe: sample_vg(VG_ROUGHE),
        twist: sample_vg(VG_TWIST),
    })
}

fn do_kink_spiral_deform(
    state: &mut V3,
    dir: V3,
    kink: V3,
    time: f32,
    freq: f32,
    shape: f32,
    amplitude: f32,
    spiral_start: V3,
) {
    let time = time.clamp(0., 1.);
    let b = shape * (1.0 + 5.0f32.sqrt()) / std::f32::consts::PI * 0.25;
    let start_angle = (if b != 0.0 {
        (1.0 / b).atan()
    } else {
        -std::f32::consts::FRAC_PI_2
    }) + if b > 0.0 {
        -std::f32::consts::FRAC_PI_2
    } else {
        std::f32::consts::FRAC_PI_2
    };
    let mut theta = freq * time * 2.0 * std::f32::consts::PI;
    let radius = amplitude * (b * theta).exp();
    if amplitude < 0.0 {
        theta = -theta;
    }
    let spiral_axis = normalize(cross(dir, kink));
    let mut vec = mul(kink, -radius);
    vec = rotate(vec, spiral_axis, theta);
    vec = madd(vec, kink, amplitude);
    vec = rotate(vec, spiral_axis, -start_angle);
    *state = add(spiral_start, vec);
}

fn apply_child_modifiers(
    s: &Settings,
    psys_seed: i64,
    child_seed: i64,
    child_index: usize,
    obmat_rot: &[V3; 3],
    keys: &mut Vec<Key>,
    parent: &[Key],
    mat: &[V3; 3],
    orco: V3,
    par_orco: V3,
    params: ChildModParams,
) -> usize {
    let totkeys = keys.len();
    let segments = totkeys - 1;
    let ptex_len = params.length;
    let rough1 = s.rough1 * params.rough1;
    let rough2 = s.rough2 * params.rough2;
    let rough_end = s.rough_end * params.roughe;
    let kink_freq = s.kink_freq * params.kink_freq;
    let kink_amp_base = s.kink_amp * params.kink_amp;
    if s.twist != 0. && s.childtype == 1 {
        let twist_scale = (params.twist - 0.5) * 2.0;
        let axis_of = |time: f32| -> V3 {
            let idx = ((time * segments as f32) as i64).clamp(0, segments as i64) as usize;
            if idx > 0 {
                sub(parent[idx].co, parent[idx - 1].co)
            } else {
                sub(parent[1].co, parent[0].co)
            }
        };
        for k in 0..totkeys {
            let t = k as f32 / segments as f32;
            let axis = axis_of(t);
            let mut angle = s.twist * twist_scale;
            if let Some(c) = &s.twist_curve {
                let step = 1. / segments as f32;
                let mut integral = 0f32;
                let mut x = 0f32;
                while x < t {
                    integral += c.eval(x).clamp(0., 1.) * step;
                    x += step;
                }
                angle *= integral;
            } else {
                angle *= t;
            }
            let par_co = parent[k].co;
            let mut vec = sub(keys[k].co, par_co);
            vec = rotate(vec, axis, angle * 2. * std::f32::consts::PI);
            keys[k].co = add(vec, par_co);
        }
    }
    let orco_offset = sub(orco, par_orco);
    let rand_vec = if s.rough_curve.is_none() && (rough2 > 0. || rough_end > 0.) {
        psys_frand_vec(psys_seed, (child_index + 27) as u32)
    } else {
        [0.; 3]
    };
    if s.kink == KINK_SPIRAL {
        if ptex_len <= 0.0 {
            return 0;
        }
        let extrakeys = s.kink_extra_steps;
        let seed = (child_seed as i32).wrapping_add(child_index as i32);
        let kink_amp = kink_amp_base
            * (1.0 - s.kink_amp_random * psys_frand(psys_seed, 93541u32.wrapping_add(seed as u32)));
        let cut_time = (totkeys - 1) as f32 * ptex_len.clamp(0.0, 1.0);
        let mut start_index = totkeys - 1;
        let mut spiral_start = keys[totkeys - 1].co;
        let mut spiral_start_time = 1.0f32;
        let mut spiral_par_co = parent[totkeys - 1].co;
        let mut spiral_par_vel = parent[totkeys - 1].vel;
        let mut spiral_par_rot = parent[totkeys - 1].rot;
        for k in 0..totkeys - 1 {
            if (k + 1) as f32 >= cut_time {
                let fac = cut_time - k as f32;
                start_index = k + 1;
                spiral_start_time = (k as f32 + fac) / (totkeys - 1) as f32;
                spiral_start = interp(keys[k].co, keys[k + 1].co, fac);
                spiral_par_co = interp(parent[k].co, parent[k + 1].co, fac);
                spiral_par_vel = interp(parent[k].vel, parent[k + 1].vel, fac);
                spiral_par_rot = interp_qt(parent[k].rot, parent[k + 1].rot, fac);
                break;
            }
        }
        let end_index = start_index + extrakeys;
        if keys.len() < end_index {
            let last = keys.last().cloned().unwrap();
            keys.resize(end_index, last);
        }
        let kink_base = obmat_rot[s.kink_axis];
        let mut dir = [0.0f32; 3];
        for k in 0..end_index {
            let (par_time, par_co, _par_vel, _par_rot_raw) = if k < start_index {
                dir = normalize(sub(keys[k + 1].co, keys[k].co));
                (
                    k as f32 / (totkeys - 1) as f32,
                    parent[k].co,
                    parent[k].vel,
                    parent[k].rot,
                )
            } else {
                let spiral_time = if extrakeys > 1 {
                    (k - start_index) as f32 / (extrakeys - 1) as f32
                } else {
                    0.0
                };
                let mut kink = normalize(sub(kink_base, project(kink_base, dir)));
                if s.kink_axis_random > 0.0 {
                    let a = s.kink_axis_random
                        * (psys_frand(psys_seed, 7112u32.wrapping_add(seed as u32)) * 2.0 - 1.0)
                        * std::f32::consts::PI;
                    kink = rotate(kink, dir, a);
                }
                do_kink_spiral_deform(
                    &mut keys[k].co,
                    dir,
                    kink,
                    spiral_time,
                    kink_freq,
                    s.kink_shape,
                    kink_amp,
                    spiral_start,
                );
                (
                    spiral_start_time,
                    spiral_par_co,
                    spiral_par_vel,
                    spiral_par_rot,
                )
            };
            let mut state = keys[k].co;
            do_clump(&mut state, par_co, par_time, orco_offset, params.clump, s);
            if let Some(curve) = &s.rough_curve {
                let fac = rough1 * curve.eval(par_time).clamp(0., 1.);
                do_rough(orco, mat, par_time, fac, s.rough1_size, 0., &mut state);
            } else {
                if rough1 > 0. {
                    do_rough(orco, mat, par_time, rough1, s.rough1_size, 0., &mut state);
                }
                if rough2 > 0. {
                    do_rough(
                        rand_vec,
                        mat,
                        par_time,
                        rough2,
                        s.rough2_size,
                        s.rough2_thres,
                        &mut state,
                    );
                }
                if rough_end > 0. {
                    do_rough_end(rand_vec, mat, par_time, rough_end, s.rough_end_shape, &mut state);
                }
            }
            keys[k].co = state;
        }
        return end_index - 1;
    }
    let inv_seg = 1.0 / segments as f32;
    for k in 0..totkeys {
        let t = k as f32 * inv_seg;
        let par = &parent[k];
        let par_rot = if k > 0 {
            mul_qt_qtqt(par.rot, parent[0].rot)
        } else {
            parent[0].rot
        };
        let mut state = keys[k].co;
        let clump = do_clump(&mut state, par.co, t, orco_offset, params.clump, s);
        if kink_freq != 0. && s.kink != KINK_NO {
            let amp = kink_amp_base * (1. - s.kink_amp_clump * clump);
            do_kink(
                &mut state,
                par.co,
                par.vel,
                par_rot,
                t,
                kink_freq,
                s.kink_shape,
                amp,
                s.kink_flat,
                s.kink,
                s.kink_axis,
                s.childtype == 2,
            );
        }
        if let Some(curve) = &s.rough_curve {
            let fac = rough1 * curve.eval(t).clamp(0., 1.);
            do_rough(orco, mat, t, fac, s.rough1_size, 0., &mut state);
        } else {
            if rough1 > 0. {
                do_rough(orco, mat, t, rough1, s.rough1_size, 0., &mut state);
            }
            if rough2 > 0. {
                do_rough(
                    rand_vec,
                    mat,
                    t,
                    rough2,
                    s.rough2_size,
                    s.rough2_thres,
                    &mut state,
                );
            }
            if rough_end > 0. {
                do_rough_end(rand_vec, mat, t, rough_end, s.rough_end_shape, &mut state);
            }
        }
        keys[k].co = state;
    }
    // Crop the strand at ptex length, exactly as psys_apply_child_modifiers.
    if ptex_len <= 0. {
        return 0;
    }
    let step_length = inv_seg;
    let mut cur = 0f32;
    for k in 1..totkeys {
        if cur + step_length > ptex_len {
            let d = sub(keys[k].co, keys[k - 1].co);
            let fac = (ptex_len - cur) / step_length;
            keys[k].co = add(keys[k - 1].co, mul(d, fac));
            return k;
        }
        cur += step_length;
    }
    segments
}

/// Duplication metadata per emitted curve for `PART_DRAW_OB` / `PART_DRAW_GR` hair systems.
#[derive(Clone, Copy, Debug)]
pub struct DupliStrand {
    pub particle_index: usize,
    pub parent_index: usize,
    pub parent_face: usize,
    pub parent_fuv: [f32; 4],
    pub size: f32,
}

/// Tessellated render keys and radii for one particle PATH hair system.
pub struct StrandSet {
    pub positions: Vec<[f32; 3]>,
    pub radii: Vec<f32>,
    pub offsets: Vec<u32>,
    pub material_slot: usize,
    /// Emitter polygon index and interpolation weights for each output curve.
    pub emission: Vec<(usize, [f32; 4])>,
    /// Absolute corner indices into `mesh.corner_verts` for each output curve
    /// (`u32::MAX` for unused slots or vertex-only emission without faces).
    pub emission_corners: Vec<[u32; 4]>,
    /// Per-curve duplication metadata when evaluated for object/collection instancing.
    pub dupli: Vec<DupliStrand>,
}

/// Optional evaluation parameters for [`particle_strands_with_options`].
#[derive(Clone, Copy)]
pub struct HairEvalOptions<'a> {
    pub simplify_child: f32,
    pub use_simplify: bool,
    pub use_render_params: bool,
    pub obmat_rot: &'a [[f32; 3]; 3],
    /// Column-major inverse of the emitter's world matrix, used when
    /// `PSYS_GLOBAL_HAIR` stores keys in world space.
    pub obmat_inv: Option<&'a [[f32; 4]; 4]>,
    pub frame: Option<f32>,
    pub tex_sampler: Option<HairTexSampler<'a>>,
    pub for_dupli: bool,
}

const IDENTITY_ROT: [[f32; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

pub fn particle_strands(
    modifier: Value<'_>,
    mesh: &Mesh,
    simplify_child: f32,
    use_simplify: bool,
) -> Option<StrandSet> {
    particle_strands_with_rest(modifier, mesh, mesh, true, simplify_child, use_simplify)
}

pub fn particle_strands_with_rest(
    modifier: Value<'_>,
    mesh: &Mesh,
    rest_mesh: &Mesh,
    deformed_only: bool,
    simplify_child: f32,
    use_simplify: bool,
) -> Option<StrandSet> {
    particle_strands_with_sampler(
        modifier,
        mesh,
        rest_mesh,
        deformed_only,
        simplify_child,
        use_simplify,
        &IDENTITY_ROT,
        None,
    )
}

/// Sampler returning `(exist, length)` particle texture multipliers for `(face, fuv)`.
pub type HairTexSampler<'a> = &'a (dyn Fn(usize, &[f32; 4]) -> (f32, f32) + Sync);

pub fn particle_strands_with_sampler(
    modifier: Value<'_>,
    mesh: &Mesh,
    rest_mesh: &Mesh,
    deformed_only: bool,
    simplify_child: f32,
    use_simplify: bool,
    obmat_rot: &[[f32; 3]; 3],
    tex_sampler: Option<HairTexSampler<'_>>,
) -> Option<StrandSet> {
    particle_strands_with_options(
        modifier,
        mesh,
        rest_mesh,
        deformed_only,
        HairEvalOptions {
            simplify_child,
            use_simplify,
            use_render_params: true,
            obmat_rot,
            obmat_inv: None,
            frame: None,
            tex_sampler,
            for_dupli: false,
        },
    )
}

pub fn particle_dupli_strands(
    modifier: Value<'_>,
    mesh: &Mesh,
    rest_mesh: &Mesh,
    deformed_only: bool,
    simplify_child: f32,
    use_simplify: bool,
    obmat_rot: &[[f32; 3]; 3],
    tex_sampler: Option<HairTexSampler<'_>>,
) -> Option<StrandSet> {
    particle_strands_with_options(
        modifier,
        mesh,
        rest_mesh,
        deformed_only,
        HairEvalOptions {
            simplify_child,
            use_simplify,
            use_render_params: true,
            obmat_rot,
            obmat_inv: None,
            frame: None,
            tex_sampler,
            for_dupli: true,
        },
    )
}

pub fn particle_strands_with_options(
    modifier: Value<'_>,
    mesh: &Mesh,
    rest_mesh: &Mesh,
    deformed_only: bool,
    opts: HairEvalOptions<'_>,
) -> Option<StrandSet> {
    eval_particle_strands(modifier, mesh, rest_mesh, deformed_only, opts)
}

#[derive(Default)]
struct StrandChunk {
    positions: Vec<[f32; 3]>,
    radii: Vec<f32>,
    lengths: Vec<u32>,
    emission: Vec<(usize, [f32; 4])>,
    emission_corners: Vec<[u32; 4]>,
    dupli: Vec<DupliStrand>,
}

#[inline]
fn push_curve_into(
    chunk: &mut StrandChunk,
    dists: &mut Vec<f32>,
    pts: &[Key],
    max_k: usize,
    keys_per_curve: usize,
    s: &Settings,
    do_close: bool,
) -> bool {
    if max_k == 0 {
        return false;
    }
    let out_keys = if s.kink == KINK_SPIRAL && pts.len() > keys_per_curve {
        max_k + 1
    } else {
        keys_per_curve
    };
    if out_keys < 2 {
        return false;
    }
    dists.clear();
    let pos_start = chunk.positions.len();
    let rad_start = chunk.radii.len();
    let mut prev = [0f32; 3];
    let mut curve_length = 0f32;
    for step in 0..out_keys {
        let co = if step <= max_k {
            match pts.get(step) {
                Some(k) => k.co,
                None => {
                    chunk.positions.truncate(pos_start);
                    return false;
                }
            }
        } else {
            prev
        };
        if !co[0].is_finite() || !co[1].is_finite() || !co[2].is_finite() {
            chunk.positions.truncate(pos_start);
            return false;
        }
        if step > 0 {
            curve_length += len(sub(co, prev));
        }
        prev = co;
        chunk.positions.push(co);
        dists.push(curve_length);
    }
    let inv_len = if curve_length > 0. {
        1.0 / curve_length
    } else {
        0.0
    };
    for (i, &distance) in dists.iter().enumerate() {
        let time = distance * inv_len;
        let mut r = shaperadius(s.shape, s.root, s.tip, time);
        if do_close && i + 1 == out_keys {
            r = 0.;
        }
        if !r.is_finite() || r < 0. {
            chunk.positions.truncate(pos_start);
            chunk.radii.truncate(rad_start);
            return false;
        }
        chunk.radii.push(r);
    }
    chunk.lengths.push(out_keys as u32);
    true
}

fn read_embedded_hair_dynamics(system: Value<'_>, frame: f32) -> Option<Vec<[f32; 3]>> {
    let cache = system
        .follow("clmd")
        .and_then(|c| c.follow("point_cache"))
        .or_else(|| system.follow("pointcache"))?;
    let target = frame.round() as i64;
    let mut best: Option<(i64, Value<'_>)> = None;
    for entry in cache.list("mem_cache") {
        if entry.ty() != "PTCacheMem" {
            continue;
        }
        let f = entry.int("frame");
        let dist = (f - target).abs();
        if best.is_none_or(|(bd, _)| dist < bd) {
            best = Some((dist, entry));
            if dist == 0 {
                break;
            }
        }
    }
    let (_, entry) = best?;
    let count = usize::try_from(entry.int("totpoint")).ok()?;
    if count == 0 || entry.int("data_types") & (1 << 1) == 0 {
        return None;
    }
    let bytes = entry.field("data")?.at(1)?.data("")?;
    if bytes.len() != count.checked_mul(12)? {
        return None;
    }
    let endian = entry.header().endian;
    let mut out = Vec::with_capacity(count);
    for p in bytes.as_chunks::<12>().0 {
        let [x, y, z] = *p.as_chunks::<4>().0.first_chunk::<3>()?;
        let pt = [x, y, z].map(|v| endian.f32(v));
        if !pt.iter().all(|c| c.is_finite()) {
            return None;
        }
        out.push(pt);
    }
    Some(out)
}

#[inline]
fn build_interpolated_base_keys(
    cpa: &Child,
    s: &Settings,
    faces: &[Face],
    pos: &[[f32; 3]],
    parent_paths: &[Vec<Key>],
    segments: usize,
    keys: &mut Vec<Key>,
) {
    let mut key_ptrs = [&parent_paths[0]; 4];
    for w in 0..4 {
        if cpa.pa[w] >= 0 {
            key_ptrs[w] = &parent_paths[cpa.pa[w] as usize];
        }
    }
    let cf = &faces[cpa.num];
    let co = face_point(pos, cf, &cpa.fuv);
    let mut weight = cpa.w;
    if s.parting_fac > 0. {
        let p_min = s.parting_min;
        let p_max = s.parting_max;
        let p_fac = if s.virtual_parents > 0. {
            0.
        } else {
            s.parting_fac
        };
        let mut wsum = 0f32;
        let v1 = normalize(sub(key_ptrs[0][segments].co, key_ptrs[0][0].co));
        for w in 0..4 {
            if w > 0 && weight[w] > 0. {
                let v2 = normalize(sub(key_ptrs[w][segments].co, key_ptrs[w][0].co));
                let mut d = if s.long_hair {
                    let d1 = len(sub(key_ptrs[0][0].co, key_ptrs[w][0].co));
                    let d2 = len(sub(key_ptrs[0][segments].co, key_ptrs[w][segments].co));
                    if d1 > 0. { d2 / d1 - 1. } else { 10000. }
                } else {
                    dot(v1, v2).clamp(-1., 1.).acos().to_degrees()
                };
                if p_max > p_min {
                    d = (d - p_min) / (p_max - p_min);
                } else {
                    d = if d - p_min <= 0. { 0. } else { 1. };
                }
                let d = d.clamp(0., 1.);
                if d > 0. {
                    weight[w] *= 1. - d;
                }
            }
            wsum += weight[w];
        }
        if wsum > 0. {
            let inv = 1.0 / wsum;
            for w in &mut weight {
                *w *= inv;
            }
        }
        weight = interp4_scalar(cpa.w, weight, p_fac);
    }
    let off1 = [
        sub(co, key_ptrs[0][0].co),
        sub(co, key_ptrs[1][0].co),
        sub(co, key_ptrs[2][0].co),
        sub(co, key_ptrs[3][0].co),
    ];
    let inv_seg = 1.0 / segments as f32;
    keys.clear();
    for k in 0..=segments {
        let t = k as f32 * inv_seg;
        let mut off2 = off1;
        for w in 0..4 {
            if weight[w] == 0. {
                off2[w] = [0.; 3];
                continue;
            }
            if s.long_hair {
                if k > 0 {
                    off2[w] = mul_qt_v3(key_ptrs[w][k].rot, off2[w]);
                }
                let dvec = project(off2[w], key_ptrs[w][k].vel);
                off2[w] = madd(off2[w], dvec, -t);
            }
            off2[w] = add(off2[w], key_ptrs[w][k].co);
        }
        let c = interp4(off2[0], off2[1], off2[2], off2[3], weight);
        let v = interp4(
            key_ptrs[0][k].vel,
            key_ptrs[1][k].vel,
            key_ptrs[2][k].vel,
            key_ptrs[3][k].vel,
            weight,
        );
        keys.push(Key {
            co: c,
            time: t,
            vel: v,
            rot: key_ptrs[0][k].rot,
        });
    }
}

/// Blender's `init_mv_jit` (with `BLI_jitterate1` / `BLI_jitterate2` relaxation
/// for moderate counts, and the same quasi-random R-sequence without O(N^2)
/// relaxation for very large per-face counts).
pub fn init_mv_jit(num: usize, seed2: u32, amount: f32) -> Vec<[f32; 2]> {
    if num == 0 {
        return Vec::new();
    }
    let nf = num as f32;
    let rad1 = 1.0 / nf.sqrt();
    let rad2 = 1.0 / nf;
    let rad3 = nf.sqrt() / nf;
    let mut rng = Rng::new(31415926u32.wrapping_add(num as u32).wrapping_add(seed2));
    let mut jit = Vec::with_capacity(num);
    let mut x = 0.0f32;
    for i in 0..num {
        let mut u = x + amount * rad1 * (0.5 - rng.get_float());
        let mut v = (i as f32) / nf + amount * rad1 * (0.5 - rng.get_float());
        u -= u.floor();
        v -= v.floor();
        jit.push([u, v]);
        x += rad3;
        x -= x.floor();
    }
    if num <= 256 {
        let mut jit2 = vec![[0.0f32; 2]; num];
        let jitterate1 = |j1: &mut [[f32; 2]], j2: &mut [[f32; 2]]| {
            for i in (0..num).rev() {
                let (mut dvx, mut dvy) = (0.0f32, 0.0f32);
                let (px, py) = (j1[i][0], j1[i][1]);
                for j in (0..num).rev() {
                    if i == j {
                        continue;
                    }
                    let mut vx = j1[j][0] - px - 1.0;
                    let mut vy = j1[j][1] - py - 1.0;
                    for _ in 0..3 {
                        for _ in 0..3 {
                            if vx.abs() < rad1 && vy.abs() < rad1 {
                                let l = (vx * vx + vy * vy).sqrt();
                                if l > 0.0 && l < rad1 {
                                    let ln = l / rad1;
                                    dvx += vx / ln;
                                    dvy += vy / ln;
                                }
                            }
                            vx += 1.0;
                        }
                        vx -= 3.0;
                        vy += 1.0;
                    }
                }
                let nx = px - dvx / 18.0;
                let ny = py - dvy / 18.0;
                j2[i] = [nx - nx.floor(), ny - ny.floor()];
            }
            j1.copy_from_slice(j2);
        };
        let jitterate2 = |j1: &mut [[f32; 2]], j2: &mut [[f32; 2]]| {
            for i in (0..num).rev() {
                let (mut dvx, mut dvy) = (0.0f32, 0.0f32);
                let (px, py) = (j1[i][0], j1[i][1]);
                for j in (0..num).rev() {
                    if i == j {
                        continue;
                    }
                    let mut vx = j1[j][0] - px - 1.0;
                    let mut vy = j1[j][1] - py - 1.0;
                    for _ in 0..3 {
                        if vx.abs() < rad2 {
                            dvx += vx * rad2;
                        }
                        vx += 1.0;
                        if vy.abs() < rad2 {
                            dvy += vy * rad2;
                        }
                        vy += 1.0;
                    }
                }
                let nx = px - dvx * 0.5;
                let ny = py - dvy * 0.5;
                j2[i] = [nx - nx.floor(), ny - ny.floor()];
            }
            j1.copy_from_slice(j2);
        };
        for _ in 0..4 {
            jitterate1(&mut jit, &mut jit2);
            jitterate1(&mut jit, &mut jit2);
            jitterate2(&mut jit, &mut jit2);
        }
    }
    jit
}

fn distribute_parent_hairs(
    psys_seed: i64,
    count: usize,
    rest_pos: &[[f32; 3]],
    faces: &[Face],
    s: &Settings,
    vg_density: Option<&[f32]>,
) -> Option<Vec<ParentData>> {
    if count == 0 || rest_pos.is_empty() {
        return None;
    }
    let from_vert = s.from == PART_FROM_VERT || faces.is_empty();
    let weights: Vec<f32> = if from_vert {
        (0..rest_pos.len())
            .map(|i| vg_density.map_or(1.0, |vg| vg[i].max(0.0)))
            .collect()
    } else {
        let even = s.part_flag & PART_EDISTR != 0;
        faces
            .iter()
            .map(|f| {
                let base = if even { face_area(rest_pos, f) } else { 1.0 };
                let dw = match vg_density {
                    Some(vg) => {
                        let mut tw = vg[f.v[0]] + vg[f.v[1]] + vg[f.v[2]];
                        if f.n == 4 {
                            tw = (tw + vg[f.v[3]]) * 0.25;
                        } else {
                            tw /= 3.0;
                        }
                        tw.max(0.0)
                    }
                    None => 1.0,
                };
                base * dw
            })
            .collect()
    };
    let totw: f32 = weights
        .iter()
        .copied()
        .filter(|&w| w > 0.0 && w.is_finite())
        .sum();
    if totw <= 0.0 || !totw.is_finite() {
        return None;
    }
    let inv = 1.0 / totw;
    let mut sum = Vec::with_capacity(weights.len());
    let mut map = Vec::with_capacity(weights.len());
    let mut acc = 0.0f32;
    for (i, &w) in weights.iter().enumerate() {
        if w > 0.0 && w.is_finite() {
            let next = acc + w * inv;
            if next > acc {
                acc = next;
                sum.push(acc);
                map.push(i);
            }
        }
    }
    if sum.is_empty() {
        return None;
    }
    let mut rng = Rng::from_random(31415926u32.wrapping_add(psys_seed as u32));
    let mut elements = Vec::with_capacity(count);
    if s.part_flag & PART_TRAND != 0 {
        let last = *sum.last()?;
        for _ in 0..count {
            let p = rng.get_float() * last;
            elements.push(map[binary_search(&sum, p)]);
        }
    } else {
        let step = if count < 2 { 0.5 } else { 1.0 / count as f64 };
        let mut p = if count < map.len() {
            0.5 / map.len() as f64
        } else {
            step * 0.5
        };
        let mut i = 0usize;
        for _ in 0..count {
            while i + 1 < map.len() && p > f64::from(sum[i]) {
                i += 1;
            }
            elements.push(map[i]);
            p += step;
        }
    }
    let jitlevel = if s.userjit > 0 {
        s.userjit
    } else if !from_vert {
        (count / faces.len().max(1)).max(1)
    } else {
        1
    };
    let jit = if !from_vert && s.distr == 0 && jitlevel > 1 {
        init_mv_jit(jitlevel, psys_seed as u32, s.jitfac)
    } else {
        Vec::new()
    };
    let mut uv_rng = Rng::new(31415926u32.wrapping_add(psys_seed as u32));
    let nkeys = s.hair_step + 1;
    let mut out = Vec::with_capacity(count);
    for (p, &elem) in elements.iter().enumerate() {
        let (face, vert, fuv) = if from_vert {
            (0usize, elem, [1.0, 0.0, 0.0, 0.0])
        } else {
            let f = &faces[elem];
            let (u, v) = if s.distr == 0 {
                if jitlevel == 1 {
                    if f.n == 4 {
                        (0.5, 0.5)
                    } else {
                        (1.0 / 3.0, 1.0 / 3.0)
                    }
                } else {
                    let [ju, jv] = jit[(elem + p) % jit.len()];
                    (ju, jv)
                }
            } else {
                let ru = uv_rng.get_float();
                let rv = uv_rng.get_float();
                uv_rng.step();
                (ru, rv)
            };
            (elem, f.v[0], uv_to_w(u, v, f.n == 4))
        };
        let mut dir = [0.0f32, 0.0, s.hair_length];
        if s.randfac != 0.0 {
            let rv = normalize([
                2.0 * (psys_frand(psys_seed, (p + 10) as u32) - 0.5),
                2.0 * (psys_frand(psys_seed, (p + 11) as u32) - 0.5),
                2.0 * (psys_frand(psys_seed, (p + 12) as u32) - 0.5),
            ]);
            dir = madd(dir, rv, s.randfac * 4.0 * s.timetweak);
        }
        let mut keys = Vec::with_capacity(nkeys);
        for k in 0..nkeys {
            let t = k as f32 / s.hair_step as f32;
            keys.push((mul(dir, t), t * 100.0));
        }
        let mut size = s.size;
        if s.randsize > 0.0 {
            size *= 1.0 - s.randsize * psys_frand(psys_seed, (p + 1) as u32);
        }
        out.push(ParentData {
            keys,
            face,
            vert,
            fuv,
            flag: 0,
            size,
        });
    }
    Some(out)
}

fn eval_particle_strands(
    modifier: Value<'_>,
    mesh: &Mesh,
    rest_mesh: &Mesh,
    deformed_only: bool,
    opts: HairEvalOptions<'_>,
) -> Option<StrandSet> {
    let system = modifier.follow("psys")?;
    let part = system.follow("part")?;
    if modifier.ty() != "ParticleSystemModifierData"
        || system.ty() != "ParticleSystem"
        || part.ty() != "ParticleSettings"
    {
        return None;
    }
    let flag = system.int("flag");
    if flag & PSYS_DISABLED != 0 {
        return None;
    }
    let global_hair = flag & PSYS_GLOBAL_HAIR != 0;
    let s = parse_settings(
        part,
        opts.simplify_child,
        opts.use_simplify,
        opts.for_dupli,
        opts.use_render_params,
    )?;
    let faces = faces(mesh)?;
    let pos = &mesh.positions;
    if pos.is_empty() {
        return None;
    }
    if s.from != PART_FROM_VERT && faces.is_empty() && !global_hair {
        return None;
    }
    let rest_pos =
        if rest_mesh.positions.len() == pos.len() && rest_mesh.face_offsets == mesh.face_offsets {
            &rest_mesh.positions
        } else {
            pos
        };
    let mut vg: BTreeMap<usize, Vec<f32>> = BTreeMap::new();
    for idx in [
        VG_DENSITY,
        VG_LENGTH,
        VG_CLUMP,
        VG_KINK,
        VG_ROUGH1,
        VG_ROUGH2,
        VG_ROUGHE,
        VG_EFFECTOR,
        VG_TWIST,
    ] {
        if let Some(w) = group_weights(mesh, system, idx, system.int("vg_neg")) {
            vg.insert(idx, w);
        }
    }
    let saved_parent_n = if system.ptr("particles") != 0 {
        usize::try_from(system.int("totpart").max(0)).ok()?
    } else {
        0
    };
    let settings_parent_n = usize::try_from(part.int("totpart").max(0)).ok()?;
    if saved_parent_n == 0 && settings_parent_n == 0 {
        return None;
    }
    let step_field = if opts.use_render_params {
        "ren_step"
    } else {
        "draw_step"
    };
    let ren_step = usize::try_from(int_or(part, step_field, 3).max(0)).ok()?;
    if ren_step > 20 {
        return None;
    }
    let segments = 1usize << ren_step;
    let keys_per_curve = segments + 1;
    let scene_frame = opts.frame.unwrap_or_else(|| {
        system
            .file()
            .ids("GLOB")
            .next()
            .and_then(|g| g.follow("curscene"))
            .or_else(|| system.file().ids("SC").next())
            .map_or(1.0, |sc| sc.int("r.cfra") as f32 + sc.float("r.subframe"))
    });
    let dyn_positions = if flag & PSYS_HAIR_DYNAMICS != 0 {
        read_embedded_hair_dynamics(system, scene_frame)
    } else {
        None
    };
    let mut parents = Vec::with_capacity(saved_parent_n);
    let mut arr = system.array("particles");
    let mut dyn_cursor = 0usize;
    let mut all_dyn_matched = dyn_positions.is_some() && saved_parent_n > 0;
    for _ in 0..saved_parent_n {
        let pa = arr.next().filter(|p| p.ty() == "ParticleData")?;
        let (face, vert) = if s.from == PART_FROM_VERT {
            let vi = usize::try_from(pa.int("num")).ok()?;
            if vi >= pos.len() {
                return None;
            }
            (0usize, vi)
        } else if faces.is_empty() {
            (0usize, 0usize)
        } else {
            let dm = pa.int("num_dmcache");
            let num = pa.int("num");
            let face_i = if deformed_only || matches!(dm, -1 | -2) {
                num
            } else if part.int("use_modifier_stack") != 0
                || (dm >= 0 && (dm as usize) < faces.len())
            {
                dm
            } else {
                num
            };
            let face = usize::try_from(face_i).ok()?;
            if face >= faces.len() {
                return None;
            }
            (face, faces[face].v[0])
        };
        let totkey = usize::try_from(pa.int("totkey").max(0)).ok()?;
        let mut keys = if totkey >= 2 {
            let mut ks = Vec::with_capacity(totkey);
            for key in pa.array("hair").take(totkey) {
                if key.ty() != "HairKey" {
                    return None;
                }
                let mut co = key.floats::<3>("co");
                let time = key.float("time");
                if global_hair && let Some(inv) = opts.obmat_inv {
                    co = transform_point_m4(inv, co);
                }
                if !co.iter().all(|v| v.is_finite()) || !time.is_finite() {
                    return None;
                }
                ks.push((co, time));
            }
            if ks.len() != totkey {
                return None;
            }
            if let Some(dp) = &dyn_positions {
                if dyn_cursor + totkey <= dp.len() {
                    for (j, slot) in ks.iter_mut().enumerate() {
                        slot.0 = dp[dyn_cursor + j];
                    }
                    dyn_cursor += totkey;
                } else {
                    all_dyn_matched = false;
                }
            }
            ks
        } else {
            all_dyn_matched = false;
            // Synthesize straight normal-aligned keys when HairKey records are absent.
            let nkeys = s.hair_step + 1;
            let mut ks = Vec::with_capacity(nkeys);
            for k in 0..nkeys {
                let t = k as f32 / s.hair_step as f32;
                ks.push(([0.0, 0.0, s.hair_length * t], t * 100.0));
            }
            ks
        };
        // Ensure strictly increasing key times for degenerate saved records.
        if keys.first().unwrap().1 >= keys.last().unwrap().1 {
            let last = (keys.len() - 1) as f32;
            for (k, slot) in keys.iter_mut().enumerate() {
                slot.1 = k as f32 / last;
            }
        }
        parents.push(ParentData {
            keys,
            face,
            vert,
            fuv: pa.floats::<4>("fuv"),
            flag: pa.int("flag"),
            size: pa.float("size"),
        });
    }
    // Unedited Blender 5.3 legacy hair systems do not serialize psys->particles;
    // regenerate parent guide strands deterministically from ParticleSettings.
    if parents.is_empty() {
        parents = distribute_parent_hairs(
            system.int("seed"),
            settings_parent_n,
            rest_pos,
            &faces,
            &s,
            vg.get(&VG_DENSITY).map(Vec::as_slice),
        )?;
    }
    let parent_n = parents.len();
    let keys_in_object_space = global_hair
        || (all_dyn_matched && dyn_positions.as_ref().is_some_and(|dp| dyn_cursor == dp.len()));
    let vert_normals = if s.from == PART_FROM_VERT {
        Some(compute_vertex_normals(mesh, &faces))
    } else {
        None
    };
    type EmitInfo = (usize, [u32; 4], [f32; 4]);
    let vert_to_face: Option<Vec<EmitInfo>> = if s.from == PART_FROM_VERT {
        let mut map = vec![(0usize, [u32::MAX; 4], [1.0, 0.0, 0.0, 0.0]); pos.len()];
        for f in &faces {
            for k in 0..f.n {
                let vi = f.v[k];
                if map[vi].1[0] == u32::MAX {
                    let mut w = [0.0f32; 4];
                    w[k] = 1.0;
                    map[vi] = (f.poly, f.corners, w);
                }
            }
        }
        Some(map)
    } else {
        None
    };
    let parents_emission: Vec<([V3; 3], V3)> = parents
        .iter()
        .map(|pa| {
            if let Some(vn) = &vert_normals {
                (vert_frame(vn[pa.vert]), pos[pa.vert])
            } else if !faces.is_empty() {
                emission_mat(pos, &faces[pa.face], &pa.fuv)
            } else {
                (IDENTITY_ROT, [0.0; 3])
            }
        })
        .collect();
    let parent_paths: Vec<Vec<Key>> = parents
        .par_iter()
        .zip(parents_emission.par_iter())
        .map(|(pa, (axes, origin))| {
            if keys_in_object_space {
                let mut path =
                    parent_path(&pa.keys, &IDENTITY_ROT, [0.0; 3], s.bspline, segments)?;
                finish_parent_rotations(&mut path, axes);
                Some(path)
            } else {
                parent_path(&pa.keys, axes, *origin, s.bspline, segments)
            }
        })
        .collect::<Option<Vec<_>>>()?;
    // Blender's psys_cache_child_paths returns early when PSYS_GLOBAL_HAIR is set.
    let has_children = !global_hair && s.childtype != 0 && s.child_num > 0;
    let mut children = if has_children {
        let num = usize::try_from(s.child_num).ok()?;
        if s.childtype == 1 {
            simple_children(system, parent_n, num)
        } else if !faces.is_empty() {
            let space = texspace(mesh.old, system.file(), rest_pos);
            interpolated_children(
                system,
                rest_pos,
                &faces,
                &parents,
                num,
                &s,
                vg.get(&VG_DENSITY).map(Vec::as_slice),
                space,
            )
        } else {
            None
        }
    } else {
        None
    };
    let psys_seed = system.int("seed");
    let childsize = float_or(part, "childsize", 1.0);
    let childrandsize = float_or(part, "childrandsize", 0.0);
    let draw_parent = part.int("draw") & PART_DRAW_PARENT != 0;
    let child_seed = int_or(system, "child_seed", 0);
    let tex_sampler = opts.tex_sampler;
    let obmat_rot = opts.obmat_rot;
    let for_dupli = opts.for_dupli;

    let parent_emit_info = |pa: &ParentData| -> (usize, [u32; 4], [f32; 4]) {
        if let Some(vmap) = &vert_to_face {
            vmap[pa.vert]
        } else if !faces.is_empty() {
            let f = &faces[pa.face];
            (f.poly, f.corners, pa.fuv)
        } else {
            (0, [u32::MAX; 4], pa.fuv)
        }
    };

    let mut chunks: Vec<StrandChunk> = Vec::new();
    if let Some(children) = children.as_mut() {
        // Optional virtual parents for interpolated children (psys_find_parents).
        let mut tot_vparent = 0usize;
        let mut vparent_paths: Vec<Vec<Key>> = Vec::new();
        if s.childtype == 2 && s.virtual_parents > 0.0 && !children.is_empty() {
            let mut tp = (children.len() as f32 * s.virtual_parents * 0.3) as usize;
            if opts.use_render_params && s.child_percent > 0 && s.child_render_percent > 0 {
                tp = (tp as f32 * (s.child_percent as f32 / s.child_render_percent as f32)) as usize;
            }
            tp = tp.min(parent_n).min(children.len());
            if tp > 0 {
                let mut vp_items = Vec::with_capacity(tp);
                for (p, cpa) in children[..tp].iter().enumerate() {
                    let cf = &faces[cpa.num];
                    let (exist, _) = tex_sampler.map_or((1.0, 1.0), |f| f(cf.poly, &cpa.fuv));
                    if exist >= psys_frand(psys_seed, (p + 24) as u32) {
                        vp_items.push((face_point(rest_pos, cf, &cpa.fuv), p as u32));
                    }
                }
                let vp_tree = KdTree3::build(&vp_items);
                if !vp_tree.is_empty() {
                    tot_vparent = tp;
                    vparent_paths = children[..tp]
                        .par_iter()
                        .map(|cpa| {
                            let mut ks = Vec::with_capacity(keys_per_curve);
                            build_interpolated_base_keys(
                                cpa,
                                &s,
                                &faces,
                                pos,
                                &parent_paths,
                                segments,
                                &mut ks,
                            );
                            ks
                        })
                        .collect();
                    children[tp..].par_iter_mut().for_each(|cpa| {
                        let orco = face_point(rest_pos, &faces[cpa.num], &cpa.fuv);
                        if let Some(nearest) = vp_tree.find_nearest(orco) {
                            cpa.parent = nearest as usize;
                        }
                    });
                }
            }
        }

        if for_dupli && draw_parent {
            let mut pchunk = StrandChunk::default();
            let mut dists = Vec::with_capacity(keys_per_curve);
            for (p, path) in parent_paths.iter().enumerate() {
                if parents[p].flag & 1 != 0 {
                    continue;
                }
                if push_curve_into(
                    &mut pchunk,
                    &mut dists,
                    path,
                    segments,
                    keys_per_curve,
                    &s,
                    s.close_tip,
                ) {
                    let (poly, corners, fuv) = parent_emit_info(&parents[p]);
                    pchunk.emission.push((poly, fuv));
                    pchunk.emission_corners.push(corners);
                    pchunk.dupli.push(DupliStrand {
                        particle_index: p,
                        parent_index: p,
                        parent_face: poly,
                        parent_fuv: fuv,
                        size: parents[p].size,
                    });
                }
            }
            chunks.push(pchunk);
        }

        let children: &[Child] = children.as_slice();
        let eval_slice = |base_idx: usize, slice: &[Child]| -> StrandChunk {
            let max_keys = if s.kink == KINK_SPIRAL {
                keys_per_curve + s.kink_extra_steps
            } else {
                keys_per_curve
            };
            let mut chunk = StrandChunk {
                positions: Vec::with_capacity(slice.len() * keys_per_curve),
                radii: Vec::with_capacity(slice.len() * keys_per_curve),
                lengths: Vec::with_capacity(slice.len()),
                emission: Vec::with_capacity(slice.len()),
                emission_corners: Vec::with_capacity(slice.len()),
                dupli: if for_dupli {
                    Vec::with_capacity(slice.len())
                } else {
                    Vec::new()
                },
            };
            // Reusable scratch buffers: zero per-strand heap allocations.
            let mut keys = Vec::with_capacity(max_keys);
            let mut dists = Vec::with_capacity(max_keys);
            let inv_seg = 1.0 / segments as f32;
            for (local_i, cpa) in slice.iter().enumerate() {
                let child_index = base_idx + local_i;
                if s.childtype == 1 {
                    let parent = &parent_paths[cpa.parent];
                    let pdata = &parents[cpa.parent];
                    let axes = parents_emission[cpa.parent].0;
                    let (pface_opt, orco) = if s.from == PART_FROM_VERT {
                        (None, rest_pos[pdata.vert])
                    } else {
                        let pf = &faces[pdata.face];
                        (Some(pf), face_point(rest_pos, pf, &pdata.fuv))
                    };
                    let (poly, corners, emit_fuv) = parent_emit_info(pdata);
                    let (ptex_exist, ptex_len) =
                        tex_sampler.map_or((1.0, 1.0), |f| f(poly, &emit_fuv));
                    let Some(params) = modifier_parameters(
                        &s,
                        psys_seed,
                        child_index,
                        pface_opt,
                        pdata.vert,
                        &pdata.fuv,
                        &vg,
                        ptex_exist,
                        ptex_len,
                    ) else {
                        continue;
                    };
                    if params.length <= 0.0 {
                        continue;
                    }
                    keys.clear();
                    for k in 0..=segments {
                        let par_rot = if k > 0 {
                            mul_qt_qtqt(parent[k].rot, parent[0].rot)
                        } else {
                            parent[0].rot
                        };
                        let mut key =
                            child_offset(&cpa.fuv, &parent[k], par_rot, s.childflat, s.childrad);
                        key.time = k as f32 * inv_seg;
                        keys.push(key);
                    }
                    let max_k = apply_child_modifiers(
                        &s,
                        psys_seed,
                        child_seed,
                        child_index,
                        obmat_rot,
                        &mut keys,
                        parent,
                        &axes,
                        orco,
                        orco,
                        params,
                    );
                    if max_k > 0
                        && push_curve_into(
                            &mut chunk,
                            &mut dists,
                            &keys,
                            max_k,
                            keys_per_curve,
                            &s,
                            s.close_tip,
                        )
                    {
                        chunk.emission.push((poly, emit_fuv));
                        chunk.emission_corners.push(corners);
                        if for_dupli {
                            let mut csize = pdata.size * childsize;
                            if childrandsize != 0.0 {
                                csize *= 1.0
                                    - childrandsize
                                        * psys_frand(psys_seed, (child_index + 26) as u32);
                            }
                            chunk.dupli.push(DupliStrand {
                                particle_index: parent_n + child_index,
                                parent_index: cpa.parent,
                                parent_face: poly,
                                parent_fuv: emit_fuv,
                                size: csize,
                            });
                        }
                    }
                } else {
                    if child_index < tot_vparent {
                        continue;
                    }
                    let cf = &faces[cpa.num];
                    let child_fuv = cpa.fuv;
                    let (ptex_exist, ptex_len) =
                        tex_sampler.map_or((1.0, 1.0), |f| f(cf.poly, &child_fuv));
                    let Some(params) = modifier_parameters(
                        &s,
                        psys_seed,
                        child_index,
                        Some(cf),
                        cf.v[0],
                        &child_fuv,
                        &vg,
                        ptex_exist,
                        ptex_len,
                    ) else {
                        continue;
                    };
                    if params.length <= 0.0 {
                        continue;
                    }
                    build_interpolated_base_keys(
                        cpa,
                        &s,
                        &faces,
                        pos,
                        &parent_paths,
                        segments,
                        &mut keys,
                    );
                    let child_orco = face_point(rest_pos, cf, &child_fuv);
                    let p0 = cpa.pa[0].max(0) as usize;
                    let (par_path, par_orco, hairmat): (&[Key], V3, &[V3; 3]) =
                        if tot_vparent > 0 && cpa.parent < vparent_paths.len() {
                            let vp = &children[cpa.parent];
                            let vp_orco = face_point(rest_pos, &faces[vp.num], &vp.fuv);
                            let vp_p0 = vp.pa[0].max(0) as usize;
                            (
                                &vparent_paths[cpa.parent],
                                vp_orco,
                                &parents_emission[vp_p0].0,
                            )
                        } else {
                            let par_idx = cpa.parent.min(parent_n - 1);
                            let par_data = &parents[par_idx];
                            let po = if s.from == PART_FROM_VERT {
                                rest_pos[par_data.vert]
                            } else {
                                face_point(rest_pos, &faces[par_data.face], &par_data.fuv)
                            };
                            (&parent_paths[par_idx], po, &parents_emission[par_idx].0)
                        };
                    let max_k = apply_child_modifiers(
                        &s,
                        psys_seed,
                        child_seed,
                        child_index,
                        obmat_rot,
                        &mut keys,
                        par_path,
                        hairmat,
                        child_orco,
                        par_orco,
                        params,
                    );
                    if max_k > 0
                        && push_curve_into(
                            &mut chunk,
                            &mut dists,
                            &keys,
                            max_k,
                            keys_per_curve,
                            &s,
                            s.close_tip,
                        )
                    {
                        chunk.emission.push((cf.poly, child_fuv));
                        chunk.emission_corners.push(cf.corners);
                        if for_dupli {
                            let mut base_size = 0.0f32;
                            for w in 0..4 {
                                if cpa.pa[w] >= 0 {
                                    base_size += cpa.w[w] * parents[cpa.pa[w] as usize].size;
                                }
                            }
                            let mut csize = base_size * childsize;
                            if childrandsize != 0.0 {
                                csize *= 1.0
                                    - childrandsize
                                        * psys_frand(psys_seed, (child_index + 26) as u32);
                            }
                            let (p_poly, _, p_fuv) = parent_emit_info(&parents[p0]);
                            chunk.dupli.push(DupliStrand {
                                particle_index: parent_n + child_index,
                                parent_index: p0,
                                parent_face: p_poly,
                                parent_fuv: p_fuv,
                                size: csize,
                            });
                        }
                    }
                }
            }
            chunk
        };

        const CHUNK_SIZE: usize = 1024;
        if children.len() >= CHUNK_SIZE * 2 {
            let child_chunks: Vec<StrandChunk> = children
                .par_chunks(CHUNK_SIZE)
                .enumerate()
                .map(|(ci, slice)| eval_slice(ci * CHUNK_SIZE, slice))
                .collect();
            chunks.extend(child_chunks);
        } else {
            chunks.push(eval_slice(0, children));
        }
    } else {
        let mut pchunk = StrandChunk {
            positions: Vec::with_capacity(parent_n * keys_per_curve),
            radii: Vec::with_capacity(parent_n * keys_per_curve),
            lengths: Vec::with_capacity(parent_n),
            emission: Vec::with_capacity(parent_n),
            emission_corners: Vec::with_capacity(parent_n),
            dupli: if for_dupli {
                Vec::with_capacity(parent_n)
            } else {
                Vec::new()
            },
        };
        let mut dists = Vec::with_capacity(keys_per_curve);
        let mut scratch = Vec::with_capacity(keys_per_curve);
        let vg_len = vg.get(&VG_LENGTH);
        for (p, path) in parent_paths.iter().enumerate() {
            if parents[p].flag & 1 != 0 {
                continue;
            }
            let (poly, corners, fuv) = parent_emit_info(&parents[p]);
            let (ptex_exist, ptex_len) = tex_sampler.map_or((1.0, 1.0), |f| f(poly, &fuv));
            if ptex_exist < psys_frand(psys_seed, (p + 125) as u32) {
                continue;
            }
            let mut max_len = ptex_len;
            if !global_hair && let Some(w) = vg_len {
                max_len *= if s.from == PART_FROM_VERT {
                    w.get(parents[p].vert).copied().unwrap_or(1.0).clamp(0., 1.)
                } else if !faces.is_empty() {
                    interp_group(&faces[parents[p].face], w, &parents[p].fuv)
                } else {
                    1.0
                };
            }
            if max_len <= 0.0 {
                continue;
            }
            let (pts, max_k): (&[Key], usize) = if max_len < 1.0 {
                scratch.clear();
                scratch.extend_from_slice(path);
                let step_length = 1.0 / segments as f32;
                let mut cur = 0.0f32;
                let mut cut = segments;
                for k in 1..scratch.len() {
                    if cur + step_length > max_len {
                        let d = sub(scratch[k].co, scratch[k - 1].co);
                        let fac = (max_len - cur) / step_length;
                        scratch[k].co = add(scratch[k - 1].co, mul(d, fac));
                        cut = k;
                        break;
                    }
                    cur += step_length;
                }
                (&scratch, cut)
            } else {
                (path, segments)
            };
            if push_curve_into(
                &mut pchunk,
                &mut dists,
                pts,
                max_k,
                keys_per_curve,
                &s,
                s.close_tip,
            ) {
                pchunk.emission.push((poly, fuv));
                pchunk.emission_corners.push(corners);
                if for_dupli {
                    pchunk.dupli.push(DupliStrand {
                        particle_index: p,
                        parent_index: p,
                        parent_face: poly,
                        parent_fuv: fuv,
                        size: parents[p].size,
                    });
                }
            }
        }
        chunks.push(pchunk);
    }

    let total_keys: usize = chunks.iter().map(|c| c.positions.len()).sum();
    let total_curves: usize = chunks.iter().map(|c| c.lengths.len()).sum();
    if total_keys == 0 || total_curves == 0 || u32::try_from(total_keys).is_err() {
        return None;
    }
    let mut positions = Vec::with_capacity(total_keys);
    let mut radii = Vec::with_capacity(total_keys);
    let mut offsets = Vec::with_capacity(total_curves + 1);
    offsets.push(0u32);
    let mut emission = Vec::with_capacity(total_curves);
    let mut emission_corners = Vec::with_capacity(total_curves);
    let mut dupli = if for_dupli {
        Vec::with_capacity(total_curves)
    } else {
        Vec::new()
    };
    let mut cursor = 0u32;
    for chunk in chunks {
        positions.extend_from_slice(&chunk.positions);
        radii.extend_from_slice(&chunk.radii);
        for len_k in chunk.lengths {
            cursor += len_k;
            offsets.push(cursor);
        }
        emission.extend_from_slice(&chunk.emission);
        emission_corners.extend_from_slice(&chunk.emission_corners);
        if for_dupli {
            dupli.extend_from_slice(&chunk.dupli);
        }
    }
    Some(StrandSet {
        positions,
        radii,
        offsets,
        material_slot: s.mat_slot,
        emission,
        emission_corners,
        dupli,
    })
}

/// Normalized per-key intercept and per-curve length attributes.
pub fn hair_info(positions: &[[f32; 3]], offsets: &[u32]) -> (Vec<f32>, Vec<f32>) {
    let mut intercept = vec![0f32; positions.len()];
    let mut length = Vec::with_capacity(offsets.len().saturating_sub(1));
    for curve in 0..offsets.len().saturating_sub(1) {
        let start = offsets[curve] as usize;
        let end = offsets[curve + 1] as usize;
        let mut d = 0f32;
        for i in start..end {
            if i > start {
                d += len(sub(positions[i], positions[i - 1]));
            }
            intercept[i] = d;
        }
        length.push(d);
        if d > 0. {
            for value in &mut intercept[start + 1..end] {
                *value /= d;
            }
        }
    }
    (intercept, length)
}

/// Sample the render-step positions of one saved parent hair path.
pub fn sample_parent_path(
    keys: &[([f32; 3], f32)],
    axes: &[[f32; 3]; 3],
    origin: [f32; 3],
    bspline: bool,
    segments: usize,
) -> Option<Vec<[f32; 3]>> {
    if segments == 0 {
        return None;
    }
    let path = parent_path(keys, axes, origin, bspline, segments)?;
    Some(path.into_iter().map(|key| key.co).collect())
}

/// Radius of a hair key at normalized time for Blender's shaperadius rule.
pub fn shape_radius(shape: f32, root: f32, tip: f32, time: f32) -> f32 {
    shaperadius(shape, root, tip, time)
}

/// Offset a simple child key from its parent by a unit-sphere sample.
pub fn place_child(
    fuv: &[f32; 4],
    parent: [f32; 3],
    rotation: [f32; 4],
    flat: f32,
    radius: f32,
) -> [f32; 3] {
    let key = Key {
        co: parent,
        time: 0.,
        vel: [0.; 3],
        rot: unit_qt(),
    };
    child_offset(fuv, &key, rotation, flat, radius).co
}

/// Barycentric/mean-value weights for a square or triangle emission face.
pub fn mean_value_weights(u: f32, v: f32, quad: bool) -> [f32; 4] {
    uv_to_w(u, v, quad)
}