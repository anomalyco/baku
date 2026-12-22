//! Blender 5.3 particle PATH hair evaluation: saved parent keys, render-step
//! interpolation, SIMPLE and INTERPOLATED children, child modifiers, vertex
//! groups, shape/radius and Cycles curve attributes.
#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]

mod curve;
mod math;
mod noise;
mod noise_tables;
mod rng;

use crate::Value;
use crate::mesh::Mesh;
use curve::Curve;
use math::*;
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
const KINK_SPIRAL: i64 = 5;

const PSYS_GLOBAL_HAIR: i64 = 1 << 1;
const PSYS_HAIR_DYNAMICS: i64 = 1 << 2;
const PSYS_DISABLED: i64 = 1 << 13;

#[derive(Clone, Copy)]
struct Face {
    v: [usize; 4],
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
    fuv: [f32; 4],
    flag: i64,
    size: f32,
}

struct Settings {
    shape: f32,
    root: f32,
    tip: f32,
    close_tip: bool,
    bspline: bool,
    childtype: i64,
    child_num: i64,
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
) -> Option<Settings> {
    let ren_ok = if for_dupli {
        matches!(part.int("ren_as"), 6..=8)
    } else {
        part.int("ren_as") == 6
    };
    if part.ty() != "ParticleSettings" || part.int("type") != 2 || !ren_ok {
        return None;
    }
    if part.int("from") != 1 || part.int("phystype") == 2 && false {
        return None;
    }
    for m_idx in 0..18 {
        let Some(slot_field) = part.field("mtex").and_then(|f| f.at(m_idx)) else {
            break;
        };
        let slot_ptr = slot_field.ptr("");
        if slot_ptr == 0 {
            continue;
        }
        let mtex = part.get(slot_ptr).filter(|v| v.ty() == "MTex")?;
        if mtex.ptr("tex") == 0 {
            continue;
        }
        let mapto = mtex.int("mapto");
        if mapto == 0 {
            continue;
        }
        // PAMAP_DENS (1 << 2) and PAMAP_LENGTH (1 << 4) are evaluated via the texture sampler.
        if mapto & !((1 << 2) | (1 << 4)) != 0 {
            return None;
        }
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
    let rad = scale * 0.5;
    let childtype = part.int("childtype");
    if !(0..=2).contains(&childtype) {
        return None;
    }
    let raw_child = if part.field("child_render_percent").is_some() {
        part.int("child_render_percent")
    } else if part.field("ren_child_nbr").is_some() {
        part.int("ren_child_nbr")
    } else {
        100
    };
    let child_num = if childtype == 0 {
        0
    } else if use_simplify {
        (simplify_child * raw_child as f32) as i64
    } else {
        raw_child
    };
    let part_flag = part.int("flag");
    if part_flag & PART_CHILD_EFFECT != 0 {
        return None;
    }
    let kink = part.int("kink");
    if !matches!(
        kink,
        KINK_NO | KINK_CURL | KINK_RADIAL | KINK_WAVE | KINK_SPIRAL
    ) {
        return None;
    }
    let child_flag = part.int("child_flag");
    let read_curve = |flag: i64, field: &str| -> Option<Option<Curve>> {
        if child_flag & flag == 0 {
            return Some(None);
        }
        match part.follow(field) {
            Some(v) => Some(Some(curve::read(v)?)),
            None => Some(None),
        }
    };
    let clump_curve = read_curve(PART_CHILD_USE_CLUMP_CURVE, "clumpcurve")?;
    let rough_curve = read_curve(PART_CHILD_USE_ROUGH_CURVE, "roughcurve")?;
    let twist_curve = read_curve(PART_CHILD_USE_TWIST_CURVE, "twistcurve")?;
    Some(Settings {
        shape,
        root: rad * root,
        tip: rad * tip,
        close_tip,
        bspline: part_flag & PART_HAIR_BSPLINE != 0,
        childtype,
        child_num,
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
        kink_extra_steps: int_or(part, "kink_extra_steps", 4).clamp(1, 64) as usize,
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
        let verts = mesh.face_verts(i)?;
        let mut v = [0usize; 4];
        match verts.len() {
            3 | 4 => {
                for (k, &idx) in verts.iter().enumerate() {
                    let idx = usize::try_from(idx).ok()?;
                    if idx >= mesh.positions.len() {
                        return None;
                    }
                    v[k] = idx;
                }
                out.push(Face { v, n: verts.len() });
            }
            _ => return None,
        }
    }
    Some(out)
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

fn shaperadius(shape: f32, root: f32, tip: f32, time: f32) -> f32 {
    let mut radius = 1. - time;
    if shape != 0. {
        if shape < 0. {
            radius = radius.powf(1. + shape);
        } else {
            radius = radius.powf(1. / (1. - shape));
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

fn texspace(mesh_old: u64, file: &crate::Blend<'_>) -> Option<([f32; 3], [f32; 3])> {
    let id = file.get(mesh_old)?;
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
    if size.iter().all(|&s| s != 0.) {
        Some((loc, size))
    } else {
        None
    }
}

fn interpolated_children(
    psys: Value<'_>,
    mesh: &Mesh,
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
    if tot == 0 {
        return None;
    }
    let pos = &mesh.positions;
    let mut weights = Vec::with_capacity(faces.len());
    let mut totw = 0f32;
    for f in faces {
        let mut w = face_area(pos, f);
        if let Some(vg) = vg_density {
            let vals: Vec<f32> = f.v.iter().take(f.n).map(|&i| vg[i]).collect();
            let mut tw = vals[0] + vals[1] + vals[2];
            if f.n == 4 {
                tw += vals[3];
                tw /= 4.;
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
        for _ in 0..tot {
            let p = rng.get_float() * sum[mapped - 1];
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
    elements.sort_by_key(|&f| f);
    let mut rng = Rng::new((31415926u32).wrapping_add(psys.int("seed") as u32));
    let mut out = Vec::with_capacity(tot);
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
    let parent_positions: Vec<V3> = parents
        .iter()
        .map(|pa| {
            let f = &faces[pa.face];
            space_p(face_point(rest_pos, f, &pa.fuv))
        })
        .collect();
    for &face_i in &elements {
        let f = &faces[face_i];
        let randu = rng.get_float();
        let randv = rng.get_float();
        rng.step();
        let fuv = uv_to_w(randu, randv, f.n == 4);
        let point = face_point(rest_pos, f, &fuv);
        let q = space_p(point);
        // Three nearest parents; weights 2^(-6 d / maxd).
        let mut best: [(f32, usize); 3] = [(f32::MAX, usize::MAX); 3];
        for (p, &pp) in parent_positions.iter().enumerate() {
            let d2 = dot(sub(pp, q), sub(pp, q));
            let d = d2.sqrt();
            if d < best[2].0 {
                best[2] = (d, p);
                if best[2].0 < best[1].0 {
                    best.swap(2, 1);
                }
                if best[1].0 < best[0].0 {
                    best.swap(1, 0);
                }
            }
        }
        let maxd = best[2].0;
        let mut cpa = Child {
            parent: 0,
            num: face_i,
            pa: [-1; 4],
            w: [0.; 4],
            fuv,
        };
        let mut tot = 0f32;
        for (k, &(d, p)) in best.iter().enumerate() {
            if p == usize::MAX || !d.is_finite() || !maxd.is_finite() {
                break;
            }
            let w = if maxd > 0. {
                2f32.powf(-6. * d / maxd)
            } else {
                1.
            };
            cpa.pa[k] = p as i32;
            cpa.w[k] = w;
            tot += w;
        }
        if tot > 0. {
            for w in &mut cpa.w {
                *w /= tot;
            }
        }
        cpa.parent = cpa.pa[0].max(0) as usize;
        out.push(cpa);
    }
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

fn uv_to_w(u: f32, mut v: f32, quad: bool) -> [f32; 4] {
    let mut u = u;
    if !quad {
        if u + v > 1. {
            v = 1. - v;
        } else {
            u = 1. - u;
        }
    }
    let verts: &[[f32; 2]] = if quad {
        &[[0., 0.], [1., 0.], [1., 1.], [0., 1.]]
    } else {
        &[[0., 0.], [1., 0.], [1., 1.]]
    };
    let mut w = poly_weights(verts, [u, v]);
    if !quad {
        w.push(0.);
    }
    [w[0], w[1], w[2], w[3]]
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
    if matches!(kind, KINK_NO) {
        return;
    }
    let mut time = time.clamp(0., 1.);
    if shape != 0. {
        if shape < 0. {
            time = time.powf(1. + shape);
        } else {
            time = time.powf(1. / (1. - shape));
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

// Returns ptex length multiplier (and culls when exist < frand).
fn modifier_parameters(
    s: &Settings,
    psys_seed: i64,
    child_index: usize,
    face: &Face,
    fuv: &[f32; 4],
    vg: &BTreeMap<usize, Vec<f32>>,
    ptex_exist: f32,
    ptex_length: f32,
) -> Option<f32> {
    let i = child_index;
    if ptex_exist < psys_frand(psys_seed, (i + 24) as u32) {
        return None;
    }
    let mut length = ptex_length * (1. - s.randlength * psys_frand(psys_seed, (i + 26) as u32));
    if s.clength_thres < psys_frand(psys_seed, (i + 27) as u32) {
        length *= s.clength;
    }
    if let Some(w) = vg.get(&VG_LENGTH) {
        length *= interp_group(face, w, fuv);
    }
    Some(length)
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
    max_length: f32,
) -> usize {
    let totkeys = keys.len();
    let segments = totkeys - 1;
    let ptex_len = max_length;
    if s.twist != 0. {
        // do_twist is supported for simple children.
        if s.childtype == 1 {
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
                let mut angle = s.twist;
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
    }
    let orco_offset = sub(orco, par_orco);
    if s.kink == KINK_SPIRAL {
        if max_length <= 0.0 {
            return 0;
        }
        let extrakeys = s.kink_extra_steps;
        let seed = (child_seed as i32).wrapping_add(child_index as i32);
        let kink_amp = s.kink_amp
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
                let q = [
                    parent[k].rot[0] + (parent[k + 1].rot[0] - parent[k].rot[0]) * fac,
                    parent[k].rot[1] + (parent[k + 1].rot[1] - parent[k].rot[1]) * fac,
                    parent[k].rot[2] + (parent[k + 1].rot[2] - parent[k].rot[2]) * fac,
                    parent[k].rot[3] + (parent[k + 1].rot[3] - parent[k].rot[3]) * fac,
                ];
                let ql = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
                spiral_par_rot = if ql > 0.0 {
                    [q[0] / ql, q[1] / ql, q[2] / ql, q[3] / ql]
                } else {
                    unit_qt()
                };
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
            let (par_time, par_co, par_vel, par_rot_raw) = if k < start_index {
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
                    s.kink_freq,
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
            let _ = par_vel;
            let _ = par_rot_raw;
            let mut state = keys[k].co;
            do_clump(&mut state, par_co, par_time, orco_offset, 1.0, s);
            if let Some(curve) = &s.rough_curve {
                let fac = s.rough1 * curve.eval(par_time).clamp(0., 1.);
                do_rough(orco, mat, par_time, fac, s.rough1_size, 0., &mut state);
            } else {
                if s.rough1 > 0. {
                    do_rough(orco, mat, par_time, s.rough1, s.rough1_size, 0., &mut state);
                }
                if s.rough2 > 0. {
                    let v = psys_frand_vec(psys_seed, (child_index + 27) as u32);
                    do_rough(
                        v,
                        mat,
                        par_time,
                        s.rough2,
                        s.rough2_size,
                        s.rough2_thres,
                        &mut state,
                    );
                }
                if s.rough_end > 0. {
                    let v = psys_frand_vec(psys_seed, (child_index + 27) as u32);
                    do_rough_end(v, mat, par_time, s.rough_end, s.rough_end_shape, &mut state);
                }
            }
            keys[k].co = state;
        }
        return end_index - 1;
    }
    for k in 0..totkeys {
        let t = k as f32 / segments as f32;
        let par = &parent[k];
        let par_rot = if k > 0 {
            mul_qt_qtqt(par.rot, parent[0].rot)
        } else {
            parent[0].rot
        };
        let mut state = keys[k].co;
        let clump = do_clump(&mut state, par.co, t, orco_offset, 1., s);
        if s.kink_freq != 0. {
            let amp = s.kink_amp * (1. - s.kink_amp_clump * clump);
            do_kink(
                &mut state,
                par.co,
                par.vel,
                par_rot,
                t,
                s.kink_freq,
                s.kink_shape,
                amp,
                s.kink_flat,
                s.kink,
                s.kink_axis,
                s.childtype == 2,
            );
        }
        if let Some(curve) = &s.rough_curve {
            let fac = s.rough1 * curve.eval(t).clamp(0., 1.);
            do_rough(orco, mat, t, fac, s.rough1_size, 0., &mut state);
        } else {
            if s.rough1 > 0. {
                do_rough(orco, mat, t, s.rough1, s.rough1_size, 0., &mut state);
            }
            if s.rough2 > 0. {
                let v = psys_frand_vec(psys_seed, (child_index + 27) as u32);
                do_rough(
                    v,
                    mat,
                    t,
                    s.rough2,
                    s.rough2_size,
                    s.rough2_thres,
                    &mut state,
                );
            }
            if s.rough_end > 0. {
                let v = psys_frand_vec(psys_seed, (child_index + 27) as u32);
                do_rough_end(v, mat, t, s.rough_end, s.rough_end_shape, &mut state);
            }
        }
        keys[k].co = state;
    }
    // Crop the strand at ptex length, exactly as psys_apply_child_modifiers.
    if max_length <= 0. {
        return 0;
    }
    let step_length = 1. / (totkeys - 1) as f32;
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
    /// Emitter tessface and interpolation weights for each output curve.
    pub emission: Vec<(usize, [f32; 4])>,
    /// Per-curve duplication metadata when evaluated for object/collection instancing.
    pub dupli: Vec<DupliStrand>,
}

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
        &[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        None,
    )
}

/// Sampler returning `(exist, length)` particle texture multipliers for `(face, fuv)`.
pub type HairTexSampler<'a> = &'a dyn Fn(usize, &[f32; 4]) -> (f32, f32);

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
    eval_particle_strands(
        modifier,
        mesh,
        rest_mesh,
        deformed_only,
        simplify_child,
        use_simplify,
        obmat_rot,
        tex_sampler,
        false,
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
    eval_particle_strands(
        modifier,
        mesh,
        rest_mesh,
        deformed_only,
        simplify_child,
        use_simplify,
        obmat_rot,
        tex_sampler,
        true,
    )
}

fn eval_particle_strands(
    modifier: Value<'_>,
    mesh: &Mesh,
    rest_mesh: &Mesh,
    deformed_only: bool,
    simplify_child: f32,
    use_simplify: bool,
    obmat_rot: &[[f32; 3]; 3],
    tex_sampler: Option<HairTexSampler<'_>>,
    for_dupli: bool,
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
    if flag & (PSYS_GLOBAL_HAIR | PSYS_DISABLED) != 0 {
        return None;
    }
    if flag & PSYS_HAIR_DYNAMICS != 0 {
        const PTCACHE_BAKED: i64 = 1 << 0;
        let ptcache = system.follow("pointcache")?;
        let scene = system
            .file()
            .ids("GLOB")
            .next()
            .and_then(|g| g.follow("curscene"))
            .or_else(|| system.file().ids("SC").next())?;
        let cfra = scene.int("r.cfra");
        let subframe = scene.float("r.subframe");
        let startframe = ptcache.int("startframe");
        if ptcache.int("flag") & PTCACHE_BAKED != 0 || cfra != startframe || subframe != 0.0 {
            return None;
        }
    }
    if system.ptr("effectors") != 0 || system.ptr("lattice_deform_data") != 0 {
        return None;
    }
    let s = parse_settings(part, simplify_child, use_simplify, for_dupli)?;
    let faces = faces(mesh)?;
    let pos = &mesh.positions;
    let rest_pos =
        if rest_mesh.positions.len() == pos.len() && rest_mesh.face_offsets == mesh.face_offsets {
            &rest_mesh.positions
        } else {
            pos
        };
    let parent_n = usize::try_from(system.int("totpart")).ok()?;
    if parent_n == 0 {
        return None;
    }
    let ren_step = usize::try_from(part.int("ren_step")).ok()?;
    if ren_step > 20 {
        return None;
    }
    let segments = 1usize << ren_step;
    let keys_per_curve = segments + 1;
    let mut parents = Vec::with_capacity(parent_n);
    let mut arr = system.array("particles");
    for _ in 0..parent_n {
        let pa = arr.next().filter(|p| p.ty() == "ParticleData")?;
        let face_i = if deformed_only || matches!(pa.int("num_dmcache"), -1 | -2) {
            pa.int("num")
        } else if part.int("use_modifier_stack") != 0 {
            pa.int("num_dmcache")
        } else {
            return None;
        };
        let face = usize::try_from(face_i).ok()?;
        if face >= faces.len() {
            return None;
        }
        let totkey = usize::try_from(pa.int("totkey")).ok()?;
        if totkey < 2 {
            return None;
        }
        let mut keys = Vec::with_capacity(totkey);
        for key in pa.array("hair").take(totkey) {
            if key.ty() != "HairKey" {
                return None;
            }
            let co = key.floats::<3>("co");
            let time = key.float("time");
            if !co.iter().all(|v| v.is_finite()) || !time.is_finite() {
                return None;
            }
            keys.push((co, time));
        }
        if keys.len() != totkey {
            return None;
        }
        parents.push(ParentData {
            keys,
            face,
            fuv: pa.floats::<4>("fuv"),
            flag: pa.int("flag"),
            size: pa.float("size"),
        });
    }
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
    if vg.contains_key(&VG_EFFECTOR) {
        return None;
    }
    let parents_emission: Vec<([V3; 3], V3)> = parents
        .iter()
        .map(|pa| {
            let f = &faces[pa.face];
            emission_mat(pos, f, &pa.fuv)
        })
        .collect();
    let parent_paths: Vec<Vec<Key>> = parents
        .iter()
        .zip(&parents_emission)
        .map(|(pa, (axes, origin))| parent_path(&pa.keys, axes, *origin, s.bspline, segments))
        .collect::<Option<Vec<_>>>()?;
    let has_children = s.childtype != 0 && s.child_num > 0;
    let children = if has_children {
        let num = usize::try_from(s.child_num).ok()?;
        Some(if s.childtype == 1 {
            simple_children(system, parent_n, num)?
        } else {
            let space = texspace(mesh.old, system.file())?;
            interpolated_children(
                system,
                mesh,
                rest_pos,
                &faces,
                &parents,
                num,
                &s,
                vg.get(&VG_DENSITY).map(Vec::as_slice),
                space,
            )?
        })
    } else {
        None
    };
    let psys_seed = system.int("seed");
    let mut positions = Vec::new();
    let mut radii = Vec::new();
    let mut offsets = Vec::new();
    offsets.push(0u32);
    let mut emission = Vec::new();
    let mut dupli = Vec::new();
    let childsize = float_or(part, "childsize", 1.0);
    let childrandsize = float_or(part, "childrandsize", 0.0);
    let draw_parent = part.int("draw") & (1 << 11) != 0;
    let child_seed = int_or(system, "child_seed", 0);
    let mut push_curve = |pts: &[Key], max_k: isize, do_close: bool| -> Option<()> {
        if max_k <= 0 {
            return Some(());
        }
        let out_keys = if s.kink == KINK_SPIRAL && pts.len() > keys_per_curve {
            (max_k as usize) + 1
        } else {
            keys_per_curve
        };
        let start = positions.len();
        let mut prev = [0f32; 3];
        let mut curve_length = 0f32;
        let mut times = Vec::with_capacity(out_keys);
        for step in 0..out_keys {
            let co = if (step as isize) <= max_k {
                pts.get(step)?.co
            } else {
                prev
            };
            if step > 0 {
                curve_length += len(sub(co, prev));
            }
            prev = co;
            positions.push(co);
            times.push((co, curve_length));
        }
        let shape_root = s.root;
        let shape_tip = s.tip;
        for (i, &(_, distance)) in times.iter().enumerate() {
            let time = if curve_length > 0. {
                distance / curve_length
            } else {
                0.
            };
            let mut r = shaperadius(s.shape, shape_root, shape_tip, time);
            if do_close && i + 1 == out_keys {
                r = 0.;
            }
            if !r.is_finite() || r < 0. {
                return None;
            }
            radii.push(r);
        }
        let _ = start;
        offsets.push(u32::try_from(positions.len()).ok()?);
        Some(())
    };
    if let Some(children) = &children {
        if for_dupli && draw_parent {
            for (p, path) in parent_paths.iter().enumerate() {
                if parents[p].flag & 1 != 0 {
                    continue;
                }
                emission.push((parents[p].face, parents[p].fuv));
                dupli.push(DupliStrand {
                    particle_index: p,
                    parent_index: p,
                    parent_face: parents[p].face,
                    parent_fuv: parents[p].fuv,
                    size: parents[p].size,
                });
                push_curve(path, segments as isize, s.close_tip)?;
            }
        }
        let num = children.len();
        for (child_index, cpa) in children.iter().enumerate() {
            let parent = &parent_paths[cpa.parent];
            let pdata = &parents[cpa.parent];
            let axes = parents_emission[cpa.parent].0;
            let parent_face = &faces[pdata.face];
            let orco = face_point(rest_pos, parent_face, &pdata.fuv);
            let par_orco = orco;
            let mut keys = Vec::with_capacity(keys_per_curve);
            if s.childtype == 1 {
                for k in 0..=segments {
                    let par_rot = if k > 0 {
                        mul_qt_qtqt(parent[k].rot, parent[0].rot)
                    } else {
                        parent[0].rot
                    };
                    let mut key =
                        child_offset(&cpa.fuv, &parent[k], par_rot, s.childflat, s.childrad);
                    key.time = k as f32 / segments as f32;
                    keys.push(key);
                }
                let (ptex_exist, ptex_len) =
                    tex_sampler.map_or((1.0, 1.0), |f| f(pdata.face, &pdata.fuv));
                let Some(max_length) = modifier_parameters(
                    &s,
                    psys_seed,
                    child_index,
                    parent_face,
                    &pdata.fuv,
                    &vg,
                    ptex_exist,
                    ptex_len,
                ) else {
                    continue;
                };
                if max_length <= 0.0 {
                    continue;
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
                    par_orco,
                    max_length,
                );
                if max_k > 0 {
                    let mut csize = pdata.size * childsize;
                    if childrandsize != 0.0 {
                        csize *=
                            1.0 - childrandsize * psys_frand(psys_seed, (child_index + 26) as u32);
                    }
                    emission.push((pdata.face, pdata.fuv));
                    dupli.push(DupliStrand {
                        particle_index: parent_n + child_index,
                        parent_index: cpa.parent,
                        parent_face: pdata.face,
                        parent_fuv: pdata.fuv,
                        size: csize,
                    });
                    push_curve(&keys, max_k as isize, s.close_tip)?;
                }
            } else {
                // INTERPOLATED children are built between four parent paths.
                let mut key_ptrs = [&parent_paths[0]; 4];
                for w in 0..4 {
                    if cpa.pa[w] >= 0 {
                        key_ptrs[w] = &parent_paths[cpa.pa[w] as usize];
                    }
                }
                let child_face = cpa.num;
                let child_fuv = cpa.fuv;
                let cf = &faces[child_face];
                let child_point = face_point(pos, cf, &child_fuv);
                let child_orco = face_point(rest_pos, cf, &child_fuv);
                let mut weight = cpa.w;
                if s.parting_fac > 0. {
                    let p_min = s.parting_min;
                    let p_max = s.parting_max;
                    let p_fac = if part.float("parents") > 0. {
                        0.
                    } else {
                        s.parting_fac
                    };
                    let mut wsum = 0f32;
                    let v1 = {
                        let a = key_ptrs[0][segments].co;
                        let b = key_ptrs[0][0].co;
                        normalize(sub(a, b))
                    };
                    for w in 0..4 {
                        if w > 0 && weight[w] > 0. {
                            let v2 = {
                                let a = key_ptrs[w][segments].co;
                                let b = key_ptrs[w][0].co;
                                normalize(sub(a, b))
                            };
                            let mut d = dot(v1, v2).clamp(-1., 1.).acos().to_degrees();
                            if s.long_hair {
                                let d1 = len(sub(key_ptrs[0][0].co, key_ptrs[w][0].co));
                                let d2 =
                                    len(sub(key_ptrs[0][segments].co, key_ptrs[w][segments].co));
                                d = if d1 > 0. { d2 / d1 - 1. } else { 10000. };
                            }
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
                    for w in &mut weight {
                        *w /= wsum;
                    }
                    weight = interp4_scalar(cpa.w, weight, p_fac);
                }
                let co = child_point;
                let off1 = [
                    sub(co, key_ptrs[0][0].co),
                    sub(co, key_ptrs[1][0].co),
                    sub(co, key_ptrs[2][0].co),
                    sub(co, key_ptrs[3][0].co),
                ];
                let hairmat = &axes;
                for k in 0..=segments {
                    let mut off2 = off1;
                    for w in 0..4 {
                        if s.long_hair {
                            if k > 0 {
                                off2[w] = mul_qt_v3(key_ptrs[w][k].rot, off2[w]);
                            }
                            let dvec = project(off2[w], key_ptrs[w][k].vel);
                            off2[w] = madd(off2[w], dvec, -(k as f32) / segments as f32);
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
                        time: k as f32 / segments as f32,
                        vel: v,
                        rot: key_ptrs[0][k].rot,
                    });
                }
                let (ptex_exist, ptex_len) =
                    tex_sampler.map_or((1.0, 1.0), |f| f(child_face, &child_fuv));
                let Some(max_length) = modifier_parameters(
                    &s,
                    psys_seed,
                    child_index,
                    cf,
                    &child_fuv,
                    &vg,
                    ptex_exist,
                    ptex_len,
                ) else {
                    continue;
                };
                if max_length <= 0.0 {
                    continue;
                }
                let par_idx = cpa.parent;
                let par_path = &parent_paths[par_idx];
                let par_data = &parents[par_idx];
                let par_face = &faces[par_data.face];
                let par_orco = face_point(rest_pos, par_face, &par_data.fuv);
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
                    max_length,
                );
                if max_k > 0 {
                    let mut base_size = 0.0f32;
                    for w in 0..4 {
                        if cpa.pa[w] >= 0 {
                            base_size += cpa.w[w] * parents[cpa.pa[w] as usize].size;
                        }
                    }
                    let mut csize = base_size * childsize;
                    if childrandsize != 0.0 {
                        csize *=
                            1.0 - childrandsize * psys_frand(psys_seed, (child_index + 26) as u32);
                    }
                    let p0 = cpa.pa[0].max(0) as usize;
                    emission.push((child_face, child_fuv));
                    dupli.push(DupliStrand {
                        particle_index: parent_n + child_index,
                        parent_index: p0,
                        parent_face: parents[p0].face,
                        parent_fuv: parents[p0].fuv,
                        size: csize,
                    });
                    push_curve(&keys, max_k as isize, s.close_tip)?;
                }
            }
        }
        let _ = num;
    } else {
        for (p, path) in parent_paths.iter().enumerate() {
            if parents[p].flag & 1 != 0 {
                continue;
            }
            emission.push((parents[p].face, parents[p].fuv));
            dupli.push(DupliStrand {
                particle_index: p,
                parent_index: p,
                parent_face: parents[p].face,
                parent_fuv: parents[p].fuv,
                size: parents[p].size,
            });
            push_curve(path, segments as isize, s.close_tip)?;
        }
    }
    if positions.is_empty() || offsets.len() < 2 {
        return None;
    }
    Some(StrandSet {
        positions,
        radii,
        offsets,
        material_slot: s.mat_slot,
        emission,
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
