//! Deterministic Blender 5.3 emitter particle simulation and `PTCache` reader.
//!
//! Supports embedded `PTCacheMem` and disk `.bphys` particle caches (with
//! sparse index buffers, zstd compression and frame interpolation), as well as
//! parallel `rayon` Newtonian simulation matching Blender 5.3's
//! `psys_get_birth_coords`, `basic_integrate`, `basic_force_cb` and
//! `basic_rotate`.

use super::{
    Mesh, cache_geometry,
    particle_geometry::{Rng, binary_search_sum, interp_quat, psys_frand, vec_to_quat},
};
use ba_blend::{
    Blend, Value,
    mesh::cache::{self, BphysParticleFrame},
    scene::Object,
};
use glam::{Mat3, Mat4, Quat, Vec3};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::path::Path;

pub(super) const PARS_DEAD: i64 = 1;
pub(super) const PARS_UNBORN: i64 = 2;
pub(super) const PARS_ALIVE: i64 = 3;
pub(super) const PARS_DYING: i64 = 4;

const PARS_UNEXIST: i64 = 1 << 0;

const PART_UNBORN: i64 = 1 << 5;
const PART_DIED: i64 = 1 << 6;
const PART_TRAND: i64 = 1 << 7;
const PART_EDISTR: i64 = 1 << 8;
const PART_ROTATIONS: i64 = 1 << 9;
const PART_ROT_DYN: i64 = 1 << 14;
const PART_SIZEMASS: i64 = 1 << 16;
const PART_GRID_HEXAGONAL: i64 = 1 << 24;
const PART_GRID_INVERT: i64 = 1 << 26;

const PART_FROM_VERT: i64 = 0;
const PART_FROM_FACE: i64 = 1;
const PART_FROM_VOLUME: i64 = 2;

const PART_DISTR_JIT: i64 = 0;
const PART_DISTR_RAND: i64 = 1;
const PART_DISTR_GRID: i64 = 2;

const PART_PHYS_NO: i64 = 0;
const PART_PHYS_NEWTON: i64 = 1;

const PART_INT_EULER: i64 = 0;
const PART_INT_MIDPOINT: i64 = 1;
const PART_INT_RK4: i64 = 2;
const PART_INT_VERLET: i64 = 3;

const PART_ROT_NOR: i64 = 1;
const PART_ROT_VEL: i64 = 2;
const PART_ROT_GLOB_X: i64 = 3;
const PART_ROT_GLOB_Y: i64 = 4;
const PART_ROT_GLOB_Z: i64 = 5;
const PART_ROT_OB_X: i64 = 6;
const PART_ROT_OB_Y: i64 = 7;
const PART_ROT_OB_Z: i64 = 8;
const PART_ROT_NOR_TAN: i64 = 9;

const PART_AVE_VELOCITY: i64 = 1;
const PART_AVE_RAND: i64 = 2;
const PART_AVE_HORIZONTAL: i64 = 3;
const PART_AVE_VERTICAL: i64 = 4;
const PART_AVE_GLOBAL_X: i64 = 5;
const PART_AVE_GLOBAL_Y: i64 = 6;
const PART_AVE_GLOBAL_Z: i64 = 7;

const PTCACHE_BAKED: i64 = 1 << 0;
const PTCACHE_OUTDATED: i64 = 1 << 1;
const PTCACHE_DISK_CACHE: i64 = 1 << 6;
const PTCACHE_EXTERNAL: i64 = 1 << 9;

const PFIELD_USEMAX: i64 = 1 << 0;
const PFIELD_GLOBAL_CO: i64 = 1 << 6;
const PFIELD_USEMIN: i64 = 1 << 8;
const PFIELD_DO_LOCATION: i64 = 1 << 14;

const PFIELD_FORCE: i64 = 1;
const PFIELD_VORTEX: i64 = 2;
const PFIELD_MAGNET: i64 = 3;
const PFIELD_WIND: i64 = 4;
const PFIELD_HARMONIC: i64 = 7;
const PFIELD_TURBULENCE: i64 = 11;
const PFIELD_DRAG: i64 = 12;

const PSYS_VG_DENSITY: usize = 0;
const PSYS_VG_VEL: usize = 1;
const PSYS_VG_SIZE: usize = 8;

#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub(super) struct ParticleState {
    pub index: usize,
    pub co: Vec3,
    pub vel: Vec3,
    pub rot: Quat,
    pub ave: Vec3,
    pub size: f32,
    pub time: f32,
    pub dietime: f32,
    pub lifetime: f32,
    pub alive: i64,
    pub unexist: bool,
    pub face: usize,
    pub fuv: [f32; 4],
}

#[derive(Clone, Copy)]
struct BirthRecord {
    index: usize,
    num: usize,
    fuv: [f32; 4],
    foffset: f32,
    /// Optional explicit object-space position for `PART_DISTR_GRID`.
    grid_pos: Option<Vec3>,
    time: f32,
    lifetime: f32,
    dietime: f32,
    size: f32,
    unexist: bool,
}

#[derive(Clone, Copy)]
struct TessFace {
    v: [usize; 4],
    poly: usize,
    n: usize,
}

#[derive(Clone, Copy)]
struct Effector {
    kind: i64,
    flag: i64,
    loc: Vec3,
    nor: Vec3,
    strength: f32,
    damp: f32,
    flow: f32,
    size: f32,
    power: f32,
    mindist: f32,
    maxdist: f32,
}

struct SimParams {
    seed: i64,
    flag: i64,
    from: i64,
    distr: i64,
    phystype: i64,
    integrator: i64,
    rotmode: i64,
    avemode: i64,
    subframes: usize,
    sta: f32,
    end: f32,
    lifetime: f32,
    randlife: f32,
    timetweak: f32,
    jitfac: f32,
    userjit: usize,
    grid_res: usize,
    grid_rand: f32,
    normfac: f32,
    obfac: f32,
    randfac: f32,
    tanfac: f32,
    tanphase: f32,
    ob_vel: Vec3,
    avefac: f32,
    phasefac: f32,
    randrotfac: f32,
    randphasefac: f32,
    mass: f32,
    size: f32,
    randsize: f32,
    dragfac: f32,
    brownfac: f32,
    dampfac: f32,
    gravity: Vec3,
    effectors: Vec<Effector>,
}

struct EmitterMotion {
    fallback: Mat4,
    start_frame: i32,
    samples: Option<Vec<Mat4>>,
}

impl EmitterMotion {
    fn new(file: &Blend<'_>, owner_old: u64, f_min: i32, f_max: i32, fallback: Mat4) -> Self {
        let samples = if f_max >= f_min {
            crate::blend_bridge::animation::object_world_samples(
                file, owner_old, f_min, f_max, fallback,
            )
        } else {
            None
        };
        Self {
            fallback,
            start_frame: f_min,
            samples,
        }
    }

    #[inline]
    fn at(&self, frame: f32) -> Mat4 {
        let Some(samples) = &self.samples else {
            return self.fallback;
        };
        if samples.is_empty() {
            return self.fallback;
        }
        let rel = frame - self.start_frame as f32;
        if rel <= 0.0 {
            return samples[0];
        }
        let last = samples.len() - 1;
        if rel >= last as f32 {
            return samples[last];
        }
        let i0 = rel.floor() as usize;
        let frac = rel - i0 as f32;
        if frac <= 1e-5 {
            return samples[i0];
        }
        let (s0, r0, t0) = samples[i0].to_scale_rotation_translation();
        let (s1, r1, t1) = samples[i0 + 1].to_scale_rotation_translation();
        Mat4::from_scale_rotation_translation(
            s0.lerp(s1, frac),
            r0.slerp(r1, frac),
            t0.lerp(t1, frac),
        )
    }
}

fn float_or(v: Value<'_>, name: &str, default: f32) -> f32 {
    if v.field(name).is_some() {
        let x = v.float(name);
        if x.is_finite() { x } else { default }
    } else {
        default
    }
}

fn int_or(v: Value<'_>, name: &str, default: i64) -> i64 {
    if v.field(name).is_some() {
        v.int(name)
    } else {
        default
    }
}

fn quat_from_wxyz(rot: [f32; 4]) -> Option<Quat> {
    let q = Quat::from_xyzw(rot[1], rot[2], rot[3], rot[0]);
    (q.is_finite() && q.length_squared() > f32::EPSILON * f32::EPSILON).then(|| q.normalize())
}

fn scene_value<'a>(file: &'a Blend<'_>) -> Option<Value<'a>> {
    file.ids("GLOB")
        .next()
        .and_then(|v| v.follow("curscene"))
        .filter(|v| v.ty() == "Scene")
        .or_else(|| file.ids("SC").next())
}

fn collect_collection_objects(file: &Blend<'_>, root: u64) -> HashSet<u64> {
    let mut out = HashSet::new();
    let mut seen = HashSet::new();
    let mut stack = vec![root];
    while let Some(cid) = stack.pop() {
        if cid == 0 || !seen.insert(cid) {
            continue;
        }
        let Some(coll) = file
            .get(cid)
            .filter(|v| matches!(v.ty(), "Collection" | "Group"))
        else {
            continue;
        };
        for link in coll.list("gobject") {
            let ob = link.ptr("ob");
            if ob != 0 {
                out.insert(ob);
            }
        }
        for child in coll.list("children") {
            let c = child.ptr("collection");
            if c != 0 {
                stack.push(c);
            }
        }
    }
    out
}

fn parse_sim_params(
    file: &Blend<'_>,
    system: Value<'_>,
    part: Value<'_>,
    worlds: &HashMap<u64, Mat4>,
) -> SimParams {
    let mut gravity = Vec3::new(0.0, 0.0, -9.81);
    let mut use_gravity = true;
    if let Some(sc) = scene_value(file)
        && let Some(ps) = sc.field("physics_settings")
    {
        use_gravity = ps.int("flag") & 1 != 0;
        if ps.field("gravity").is_some() {
            let g = ps.floats::<3>("gravity");
            if g.iter().all(|v| v.is_finite()) {
                gravity = Vec3::from(g);
            }
        }
    }
    let mut global_gravity = 1.0f32;
    let mut weights = [1.0f32; 14];
    let mut eff_group: Option<HashSet<u64>> = None;
    if let Some(ew) = part
        .follow("effector_weights")
        .filter(|v| v.ty() == "EffectorWeights")
    {
        global_gravity = float_or(ew, "global_gravity", 1.0);
        if let Some(wf) = ew.field("weight") {
            for (i, slot) in weights.iter_mut().enumerate() {
                if let Some(item) = wf.at(i) {
                    let v = item.float("");
                    if v.is_finite() {
                        *slot = v;
                    }
                }
            }
        }
        let grp = ew.ptr("group");
        if grp != 0 {
            eff_group = Some(collect_collection_objects(file, grp));
        }
    }
    let gravity = if use_gravity {
        gravity * global_gravity
    } else {
        Vec3::ZERO
    };

    let mut effectors = Vec::new();
    let all_w = weights[0];
    if all_w != 0.0 {
        for ob in file.ids("OB") {
            if let Some(grp) = &eff_group
                && !grp.contains(&ob.old())
            {
                continue;
            }
            let Some(pd) = ob.follow("pd").filter(|v| v.ty() == "PartDeflect") else {
                continue;
            };
            let kind = pd.int("forcefield");
            if !matches!(
                kind,
                PFIELD_FORCE
                    | PFIELD_VORTEX
                    | PFIELD_MAGNET
                    | PFIELD_WIND
                    | PFIELD_HARMONIC
                    | PFIELD_TURBULENCE
                    | PFIELD_DRAG
            ) {
                continue;
            }
            let flag = pd.int("flag");
            if flag & PFIELD_DO_LOCATION == 0 {
                continue;
            }
            let kw = weights.get(kind as usize).copied().unwrap_or(1.0) * all_w;
            if kw == 0.0 {
                continue;
            }
            let strength = float_or(pd, "f_strength", 0.0) * kw;
            let damp = float_or(pd, "f_damp", 0.0) * kw;
            if strength == 0.0 && !(kind == PFIELD_DRAG && damp != 0.0) {
                continue;
            }
            let world = worlds
                .get(&ob.old())
                .copied()
                .or_else(|| file.object_world(ob.old()).map(|m| Mat4::from_cols_array_2d(&m)))
                .unwrap_or(Mat4::IDENTITY);
            let loc = world.w_axis.truncate();
            let nor = world.z_axis.truncate().try_normalize().unwrap_or(Vec3::Z);
            effectors.push(Effector {
                kind,
                flag,
                loc,
                nor,
                strength,
                damp,
                flow: float_or(pd, "f_flow", 0.0),
                size: float_or(pd, "f_size", 1.0),
                power: float_or(pd, "f_power", 0.0).max(0.0),
                mindist: float_or(pd, "mindist", 0.0).max(0.0),
                maxdist: float_or(pd, "maxdist", 0.0).max(0.0),
            });
        }
    }

    let ob_vel = if part.field("ob_vel").is_some() {
        let v = part.floats::<3>("ob_vel");
        if v.iter().all(|x| x.is_finite()) {
            Vec3::from(v)
        } else {
            Vec3::ZERO
        }
    } else {
        Vec3::ZERO
    };
    let sta = float_or(part, "sta", 1.0);
    let end = float_or(part, "end", 200.0).max(sta);
    let timetweak = float_or(part, "timetweak", 1.0).max(1e-6);
    SimParams {
        seed: system.int("seed"),
        flag: part.int("flag"),
        from: int_or(part, "from", PART_FROM_FACE),
        distr: int_or(part, "distr", PART_DISTR_JIT),
        phystype: int_or(part, "phystype", PART_PHYS_NEWTON),
        integrator: int_or(part, "integrator", PART_INT_MIDPOINT),
        rotmode: int_or(part, "rotmode", PART_ROT_VEL),
        avemode: int_or(part, "avemode", PART_AVE_VELOCITY),
        subframes: usize::try_from(int_or(part, "subframes", 0).max(0))
            .unwrap_or(0)
            .saturating_add(1),
        sta,
        end,
        lifetime: float_or(part, "lifetime", 50.0).max(0.0),
        randlife: float_or(part, "randlife", 0.0).clamp(0.0, 1.0),
        timetweak,
        jitfac: float_or(part, "jitfac", 1.0).max(0.0),
        userjit: usize::try_from(int_or(part, "userjit", 0).max(0)).unwrap_or(0),
        grid_res: usize::try_from(int_or(part, "grid_res", 10).max(1)).unwrap_or(10),
        grid_rand: float_or(part, "grid_rand", 0.0).clamp(0.0, 1.0),
        normfac: float_or(part, "normfac", 1.0),
        obfac: float_or(part, "obfac", 0.0),
        randfac: float_or(part, "randfac", 0.0),
        tanfac: float_or(part, "tanfac", 0.0),
        tanphase: float_or(part, "tanphase", 0.0),
        ob_vel,
        avefac: float_or(part, "avefac", 0.0),
        phasefac: float_or(part, "phasefac", 0.0),
        randrotfac: float_or(part, "randrotfac", 0.0),
        randphasefac: float_or(part, "randphasefac", 0.0),
        mass: float_or(part, "mass", 1.0).max(1e-6),
        size: float_or(part, "size", 0.05).max(0.0),
        randsize: float_or(part, "randsize", 0.0).clamp(0.0, 1.0),
        dragfac: float_or(part, "dragfac", 0.0),
        brownfac: float_or(part, "brownfac", 0.0),
        dampfac: float_or(part, "dampfac", 0.0),
        gravity,
        effectors,
    }
}

fn vgroup_weights(mesh: &Mesh, system: Value<'_>, slot: usize) -> Option<Vec<f32>> {
    let idx = system
        .field("vgroup")
        .and_then(|v| v.at(slot))
        .map(|v| v.int(""))
        .unwrap_or(0);
    if idx <= 0 {
        return None;
    }
    let target = u32::try_from(idx - 1).ok()?;
    let flip = system.int("vg_neg") & (1 << slot) != 0;
    if mesh.weights.len() != mesh.positions.len() {
        return None;
    }
    Some(
        mesh.weights
            .iter()
            .map(|ws| {
                let v = ws
                    .iter()
                    .find(|(g, _)| *g == target)
                    .map_or(0.0, |(_, w)| *w);
                if flip { 1.0 - v } else { v }
            })
            .collect(),
    )
}

fn build_tess_faces(mesh: &Mesh) -> Vec<TessFace> {
    let mut out = Vec::with_capacity(mesh.face_count());
    let nverts = mesh.positions.len();
    for i in 0..mesh.face_count() {
        let Some(verts) = mesh.face_verts(i) else {
            continue;
        };
        if verts.len() == 3 || verts.len() == 4 {
            let mut v = [0usize; 4];
            let mut ok = true;
            for (k, &vi) in verts.iter().enumerate() {
                if vi < 0 || (vi as usize) >= nverts {
                    ok = false;
                    break;
                }
                v[k] = vi as usize;
            }
            if ok {
                out.push(TessFace {
                    v,
                    poly: i,
                    n: verts.len(),
                });
            }
        } else if verts.len() > 4 {
            let v0 = verts[0];
            if v0 < 0 || (v0 as usize) >= nverts {
                continue;
            }
            for k in 1..verts.len() - 1 {
                let v1 = verts[k];
                let v2 = verts[k + 1];
                if v1 >= 0 && (v1 as usize) < nverts && v2 >= 0 && (v2 as usize) < nverts {
                    out.push(TessFace {
                        v: [v0 as usize, v1 as usize, v2 as usize, 0],
                        poly: i,
                        n: 3,
                    });
                }
            }
        }
    }
    out
}

fn build_vertex_normals(mesh: &Mesh, faces: &[TessFace]) -> Vec<Vec3> {
    if mesh.normals.len() == mesh.positions.len() {
        return mesh.normals.iter().copied().map(Vec3::from).collect();
    }
    let mut acc = vec![Vec3::ZERO; mesh.positions.len()];
    for f in faces {
        let a = Vec3::from(mesh.positions[f.v[0]]);
        let b = Vec3::from(mesh.positions[f.v[1]]);
        let c = Vec3::from(mesh.positions[f.v[2]]);
        let n = (b - a).cross(c - a);
        for &vi in &f.v[..f.n] {
            acc[vi] += n;
        }
    }
    for n in &mut acc {
        *n = n.try_normalize().unwrap_or(Vec3::Z);
    }
    acc
}

fn tess_face_area(pos: &[[f32; 3]], f: &TessFace) -> f32 {
    let a = Vec3::from(pos[f.v[0]]);
    let b = Vec3::from(pos[f.v[1]]);
    let c = Vec3::from(pos[f.v[2]]);
    let mut area = 0.5 * (b - a).cross(c - a).length();
    if f.n == 4 {
        let d = Vec3::from(pos[f.v[3]]);
        area += 0.5 * (c - a).cross(d - a).length();
    }
    area
}

fn sample_face(
    mesh: &Mesh,
    vnormals: &[Vec3],
    f: &TessFace,
    fuv: &[f32; 4],
    need_tan: bool,
) -> (Vec3, Vec3, Vec3, Vec3) {
    let mut loc = Vec3::ZERO;
    for k in 0..f.n {
        loc += Vec3::from(mesh.positions[f.v[k]]) * fuv[k];
    }
    let a = Vec3::from(mesh.positions[f.v[0]]);
    let b = Vec3::from(mesh.positions[f.v[1]]);
    let c = Vec3::from(mesh.positions[f.v[2]]);
    let flat_nor = (b - a).cross(c - a).try_normalize().unwrap_or(Vec3::Z);
    let sharp = mesh.sharp_face.get(f.poly).copied().unwrap_or(false);
    let nor = if !sharp && vnormals.len() == mesh.positions.len() {
        let mut sn = Vec3::ZERO;
        for k in 0..f.n {
            sn += vnormals[f.v[k]] * fuv[k];
        }
        sn.try_normalize().unwrap_or(flat_nor)
    } else {
        flat_nor
    };
    if !need_tan {
        return (loc, nor, Vec3::Y, Vec3::Z);
    }
    let utan = (b - a).try_normalize().unwrap_or(Vec3::X);
    let vtan = nor.cross(utan).try_normalize().unwrap_or(Vec3::Y);
    (loc, nor, utan, vtan)
}

#[inline]
fn ray_tri_hit(orig: Vec3, dir: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Option<f32> {
    let e1 = b - a;
    let e2 = c - a;
    let pvec = dir.cross(e2);
    let det = e1.dot(pvec);
    if det.abs() < 1e-8 {
        return None;
    }
    let inv = 1.0 / det;
    let tvec = orig - a;
    let u = tvec.dot(pvec) * inv;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let qvec = tvec.cross(e1);
    let v = dir.dot(qvec) * inv;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = e2.dot(qvec) * inv;
    (t > 1e-5).then_some(t)
}

fn volume_depth(pos: &[[f32; 3]], faces: &[TessFace], orig: Vec3, dir: Vec3) -> f32 {
    let mut best = f32::INFINITY;
    for f in faces {
        let a = Vec3::from(pos[f.v[0]]);
        let b = Vec3::from(pos[f.v[1]]);
        let c = Vec3::from(pos[f.v[2]]);
        if let Some(t) = ray_tri_hit(orig, dir, a, b, c) {
            best = best.min(t);
        }
        if f.n == 4 {
            let d = Vec3::from(pos[f.v[3]]);
            if let Some(t) = ray_tri_hit(orig, dir, a, c, d) {
                best = best.min(t);
            }
        }
    }
    if best.is_finite() { best } else { 0.0 }
}

fn point_inside_mesh(pos: &[[f32; 3]], faces: &[TessFace], p: Vec3) -> bool {
    let dir = Vec3::new(1.0, 1e-4, 1.3e-4).normalize();
    let mut hits = 0u32;
    for f in faces {
        let a = Vec3::from(pos[f.v[0]]);
        let b = Vec3::from(pos[f.v[1]]);
        let c = Vec3::from(pos[f.v[2]]);
        if ray_tri_hit(p, dir, a, b, c).is_some() {
            hits += 1;
        }
        if f.n == 4 {
            let d = Vec3::from(pos[f.v[3]]);
            if ray_tri_hit(p, dir, a, c, d).is_some() {
                hits += 1;
            }
        }
    }
    hits & 1 == 1
}

fn build_cdf(weights: &[f32]) -> Option<(Vec<f32>, Vec<usize>)> {
    let total: f32 = weights.iter().copied().filter(|&w| w > 0.0 && w.is_finite()).sum();
    if total <= 0.0 || !total.is_finite() {
        return None;
    }
    let inv = 1.0 / total;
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
    (!sum.is_empty()).then_some((sum, map))
}

fn distribute_births(
    params: &SimParams,
    mesh: &Mesh,
    faces: &[TessFace],
    vnormals: &[Vec3],
    totpart: usize,
    vg_density: Option<&[f32]>,
    vg_size: Option<&[f32]>,
) -> Vec<BirthRecord> {
    let nverts = mesh.positions.len();
    if nverts == 0 {
        return Vec::new();
    }
    if params.distr == PART_DISTR_GRID && !faces.is_empty() {
        let mut mn = Vec3::from(mesh.positions[0]);
        let mut mx = mn;
        for &p in &mesh.positions[1..] {
            let v = Vec3::from(p);
            mn = mn.min(v);
            mx = mx.max(v);
        }
        let res = params.grid_res.max(1);
        let extent = mx - mn;
        let max_ext = extent.x.max(extent.y).max(extent.z).max(1e-5);
        let step = max_ext / res as f32;
        let center = 0.5 * (mn + mx);
        let origin = center - Vec3::splat(0.5 * max_ext);
        let hex = params.flag & PART_GRID_HEXAGONAL != 0;
        let invert = params.flag & PART_GRID_INVERT != 0;
        let mut rng = Rng::new_srandom(31415926u32.wrapping_add(params.seed as u32));
        let mut pts = Vec::new();
        for iz in 0..res {
            for iy in 0..res {
                for ix in 0..res {
                    let mut gx = ix as f32 + 0.5;
                    let mut gy = iy as f32 + 0.5;
                    let gz = iz as f32 + 0.5;
                    if hex {
                        if iy & 1 == 1 {
                            gx += 0.5;
                        }
                        if iz & 1 == 1 {
                            gy += 0.5;
                        }
                    }
                    let mut p = origin + Vec3::new(gx, gy, gz) * step;
                    if params.grid_rand > 0.0 {
                        p.x += (rng.float() - 0.5) * step * params.grid_rand;
                        p.y += (rng.float() - 0.5) * step * params.grid_rand;
                        p.z += (rng.float() - 0.5) * step * params.grid_rand;
                    }
                    let keep = if params.from == PART_FROM_VOLUME {
                        let inside = point_inside_mesh(&mesh.positions, faces, p);
                        if invert { !inside } else { inside }
                    } else {
                        // Surface grid: keep cells within half-diagonal of any face centroid/plane.
                        let thresh = step * 0.87;
                        let near = faces.iter().any(|f| {
                            let a = Vec3::from(mesh.positions[f.v[0]]);
                            let b = Vec3::from(mesh.positions[f.v[1]]);
                            let c = Vec3::from(mesh.positions[f.v[2]]);
                            let n = (b - a).cross(c - a).try_normalize().unwrap_or(Vec3::Z);
                            if (p - a).dot(n).abs() > thresh {
                                return false;
                            }
                            let fmin = a.min(b).min(c) - Vec3::splat(thresh);
                            let fmax = a.max(b).max(c) + Vec3::splat(thresh);
                            p.x >= fmin.x
                                && p.x <= fmax.x
                                && p.y >= fmin.y
                                && p.y <= fmax.y
                                && p.z >= fmin.z
                                && p.z <= fmax.z
                        });
                        if invert { !near } else { near }
                    };
                    if keep {
                        pts.push(p);
                    }
                }
            }
        }
        let n = pts.len().max(1);
        return pts
            .into_iter()
            .enumerate()
            .map(|(p, gp)| {
                let time = params.sta + (params.end - params.sta) * (p as f32 / n as f32);
                let lifetime = params.lifetime
                    * (1.0 - params.randlife * psys_frand(params.seed, (p + 21) as u32));
                let mut size = params.size;
                if params.randsize > 0.0 {
                    size *= 1.0 - params.randsize * psys_frand(params.seed, (p + 1) as u32);
                }
                BirthRecord {
                    index: p,
                    num: 0,
                    fuv: [1.0, 0.0, 0.0, 0.0],
                    foffset: 0.0,
                    grid_pos: Some(gp),
                    time,
                    lifetime,
                    dietime: time + lifetime,
                    size,
                    unexist: false,
                }
            })
            .collect();
    }

    if totpart == 0 {
        return Vec::new();
    }
    let from_vert = params.from == PART_FROM_VERT || faces.is_empty();
    let weights: Vec<f32> = if from_vert {
        (0..nverts)
            .map(|i| vg_density.map_or(1.0, |vg| vg[i].max(0.0)))
            .collect()
    } else {
        let even = params.flag & PART_EDISTR != 0;
        faces
            .iter()
            .map(|f| {
                let base = if even {
                    tess_face_area(&mesh.positions, f)
                } else {
                    1.0
                };
                let dw = match vg_density {
                    Some(vg) => {
                        let mut s = vg[f.v[0]] + vg[f.v[1]] + vg[f.v[2]];
                        if f.n == 4 {
                            s = (s + vg[f.v[3]]) * 0.25;
                        } else {
                            s /= 3.0;
                        }
                        s.max(0.0)
                    }
                    None => 1.0,
                };
                base * dw
            })
            .collect()
    };
    let Some((sum, map)) = build_cdf(&weights) else {
        return Vec::new();
    };
    let mut rng = Rng::new_srandom(31415926u32.wrapping_add(params.seed as u32));
    let mut elems = Vec::with_capacity(totpart);
    if params.flag & PART_TRAND != 0 {
        let last = *sum.last().unwrap();
        for _ in 0..totpart {
            let v = rng.float() * last;
            elems.push(map[binary_search_sum(&sum, v)]);
        }
    } else {
        let step = if totpart < 2 {
            0.5f64
        } else {
            1.0 / totpart as f64
        };
        let mut pos = if totpart < map.len() {
            0.5 / map.len() as f64
        } else {
            step * 0.5
        };
        let mut i = 0usize;
        for _ in 0..totpart {
            while i + 1 < map.len() && pos > f64::from(sum[i]) {
                i += 1;
            }
            elems.push(map[i]);
            pos += step;
        }
    }
    let jitlevel = if params.userjit > 0 {
        params.userjit
    } else if !from_vert {
        (totpart / faces.len().max(1)).max(1)
    } else {
        1
    };
    let jit = if !from_vert && params.distr == PART_DISTR_JIT && jitlevel > 1 {
        ba_blend::hair::init_mv_jit(jitlevel, params.seed as u32, params.jitfac)
    } else {
        Vec::new()
    };
    let mut out = Vec::with_capacity(totpart);
    for (p, &elem) in elems.iter().enumerate() {
        let (fuv, foffset, size_vg) = if from_vert {
            let sv = vg_size.map_or(1.0, |vg| vg[elem].clamp(0.0, 1.0));
            ([1.0, 0.0, 0.0, 0.0], 0.0, sv)
        } else {
            let f = &faces[elem];
            let (u, v) = if params.distr == PART_DISTR_JIT {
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
                let _ = PART_DISTR_RAND;
                (rng.float(), rng.float())
            };
            let fuv = ba_blend::hair::mean_value_weights(u, v, f.n == 4);
            let foffset = if params.from == PART_FROM_VOLUME {
                let (loc, nor, _, _) = sample_face(mesh, vnormals, f, &fuv, false);
                let depth = volume_depth(&mesh.positions, faces, loc - nor * 1e-4, -nor);
                depth * rng.float()
            } else {
                0.0
            };
            let sv = match vg_size {
                Some(vg) => {
                    let mut s = 0.0f32;
                    for k in 0..f.n {
                        s += vg[f.v[k]] * fuv[k];
                    }
                    s.clamp(0.0, 1.0)
                }
                None => 1.0,
            };
            (fuv, foffset, sv)
        };
        let time = params.sta + (params.end - params.sta) * (p as f32 / totpart as f32);
        let lifetime =
            params.lifetime * (1.0 - params.randlife * psys_frand(params.seed, (p + 21) as u32));
        let mut size = params.size * size_vg;
        if params.randsize > 0.0 {
            size *= 1.0 - params.randsize * psys_frand(params.seed, (p + 1) as u32);
        }
        out.push(BirthRecord {
            index: p,
            num: elem,
            fuv,
            foffset,
            grid_pos: None,
            time,
            lifetime,
            dietime: time + lifetime,
            size,
            unexist: false,
        });
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn load_or_distribute_births(
    system: Value<'_>,
    part: Value<'_>,
    params: &SimParams,
    mesh: &Mesh,
    faces: &[TessFace],
    vnormals: &[Vec3],
    vg_density: Option<&[f32]>,
    vg_size: Option<&[f32]>,
) -> Vec<BirthRecord> {
    let saved_n = usize::try_from(system.int("totpart").max(0)).unwrap_or(0);
    let settings_n = usize::try_from(part.int("totpart").max(0)).unwrap_or(0);
    let from_vert = params.from == PART_FROM_VERT || faces.is_empty();
    let max_elem = if from_vert {
        mesh.positions.len()
    } else {
        faces.len()
    };
    if saved_n > 0 && max_elem > 0 && params.distr != PART_DISTR_GRID {
        let mut out = Vec::with_capacity(saved_n);
        let mut ok = true;
        let mut any_nonzero_fuv = false;
        let mut any_nonzero_time = false;
        let mut records = system.array("particles");
        for p in 0..saved_n {
            let Some(pa) = records.next().filter(|v| v.ty() == "ParticleData") else {
                ok = false;
                break;
            };
            let dm = pa.int("num_dmcache");
            let raw_num = if !from_vert && dm >= 0 && (dm as usize) < max_elem {
                dm
            } else {
                pa.int("num")
            };
            let Ok(num) = usize::try_from(raw_num) else {
                ok = false;
                break;
            };
            if num >= max_elem {
                ok = false;
                break;
            }
            let fuv = pa.floats::<4>("fuv");
            if !fuv.iter().all(|v| v.is_finite()) {
                ok = false;
                break;
            }
            if from_vert || fuv.iter().any(|&v| v != 0.0) {
                any_nonzero_fuv = true;
            }
            let foffset = pa.float("foffset");
            let saved_time = pa.float("time");
            let saved_life = pa.float("lifetime");
            let saved_die = pa.float("dietime");
            if saved_time != 0.0 {
                any_nonzero_time = true;
            }
            let time = if saved_time.is_finite()
                && saved_time >= params.sta - 1e-3
                && saved_time <= params.end + 1e-3
            {
                saved_time
            } else {
                params.sta + (params.end - params.sta) * (p as f32 / saved_n as f32)
            };
            let lifetime = if saved_life.is_finite() && saved_life > 0.0 {
                saved_life
            } else {
                params.lifetime
                    * (1.0 - params.randlife * psys_frand(params.seed, (p + 21) as u32))
            };
            let dietime = if saved_die.is_finite() && saved_die >= time && saved_life > 0.0 {
                saved_die
            } else {
                time + lifetime
            };
            let mut size = params.size;
            if params.randsize > 0.0 {
                size *= 1.0 - params.randsize * psys_frand(params.seed, (p + 1) as u32);
            }
            if let Some(vg) = vg_size {
                if from_vert {
                    size *= vg[num].clamp(0.0, 1.0);
                } else {
                    let f = &faces[num];
                    let mut s = 0.0f32;
                    for k in 0..f.n {
                        s += vg[f.v[k]] * fuv[k];
                    }
                    size *= s.clamp(0.0, 1.0);
                }
            }
            out.push(BirthRecord {
                index: p,
                num,
                fuv,
                foffset: if foffset.is_finite() { foffset } else { 0.0 },
                grid_pos: None,
                time,
                lifetime,
                dietime,
                size,
                unexist: pa.int("flag") & PARS_UNEXIST != 0,
            });
        }
        if ok && any_nonzero_fuv {
            if !any_nonzero_time && (params.sta != 0.0 || params.end != 0.0) {
                for rec in &mut out {
                    rec.time = params.sta
                        + (params.end - params.sta) * (rec.index as f32 / saved_n as f32);
                    rec.dietime = rec.time + rec.lifetime;
                }
            }
            return out;
        }
    }
    let count = if saved_n > 0 { saved_n } else { settings_n };
    distribute_births(params, mesh, faces, vnormals, count, vg_density, vg_size)
}

fn angular_velocity_vec(avemode: i64, vel: Vec3) -> Vec3 {
    match avemode {
        PART_AVE_VELOCITY => vel,
        PART_AVE_HORIZONTAL => vel.cross(Vec3::Z),
        PART_AVE_VERTICAL => vel.cross(Vec3::Z).cross(vel),
        PART_AVE_GLOBAL_X => Vec3::X,
        PART_AVE_GLOBAL_Y => Vec3::Y,
        PART_AVE_GLOBAL_Z => Vec3::Z,
        _ => Vec3::ZERO,
    }
}

#[allow(clippy::too_many_arguments)]
fn birth_state(
    rec: &BirthRecord,
    params: &SimParams,
    mesh: &Mesh,
    faces: &[TessFace],
    vnormals: &[Vec3],
    vg_vel: Option<&[f32]>,
    motion: &EmitterMotion,
    eval_frame: f32,
    step_dfra: f32,
) -> (Vec3, Vec3, Quat, Vec3, usize) {
    let from_vert = params.from == PART_FROM_VERT || faces.is_empty();
    let need_tan = params.tanfac != 0.0 || params.rotmode == PART_ROT_NOR_TAN;
    let (local_loc, local_nor, local_utan, local_vtan, poly, vel_w) = if let Some(gp) = rec.grid_pos
    {
        (gp, Vec3::Z, Vec3::X, Vec3::Y, 0usize, 1.0f32)
    } else if from_vert {
        let vi = rec.num.min(mesh.positions.len() - 1);
        let vw = vg_vel.map_or(1.0, |vg| vg[vi].clamp(0.0, 1.0));
        (
            Vec3::from(mesh.positions[vi]),
            vnormals[vi],
            Vec3::X,
            Vec3::Y,
            0usize,
            vw,
        )
    } else {
        let f = &faces[rec.num.min(faces.len() - 1)];
        let (mut loc, nor, utan, vtan) = sample_face(mesh, vnormals, f, &rec.fuv, need_tan);
        if params.from == PART_FROM_VOLUME && rec.foffset != 0.0 {
            loc -= nor * rec.foffset;
        }
        let vw = match vg_vel {
            Some(vg) => {
                let mut s = 0.0f32;
                for k in 0..f.n {
                    s += vg[f.v[k]] * rec.fuv[k];
                }
                s.clamp(0.0, 1.0)
            }
            None => 1.0,
        };
        (loc, nor, utan, vtan, f.poly, vw)
    };

    let obmat = motion.at(eval_frame);
    let loc = obmat.transform_point3(local_loc);
    let nor = obmat
        .transform_vector3(local_nor)
        .try_normalize()
        .unwrap_or(Vec3::Z);
    let vtan = if need_tan {
        let ang = std::f32::consts::PI * params.tanphase;
        let vt_local = local_vtan * (-ang.cos()) + local_utan * (-ang.sin());
        let vt_world = obmat.transform_vector3(vt_local);
        (vt_world - nor * vt_world.dot(nor))
            .try_normalize()
            .unwrap_or(Vec3::Y)
    } else {
        Vec3::Y
    };

    let p = rec.index as u32;
    let mut vel = Vec3::ZERO;
    let timestep = 0.04 * params.timetweak;
    let dtime = step_dfra * timestep;
    if params.obfac != 0.0 && dtime > 0.0 && motion.samples.is_some() {
        let prev_loc = motion.at(eval_frame - step_dfra).transform_point3(local_loc);
        vel += (loc - prev_loc) * (params.obfac / dtime);
    }
    if params.normfac != 0.0 {
        vel += nor * params.normfac;
    }
    if params.tanfac != 0.0 {
        vel += vtan * params.tanfac;
    }
    if params.ob_vel.x != 0.0 {
        vel += obmat.x_axis.truncate().normalize_or_zero() * params.ob_vel.x;
    }
    if params.ob_vel.y != 0.0 {
        vel += obmat.y_axis.truncate().normalize_or_zero() * params.ob_vel.y;
    }
    if params.ob_vel.z != 0.0 {
        vel += obmat.z_axis.truncate().normalize_or_zero() * params.ob_vel.z;
    }
    if params.randfac != 0.0 {
        let rv = Vec3::new(
            2.0 * (psys_frand(params.seed, p + 10) - 0.5),
            2.0 * (psys_frand(params.seed, p + 11) - 0.5),
            2.0 * (psys_frand(params.seed, p + 12) - 0.5),
        );
        let rv = obmat.transform_vector3(rv).normalize_or_zero();
        vel += rv * params.randfac;
    }
    vel *= vel_w;

    let mut rot = Quat::IDENTITY;
    if params.rotmode != 0 && (params.flag & PART_ROTATIONS != 0) {
        let (_, q_obmat, _) = obmat.to_scale_rotation_translation();
        let q_obmat = if q_obmat.is_finite() {
            q_obmat.normalize()
        } else {
            Quat::IDENTITY
        };
        let r_rot = if params.randrotfac != 0.0 {
            let rw = 2.0 * (psys_frand(params.seed, p + 16) - 0.5);
            let rx = 2.0 * (psys_frand(params.seed, p + 17) - 0.5);
            let ry = 2.0 * (psys_frand(params.seed, p + 18) - 0.5);
            let rz = 2.0 * (psys_frand(params.seed, p + 19) - 0.5);
            let q = Quat::from_xyzw(rx, ry, rz, rw);
            let q = if q.length_squared() > 1e-12 {
                q.normalize()
            } else {
                Quat::IDENTITY
            };
            Some(q * q_obmat)
        } else {
            None
        };
        let (rot_vec, use_global) = match params.rotmode {
            PART_ROT_NOR | PART_ROT_NOR_TAN => (nor, false),
            PART_ROT_VEL => (vel, true),
            PART_ROT_GLOB_X => (Vec3::X, true),
            PART_ROT_GLOB_Y => (Vec3::Y, true),
            PART_ROT_GLOB_Z => (Vec3::Z, true),
            PART_ROT_OB_X => (obmat.x_axis.truncate(), false),
            PART_ROT_OB_Y => (obmat.y_axis.truncate(), false),
            PART_ROT_OB_Z => (obmat.z_axis.truncate(), false),
            _ => (Vec3::X, true),
        };
        let base_rot = if use_global {
            let q2 = vec_to_quat(-rot_vec, 0, 2);
            match r_rot {
                Some(rr) => interp_quat(q2, rr, params.randrotfac).normalize(),
                None => q2,
            }
        } else {
            let q_imat = q_obmat.inverse();
            let q2 = if params.rotmode == PART_ROT_NOR_TAN {
                let rv_l = (q_imat * rot_vec).normalize_or_zero();
                let vt_l = q_imat * vtan;
                let ut_l = vt_l.cross(rv_l).normalize_or_zero();
                let vt_l = ut_l.cross(rv_l).normalize_or_zero();
                Quat::from_mat3(&Mat3::from_cols(rv_l, vt_l, ut_l)).normalize()
            } else {
                let rv_l = (q_imat * (-rot_vec)).normalize_or_zero();
                vec_to_quat(rv_l, 0, 2)
            };
            let local_r = match r_rot {
                Some(rr) => interp_quat(q2, rr * q_imat, params.randrotfac).normalize(),
                None => q2,
            };
            q_obmat * local_r
        };
        let mut phasefac = params.phasefac;
        if params.randphasefac != 0.0 {
            phasefac += params.randphasefac * psys_frand(params.seed, p + 20);
        }
        let q_phase = Quat::from_axis_angle(Vec3::X, phasefac * std::f32::consts::PI);
        rot = (base_rot * q_phase).normalize();
    }

    let mut ave = Vec3::ZERO;
    if params.avemode != 0 && params.avefac != 0.0 {
        let dir = if params.avemode == PART_AVE_RAND {
            let ra = Vec3::new(
                2.0 * (psys_frand(params.seed, p + 13) - 0.5),
                2.0 * (psys_frand(params.seed, p + 14) - 0.5),
                2.0 * (psys_frand(params.seed, p + 15) - 0.5),
            );
            obmat.transform_vector3(ra)
        } else {
            angular_velocity_vec(params.avemode, vel)
        };
        ave = dir.normalize_or_zero() * params.avefac;
    }

    (loc, vel, rot, ave, poly)
}

#[inline]
fn effector_falloff(eff: &Effector, dist: f32) -> f32 {
    if eff.flag & PFIELD_USEMAX != 0 && eff.maxdist > 0.0 && dist > eff.maxdist {
        return 0.0;
    }
    if eff.flag & PFIELD_USEMIN != 0 && dist < eff.mindist {
        return 1.0;
    }
    let d = if eff.flag & PFIELD_USEMIN != 0 {
        (dist - eff.mindist).max(0.0)
    } else {
        dist
    };
    if eff.power == 0.0 {
        1.0
    } else if eff.flag & PFIELD_USEMAX != 0 && eff.maxdist > eff.mindist {
        let span = eff.maxdist - if eff.flag & PFIELD_USEMIN != 0 { eff.mindist } else { 0.0 };
        (1.0 - (d / span).clamp(0.0, 1.0)).powf(eff.power)
    } else {
        1.0 / (1.0 + d).powf(eff.power)
    }
}

#[inline]
fn eval_force(
    params: &SimParams,
    co: Vec3,
    vel: Vec3,
    size: f32,
    p_idx: u32,
    step_id: u32,
) -> Vec3 {
    let mut force = Vec3::ZERO;
    for eff in &params.effectors {
        let to_pt = co - eff.loc;
        let dist = to_pt.length();
        let falloff = effector_falloff(eff, dist);
        if falloff <= 0.0 {
            continue;
        }
        let mut f = match eff.kind {
            PFIELD_FORCE => to_pt.normalize_or_zero() * (eff.strength * falloff),
            PFIELD_WIND => eff.nor * (eff.strength * falloff),
            PFIELD_VORTEX => eff.nor.cross(to_pt).normalize_or_zero() * (eff.strength * falloff),
            PFIELD_MAGNET => eff.nor.cross(vel) * (eff.strength * falloff),
            PFIELD_HARMONIC => (-to_pt * eff.strength - vel * eff.damp) * falloff,
            PFIELD_TURBULENCE => {
                let tc = if eff.flag & PFIELD_GLOBAL_CO != 0 {
                    co
                } else {
                    to_pt + eff.nor
                };
                let tc = if eff.size == 0.0 { tc } else { tc / eff.size };
                let turbulence = |p| {
                    ba_blend::noise::turbulence(p, 2, false, ba_blend::noise::Basis::Improved)
                };
                let tx = -1.0 + 2.0 * turbulence([tc.x, tc.y, tc.z]);
                let ty = -1.0 + 2.0 * turbulence([tc.y, tc.z, tc.x]);
                let tz = -1.0 + 2.0 * turbulence([tc.z, tc.x, tc.y]);
                Vec3::new(tx, ty, tz) * (eff.strength * falloff)
            }
            PFIELD_DRAG => {
                let speed = vel.length();
                if speed > 0.0 {
                    let s = eff.strength.min(2.0);
                    let d = eff.damp.min(2.0);
                    -(vel / speed) * (falloff * speed * (s * speed + d))
                } else {
                    Vec3::ZERO
                }
            }
            _ => Vec3::ZERO,
        };
        if eff.flow != 0.0 && eff.kind != PFIELD_DRAG {
            f -= vel * (eff.flow * falloff);
        }
        force += f;
    }
    if params.dragfac != 0.0 {
        force += vel * (-params.dragfac * size * size * vel.length());
    }
    if params.brownfac != 0.0 {
        let mut rng = Rng::new_srandom(
            31415926u32
                .wrapping_add(params.seed as u32)
                .wrapping_add(step_id.wrapping_mul(7919))
                .wrapping_add(p_idx.wrapping_mul(104729)),
        );
        force.x += (rng.float() - 0.5) * params.brownfac;
        force.y += (rng.float() - 0.5) * params.brownfac;
        force.z += (rng.float() - 0.5) * params.brownfac;
    }
    force
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn step_particle(
    params: &SimParams,
    co: &mut Vec3,
    vel: &mut Vec3,
    rot: &mut Quat,
    ave: &mut Vec3,
    prev_co: &mut Option<Vec3>,
    size: f32,
    inv_mass: f32,
    dfra: f32,
    p_idx: u32,
    step_id: u32,
) {
    if dfra <= 0.0 {
        return;
    }
    let timestep = 0.04 * params.timetweak;
    let dtime = dfra * timestep;
    let old_co = *co;
    let old_vel = *vel;
    let old_rot = *rot;
    let acc_at = |c: Vec3, v: Vec3| -> Vec3 {
        eval_force(params, c, v, size, p_idx, step_id) * inv_mass + params.gravity
    };
    let integrator = if params.integrator == PART_INT_VERLET && prev_co.is_none() {
        PART_INT_EULER
    } else {
        params.integrator
    };
    match integrator {
        PART_INT_EULER => {
            let a0 = acc_at(old_co, old_vel);
            *co = old_co + old_vel * dtime;
            *vel = old_vel + a0 * dtime;
        }
        PART_INT_RK4 => {
            let a0 = acc_at(old_co, old_vel);
            let dx0 = old_vel * dtime;
            let dv0 = a0 * dtime;
            let a1 = acc_at(old_co + dx0 * 0.5, old_vel + dv0 * 0.5);
            let dx1 = (old_vel + dv0 * 0.5) * dtime;
            let dv1 = a1 * dtime;
            let a2 = acc_at(old_co + dx1 * 0.5, old_vel + dv1 * 0.5);
            let dx2 = (old_vel + dv1 * 0.5) * dtime;
            let dv2 = a2 * dtime;
            let a3 = acc_at(old_co + dx2, old_vel + dv2);
            let dx3 = (old_vel + dv2) * dtime;
            let dv3 = a3 * dtime;
            *co = old_co + (dx0 + 2.0 * dx1 + 2.0 * dx2 + dx3) * (1.0 / 6.0);
            *vel = old_vel + (dv0 + 2.0 * dv1 + 2.0 * dv2 + dv3) * (1.0 / 6.0);
        }
        PART_INT_VERLET => {
            let a0 = acc_at(old_co, old_vel);
            let pc = prev_co.unwrap_or(old_co);
            let next_co = old_co + (old_co - pc) + a0 * (dtime * dtime);
            *vel = (next_co - old_co) / dtime;
            *co = next_co;
        }
        _ => {
            // PART_INT_MIDPOINT (Blender default)
            let a0 = acc_at(old_co, old_vel);
            let mid_co = old_co + old_vel * (dtime * 0.5);
            let mid_vel = old_vel + a0 * (dtime * 0.5);
            let a1 = acc_at(mid_co, mid_vel);
            *co = old_co + mid_vel * dtime;
            *vel = old_vel + a1 * dtime;
        }
    }
    *prev_co = Some(old_co);
    if params.dampfac != 0.0 {
        *vel *= 1.0 - params.dampfac * 25.0 * dtime;
    }

    // basic_rotate
    if params.flag & PART_ROTATIONS == 0 {
        *rot = Quat::IDENTITY;
        return;
    }
    let dyn_rot = params.flag & PART_ROT_DYN != 0;
    let extrotfac = if dyn_rot { ave.length() } else { 0.0 };
    let mut rot2 = Quat::IDENTITY;
    if dyn_rot
        && matches!(
            params.avemode,
            PART_AVE_VELOCITY | PART_AVE_HORIZONTAL | PART_AVE_VERTICAL
        )
    {
        let l1 = old_vel.length();
        let l2 = vel.length();
        if l1 == 0.0 || l2 == 0.0 {
            *ave = Vec3::ZERO;
        } else {
            let axis = old_vel.cross(*vel).normalize_or_zero();
            let cos_a = (old_vel.dot(*vel) / (l1 * l2)).clamp(-1.0, 1.0);
            *ave = axis * (cos_a.acos() / dtime);
        }
        let vec = angular_velocity_vec(params.avemode, *vel);
        if let Some(axis) = vec.try_normalize() {
            rot2 = Quat::from_axis_angle(axis, dtime * params.avefac);
        }
    }
    let rotfac = ave.length();
    let rot1 = if rotfac == 0.0 || !dyn_rot || extrotfac == 0.0 {
        Quat::IDENTITY
    } else if let Some(axis) = ave.try_normalize() {
        Quat::from_axis_angle(axis, rotfac * dtime)
    } else {
        Quat::IDENTITY
    };
    *rot = (rot2 * (rot1 * old_rot)).normalize();
}

fn parse_embedded_particle_frame(entry: Value<'_>) -> Option<BphysParticleFrame> {
    let totpoint = usize::try_from(entry.int("totpoint")).ok()?;
    if totpoint == 0 {
        return Some(BphysParticleFrame::default());
    }
    let data_types = entry.int("data_types");
    let data_field = entry.field("data")?;
    let endian = entry.header().endian;
    let chan = |idx: usize, elem_size: usize| -> Option<Option<&[u8]>> {
        if data_types & (1 << idx) == 0 {
            return Some(None);
        }
        let bytes = data_field.at(idx)?.data("")?;
        if bytes.len() != totpoint.checked_mul(elem_size)? {
            return None;
        }
        Some(Some(bytes))
    };
    let read_v3 = |bytes: &[u8]| -> Vec<[f32; 3]> {
        let mut out = Vec::with_capacity(totpoint);
        for chunk in bytes.as_chunks::<12>().0 {
            let cs = chunk.as_chunks::<4>().0;
            out.push([endian.f32(cs[0]), endian.f32(cs[1]), endian.f32(cs[2])]);
        }
        out
    };
    let read_v4 = |bytes: &[u8]| -> Vec<[f32; 4]> {
        let mut out = Vec::with_capacity(totpoint);
        for chunk in bytes.as_chunks::<16>().0 {
            let cs = chunk.as_chunks::<4>().0;
            out.push([
                endian.f32(cs[0]),
                endian.f32(cs[1]),
                endian.f32(cs[2]),
                endian.f32(cs[3]),
            ]);
        }
        out
    };
    let indices = chan(0, 4)?.map(|bytes| {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| endian.u32(b))
            .collect()
    });
    let locations = chan(1, 12)?.map(read_v3);
    let velocities = chan(2, 12)?.map(read_v3);
    let rotations = chan(3, 16)?.map(read_v4);
    let avelocities = chan(4, 12)?.map(read_v3);
    let sizes = chan(5, 4)?.map(|bytes| {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| endian.f32(b))
            .collect()
    });
    let times = chan(6, 12)?.map(read_v3);
    Some(BphysParticleFrame {
        totpoint,
        indices,
        locations,
        velocities,
        rotations,
        avelocities,
        sizes,
        times,
    })
}

fn read_cache_frame(
    ptcache: Value<'_>,
    owner: &Object,
    dir: Option<&Path>,
    frame: i32,
) -> Option<BphysParticleFrame> {
    let flag = ptcache.int("flag");
    if flag & (PTCACHE_DISK_CACHE | PTCACHE_EXTERNAL) == 0 {
        let entry = ptcache
            .list("mem_cache")
            .find(|e| e.ty() == "PTCacheMem" && e.int("frame") == i64::from(frame))?;
        return parse_embedded_particle_frame(entry);
    }
    let dir = dir?;
    let mut candidates = cache_geometry::candidate_point_cache_paths(ptcache, owner, dir, frame);
    // Blender 5.3 leaves FileGlobal.filepath empty in saved .blend files; when
    // using a local (non-external) disk cache, match blendcache_* folders in dir
    // containing this exact object's hex-encoded cache filename.
    if candidates.is_empty() && (flag & PTCACHE_EXTERNAL == 0) {
        let raw_name = ptcache.string("name");
        let base = if raw_name.is_empty() {
            let mut hex = String::with_capacity(owner.name.len() * 2);
            for b in owner.name.bytes() {
                use std::fmt::Write;
                let _ = write!(&mut hex, "{b:02X}");
            }
            hex
        } else {
            raw_name.to_owned()
        };
        if !base.contains(['/', '\\'])
            && let Ok(root) = dir.canonicalize()
            && let Ok(entries) = std::fs::read_dir(&root)
        {
            let index = ptcache.int("index");
            let file_name = if index >= 0 {
                format!("{base}_{frame:06}_{index:02}.bphys")
            } else {
                format!("{base}_{frame:06}_00.bphys")
            };
            let mut dirs: Vec<_> = entries
                .filter_map(Result::ok)
                .filter(|e| e.file_name().to_string_lossy().starts_with("blendcache_"))
                .map(|e| e.path())
                .collect();
            dirs.sort();
            for sub in dirs {
                if let Ok(resolved) = sub.join(&file_name).canonicalize()
                    && resolved.starts_with(&root)
                {
                    candidates.push(resolved);
                }
            }
        }
    }
    for path in candidates {
        let Some(bytes) = cache::read_file_bounded(&path) else {
            continue;
        };
        if let Some(parsed) = cache::parse_bphys_particles(&bytes) {
            return Some(parsed);
        }
    }
    None
}

type CacheBracket = (i32, BphysParticleFrame, Option<(i32, BphysParticleFrame)>);
pub(super) type Trajectory = (Vec<Vec3>, Vec<f32>, usize, [f32; 4]);

fn find_cache_bracket(
    ptcache: Value<'_>,
    owner: &Object,
    dir: Option<&Path>,
    frame: f32,
) -> Option<CacheBracket> {
    let flag = ptcache.int("flag");
    let is_disk = flag & (PTCACHE_DISK_CACHE | PTCACHE_EXTERNAL) != 0;
    let is_baked = flag & PTCACHE_BAKED != 0;
    if !is_baked && !is_disk && (flag & PTCACHE_OUTDATED != 0) {
        return None;
    }
    if !is_disk {
        let mut frames: Vec<i32> = ptcache
            .list("mem_cache")
            .filter(|e| e.ty() == "PTCacheMem")
            .filter_map(|e| i32::try_from(e.int("frame")).ok())
            .collect();
        if frames.is_empty() {
            return None;
        }
        frames.sort_unstable();
        frames.dedup();
        let rounded = frame.round() as i32;
        if (frame - rounded as f32).abs() < 1e-4 && frames.binary_search(&rounded).is_ok() {
            let f = read_cache_frame(ptcache, owner, dir, rounded)?;
            return Some((rounded, f, None));
        }
        let mut lo = None;
        let mut hi = None;
        for &f in &frames {
            if (f as f32) <= frame {
                lo = Some(f);
            } else if hi.is_none() {
                hi = Some(f);
                break;
            }
        }
        match (lo, hi) {
            (Some(f1), Some(f2)) => {
                let d1 = read_cache_frame(ptcache, owner, dir, f1)?;
                let d2 = read_cache_frame(ptcache, owner, dir, f2);
                Some((f1, d1, d2.map(|d| (f2, d))))
            }
            (Some(f1), None) if is_baked || (frame - f1 as f32) <= 1.0 => {
                Some((f1, read_cache_frame(ptcache, owner, dir, f1)?, None))
            }
            (None, Some(f2)) if is_baked => {
                Some((f2, read_cache_frame(ptcache, owner, dir, f2)?, None))
            }
            _ => None,
        }
    } else {
        let start = i32::try_from(int_or(ptcache, "startframe", 1)).unwrap_or(1);
        let end = i32::try_from(int_or(ptcache, "endframe", 250))
            .unwrap_or(250)
            .max(start);
        let step = i32::try_from(int_or(ptcache, "step", 1).max(1)).unwrap_or(1);
        let rounded = frame.round() as i32;
        if (frame - rounded as f32).abs() < 1e-4
            && let Some(d) = read_cache_frame(ptcache, owner, dir, rounded)
        {
            return Some((rounded, d, None));
        }
        let clamped = frame.clamp(start as f32, end as f32);
        let fl = clamped.floor() as i32;
        let aligned_lo = start + ((fl - start).max(0) / step) * step;
        let mut lo_res = None;
        for cand in [fl, aligned_lo, start] {
            if cand >= start
                && cand <= end
                && (cand as f32) <= clamped
                && let Some(d) = read_cache_frame(ptcache, owner, dir, cand)
            {
                lo_res = Some((cand, d));
                break;
            }
        }
        if lo_res.is_none() {
            let mut f = aligned_lo - step;
            while f >= start {
                if let Some(d) = read_cache_frame(ptcache, owner, dir, f) {
                    lo_res = Some((f, d));
                    break;
                }
                f -= step;
            }
        }
        let ce = clamped.ceil() as i32;
        let aligned_hi = (aligned_lo + step).min(end);
        let mut hi_res = None;
        for cand in [ce, aligned_hi, end] {
            if cand >= start
                && cand <= end
                && (cand as f32) > clamped
                && let Some(d) = read_cache_frame(ptcache, owner, dir, cand)
            {
                hi_res = Some((cand, d));
                break;
            }
        }
        match (lo_res, hi_res) {
            (Some((f1, d1)), Some((f2, d2))) if f1 != f2 => Some((f1, d1, Some((f2, d2)))),
            (Some((f1, d1)), _) => Some((f1, d1, None)),
            (None, Some((f2, d2))) => Some((f2, d2, None)),
            (None, None) => None,
        }
    }
}

#[derive(Clone, Copy)]
struct CachedSample {
    co: Vec3,
    vel: Option<Vec3>,
    rot: Option<Quat>,
    ave: Vec3,
    size: Option<f32>,
    times: Option<[f32; 3]>,
}

fn index_cache_frame(cf: &BphysParticleFrame) -> HashMap<usize, CachedSample> {
    let mut map = HashMap::with_capacity(cf.totpoint);
    let Some(locs) = &cf.locations else {
        return map;
    };
    for i in 0..cf.totpoint {
        let idx = cf
            .indices
            .as_ref()
            .map_or(i, |ids| ids[i] as usize);
        let co = Vec3::from(locs[i]);
        if !co.is_finite() {
            continue;
        }
        let vel = cf
            .velocities
            .as_ref()
            .map(|v| Vec3::from(v[i]))
            .filter(|v| v.is_finite());
        let rot = cf.rotations.as_ref().and_then(|r| quat_from_wxyz(r[i]));
        let ave = cf
            .avelocities
            .as_ref()
            .map(|a| Vec3::from(a[i]))
            .filter(|a| a.is_finite())
            .unwrap_or(Vec3::ZERO);
        let size = cf
            .sizes
            .as_ref()
            .map(|s| s[i])
            .filter(|s| s.is_finite());
        let times = cf
            .times
            .as_ref()
            .map(|t| t[i])
            .filter(|t| t.iter().all(|v| v.is_finite()));
        map.insert(
            idx,
            CachedSample {
                co,
                vel,
                rot,
                ave,
                size,
                times,
            },
        );
    }
    map
}

fn read_from_ptcache(
    system: Value<'_>,
    owner: &Object,
    dir: Option<&Path>,
    params: &SimParams,
    births: &[BirthRecord],
    faces: &[TessFace],
    frame: f32,
) -> Option<Vec<ParticleState>> {
    let ptcache = system
        .follow("pointcache")
        .or_else(|| system.list("ptcaches").next())?;
    let (f1, d1, second) = find_cache_bracket(ptcache, owner, dir, frame)?;
    let m1 = index_cache_frame(&d1);
    let m2 = second.as_ref().map(|(f2, d2)| (*f2, index_cache_frame(d2)));
    let timestep = 0.04 * params.timetweak;
    let from_vert = params.from == PART_FROM_VERT || faces.is_empty();
    let mut out = Vec::with_capacity(births.len());
    for rec in births {
        let s1 = m1.get(&rec.index).copied();
        let s2 = m2.as_ref().and_then(|(_, m)| m.get(&rec.index).copied());
        let (mut time, mut dietime, mut lifetime) = (rec.time, rec.dietime, rec.lifetime);
        if let Some(ts) = s1.and_then(|s| s.times).or_else(|| s2.and_then(|s| s.times)) {
            time = ts[0];
            dietime = ts[1];
            lifetime = ts[2];
        }
        let alive = if frame < time {
            PARS_UNBORN
        } else if frame >= dietime {
            PARS_DEAD
        } else {
            PARS_ALIVE
        };
        let poly = if from_vert {
            0
        } else {
            faces.get(rec.num).map_or(0, |f| f.poly)
        };
        let (co, vel, rot, ave, size, present) = match (s1, s2, &m2) {
            (Some(a), Some(b), Some((f2, _))) if *f2 != f1 => {
                let cf1 = (f1 as f32).clamp(time, dietime);
                let cf2 = (*f2 as f32).clamp(time, dietime);
                let cf = frame.clamp(time, dietime);
                let dfra = cf2 - cf1;
                if dfra.abs() > 1e-5 {
                    let t = ((cf - cf1) / dfra).clamp(0.0, 1.0);
                    let (co, vel) = if let (Some(v1), Some(v2)) = (a.vel, b.vel) {
                        // Cubic Hermite interpolation matching Blender's particle key interpolation.
                        let dt = dfra * timestep;
                        let t2 = t * t;
                        let t3 = t2 * t;
                        let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
                        let h10 = t3 - 2.0 * t2 + t;
                        let h01 = -2.0 * t3 + 3.0 * t2;
                        let h11 = t3 - t2;
                        (
                            a.co * h00 + v1 * (h10 * dt) + b.co * h01 + v2 * (h11 * dt),
                            v1.lerp(v2, t),
                        )
                    } else {
                        (a.co.lerp(b.co, t), (b.co - a.co) / (dfra * timestep))
                    };
                    let r1 = a.rot.unwrap_or(Quat::IDENTITY);
                    let r2 = b.rot.unwrap_or(Quat::IDENTITY);
                    let rot = r1.slerp(r2, t).normalize();
                    let sz = match (a.size, b.size) {
                        (Some(x), Some(y)) => x + (y - x) * t,
                        (Some(x), None) => x,
                        (None, Some(y)) => y,
                        (None, None) => rec.size,
                    };
                    (co, vel, rot, a.ave.lerp(b.ave, t), sz, true)
                } else {
                    (
                        a.co,
                        a.vel.unwrap_or(Vec3::ZERO),
                        a.rot.unwrap_or(Quat::IDENTITY),
                        a.ave,
                        a.size.unwrap_or(rec.size),
                        true,
                    )
                }
            }
            (Some(a), _, _) => (
                a.co,
                a.vel.unwrap_or(Vec3::ZERO),
                a.rot.unwrap_or(Quat::IDENTITY),
                a.ave,
                a.size.unwrap_or(rec.size),
                true,
            ),
            (None, Some(b), _) => (
                b.co,
                b.vel.unwrap_or(Vec3::ZERO),
                b.rot.unwrap_or(Quat::IDENTITY),
                b.ave,
                b.size.unwrap_or(rec.size),
                true,
            ),
            (None, None, _) => (Vec3::ZERO, Vec3::ZERO, Quat::IDENTITY, Vec3::ZERO, rec.size, false),
        };
        out.push(ParticleState {
            index: rec.index,
            co,
            vel,
            rot,
            ave,
            size,
            time,
            dietime,
            lifetime,
            alive,
            unexist: rec.unexist || !present,
            face: poly,
            fuv: rec.fuv,
        });
    }
    Some(out)
}

fn try_saved_particle_states(
    system: Value<'_>,
    params: &SimParams,
    faces: &[TessFace],
    frame: f32,
) -> Option<Vec<ParticleState>> {
    let saved_cfra = system.float("cfra");
    if !saved_cfra.is_finite() || (saved_cfra - frame).abs() > 1e-4 {
        return None;
    }
    let count = usize::try_from(system.int("totpart")).ok()?;
    if count == 0 {
        return None;
    }
    let from_vert = params.from == PART_FROM_VERT || faces.is_empty();
    let mut out = Vec::with_capacity(count);
    let mut expected_alive = 0usize;
    let mut actual_alive = 0usize;
    let mut records = system.array("particles");
    for index in 0..count {
        let pa = records.next().filter(|v| v.ty() == "ParticleData")?;
        let alive = pa.int("alive");
        if alive == 0 {
            return None;
        }
        let time = pa.float("time");
        let lifetime = pa.float("lifetime");
        let dietime = pa.float("dietime");
        let unexist = pa.int("flag") & PARS_UNEXIST != 0;
        if !unexist && time <= frame && frame < dietime {
            expected_alive += 1;
            if matches!(alive, PARS_ALIVE | PARS_DYING) {
                actual_alive += 1;
            }
        }
        let co = Vec3::from(pa.floats::<3>("state.co"));
        let vel = Vec3::from(pa.floats::<3>("state.vel"));
        let ave = Vec3::from(pa.floats::<3>("state.ave"));
        let rot = quat_from_wxyz(pa.floats::<4>("state.rot")).unwrap_or(Quat::IDENTITY);
        let size = pa.float("size");
        if matches!(alive, PARS_ALIVE | PARS_DYING) && !co.is_finite() {
            return None;
        }
        let poly = if from_vert {
            0
        } else {
            let n = usize::try_from(pa.int("num")).unwrap_or(0);
            faces.get(n).map_or(0, |f| f.poly)
        };
        out.push(ParticleState {
            index,
            co,
            vel: if vel.is_finite() { vel } else { Vec3::ZERO },
            rot,
            ave: if ave.is_finite() { ave } else { Vec3::ZERO },
            size: if size.is_finite() { size } else { params.size },
            time,
            dietime,
            lifetime,
            alive,
            unexist,
            face: poly,
            fuv: pa.floats::<4>("fuv"),
        });
    }
    if expected_alive > 0 && actual_alive == 0 {
        return None;
    }
    Some(out)
}

#[allow(clippy::too_many_arguments)]
fn simulate_one(
    rec: &BirthRecord,
    params: &SimParams,
    mesh: &Mesh,
    faces: &[TessFace],
    vnormals: &[Vec3],
    vg_vel: Option<&[f32]>,
    motion: &EmitterMotion,
    frame: f32,
) -> ParticleState {
    let step_dfra = 1.0 / params.subframes as f32;
    let from_vert = params.from == PART_FROM_VERT || faces.is_empty();
    let poly_default = if from_vert {
        0
    } else {
        faces.get(rec.num).map_or(0, |f| f.poly)
    };
    if rec.unexist {
        return ParticleState {
            index: rec.index,
            co: Vec3::ZERO,
            vel: Vec3::ZERO,
            rot: Quat::IDENTITY,
            ave: Vec3::ZERO,
            size: rec.size,
            time: rec.time,
            dietime: rec.dietime,
            lifetime: rec.lifetime,
            alive: PARS_UNBORN,
            unexist: true,
            face: poly_default,
            fuv: rec.fuv,
        };
    }
    if frame < rec.time {
        let (co, vel, rot, ave, poly) = if params.flag & PART_UNBORN != 0 {
            birth_state(rec, params, mesh, faces, vnormals, vg_vel, motion, frame, step_dfra)
        } else {
            (Vec3::ZERO, Vec3::ZERO, Quat::IDENTITY, Vec3::ZERO, poly_default)
        };
        return ParticleState {
            index: rec.index,
            co,
            vel,
            rot,
            ave,
            size: rec.size,
            time: rec.time,
            dietime: rec.dietime,
            lifetime: rec.lifetime,
            alive: PARS_UNBORN,
            unexist: false,
            face: poly,
            fuv: rec.fuv,
        };
    }
    let is_dead = frame >= rec.dietime;
    if is_dead && (params.flag & PART_DIED == 0) {
        return ParticleState {
            index: rec.index,
            co: Vec3::ZERO,
            vel: Vec3::ZERO,
            rot: Quat::IDENTITY,
            ave: Vec3::ZERO,
            size: rec.size,
            time: rec.time,
            dietime: rec.dietime,
            lifetime: rec.lifetime,
            alive: PARS_DEAD,
            unexist: false,
            face: poly_default,
            fuv: rec.fuv,
        };
    }
    if params.phystype == PART_PHYS_NO {
        let eval_f = if is_dead { rec.dietime } else { frame };
        let (co, vel, rot, ave, poly) =
            birth_state(rec, params, mesh, faces, vnormals, vg_vel, motion, eval_f, step_dfra);
        return ParticleState {
            index: rec.index,
            co,
            vel,
            rot,
            ave,
            size: rec.size,
            time: rec.time,
            dietime: rec.dietime,
            lifetime: rec.lifetime,
            alive: if is_dead { PARS_DEAD } else { PARS_ALIVE },
            unexist: false,
            face: poly,
            fuv: rec.fuv,
        };
    }

    let (mut co, mut vel, mut rot, mut ave, poly) =
        birth_state(rec, params, mesh, faces, vnormals, vg_vel, motion, rec.time, step_dfra);
    let target = if is_dead { rec.dietime } else { frame };
    let pa_mass = if params.flag & PART_SIZEMASS != 0 {
        (params.mass * rec.size).max(1e-6)
    } else {
        params.mass
    };
    let inv_mass = 1.0 / pa_mass;
    let mut cur = rec.time;
    let mut prev_co = None;
    let mut step_id = (cur * params.subframes as f32).floor() as u32;
    let p_idx = rec.index as u32;
    // Align first step to the next subframe boundary, matching Blender's dynamics_step.
    if cur < target {
        let next_boundary = ((cur / step_dfra).floor() + 1.0) * step_dfra;
        let first_end = next_boundary.min(target);
        let dfra = first_end - cur;
        if dfra > 1e-6 {
            step_particle(
                params, &mut co, &mut vel, &mut rot, &mut ave, &mut prev_co, rec.size, inv_mass,
                dfra, p_idx, step_id,
            );
            cur = first_end;
            step_id = step_id.wrapping_add(1);
        }
        while cur + step_dfra <= target + 1e-6 {
            let dfra = (target - cur).min(step_dfra);
            step_particle(
                params, &mut co, &mut vel, &mut rot, &mut ave, &mut prev_co, rec.size, inv_mass,
                dfra, p_idx, step_id,
            );
            cur += dfra;
            step_id = step_id.wrapping_add(1);
            if target - cur <= 1e-6 {
                break;
            }
        }
        if target - cur > 1e-6 {
            step_particle(
                params,
                &mut co,
                &mut vel,
                &mut rot,
                &mut ave,
                &mut prev_co,
                rec.size,
                inv_mass,
                target - cur,
                p_idx,
                step_id,
            );
        }
    }
    ParticleState {
        index: rec.index,
        co,
        vel,
        rot,
        ave,
        size: rec.size,
        time: rec.time,
        dietime: rec.dietime,
        lifetime: rec.lifetime,
        alive: if is_dead { PARS_DEAD } else { PARS_ALIVE },
        unexist: false,
        face: poly,
        fuv: rec.fuv,
    }
}

/// Evaluate all emitter particles at `frame` in world space.
/// Priority: valid `PTCache` (embedded or disk `.bphys`) -> saved `ParticleData`
/// at matching `psys.cfra` -> deterministic parallel Blender 5.3 simulation.
#[allow(clippy::too_many_arguments)]
pub(super) fn evaluate_emitter(
    file: &Blend<'_>,
    dir: Option<&Path>,
    owner: &Object,
    system: Value<'_>,
    part: Value<'_>,
    mesh: &Mesh,
    emitter_world: Mat4,
    worlds: &HashMap<u64, Mat4>,
    frame: f32,
) -> Vec<ParticleState> {
    let params = parse_sim_params(file, system, part, worlds);
    let faces = build_tess_faces(mesh);
    let vnormals = build_vertex_normals(mesh, &faces);
    let vg_density = vgroup_weights(mesh, system, PSYS_VG_DENSITY);
    let vg_vel = vgroup_weights(mesh, system, PSYS_VG_VEL);
    let vg_size = vgroup_weights(mesh, system, PSYS_VG_SIZE);
    let births = load_or_distribute_births(
        system,
        part,
        &params,
        mesh,
        &faces,
        &vnormals,
        vg_density.as_deref(),
        vg_size.as_deref(),
    );
    if births.is_empty() {
        return Vec::new();
    }
    if let Some(cached) = read_from_ptcache(system, owner, dir, &params, &births, &faces, frame) {
        return cached;
    }
    if let Some(saved) = try_saved_particle_states(system, &params, &faces, frame) {
        return saved;
    }
    let f_min = (params.sta.min(frame).floor() as i32).saturating_sub(1);
    let f_max = params.end.max(frame).ceil() as i32;
    let motion = EmitterMotion::new(file, owner.old, f_min, f_max, emitter_world);
    if births.len() >= 256 {
        births
            .par_iter()
            .map(|rec| {
                simulate_one(
                    rec,
                    &params,
                    mesh,
                    &faces,
                    &vnormals,
                    vg_vel.as_deref(),
                    &motion,
                    frame,
                )
            })
            .collect()
    } else {
        births
            .iter()
            .map(|rec| {
                simulate_one(
                    rec,
                    &params,
                    mesh,
                    &faces,
                    &vnormals,
                    vg_vel.as_deref(),
                    &motion,
                    frame,
                )
            })
            .collect()
    }
}

/// Evaluate world-space trajectory curves for an emitter system with
/// `ren_as == PART_DRAW_PATH`. Each returned entry is `(points, radii, face, fuv)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn evaluate_emitter_trajectories(
    file: &Blend<'_>,
    owner: &Object,
    system: Value<'_>,
    part: Value<'_>,
    mesh: &Mesh,
    emitter_world: Mat4,
    worlds: &HashMap<u64, Mat4>,
    segments: usize,
) -> Vec<Trajectory> {
    let params = parse_sim_params(file, system, part, worlds);
    let faces = build_tess_faces(mesh);
    let vnormals = build_vertex_normals(mesh, &faces);
    let vg_density = vgroup_weights(mesh, system, PSYS_VG_DENSITY);
    let vg_vel = vgroup_weights(mesh, system, PSYS_VG_VEL);
    let vg_size = vgroup_weights(mesh, system, PSYS_VG_SIZE);
    let births = load_or_distribute_births(
        system,
        part,
        &params,
        mesh,
        &faces,
        &vnormals,
        vg_density.as_deref(),
        vg_size.as_deref(),
    );
    if births.is_empty() || segments == 0 {
        return Vec::new();
    }
    let path_start = float_or(part, "path_start", 0.0).clamp(0.0, 1.0);
    let path_end = float_or(part, "path_end", 1.0).clamp(path_start, 1.0);
    let rad_scale = float_or(part, "rad_scale", 0.01).max(0.0) * 0.5;
    let rad_root = (float_or(part, "rad_root", 1.0) * rad_scale).max(0.0);
    let rad_tip = (float_or(part, "rad_tip", 0.0) * rad_scale).max(0.0);
    let shape = float_or(part, "shape", 0.0);
    let close_tip = int_or(part, "shape_flag", 1) & 1 != 0;
    let f_min = (params.sta.floor() as i32).saturating_sub(1);
    let f_max = (params.end + params.lifetime).ceil() as i32;
    let motion = EmitterMotion::new(file, owner.old, f_min, f_max, emitter_world);
    let step_dfra = 1.0 / params.subframes as f32;
    let sample_one = |rec: &BirthRecord| -> Option<Trajectory> {
        if rec.unexist || rec.lifetime <= 0.0 || path_end <= path_start {
            return None;
        }
        let (mut co, mut vel, mut rot, mut ave, poly) = birth_state(
            rec,
            &params,
            mesh,
            &faces,
            &vnormals,
            vg_vel.as_deref(),
            &motion,
            rec.time,
            step_dfra,
        );
        let pa_mass = if params.flag & PART_SIZEMASS != 0 {
            (params.mass * rec.size).max(1e-6)
        } else {
            params.mass
        };
        let inv_mass = 1.0 / pa_mass;
        let mut cur = rec.time;
        let mut prev_co = None;
        let mut step_id = (cur * params.subframes as f32).floor() as u32;
        let p_idx = rec.index as u32;
        let mut pts = Vec::with_capacity(segments + 1);
        let mut rads = Vec::with_capacity(segments + 1);
        for k in 0..=segments {
            let u = k as f32 / segments as f32;
            let frac = path_start + (path_end - path_start) * u;
            let target = rec.time + rec.lifetime * frac;
            if params.phystype != PART_PHYS_NO {
                while cur + 1e-6 < target {
                    let dfra = (target - cur).min(step_dfra);
                    step_particle(
                        &params,
                        &mut co,
                        &mut vel,
                        &mut rot,
                        &mut ave,
                        &mut prev_co,
                        rec.size,
                        inv_mass,
                        dfra,
                        p_idx,
                        step_id,
                    );
                    cur += dfra;
                    step_id = step_id.wrapping_add(1);
                }
            }
            if !co.is_finite() {
                return None;
            }
            pts.push(co);
            let mut r = ba_blend::hair::shape_radius(shape, rad_root, rad_tip, u);
            if close_tip && k == segments {
                r = 0.0;
            }
            rads.push(r.max(0.0));
        }
        Some((pts, rads, poly, rec.fuv))
    };
    births.par_iter().filter_map(sample_one).collect()
}
