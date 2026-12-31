//! A particle system emits a second surface, not an edit to the emitter's
//! polygon cage. Merge only after both surfaces are in triangle space.
//!
//! Saved hair paths and saved object/collection particle instances are
//! evaluated from the ParticleSystem/ParticleSettings/ParticleData records
//! stored in the blend. Missing simulation caches are not regenerated and
//! child particles are not synthesized.
use super::{Mesh, RenderMesh, geometry};
use anyhow::{Context, Result, ensure};
use ba_data_abi::blend::{Blend, Value, scene::Object};
use ba_data_abi::scene_graph::{Entity, Id, MaterialGraph, Scene};
use glam::{Mat3, Mat4, Quat, Vec3, Vec4};
use std::collections::{HashMap, HashSet};

const PART_EMITTER: i64 = 0;
const PART_HAIR: i64 = 2;
const PART_DRAW_NOT: i64 = 0;
const PART_DRAW_HALO: i64 = 1;
const PART_DRAW_LINE: i64 = 5;
const PART_DRAW_PATH: i64 = 6;
const PART_DRAW_OB: i64 = 7;
const PART_DRAW_GR: i64 = 8;
const PART_DRAW_GLOBAL_OB: i64 = 1 << 1;
const PART_DRAW_COUNT_GR: i64 = 1 << 6;
const PART_DRAW_ROTATE_OB: i64 = 1 << 7;
const PART_DRAW_PARENT: i64 = 1 << 8;
const PART_DRAW_RAND_GR: i64 = 1 << 10;
const PART_DRAW_VEL_LENGTH: i64 = 1 << 12;
const PART_DRAW_WHOLE_GR: i64 = 1 << 14;
const PART_DRAW_NO_SCALE_OB: i64 = 1 << 16;
const PART_ROT_VEL: i64 = 2;
const PSYS_DISABLED: i64 = 1 << 13;
const COLLECTION_HIDE_RENDER: i64 = 1 << 3;
const OB_DUPLI_FLAG_RENDER: u8 = 1 << 1;

// Renamed from `dup_ob` and `dup_group` in 2.80.
fn instance_object(part: Value<'_>) -> u64 {
    match part.field("instance_object") {
        Some(_) => part.ptr("instance_object"),
        None => part.ptr("dup_ob"),
    }
}

fn instance_collection(part: Value<'_>) -> Option<Value<'_>> {
    match part.field("instance_collection") {
        Some(_) => part.follow("instance_collection"),
        None => part.follow("dup_group"),
    }
}

// Renamed from `dupliweights` to `instance_weights` in dna_rename_defs.h.
fn instance_weights_field(part: Value<'_>) -> &'static str {
    if part.field("instance_weights").is_some() {
        "instance_weights"
    } else {
        "dupliweights"
    }
}

fn prototype_ids(file: &Blend<'_>, part: Value<'_>) -> Result<Vec<u64>> {
    let mut ids = Vec::new();
    match part.int("ren_as") {
        PART_DRAW_OB => {
            let ob = instance_object(part);
            if ob != 0 {
                ids.push(ob);
            }
        }
        PART_DRAW_GR => {
            let coll_old = instance_collection(part).map_or(0, |v| v.old());
            let mut members = Vec::new();
            collection_members(file, coll_old, &mut members, &mut HashSet::new())?;
            let draw = part.int("draw");
            if draw & PART_DRAW_COUNT_GR != 0 && draw & PART_DRAW_WHOLE_GR == 0 {
                let order = collection_order(file, coll_old);
                let cache: Vec<u64> = order.iter().map(|&(old, _)| old).collect();
                let member_set: HashSet<u64> = members.iter().copied().collect();
                let mut weights = part.list(instance_weights_field(part)).peekable();
                if weights.peek().is_none() {
                    ids = members;
                } else {
                    for weight in weights {
                        let ptr = weight.ptr("ob");
                        let old = if ptr != 0 {
                            ptr
                        } else {
                            usize::try_from(weight.int("index"))
                                .ok()
                                .and_then(|i| cache.get(i).copied())
                                .unwrap_or(0)
                        };
                        let count = weight.int("count");
                        if old == 0 || count <= 0 || !member_set.contains(&old) {
                            continue;
                        }
                        for _ in 0..usize::try_from(count)? {
                            ids.push(old);
                        }
                    }
                }
            } else {
                ids = members;
            }
        }
        _ => {}
    }
    Ok(ids)
}

pub(in crate::blend_bridge) fn bind(file: &Blend<'_>, objects: &mut [Object]) {
    for object in objects {
        let mod_olds: Vec<u64> = object
            .modifiers
            .iter()
            .filter(|m| m.show_render && m.kind == "PARTICLE_SYSTEM")
            .map(|m| m.old)
            .collect();
        if mod_olds.is_empty() {
            continue;
        }
        let mut materials: HashSet<_> = object.material_slots.iter().map(|s| s.material).collect();
        for mod_old in mod_olds {
            let Some(part) = file
                .get(mod_old)
                .and_then(|m| m.follow("psys"))
                .and_then(|s| s.follow("part"))
            else {
                continue;
            };
            let Ok(ids) = prototype_ids(file, part) else {
                continue;
            };
            if ids.is_empty() {
                continue;
            }
            if materials.is_empty() {
                materials.insert(0);
                object.material_slots.push(ba_data_abi::blend::scene::MaterialSlot {
                    index: 0,
                    material: 0,
                    name: String::new(),
                    linked_to_object: true,
                });
            }
            for id in ids {
                let Some(source) = render_visible_object(file, id) else {
                    continue;
                };
                for material in source
                    .material_slots
                    .iter()
                    .map(|s| s.material)
                    .chain(source.material_slots.is_empty().then_some(0))
                {
                    if materials.insert(material) {
                        object.material_slots.push(ba_data_abi::blend::scene::MaterialSlot {
                            index: object.material_slots.len(),
                            material,
                            name: String::new(),
                            linked_to_object: true,
                        });
                    }
                }
            }
        }
    }
}

pub(super) fn is_path_hair(file: &Blend<'_>, modifier_old: u64) -> bool {
    file.get(modifier_old)
        .and_then(|m| m.follow("psys"))
        .and_then(|s| s.follow("part"))
        .is_some_and(|p| p.int("type") == PART_HAIR && p.int("ren_as") == PART_DRAW_PATH)
}

pub(super) fn lower(
    modifier: Value<'_>,
    owner: &Object,
    source: &Mesh,
    slots: &[Id],
    remaining: &mut usize,
) -> Result<RenderMesh> {
    super::charge(
        remaining,
        source.corner_verts.len().max(source.positions.len()),
    )?;
    let system = modifier.follow("psys").context("missing particle system")?;
    let part = system.follow("part").context("missing particle settings")?;
    ensure!(
        modifier.ty() == "ParticleSystemModifierData"
            && system.ty() == "ParticleSystem"
            && part.ty() == "ParticleSettings",
        "invalid particle system"
    );
    let mut mesh = geometry::lower(source, slots.to_vec())?;
    // `BKE_object_visibility`: the emitter itself can be hidden in renders.
    if owner.duplicator_visibility_flag & OB_DUPLI_FLAG_RENDER == 0 {
        mesh.positions.clear();
        mesh.indices.clear();
        mesh.normals.clear();
        mesh.corner_normals = false;
        mesh.uv.clear();
        mesh.tri_material.clear();
        mesh.tri_flags.clear();
    }
    let kind = part.int("type");
    let ren_as = part.int("ren_as");
    if kind == PART_HAIR && ren_as == PART_DRAW_PATH {
        // Native Cycles Curves strands are staged separately by particle_hair::stage
        // in render mode; keep the legacy parent-tube approximation for direct
        // mesh-only lowering when applicable.
        if let Some(hair) = ba_data_abi::blend::strands::particle_paths(modifier, source, remaining) {
            let hair = geometry::lower_owned(hair, slots.to_vec())?;
            append(&mut mesh, &hair, Mat4::IDENTITY)?;
        }
    } else if matches!(kind, PART_HAIR | PART_EMITTER)
        && matches!(ren_as, PART_DRAW_GR | PART_DRAW_OB)
    {
        particle_instances(owner, system, part, source, &mut mesh, remaining)?;
    } else if matches!(
        ren_as,
        PART_DRAW_NOT | PART_DRAW_HALO | PART_DRAW_LINE | PART_DRAW_PATH
    ) {
        // NONE renders only the emitter (respecting show_emitter above);
        // HALO, LINE and emitter PATH are staged as native Cycles assets.
    }
    Ok(mesh)
}

fn append(mesh: &mut RenderMesh, extra: &RenderMesh, matrix: Mat4) -> Result<()> {
    let start = u32::try_from(mesh.positions.len())?;
    let det = matrix.determinant();
    let normal = matrix.inverse().transpose();
    ensure!(
        normal.is_finite() && det.is_finite() && det != 0.,
        "invalid particle matrix"
    );
    if !mesh.corner_normals && extra.corner_normals {
        mesh.normals = mesh
            .indices
            .iter()
            .flat_map(|tri| tri.map(|i| mesh.normals[i as usize]))
            .collect();
        mesh.corner_normals = true;
    }
    for &p in &extra.positions {
        let q = matrix.transform_point3(p.into());
        ensure!(q.is_finite(), "invalid particle position");
        mesh.positions.push(q.to_array());
    }
    let transform = |p: [f32; 3]| {
        normal
            .transform_vector3(p.into())
            .normalize_or_zero()
            .to_array()
    };
    if !mesh.corner_normals {
        mesh.normals
            .extend(extra.normals.iter().copied().map(transform));
    }
    let uv = !mesh.uv.is_empty() || !extra.uv.is_empty();
    if uv {
        mesh.uv.resize(3 * mesh.indices.len(), [0.; 2]);
    }
    let order = if det < 0. { [0, 2, 1] } else { [0, 1, 2] };
    for (f, tri) in extra.indices.iter().enumerate() {
        mesh.indices.push(order.map(|i| tri[i] + start));
        for k in order {
            let l = f * 3 + k;
            if uv {
                mesh.uv.push(extra.uv.get(l).copied().unwrap_or_default());
            }
            if mesh.corner_normals {
                let i = if extra.corner_normals {
                    l
                } else {
                    tri[k] as usize
                };
                mesh.normals.push(transform(extra.normals[i]));
            }
        }
    }
    mesh.tri_flags.extend_from_slice(&extra.tri_flags);
    mesh.tri_material.extend_from_slice(&extra.tri_material);
    Ok(())
}
fn polygon_normal(positions: &[[f32; 3]], verts: &[i32]) -> Option<Vec3> {
    if verts.len() < 3 {
        return None;
    }
    let mut normal = Vec3::ZERO;
    let mut a = Vec3::from(positions[*verts.last()? as usize]);
    for &vertex in verts {
        let b = Vec3::from(positions[vertex as usize]);
        normal.x += (a.y - b.y) * (a.z + b.z);
        normal.y += (a.z - b.z) * (a.x + b.x);
        normal.z += (a.x - b.x) * (a.y + b.y);
        a = b;
    }
    normal.try_normalize()
}

fn particle_face(pa: Value<'_>, mesh: &Mesh, face: Option<usize>) -> Option<usize> {
    let face = match face {
        Some(face) => face as i64,
        None => match pa.int("num_dmcache") {
            -1 | -2 => pa.int("num"),
            i => i,
        },
    };
    usize::try_from(face)
        .ok()
        .filter(|&f| f < mesh.face_count())
}

/// Convert a stored HairKey path from face-local coordinates to a path in
/// the emitter's object space.
fn hair_points(pa: Value<'_>, mesh: &Mesh, face: Option<usize>) -> Option<Vec<[f32; 3]>> {
    let face = particle_face(pa, mesh, face)?;
    let verts = mesh.face_verts(face)?;
    if !matches!(verts.len(), 3 | 4) {
        return None;
    }
    let co = |i: usize| {
        verts
            .get(i)
            .and_then(|&v| mesh.positions.get(v as usize))
            .copied()
    };
    let a = Vec3::from(co(0)?);
    let b = Vec3::from(co(1)?);
    let c = Vec3::from(co(2)?);
    let y = (b - a).try_normalize()?;
    let z = y.cross(c - a).try_normalize()?;
    let x = y.cross(z);
    let weights = pa.floats::<4>("fuv");
    let mut origin = Vec3::ZERO;
    for (i, &w) in weights.iter().enumerate().take(verts.len()) {
        origin += Vec3::from(co(i)?) * w;
    }
    let count = usize::try_from(pa.int("totkey")).ok()?;
    if count < 2 {
        return None;
    }
    let mut path = Vec::with_capacity(count);
    for key in pa.array("hair").take(count) {
        if key.ty() != "HairKey" {
            return None;
        }
        let [u, v, w] = key.floats::<3>("co");
        let point = origin + x * u + y * v + z * w;
        if !point.is_finite() {
            return None;
        }
        path.push(point.to_array());
    }
    (path.len() == count).then_some(path)
}

fn render_visible_object(file: &Blend<'_>, old: u64) -> Option<Object> {
    let object = file.object(old)?;
    (!object.hide_render).then_some(object)
}

fn collection_members(
    file: &Blend<'_>,
    collection: u64,
    out: &mut Vec<u64>,
    seen: &mut HashSet<u64>,
) -> Result<()> {
    let mut pending = vec![collection];
    while let Some(collection) = pending.pop() {
        if collection == 0 || !seen.insert(collection) {
            continue;
        }
        let Some(coll) = file
            .get(collection)
            .filter(|v| matches!(v.ty(), "Collection" | "Group"))
        else {
            continue;
        };
        if coll.int("flag") & COLLECTION_HIDE_RENDER != 0 {
            continue;
        }
        for link in coll.list("gobject") {
            if !matches!(link.ty(), "CollectionObject" | "GroupObject") {
                continue;
            }
            let object = link.ptr("ob");
            if object != 0 && !seen.contains(&object) {
                seen.insert(object);
                out.push(object);
            }
        }
        let children: Vec<u64> = coll
            .list("children")
            .filter(|link| link.ty() == "CollectionChild")
            .map(|link| link.ptr("collection"))
            .filter(|&old| old != 0)
            .collect();
        pending.extend(children.into_iter().rev());
    }
    Ok(())
}

struct Prototype {
    mesh: RenderMesh,
    world: Mat4,
    translation: Vec3,
    track: i16,
    up: i16,
}

impl Prototype {
    fn new(
        file: &Blend<'_>,
        old: u64,
        owner: &Object,
        slots: &[Id],
        remaining: &mut usize,
    ) -> Option<Self> {
        let object = render_visible_object(file, old)?;
        if object
            .modifiers
            .iter()
            .any(|m| m.show_render && m.kind == "PARTICLE_SYSTEM")
        {
            return None;
        }
        let raw = file.get(object.data)?;
        let cost = raw
            .int("corners_num")
            .max(raw.int("totloop"))
            .max(raw.int("verts_num"))
            .max(raw.int("totvert"));
        super::charge(remaining, usize::try_from(cost).ok()?).ok()?;
        let mut base = file.mesh(object.data).ok()?;
        // Keep duplicates and empty slots in the prototype's domain
        // through modifier evaluation. Only the final binding deduplicates.
        let ids = object
            .material_slots
            .iter()
            .map(|s| s.material)
            .chain(object.material_slots.is_empty().then_some(0));
        let remap = ids
            .map(|id| owner.material_slots.iter().position(|s| s.material == id))
            .collect::<Option<Vec<_>>>()?;
        let bindings = remap
            .iter()
            .map(|&i| slots.get(i).copied())
            .collect::<Option<Vec<_>>>()?;
        let mut mesh = super::lower(file, &mut base, &object, &bindings, None, remaining).ok()?;
        for m in &mut mesh.tri_material {
            *m = *remap.get(*m as usize)? as u32;
        }
        let world = Mat4::from_cols_array_2d(&file.object_world(old)?);
        if !world.is_finite() || world.determinant() == 0. {
            return None;
        }
        let raw = file.get(old)?;
        let track = if raw.field("trackflag").is_some() {
            raw.int("trackflag") as i16
        } else {
            1
        };
        let up = if raw.field("upflag").is_some() {
            raw.int("upflag") as i16
        } else {
            2
        };
        Some(Self {
            mesh,
            world,
            translation: world.w_axis.truncate(),
            track,
            up,
        })
    }
}

/// Blender's `vec_to_quat` used to align an instanced object to a particle.
pub(super) fn vec_to_quat(vec: Vec3, track: i16, upflag: i16) -> Quat {
    let eps = 1e-4f32;
    let mut q = Quat::IDENTITY;
    let len = vec.length();
    if len == 0. {
        return q;
    }
    let (mut tvec, mut axis) = if track > 2 {
        (vec, track - 3)
    } else {
        (-vec, track)
    };
    if !(0..=2).contains(&axis) {
        axis = 1;
    }
    let upflag = if (0..=2).contains(&upflag) { upflag } else { 2 };
    let mut nor;
    let mut co;
    if axis == 0 {
        nor = Vec3::new(0., -tvec.z, tvec.y);
        if tvec.y.abs() + tvec.z.abs() < eps {
            nor = Vec3::new(0., 1., 0.);
        }
        co = tvec.x;
    } else if axis == 1 {
        nor = Vec3::new(tvec.z, 0., -tvec.x);
        if tvec.x.abs() + tvec.z.abs() < eps {
            nor = Vec3::new(0., 0., 1.);
        }
        co = tvec.y;
    } else {
        nor = Vec3::new(-tvec.y, tvec.x, 0.);
        if tvec.x.abs() + tvec.y.abs() < eps {
            nor = Vec3::new(1., 0., 0.);
        }
        co = tvec.z;
    }
    co /= len;
    nor = nor.try_normalize().unwrap_or(Vec3::Z);
    q = Quat::from_axis_angle(nor, co.clamp(-1., 1.).acos());
    if axis != upflag {
        let mat = Mat3::from_quat(q);
        let fp = mat.col(2);
        let angle = match axis {
            0 => {
                if upflag == 1 {
                    0.5 * fp.z.atan2(fp.y)
                } else {
                    -0.5 * fp.y.atan2(fp.z)
                }
            }
            1 => {
                if upflag == 0 {
                    -0.5 * fp.z.atan2(fp.x)
                } else {
                    0.5 * fp.x.atan2(fp.z)
                }
            }
            _ => {
                if upflag == 0 {
                    0.5 * (-fp.y).atan2(-fp.x)
                } else {
                    -0.5 * (-fp.x).atan2(-fp.y)
                }
            }
        };
        let co = angle.cos();
        let si = angle.sin() / len;
        tvec *= si;
        let q2 = Quat::from_xyzw(tvec.x, tvec.y, tvec.z, co);
        q = q2 * q;
    }
    q
}

fn instance_basis_matrix(world: Mat4, track: i16, up: i16, draw: i64) -> Mat4 {
    let scale = Vec3::new(
        world.x_axis.truncate().length(),
        world.y_axis.truncate().length(),
        world.z_axis.truncate().length(),
    );
    let mut obmat = world;
    obmat.w_axis = Vec4::new(0., 0., 0., 1.);
    if draw & PART_DRAW_ROTATE_OB == 0 {
        let mut basis = Mat4::from_quat(vec_to_quat(Vec3::new(-1., 0., 0.), track, up));
        if draw & PART_DRAW_NO_SCALE_OB == 0 {
            basis *= Mat4::from_scale(scale);
        }
        obmat = basis;
    } else if draw & PART_DRAW_NO_SCALE_OB != 0 {
        let inv = Vec3::new(
            1. / scale.x.max(f32::EPSILON),
            1. / scale.y.max(f32::EPSILON),
            1. / scale.z.max(f32::EPSILON),
        );
        obmat *= Mat4::from_scale(inv);
    }
    obmat
}

fn place_instance(
    pamat: Mat4,
    proto: &Prototype,
    draw: i64,
    size: f32,
    path_scale: f32,
    collection_offset: Option<[f32; 3]>,
) -> Mat4 {
    place_instance_matrix(
        pamat,
        proto.world,
        proto.translation,
        proto.track,
        proto.up,
        draw,
        size,
        path_scale,
        collection_offset,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn place_instance_matrix(
    pamat: Mat4,
    world: Mat4,
    translation: Vec3,
    track: i16,
    up: i16,
    draw: i64,
    size: f32,
    path_scale: f32,
    collection_offset: Option<[f32; 3]>,
) -> Mat4 {
    let factor = size * path_scale;
    let mut matrix = if draw & PART_DRAW_WHOLE_GR != 0 && collection_offset.is_some() {
        let offset = collection_offset.unwrap_or([0.; 3]);
        let mut member = world;
        member.w_axis.x -= offset[0];
        member.w_axis.y -= offset[1];
        member.w_axis.z -= offset[2];
        member.x_axis *= factor;
        member.y_axis *= factor;
        member.z_axis *= factor;
        member.w_axis.x *= factor;
        member.w_axis.y *= factor;
        member.w_axis.z *= factor;
        pamat * member
    } else {
        let mut tmat = pamat * instance_basis_matrix(world, track, up, draw);
        tmat.x_axis *= factor;
        tmat.y_axis *= factor;
        tmat.z_axis *= factor;
        tmat.w_axis.w = 1.;
        if draw & PART_DRAW_GLOBAL_OB != 0 {
            tmat.w_axis.x += translation.x;
            tmat.w_axis.y += translation.y;
            tmat.w_axis.z += translation.z;
        }
        tmat
    };
    matrix.w_axis.w = 1.;
    matrix
}

fn normalize_state_quat(rot: [f32; 4]) -> Option<Quat> {
    let q = Quat::from_xyzw(rot[1], rot[2], rot[3], rot[0]);
    if !q.is_finite() || q.length_squared() <= f32::EPSILON * f32::EPSILON {
        return None;
    }
    Some(q.normalize())
}

fn frand_tables() -> &'static ([f32; 1024], [u32; 1024], [u32; 1024]) {
    static TABLES: std::sync::OnceLock<([f32; 1024], [u32; 1024], [u32; 1024])> =
        std::sync::OnceLock::new();
    TABLES.get_or_init(|| {
        let mut rng = Rng::new_srandom(5831);
        let mut base = [0f32; 1024];
        let mut offset = [0u32; 1024];
        let mut multiplier = [0u32; 1024];
        for i in 0..1024 {
            base[i] = rng.float();
            offset[i] = rng.int() as u32;
            multiplier[i] = rng.int() as u32;
        }
        (base, offset, multiplier)
    })
}

pub(super) fn psys_frand(system_seed: i64, seed: u32) -> f32 {
    let (base, offset, multiplier) = frand_tables();
    let index = system_seed.rem_euclid(1024) as usize;
    let at = offset[index].wrapping_add(seed.wrapping_mul(multiplier[index])) % 1024;
    base[at as usize]
}

fn face_normal(mesh: &Mesh, face: usize, fuv: &[f32]) -> Option<Vec3> {
    let verts = mesh.face_verts(face)?;
    if !mesh.sharp_face.get(face).copied().unwrap_or(false)
        && matches!(verts.len(), 3 | 4)
        && mesh.normals.len() == mesh.positions.len()
    {
        let mut normal = Vec3::ZERO;
        for (i, &vertex) in verts.iter().enumerate() {
            normal += Vec3::from(mesh.normals[vertex as usize]) * fuv.get(i).copied().unwrap_or(0.);
        }
        if let Some(normal) = normal.try_normalize() {
            return Some(normal);
        }
    }
    polygon_normal(&mesh.positions, verts)
}

pub(super) fn interp_quat(a: Quat, b: Quat, t: f32) -> Quat {
    let mut cosom = a.dot(b);
    let a = if cosom < 0. {
        cosom = -cosom;
        -a
    } else {
        a
    };
    let (w0, w1) = if cosom.abs() < 1.0 - 1e-4 {
        let omega = cosom.clamp(-1., 1.).acos();
        let sinom = omega.sin();
        (((1. - t) * omega).sin() / sinom, (t * omega).sin() / sinom)
    } else {
        (1. - t, t)
    };
    Quat::from_xyzw(
        w0 * a.x + w1 * b.x,
        w0 * a.y + w1 * b.y,
        w0 * a.z + w1 * b.z,
        w0 * a.w + w1 * b.w,
    )
}

fn hair_birth_rotation(
    mesh: &Mesh,
    face: usize,
    fuv: &[f32],
    part: Value<'_>,
    emitter: &Mat4,
    particle_index: usize,
    system_seed: i64,
) -> Option<Quat> {
    let local_normal = face_normal(mesh, face, fuv)?;
    let normal = emitter.transform_vector3(local_normal).try_normalize()?;
    let (_, object_rot, _) = emitter.to_scale_rotation_translation();
    let rotmode = part.int("rotmode");
    let randrotfac = part.float("randrotfac");
    let random_rotation = if randrotfac != 0. {
        let mut r = [0f32; 4];
        for (i, slot) in r.iter_mut().enumerate() {
            *slot = 2. * (psys_frand(system_seed, particle_index as u32 + 16 + i as u32) - 0.5);
        }
        let q = Quat::from_xyzw(r[1], r[2], r[3], r[0]).normalize();
        Some(q * object_rot)
    } else {
        None
    };
    let mut rot = match rotmode {
        1 | 9 | 6 | 7 | 8 => {
            let local_normal = if rotmode == 1 || rotmode == 9 {
                -normal
            } else {
                match rotmode {
                    6 => emitter.x_axis.truncate(),
                    7 => emitter.y_axis.truncate(),
                    _ => emitter.z_axis.truncate(),
                }
            };
            let local = object_rot.inverse() * local_normal;
            let q2 = vec_to_quat(local.try_normalize()?, 0, 2);
            let mut rot = q2;
            if let Some(random) = random_rotation {
                let random = random * object_rot.inverse();
                rot = interp_quat(q2, random, randrotfac).normalize();
            }
            object_rot * rot
        }
        3..=5 => {
            let axis = match rotmode {
                3 => Vec3::X,
                4 => Vec3::Y,
                _ => Vec3::Z,
            };
            let q2 = vec_to_quat(-axis, 0, 2);
            if let Some(random) = random_rotation {
                interp_quat(q2, random, randrotfac).normalize()
            } else {
                q2
            }
        }
        2 => return None,
        _ => Quat::IDENTITY,
    };
    let phase = part.float("phasefac")
        + part.float("randphasefac") * psys_frand(system_seed, particle_index as u32 + 20);
    let q_phase = Quat::from_axis_angle(Vec3::X, phase * std::f32::consts::PI);
    rot *= q_phase;
    Some(rot.normalize())
}

fn hair_particle_world(
    pa: Value<'_>,
    source: &Mesh,
    part: Value<'_>,
    emitter: &Mat4,
    face: Option<usize>,
    particle_index: usize,
    system_seed: i64,
) -> Option<(Mat4, f32)> {
    let path = hair_points(pa, source, face)?;
    let mut world_path = Vec::with_capacity(path.len());
    for &p in &path {
        world_path.push(emitter.transform_point3(Vec3::from(p)));
    }
    let root = *world_path.first()?;
    let tip = *world_path.last()?;
    let delta = tip - root;
    let length = delta.length();
    if !length.is_finite() || length <= f32::EPSILON {
        return None;
    }
    let vec = delta / length;
    let rotmode = part.int("rotmode");
    let mut pamat = if rotmode == PART_ROT_VEL {
        let face = particle_face(pa, source, face)?;
        let verts = source.face_verts(face)?;
        let fuv = pa.floats::<4>("fuv");
        let local_normal =
            face_normal(source, face, &fuv).or_else(|| polygon_normal(&source.positions, verts))?;
        let mut nor = emitter.transform_vector3(local_normal).try_normalize()?;
        if nor.dot(vec).abs() > 0.999_999 {
            nor = if Vec3::X.dot(vec).abs() > 0.999_999 {
                Vec3::new(0., 1., 0.)
            } else {
                Vec3::new(1., 0., 0.)
            };
        }
        let mut side = nor.cross(vec).try_normalize()?;
        let mut phasefac = part.float("phasefac");
        if part.float("randphasefac") != 0. {
            phasefac +=
                part.float("randphasefac") * psys_frand(system_seed, particle_index as u32 + 20);
        }
        if phasefac != 0. {
            let phase = phasefac * std::f32::consts::PI;
            side = Quat::from_axis_angle(vec, phase) * side;
        }
        let nor = vec.cross(side).try_normalize()?;
        let mut m = Mat4::from_cols(
            Vec4::new(vec.x, vec.y, vec.z, 0.),
            Vec4::new(side.x, side.y, side.z, 0.),
            Vec4::new(nor.x, nor.y, nor.z, 0.),
            Vec4::new(root.x, root.y, root.z, 1.),
        );
        m.w_axis.w = 1.;
        m
    } else {
        let face = particle_face(pa, source, face)?;
        let fuv = pa.floats::<4>("fuv");
        let q = hair_birth_rotation(
            source,
            face,
            &fuv,
            part,
            emitter,
            particle_index,
            system_seed,
        )?;
        let mut m = Mat4::from_quat(q);
        m.w_axis = Vec4::new(root.x, root.y, root.z, 1.);
        m
    };
    pamat.w_axis.w = 1.;
    Some((pamat, length))
}

fn visible_state(alive: i64, settings: i64) -> bool {
    match alive {
        3 | 4 => true,
        2 => settings & (1 << 5) != 0,
        1 => settings & (1 << 6) != 0,
        _ => false,
    }
}

fn particle_instances(
    owner: &Object,
    system: Value<'_>,
    part: Value<'_>,
    source: &Mesh,
    mesh: &mut RenderMesh,
    remaining: &mut usize,
) -> Result<()> {
    let file = system.file();
    let draw = part.int("draw");
    let kind = part.int("type");
    if system.int("flag") & (PSYS_DISABLED | PSYS_DELETE) != 0 {
        return Ok(());
    }
    let count = usize::try_from(system.int("totpart").max(0))?;
    super::charge(remaining, count)?;
    let emitter = Mat4::from_cols_array_2d(&owner.matrix_world);
    let inverse = emitter.inverse();
    if !emitter.is_finite() || !inverse.is_finite() || emitter.determinant() == 0. {
        return Ok(());
    }
    let collection_offset = instance_collection(part).map(|v| {
        v.floats::<3>(if v.field("instance_offset").is_some() {
            "instance_offset"
        } else {
            "dupli_ofs"
        })
    });
    let mut prototypes = Vec::new();
    for old in prototype_ids(file, part)? {
        if render_visible_object(file, old).is_none() {
            continue;
        }
        if let Some(proto) = Prototype::new(file, old, owner, &mesh.slots, remaining) {
            prototypes.push(proto);
        }
    }
    if prototypes.is_empty() {
        return Ok(());
    }
    // Blender BLI_rng_new_srandom: two warm-up draws, then the seeded stream.
    let reseed = |v: u32| {
        ((v.wrapping_add(u32::from(super::noise_geometry::HASH[(v & 255) as usize])) as u64) << 16)
            | 0x330e
    };
    let draw_int = |r: &mut u64| {
        *r = r.wrapping_mul(0x5deece66d).wrapping_add(11) & 0xffff_ffff_ffff;
        (*r >> 17) as u32
    };
    let mut random = reseed(31415926u32.wrapping_add(system.int("seed") as u32));
    for _ in 0..2 {
        random = reseed(draw_int(&mut random));
    }
    let mut placements: Vec<(usize, Mat4, f32, f32)> = Vec::new();
    if kind == PART_EMITTER {
        let empty_worlds = HashMap::new();
        let frame = saved_scene_frame(file);
        let states = super::particle_sim::evaluate_emitter(
            file,
            None,
            owner,
            system,
            part,
            source,
            emitter,
            &empty_worlds,
            frame,
        );
        let part_flag = part.int("flag");
        for st in states {
            if st.unexist
                || !visible_state(st.alive, part_flag)
                || !st.co.is_finite()
                || !st.size.is_finite()
                || st.size <= 0.
            {
                continue;
            }
            let mut m = Mat4::from_quat(st.rot);
            m.w_axis = Vec4::new(st.co.x, st.co.y, st.co.z, 1.);
            placements.push((st.index, m, st.size, 1.0));
        }
    } else {
        let mut records = system.array("particles");
        for particle_index in 0..count {
            let Some(pa) = records.next().filter(|v| v.ty() == "ParticleData") else {
                break;
            };
            if pa.int("flag") & 1 != 0 {
                continue;
            }
            let size = pa.float("size");
            if !size.is_finite() || size <= 0. {
                continue;
            }
            let _ = normalize_state_quat;
            if let Some((pamat, path_scale)) = hair_particle_world(
                pa,
                source,
                part,
                &emitter,
                None,
                particle_index,
                system.int("seed"),
            ) {
                placements.push((particle_index, pamat, size, path_scale));
            }
        }
    }
    let whole = draw & PART_DRAW_WHOLE_GR != 0;
    for (particle_index, pamat, size, path_scale) in placements {
        if whole && collection_offset.is_some() {
            for proto in &prototypes {
                let world = place_instance(pamat, proto, draw, size, path_scale, collection_offset);
                let local = inverse * world;
                super::charge(
                    remaining,
                    proto
                        .mesh
                        .positions
                        .len()
                        .max(3 * proto.mesh.indices.len())
                        .max(1),
                )?;
                append(mesh, &proto.mesh, local)?;
            }
        } else {
            let pcount = prototypes.len();
            let pick = if draw & PART_DRAW_RAND_GR != 0 {
                draw_int(&mut random) as usize % pcount
            } else {
                particle_index % pcount
            };
            let proto = &prototypes[pick];
            let world = place_instance(pamat, proto, draw, size, path_scale, collection_offset);
            let local = inverse * world;
            super::charge(
                remaining,
                proto
                    .mesh
                    .positions
                    .len()
                    .max(3 * proto.mesh.indices.len())
                    .max(1),
            )?;
            append(mesh, &proto.mesh, local)?;
        }
    }
    Ok(())
}

pub(super) struct Rng {
    state: u64,
}

impl Rng {
    pub(super) fn new_srandom(v: u32) -> Self {
        // RandomNumberGenerator::seed_random: three hash-seeded restarts.
        fn seed(v: u32) -> u64 {
            ((u64::from(
                v.wrapping_add(u32::from(super::noise_geometry::HASH[(v & 255) as usize])),
            )) << 16)
                | 0x330e
        }
        let mut rng = Self { state: seed(v) };
        rng.state = seed(rng.step());
        rng.state = seed(rng.step());
        rng
    }
    fn step(&mut self) -> u32 {
        self.state = self.state.wrapping_mul(0x5deece66d).wrapping_add(11) & 0xffff_ffff_ffff;
        (self.state >> 17) as u32
    }
    fn int(&mut self) -> i32 {
        self.step() as i32
    }
    pub(super) fn float(&mut self) -> f32 {
        self.int() as f32 / 2147483648.0
    }
}

const PSYS_DELETE: i64 = 1 << 8;

/// Child count percentage in render mode. Old files store the values as
/// child_nbr / ren_child_nbr (dna_rename_defs.h).
fn render_child_percent(part: Value<'_>) -> i64 {
    if part.field("ren_child_nbr").is_some() {
        part.int("ren_child_nbr")
    } else {
        part.int("child_render_percent")
    }
}

fn collection_order(file: &Blend<'_>, collection: u64) -> Vec<(u64, bool)> {
    fn visit(
        file: &Blend<'_>,
        collection: u64,
        hidden: bool,
        order: &mut Vec<(u64, bool)>,
        index: &mut HashMap<u64, usize>,
        path: &mut HashSet<u64>,
    ) {
        let Some(coll) = file
            .get(collection)
            .filter(|v| matches!(v.ty(), "Collection" | "Group"))
        else {
            return;
        };
        if !path.insert(collection) {
            return;
        }
        let hidden = hidden || coll.int("flag") & COLLECTION_HIDE_RENDER != 0;
        for link in coll.list("gobject") {
            if !matches!(link.ty(), "CollectionObject" | "GroupObject") {
                continue;
            }
            let old = link.ptr("ob");
            if old == 0 {
                continue;
            }
            if let Some(&slot) = index.get(&old) {
                order[slot].1 |= !hidden;
            } else {
                index.insert(old, order.len());
                order.push((old, !hidden));
            }
        }
        let children: Vec<u64> = coll
            .list("children")
            .filter(|link| link.ty() == "CollectionChild")
            .map(|link| link.ptr("collection"))
            .filter(|&old| old != 0)
            .collect();
        for child in children {
            visit(file, child, hidden, order, index, path);
        }
        path.remove(&collection);
    }
    let mut order = Vec::new();
    let mut index = HashMap::new();
    let mut path = HashSet::new();
    visit(file, collection, false, &mut order, &mut index, &mut path);
    order
}

fn newell_area(positions: &[[f32; 3]], verts: &[i32]) -> f32 {
    let mut n = [0f32; 3];
    if verts.len() < 3 {
        return 0.;
    }
    let mut prev = positions[verts[verts.len() - 1] as usize];
    for &vertex in verts {
        let curr = positions[vertex as usize];
        n[0] += (prev[1] - curr[1]) * (prev[2] + curr[2]);
        n[1] += (prev[2] - curr[2]) * (prev[0] + curr[0]);
        n[2] += (prev[0] - curr[0]) * (prev[1] + curr[1]);
        prev = curr;
    }
    0.5 * (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt()
}

pub(super) fn binary_search_sum(sum: &[f32], value: f32) -> usize {
    let mut low = 0usize;
    let mut high = sum.len() - 1;
    if high == low || sum[low] >= value {
        return low;
    }
    if sum[high - 1] < value {
        return high;
    }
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

/// Parent face assignment produced by particle_distribute for a hair system.
fn distribution_faces(
    part: Value<'_>,
    mesh: &Mesh,
    totpart: usize,
    seed: i64,
) -> Option<Vec<usize>> {
    distribution_faces_core(
        mesh,
        totpart,
        part.int("from"),
        part.int("flag"),
        seed,
        part.int("childtype") == 2 && part.float("parents") != 0.,
    )
}

pub(super) fn distribution_faces_core(
    mesh: &Mesh,
    totpart: usize,
    from: i64,
    flag: i64,
    seed: i64,
    virtual_parents: bool,
) -> Option<Vec<usize>> {
    if !matches!(from, 1 | 2) || totpart == 0 {
        return None;
    }
    let totelem = mesh.face_count();
    if totelem == 0 {
        return None;
    }
    let area_weighted = flag & (1 << 8) != 0;
    let mut weight = vec![0f32; totelem];
    if area_weighted {
        let mut total = 0f32;
        for (face, w) in weight.iter_mut().enumerate() {
            let area = mesh
                .face_verts(face)
                .map_or(0., |verts| newell_area(&mesh.positions, verts));
            *w = area;
            total += area;
        }
        if total == 0. || !total.is_finite() {
            return None;
        }
        for w in &mut weight {
            *w /= total;
        }
    } else {
        let min = 1. / (totelem.min(totpart) as f32);
        weight.fill(min);
    }
    let mut total_weight = 0f32;
    for &w in &weight {
        if w > 0. {
            total_weight += w;
        }
    }
    if total_weight == 0. {
        return None;
    }
    let inv = 1. / total_weight;
    let mut sum = Vec::new();
    let mut map = Vec::new();
    for (index, &w) in weight.iter().enumerate() {
        if w > 0. {
            let next = sum.last().copied().unwrap_or(0.) + w * inv;
            if sum.last().is_none_or(|&prev| next > prev) {
                sum.push(next);
                map.push(index);
            }
        }
    }
    if sum.is_empty() {
        return None;
    }
    let mut element = vec![0usize; totpart];
    let mut rng = Rng::new_srandom(31415926u32.wrapping_add(seed as u32));
    if flag & (1 << 7) != 0 {
        for item in &mut element {
            let pos = rng.float() * *sum.last()?;
            let idx = binary_search_sum(&sum, pos);
            *item = map[idx];
        }
    } else {
        let step = if totpart < 2 {
            0.5f64
        } else {
            1f64 / totpart as f64
        };
        let mut pos = if totpart < map.len() {
            0.5 / map.len() as f64
        } else {
            step * 0.5
        };
        let mut i = 0usize;
        for item in &mut element {
            while i < map.len() - 1 && pos > f64::from(sum[i]) {
                i += 1;
            }
            *item = map[i];
            pos += step;
        }
    }
    if !virtual_parents {
        element.sort_unstable();
    }
    Some(element)
}

pub(super) fn member_pick(draw: i64, particle_index: usize, len: usize, rng: &mut Rng) -> usize {
    if draw & PART_DRAW_RAND_GR != 0 {
        let value = rng.int();
        (value as u32) as usize % len
    } else {
        particle_index % len
    }
}

struct InstanceProto {
    geometry: Id,
    name: ba_data_abi::scene_graph::H,
    world: Mat4,
    translation: Vec3,
    track: i16,
    up: i16,
    visibility: u32,
}

fn affine(m: Mat4) -> [f32; 12] {
    let c = m.to_cols_array();
    std::array::from_fn(|i| c[(i % 4) * 4 + i / 4])
}

#[allow(clippy::too_many_arguments)]
fn load_proto(
    file: &Blend<'_>,
    scene: &mut Scene,
    key: &impl Fn(&[u8], u64) -> Id,
    objects: &HashMap<u64, &Object>,
    worlds: &HashMap<u64, Mat4>,
    old: u64,
    remaining: &mut usize,
    reused_nonempty: &std::collections::HashSet<Id>,
) -> Option<InstanceProto> {
    let owned;
    let object = match objects.get(&old) {
        Some(&o) => o,
        None => {
            owned = file.object(old)?;
            &owned
        }
    };
    if object.hide_render || object.ty != ba_data_abi::blend::scene::ObjectType::Mesh {
        return None;
    }
    // Reuse already-lowered scene geometry when the prototype is present in the scene
    // (also handles objects whose data pointer was remapped during nonmesh::prepare).
    if let Some(existing) = scene.entities.get(&key(b"OB", old))
        && existing.geometry != [0; 16]
        && (reused_nonempty.contains(&existing.geometry)
            || scene
                .meshes
                .get(&existing.geometry)
                .is_some_and(|m| !m.indices.is_empty()))
    {
        let t = existing.transform;
        let ent_world = Mat4::from_cols_array(&[
            t[0], t[4], t[8], 0., t[1], t[5], t[9], 0., t[2], t[6], t[10], 0., t[3], t[7], t[11],
            1.,
        ]);
        let world = worlds
            .get(&old)
            .copied()
            .filter(|m| m.is_finite() && m.determinant() != 0.)
            .unwrap_or(ent_world);
        if world.is_finite() && world.determinant() != 0. {
            let raw = file.get(old);
            let track = raw
                .filter(|r| r.field("trackflag").is_some())
                .map_or(1, |r| r.int("trackflag") as i16);
            let up = raw
                .filter(|r| r.field("upflag").is_some())
                .map_or(2, |r| r.int("upflag") as i16);
            return Some(InstanceProto {
                geometry: existing.geometry,
                name: existing.name,
                world,
                translation: world.w_axis.truncate(),
                track,
                up,
                visibility: super::super::visibility(object),
            });
        }
    }
    let data = file.get(object.data)?;
    if data.ty() != "Mesh" {
        return None;
    }
    let mut source = file.mesh(object.data).ok()?;
    let mut slots: Vec<Id> = object
        .material_slots
        .iter()
        .map(|s| key(b"MA", s.material))
        .collect();
    if slots.is_empty() {
        slots.push(key(b"MA", 0));
    }
    for &slot in &slots {
        scene
            .materials
            .entry(slot)
            .or_insert_with(|| MaterialGraph::principled([0.8; 3]));
    }
    let empty_objs = [];
    let empty_skins = HashMap::new();
    let empty_worlds = HashMap::new();
    let empty_poses = HashMap::new();
    let empty_nodes = super::NodesContext::new(&empty_objs, &empty_skins, &empty_worlds, &empty_poses);
    let mut eval_cage = None;
    let mut mesh = match super::lower_in_with_cage(
        file,
        &mut source,
        object,
        &slots,
        None,
        remaining,
        &empty_nodes,
        Some(&mut eval_cage),
    ) {
        Ok(mesh) => mesh,
        Err(_) => {
            let raw_src = file.mesh(object.data).ok()?;
            geometry::lower(&raw_src, slots.clone()).ok()?
        }
    };
    if mesh.indices.is_empty() {
        return None;
    }
    let color_src = eval_cage.as_ref().unwrap_or(&source);
    if !color_src.colors.is_empty() {
        let _ = geometry::colors(color_src, &mut mesh, scene);
    }
    if mesh.uv.is_empty()
        && slots.iter().any(|slot| {
            scene.materials.get(slot).is_some_and(|material| {
                material
                    .nodes
                    .values()
                    .any(|n| matches!(n.ty, "image_texture" | "normal_map"))
                    || material.links.iter().any(|link| link.out == "UV")
            })
        })
    {
        mesh.uv.resize(mesh.indices.len() * 3, [0.; 2]);
    }
    let geometry = key(b"PT", old);
    scene.meshes.entry(geometry).or_insert(mesh);
    let world = worlds
        .get(&old)
        .copied()
        .unwrap_or_else(|| Mat4::from_cols_array_2d(&object.matrix_world));
    if !world.is_finite() || world.determinant() == 0. {
        return None;
    }
    let raw = file.get(old)?;
    let track = if raw.field("trackflag").is_some() {
        raw.int("trackflag") as i16
    } else {
        1
    };
    let up = if raw.field("upflag").is_some() {
        raw.int("upflag") as i16
    } else {
        2
    };
    let name = scene.resources.string(&object.name).ok()?;
    Some(InstanceProto {
        geometry,
        name,
        world,
        translation: world.w_axis.truncate(),
        track,
        up,
        visibility: super::super::visibility(object),
    })
}

fn emit_instance(
    scene: &mut Scene,
    scope: Id,
    serial: u64,
    proto: &InstanceProto,
    world: Mat4,
    emitted: &mut Vec<Id>,
) -> Result<()> {
    if !world.is_finite() {
        return Ok(());
    }
    let mut entity = Entity::new(super::super::key(scope, b"I", serial));
    entity.name = proto.name;
    entity.geometry = proto.geometry;
    entity.visibility = proto.visibility;
    entity.transform = affine(world);
    let id = entity.id;
    scene.entities.entry(id).or_insert(entity);
    emitted.push(id);
    Ok(())
}

fn simplify_settings(file: &Blend<'_>) -> (bool, f32) {
    let render = file
        .ids("GLOB")
        .next()
        .and_then(|v| v.follow("curscene"))
        .or_else(|| file.ids("SC").next())
        .and_then(|sc| sc.field("r"));
    match render {
        Some(r) => (
            r.int("mode") & (1 << 24) != 0,
            if r.field("simplify_particles_render").is_some() {
                r.float("simplify_particles_render")
            } else {
                0.
            },
        ),
        None => (false, 0.),
    }
}

fn saved_scene_frame(file: &Blend<'_>) -> f32 {
    file.ids("GLOB")
        .next()
        .and_then(|v| v.follow("curscene"))
        .or_else(|| file.ids("SC").next())
        .map_or(1.0, |sc| sc.int("r.cfra") as f32 + sc.float("r.subframe"))
}

#[allow(clippy::too_many_arguments)]
fn resolve_emitter_mesh(
    file: &Blend<'_>,
    owner: &Object,
    rest_mesh: &Mesh,
    modifier_old: u64,
    use_mod_stack: bool,
    frame: f32,
    remaining: &mut usize,
    nodes: &super::nodes_mesh::NodesContext,
) -> (Mesh, bool) {
    let shaped = if file.get(owner.data).is_some_and(|d| d.ptr("key") != 0)
        && !nodes.skins.contains_key(&owner.old)
        && let Ok(pos) = crate::blend_bridge::shapes::positions(file, rest_mesh, frame)
    {
        let mut m = rest_mesh.clone();
        m.positions = pos;
        m.normals.clear();
        m.custom_normals = None;
        Some(m)
    } else {
        None
    };
    let src = shaped.as_ref().unwrap_or(rest_mesh);
    super::hair_emitter_pair(file, src, owner, modifier_old, use_mod_stack, remaining, nodes)
        .unwrap_or_else(|_| (src.clone(), true))
}

fn particle_material_id(
    owner: &Object,
    part: Value<'_>,
    key: &impl Fn(&[u8], u64) -> Id,
) -> Id {
    let omat = usize::try_from(part.int("omat").max(1) - 1).unwrap_or(0);
    let slot = if owner.material_slots.is_empty() {
        0
    } else {
        omat.min(owner.material_slots.len() - 1)
    };
    let mat_old = owner.material_slots.get(slot).map_or(0, |s| s.material);
    key(b"MA", mat_old)
}

fn sphere_sample(rng: &mut Rng) -> Vec3 {
    loop {
        let x = 2.0 * rng.float() - 1.0;
        let y = 2.0 * rng.float() - 1.0;
        let z = 2.0 * rng.float() - 1.0;
        if x * x + y * y + z * z < 1.0 {
            return Vec3::new(x, y, z);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_picked_instance(
    scene: &mut Scene,
    scope: Id,
    serial: usize,
    pamat: Mat4,
    size: f32,
    path_scale: f32,
    draw: i64,
    whole: bool,
    collection_offset: Option<[f32; 3]>,
    oblist: &[u64],
    protos: &HashMap<u64, Option<InstanceProto>>,
    rng: &mut Rng,
    owner_emitted: &mut Vec<Id>,
) -> Result<()> {
    if !size.is_finite() || size <= 0.0 {
        return Ok(());
    }
    if whole && collection_offset.is_some() {
        for &old in oblist {
            let Some(proto) = protos.get(&old).and_then(Option::as_ref) else {
                continue;
            };
            let world = place_instance_matrix(
                pamat,
                proto.world,
                proto.translation,
                proto.track,
                proto.up,
                draw,
                size,
                path_scale,
                collection_offset,
            );
            emit_instance(
                scene,
                super::super::key(scope, b"PR", old),
                serial as u64,
                proto,
                world,
                owner_emitted,
            )?;
        }
    } else {
        let pick = member_pick(draw, serial, oblist.len(), rng);
        let old = oblist[pick];
        let Some(proto) = protos.get(&old).and_then(Option::as_ref) else {
            return Ok(());
        };
        let world = place_instance_matrix(
            pamat,
            proto.world,
            proto.translation,
            proto.track,
            proto.up,
            draw,
            size,
            path_scale,
            collection_offset,
        );
        emit_instance(
            scene,
            super::super::key(scope, b"PR", old),
            serial as u64,
            proto,
            world,
            owner_emitted,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn instances(
    file: &Blend<'_>,
    dir: &std::path::Path,
    scene: &mut Scene,
    key: &impl Fn(&[u8], u64) -> Id,
    objects: &[Object],
    frame: f32,
    remaining: &mut usize,
    nodes: &super::nodes_mesh::NodesContext,
    dupli_order: &mut HashMap<u64, Vec<Id>>,
    reused_nonempty: &std::collections::HashSet<Id>,
) -> Result<()> {
    if file.evaluation() != ba_data_abi::blend::scene::InstanceMode::Render {
        return Ok(());
    }
    let by_old: HashMap<u64, &Object> = objects.iter().map(|o| (o.old, o)).collect();
    let (use_simplify, simplify_child) = simplify_settings(file);
    let curve_shape = super::super::surface::hair_shape::shape(file);
    for owner in objects {
        if owner.hide_render || owner.modifiers.is_empty() {
            continue;
        }
        let owner_key = key(b"OB", owner.old);
        if !scene.entities.contains_key(&owner_key) {
            continue;
        }
        for modifier in &owner.modifiers {
            if modifier.kind != "PARTICLE_SYSTEM" || !modifier.show_render {
                continue;
            }
            let Some(mv) = file.get(modifier.old) else {
                continue;
            };
            let Some(system) = mv.follow("psys") else {
                continue;
            };
            let Some(part) = system.follow("part") else {
                continue;
            };
            if mv.ty() != "ParticleSystemModifierData"
                || system.ty() != "ParticleSystem"
                || part.ty() != "ParticleSettings"
            {
                continue;
            }
            if system.int("flag") & (PSYS_DISABLED | PSYS_DELETE) != 0 {
                continue;
            }
            let draw = part.int("draw");
            let ren_as = part.int("ren_as");
            let kind = part.int("type");
            if ren_as == PART_DRAW_NOT || !matches!(kind, PART_HAIR | PART_EMITTER) {
                continue;
            }
            if kind == PART_HAIR && ren_as == PART_DRAW_PATH {
                // Handled by particle_hair::stage.
                continue;
            }
            let emitter = scene
                .entities
                .get(&owner_key)
                .map(|e| {
                    let t = e.transform;
                    Mat4::from_cols_array(&[
                        t[0], t[4], t[8], 0., t[1], t[5], t[9], 0., t[2], t[6], t[10], 0., t[3],
                        t[7], t[11], 1.,
                    ])
                })
                .or_else(|| nodes.worlds.get(&owner.old).copied())
                .unwrap_or_else(|| Mat4::from_cols_array_2d(&owner.matrix_world));
            let inverse = emitter.inverse();
            if !emitter.is_finite() || !inverse.is_finite() || emitter.determinant() == 0. {
                continue;
            }
            let Some(source) = file.mesh(owner.data).ok() else {
                continue;
            };
            let use_mod_stack = part.int("use_modifier_stack") != 0;

            // Native Cycles PointCloud / Hair assets for emitter HALO, LINE and PATH modes.
            if kind == PART_EMITTER
                && matches!(ren_as, PART_DRAW_HALO | PART_DRAW_LINE | PART_DRAW_PATH)
            {
                let (emit_mesh, _) = resolve_emitter_mesh(
                    file,
                    owner,
                    &source,
                    modifier.old,
                    use_mod_stack,
                    frame,
                    remaining,
                    nodes,
                );
                let material = particle_material_id(owner, part, key);
                if ren_as == PART_DRAW_HALO {
                    let states = super::particle_sim::evaluate_emitter(
                        file,
                        Some(dir),
                        owner,
                        system,
                        part,
                        &emit_mesh,
                        emitter,
                        nodes.worlds,
                        frame,
                    );
                    let part_flag = part.int("flag");
                    let mut pts = Vec::with_capacity(states.len());
                    for st in &states {
                        if st.unexist
                            || !visible_state(st.alive, part_flag)
                            || !st.co.is_finite()
                            || !st.size.is_finite()
                            || st.size <= 0.0
                        {
                            continue;
                        }
                        pts.push([st.co.x, st.co.y, st.co.z, st.size]);
                    }
                    super::particle_hair::stage_pointcloud_asset(
                        scene, owner_key, material, owner, &pts,
                    );
                } else if ren_as == PART_DRAW_LINE {
                    let states = super::particle_sim::evaluate_emitter(
                        file,
                        Some(dir),
                        owner,
                        system,
                        part,
                        &emit_mesh,
                        emitter,
                        nodes.worlds,
                        frame,
                    );
                    let part_flag = part.int("flag");
                    let dl = if part.field("draw_line").is_some() {
                        part.floats::<2>("draw_line")
                    } else {
                        [0.5, 0.5]
                    };
                    let vel_len = draw & PART_DRAW_VEL_LENGTH != 0;
                    let rad_scale = if part.field("rad_scale").is_some() {
                        part.float("rad_scale").max(0.0) * 0.5
                    } else {
                        0.005
                    };
                    let mut positions = Vec::new();
                    let mut radii = Vec::new();
                    let mut offsets = vec![0u32];
                    let mut emission = Vec::new();
                    for st in &states {
                        if st.unexist || !visible_state(st.alive, part_flag) || !st.co.is_finite() {
                            continue;
                        }
                        let dir_v = if vel_len {
                            st.vel
                        } else {
                            st.vel.try_normalize().unwrap_or(Vec3::Z)
                        };
                        let p0 = inverse.transform_point3(st.co - dir_v * dl[0]);
                        let p1 = inverse.transform_point3(st.co + dir_v * dl[1]);
                        if !p0.is_finite() || !p1.is_finite() {
                            continue;
                        }
                        let r = (st.size * rad_scale).max(1e-4);
                        positions.push(p0.to_array());
                        positions.push(p1.to_array());
                        radii.push(r);
                        radii.push(r);
                        offsets.push(positions.len() as u32);
                        emission.push((st.face, st.fuv));
                    }
                    super::particle_hair::stage_curves_asset(
                        file,
                        scene,
                        owner_key,
                        material,
                        owner,
                        curve_shape,
                        &emit_mesh,
                        &source,
                        &positions,
                        &radii,
                        &offsets,
                        &emission,
                        &[],
                    );
                } else {
                    let ren_step = usize::try_from(part.int("ren_step").clamp(0, 12)).unwrap_or(3);
                    let segments = 1usize << ren_step;
                    let trajs = super::particle_sim::evaluate_emitter_trajectories(
                        file,
                        owner,
                        system,
                        part,
                        &emit_mesh,
                        emitter,
                        nodes.worlds,
                        segments,
                    );
                    let mut positions = Vec::with_capacity(trajs.len() * (segments + 1));
                    let mut radii = Vec::with_capacity(trajs.len() * (segments + 1));
                    let mut offsets = Vec::with_capacity(trajs.len() + 1);
                    offsets.push(0u32);
                    let mut emission = Vec::with_capacity(trajs.len());
                    for (pts, rads, face, fuv) in trajs {
                        if pts.len() < 2 {
                            continue;
                        }
                        let start = positions.len();
                        let mut ok = true;
                        for p in &pts {
                            let lp = inverse.transform_point3(*p);
                            if !lp.is_finite() {
                                ok = false;
                                break;
                            }
                            positions.push(lp.to_array());
                        }
                        if !ok {
                            positions.truncate(start);
                            continue;
                        }
                        radii.extend_from_slice(&rads);
                        offsets.push(positions.len() as u32);
                        emission.push((face, fuv));
                    }
                    super::particle_hair::stage_curves_asset(
                        file,
                        scene,
                        owner_key,
                        material,
                        owner,
                        curve_shape,
                        &emit_mesh,
                        &source,
                        &positions,
                        &radii,
                        &offsets,
                        &emission,
                        &[],
                    );
                }
                continue;
            }

            if !matches!(ren_as, PART_DRAW_OB | PART_DRAW_GR) {
                continue;
            }
            let whole = draw & PART_DRAW_WHOLE_GR != 0;
            let use_count = draw & PART_DRAW_COUNT_GR != 0 && !whole;
            let collection_offset = instance_collection(part).map(|v| {
                v.floats::<3>(if v.field("instance_offset").is_some() {
                    "instance_offset"
                } else {
                    "dupli_ofs"
                })
            });
            let is_proto_visible = |old: u64| -> bool {
                by_old
                    .get(&old)
                    .map(|o| !o.hide_render)
                    .or_else(|| file.object(old).map(|o| !o.hide_render))
                    .unwrap_or(false)
            };
            let mut oblist: Vec<u64> = Vec::new();
            if ren_as == PART_DRAW_GR {
                let Some(collection) = instance_collection(part) else {
                    continue;
                };
                let order = collection_order(file, collection.old());
                if order.iter().any(|&(old, _)| old == owner.old) {
                    continue;
                }
                let visible: Vec<u64> = order
                    .iter()
                    .filter(|&&(old, shown)| shown && is_proto_visible(old))
                    .map(|&(old, _)| old)
                    .collect();
                if visible.is_empty() {
                    continue;
                }
                if use_count {
                    let mut weights = part.list(instance_weights_field(part)).peekable();
                    if weights.peek().is_none() {
                        oblist.extend_from_slice(&visible);
                    } else {
                        let visible_set: HashSet<u64> = visible.iter().copied().collect();
                        let cache: Vec<u64> = order.iter().map(|&(old, _)| old).collect();
                        for weight in weights {
                            let pointer = weight.ptr("ob");
                            let old = if pointer != 0 {
                                pointer
                            } else {
                                usize::try_from(weight.int("index"))
                                    .ok()
                                    .and_then(|i| cache.get(i).copied())
                                    .unwrap_or(0)
                            };
                            let count = weight.int("count");
                            if old == 0 || count <= 0 || !visible_set.contains(&old) {
                                continue;
                            }
                            let count = usize::try_from(count)?;
                            for _ in 0..count {
                                oblist.push(old);
                            }
                        }
                    }
                } else {
                    oblist = visible;
                }
            } else {
                let old = instance_object(part);
                if old == 0 || old == owner.old {
                    continue;
                }
                oblist.push(old);
            }
            if oblist.is_empty() {
                continue;
            }
            let mut protos: HashMap<u64, Option<InstanceProto>> = HashMap::new();
            for &old in &oblist {
                protos.entry(old).or_insert_with(|| {
                    load_proto(
                        file,
                        scene,
                        key,
                        &by_old,
                        nodes.worlds,
                        old,
                        remaining,
                        reused_nonempty,
                    )
                });
            }
            if protos.values().all(Option::is_none) {
                continue;
            }
            let psys_seed = system.int("seed");
            let mut rng = Rng::new_srandom(31415926u32.wrapping_add(psys_seed as u32));
            let scope = super::super::key(owner_key, b"psys", modifier.old);
            let owner_emitted = dupli_order.entry(owner.old).or_default();

            let childtype = part.int("childtype");
            let raw_child = if childtype == 0 {
                0
            } else {
                render_child_percent(part).max(0)
            };
            let child_num = if use_simplify {
                (simplify_child * raw_child as f32).max(0.0) as usize
            } else {
                usize::try_from(raw_child).unwrap_or(0)
            };

            if kind == PART_EMITTER {
                let (emit_mesh, _) = resolve_emitter_mesh(
                    file,
                    owner,
                    &source,
                    modifier.old,
                    use_mod_stack,
                    frame,
                    remaining,
                    nodes,
                );
                let states = super::particle_sim::evaluate_emitter(
                    file,
                    Some(dir),
                    owner,
                    system,
                    part,
                    &emit_mesh,
                    emitter,
                    nodes.worlds,
                    frame,
                );
                if states.is_empty() {
                    continue;
                }
                let part_flag = part.int("flag");
                let has_simple_children = childtype == 1 && child_num > 0;
                let draw_parent = !has_simple_children || (draw & PART_DRAW_PARENT != 0);
                if draw_parent {
                    for st in &states {
                        if st.unexist || !visible_state(st.alive, part_flag) || !st.co.is_finite() {
                            continue;
                        }
                        let mut pamat = Mat4::from_quat(st.rot);
                        pamat.w_axis = Vec4::new(st.co.x, st.co.y, st.co.z, 1.);
                        emit_picked_instance(
                            scene,
                            scope,
                            st.index,
                            pamat,
                            st.size,
                            1.0,
                            draw,
                            whole,
                            collection_offset,
                            &oblist,
                            &protos,
                            &mut rng,
                            owner_emitted,
                        )?;
                    }
                }
                if has_simple_children {
                    let child_seed = if system.field("child_seed").is_some() {
                        system.int("child_seed")
                    } else {
                        0
                    };
                    let mut crng = Rng::new_srandom(
                        31415926u32
                            .wrapping_add(psys_seed as u32)
                            .wrapping_add(child_seed as u32),
                    );
                    let childrad = if part.field("childrad").is_some() {
                        part.float("childrad")
                    } else {
                        0.2
                    };
                    let childflat = if part.field("childflat").is_some() {
                        part.float("childflat")
                    } else {
                        0.0
                    };
                    let childsize = if part.field("childsize").is_some() {
                        part.float("childsize")
                    } else {
                        1.0
                    };
                    let childrandsize = if part.field("childrandsize").is_some() {
                        part.float("childrandsize")
                    } else {
                        0.0
                    };
                    let parent_n = states.len();
                    let mut ci = 0usize;
                    for _ in 0..child_num {
                        for st in &states {
                            let mut off = sphere_sample(&mut crng) * childrad;
                            let child_index = ci;
                            ci += 1;
                            if st.unexist
                                || !visible_state(st.alive, part_flag)
                                || !st.co.is_finite()
                            {
                                continue;
                            }
                            off.x *= childflat;
                            let cpos = st.co + st.rot * off;
                            let mut csize = st.size * childsize;
                            if childrandsize != 0.0 {
                                csize *= 1.0
                                    - childrandsize
                                        * psys_frand(psys_seed, (child_index + 26) as u32);
                            }
                            let mut pamat = Mat4::from_quat(st.rot);
                            pamat.w_axis = Vec4::new(cpos.x, cpos.y, cpos.z, 1.);
                            emit_picked_instance(
                                scene,
                                scope,
                                parent_n + child_index,
                                pamat,
                                csize,
                                1.0,
                                draw,
                                whole,
                                collection_offset,
                                &oblist,
                                &protos,
                                &mut rng,
                                owner_emitted,
                            )?;
                        }
                    }
                }
                continue;
            }

            // PART_HAIR with OBJECT or COLLECTION instancing.
            let saved_totpart = if system.ptr("particles") != 0 {
                usize::try_from(system.int("totpart").max(0)).unwrap_or(0)
            } else {
                0
            };
            let totpart = if saved_totpart > 0 {
                saved_totpart
            } else {
                usize::try_from(part.int("totpart").max(0)).unwrap_or(0)
            };
            if totpart == 0 {
                continue;
            }
            let has_prior_mods = owner
                .modifiers
                .iter()
                .take_while(|m| m.old != modifier.old)
                .any(|m| {
                    m.show_render && !matches!(m.kind.as_str(), "COLLISION" | "PARTICLE_SYSTEM")
                });
            let has_children = childtype != 0 && child_num > 0;
            let has_shape_keys = file.get(owner.data).is_some_and(|d| d.ptr("key") != 0);
            if saved_totpart == 0
                || has_prior_mods
                || has_children
                || has_shape_keys
                || part.int("from") != 1
            {
                let (emit_mesh, deformed_only) = resolve_emitter_mesh(
                    file,
                    owner,
                    &source,
                    modifier.old,
                    use_mod_stack,
                    frame,
                    remaining,
                    nodes,
                );
                let obmat_rot = [
                    emitter.x_axis.truncate().to_array(),
                    emitter.y_axis.truncate().to_array(),
                    emitter.z_axis.truncate().to_array(),
                ];
                let obmat_inv = inverse.to_cols_array_2d();
                let Some(strands) = ba_data_abi::blend::hair::particle_strands_with_options(
                    mv,
                    &emit_mesh,
                    &source,
                    deformed_only,
                    ba_data_abi::blend::hair::HairEvalOptions {
                        simplify_child,
                        use_simplify,
                        use_render_params: true,
                        obmat_rot: &obmat_rot,
                        obmat_inv: Some(&obmat_inv),
                        frame: Some(frame),
                        tex_sampler: None,
                        for_dupli: true,
                    },
                ) else {
                    continue;
                };
                let rotmode = part.int("rotmode");
                let curves = strands.offsets.len().saturating_sub(1);
                for curve_idx in 0..curves {
                    let Some(&ds) = strands.dupli.get(curve_idx) else {
                        continue;
                    };
                    if !ds.size.is_finite() {
                        continue;
                    }
                    let start_k = strands.offsets[curve_idx] as usize;
                    let end_k = strands.offsets[curve_idx + 1] as usize;
                    if end_k <= start_k + 1 {
                        continue;
                    }
                    let root = emitter.transform_point3(Vec3::from(strands.positions[start_k]));
                    let tip = emitter.transform_point3(Vec3::from(strands.positions[end_k - 1]));
                    let delta = tip - root;
                    let length = delta.length();
                    if !length.is_finite() || length <= f32::EPSILON {
                        continue;
                    }
                    let vec = delta / length;
                    let mut pamat = if rotmode == PART_ROT_VEL {
                        let local_normal = emit_mesh
                            .face_verts(ds.parent_face)
                            .and_then(|verts| {
                                face_normal(&emit_mesh, ds.parent_face, &ds.parent_fuv)
                                    .or_else(|| polygon_normal(&emit_mesh.positions, verts))
                            })
                            .unwrap_or(Vec3::Z);
                        let mut nor = emitter
                            .transform_vector3(local_normal)
                            .try_normalize()
                            .unwrap_or(Vec3::Z);
                        if nor.dot(vec).abs() > 0.999_999 {
                            nor = if Vec3::X.dot(vec).abs() > 0.999_999 {
                                Vec3::new(0., 1., 0.)
                            } else {
                                Vec3::new(1., 0., 0.)
                            };
                        }
                        let Some(mut side) = nor.cross(vec).try_normalize() else {
                            continue;
                        };
                        let mut phasefac = part.float("phasefac");
                        if part.float("randphasefac") != 0. {
                            phasefac += part.float("randphasefac")
                                * psys_frand(psys_seed, ds.parent_index as u32 + 20);
                        }
                        if phasefac != 0. {
                            side =
                                Quat::from_axis_angle(vec, phasefac * std::f32::consts::PI) * side;
                        }
                        let Some(nor) = vec.cross(side).try_normalize() else {
                            continue;
                        };
                        Mat4::from_cols(
                            Vec4::new(vec.x, vec.y, vec.z, 0.),
                            Vec4::new(side.x, side.y, side.z, 0.),
                            Vec4::new(nor.x, nor.y, nor.z, 0.),
                            Vec4::new(root.x, root.y, root.z, 1.),
                        )
                    } else {
                        let q = hair_birth_rotation(
                            &emit_mesh,
                            ds.parent_face,
                            &ds.parent_fuv,
                            part,
                            &emitter,
                            ds.parent_index,
                            psys_seed,
                        )
                        .unwrap_or(Quat::IDENTITY);
                        let mut m = Mat4::from_quat(q);
                        m.w_axis = Vec4::new(root.x, root.y, root.z, 1.);
                        m
                    };
                    pamat.w_axis.w = 1.;
                    emit_picked_instance(
                        scene,
                        scope,
                        ds.particle_index,
                        pamat,
                        ds.size,
                        length,
                        draw,
                        whole,
                        collection_offset,
                        &oblist,
                        &protos,
                        &mut rng,
                        owner_emitted,
                    )?;
                }
                continue;
            }

            let emitter_mesh =
                match super::emitter_mesh(file, &source, owner, modifier.old, remaining) {
                    Ok(mesh) => mesh,
                    Err(_) => source.clone(),
                };
            let distribution = if use_mod_stack {
                &emitter_mesh
            } else {
                &source
            };
            let faces = distribution_faces(part, distribution, totpart, psys_seed);
            let mut records = system.array("particles");
            for index in 0..totpart {
                let pa = records
                    .next()
                    .filter(|v| v.ty() == "ParticleData")
                    .context("invalid particle records")?;
                if pa.int("flag") & 1 != 0 {
                    continue;
                }
                let size = pa.float("size");
                if !size.is_finite() {
                    continue;
                }
                let Some((pamat, path_scale)) = hair_particle_world(
                    pa,
                    &emitter_mesh,
                    part,
                    &emitter,
                    faces.as_ref().and_then(|f| f.get(index).copied()),
                    index,
                    psys_seed,
                ) else {
                    continue;
                };
                emit_picked_instance(
                    scene,
                    scope,
                    index,
                    pamat,
                    size,
                    path_scale,
                    draw,
                    whole,
                    collection_offset,
                    &oblist,
                    &protos,
                    &mut rng,
                    owner_emitted,
                )?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vec_to_quat_matches_blender_default_axis_basis() {
        let q = vec_to_quat(Vec3::new(-1., 0., 0.), 1, 2);
        let got = [q.w, q.x, q.y, q.z];
        let want = [
            std::f32::consts::FRAC_1_SQRT_2,
            0.,
            0.,
            -std::f32::consts::FRAC_1_SQRT_2,
        ];
        for (a, b) in got.into_iter().zip(want) {
            assert!((a - b).abs() < 1e-5, "{got:?} vs {want:?}");
        }
    }

    #[test]
    fn instance_matrix_matches_blender_object_scale_and_rotation() {
        let proto = Prototype {
            mesh: RenderMesh::default(),
            world: Mat4::from_cols_array(&[
                0.8091, 0., 0., 0., 0., 0.8091, 0., 0., 0., 0., 0.8091, 0., 36., 0.04, -24.95, 1.,
            ]),
            translation: Vec3::new(36., 0.04, -24.95),
            track: 1,
            up: 2,
        };
        let mut pamat = Mat4::IDENTITY;
        pamat.w_axis = Vec4::new(-3.4756, 37.4851, 13.4474, 1.);
        let m = place_instance(pamat, &proto, 0, 0.03358, 1., None);
        let t = m.w_axis.truncate();
        assert!((t - Vec3::new(-3.4756, 37.4851, 13.4474)).length() < 1e-4);
        let scale = m.x_axis.truncate().length();
        assert!((scale - 0.8091 * 0.03358).abs() < 1e-5);
        let q = m.to_scale_rotation_translation().1;
        assert!((q.w.abs() - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-4);
        assert!((q.z.abs() - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-4);
        // Global object coordinates add the object's world translation.
        let global = place_instance(pamat, &proto, PART_DRAW_GLOBAL_OB, 0.03358, 1., None);
        let gt = global.w_axis.truncate();
        assert!((gt - (t + proto.translation)).length() < 1e-4);
    }

    #[test]
    fn hair_emitter_lowers_stored_strands() -> Result<()> {
        let bytes = include_bytes!("../../../../blood/ba-blend/testdata/surfaces.blend");
        let file = Blend::parse(bytes)?;
        let emitter = file
            .objects()
            .find(|o| o.name == "Emitter")
            .context("emitter")?;
        let source = file.mesh(emitter.data)?;
        let modifier = emitter.modifiers[0].old;
        let mut remaining = 100_000usize;
        let render = lower(
            file.get(modifier).unwrap(),
            &emitter,
            &source,
            &[[1; 16]],
            &mut remaining,
        )?;
        assert_eq!(render.positions.len(), source.positions.len() + 54);
        assert!(render.indices.len() > 12);
        Ok(())
    }
}