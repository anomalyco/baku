//! A particle system emits a second surface, not an edit to the emitter's
//! polygon cage. Merge only after both surfaces are in triangle space.
//!
//! Saved hair paths and saved object/collection particle instances are
//! evaluated from the ParticleSystem/ParticleSettings/ParticleData records
//! stored in the blend. Missing simulation caches are not regenerated and
//! child particles are not synthesized.
use super::{Mesh, RenderMesh, geometry};
use anyhow::{Context, Result, ensure};
use ba_blend::{Blend, Value, scene::Object};
use ba_scene_graph::Id;
use glam::{Mat3, Mat4, Quat, Vec3, Vec4};
use std::collections::HashSet;

const PART_EMITTER: i64 = 0;
const PART_HAIR: i64 = 2;
const PART_DRAW_PATH: i64 = 6;
const PART_DRAW_OB: i64 = 7;
const PART_DRAW_GR: i64 = 8;
const PART_DRAW_GLOBAL_OB: i64 = 1 << 1;
const PART_DRAW_COUNT_GR: i64 = 1 << 6;
const PART_DRAW_ROTATE_OB: i64 = 1 << 7;
const PSYS_GLOBAL_HAIR: i64 = 1 << 1;
const PART_DRAW_RAND_GR: i64 = 1 << 10;
const PART_DRAW_WHOLE_GR: i64 = 1 << 14;
const PART_DRAW_NO_SCALE_OB: i64 = 1 << 16;
const PART_ROT_VEL: i64 = 2;
const PSYS_HAIR_DYNAMICS: i64 = 1 << 2;
const PSYS_DISABLED: i64 = 1 << 13;
const COLLECTION_HIDE_RENDER: i64 = 1 << 3;
const OB_DUPLI_FLAG_RENDER: u8 = 1 << 1;
const MAX_INSTANCES: usize = 1_000_000;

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

fn prototype_ids(file: &Blend<'_>, part: Value<'_>) -> Result<Vec<u64>> {
    let mut ids = Vec::new();
    match part.int("ren_as") {
        PART_DRAW_OB => ids.push(instance_object(part)),
        PART_DRAW_GR => {
            ensure!(
                part.int("draw") & PART_DRAW_COUNT_GR == 0,
                "weighted particle groups"
            );
            collection_members(
                file,
                instance_collection(part).map_or(0, |v| v.old()),
                &mut ids,
                &mut HashSet::new(),
                0,
            )?;
        }
        _ => {}
    }
    Ok(ids)
}

pub(in crate::blend_bridge) fn bind(file: &Blend<'_>, objects: &mut [Object]) {
    let mut remaining = 16_384usize;
    for object in objects {
        let mut active = object
            .modifiers
            .iter()
            .filter(|m| m.show_render && m.kind != "COLLISION");
        let Some(m) = active.next() else {
            continue;
        };
        if m.kind != "PARTICLE_SYSTEM" || active.next().is_some() {
            continue;
        }
        let Some(part) = file
            .get(m.old)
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
        let mut materials: HashSet<_> = object.material_slots.iter().map(|s| s.material).collect();
        if materials.is_empty() {
            materials.insert(0);
            object.material_slots.push(ba_blend::scene::MaterialSlot {
                index: 0,
                material: 0,
                name: String::new(),
                linked_to_object: true,
            });
        }
        for id in ids {
            if remaining == 0 {
                return;
            }
            remaining -= 1;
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
                    if remaining == 0 {
                        return;
                    }
                    remaining -= 1;
                    object.material_slots.push(ba_blend::scene::MaterialSlot {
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

pub(super) fn lower(
    modifier: Value<'_>,
    owner: &Object,
    source: &Mesh,
    slots: &[Id],
    remaining: &mut usize,
) -> Result<RenderMesh> {
    ensure!(source.colors.is_empty(), "particle emitter color domain");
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
    if part.int("type") == PART_HAIR && part.int("ren_as") == PART_DRAW_PATH {
        let hair = ba_blend::strands::particle_paths(modifier, source, remaining)
            .context("unsupported hair paths")?;
        let hair = geometry::lower_owned(hair, slots.to_vec())?;
        append(&mut mesh, &hair, Mat4::IDENTITY)?;
    } else {
        ensure!(
            matches!(part.int("type"), PART_HAIR | PART_EMITTER)
                && matches!(part.int("ren_as"), PART_DRAW_GR | PART_DRAW_OB),
            "unsupported particle render mode"
        );
        particle_instances(owner, system, part, source, &mut mesh, remaining)?;
    }
    Ok(mesh)
}

fn append(mesh: &mut RenderMesh, extra: &RenderMesh, matrix: Mat4) -> Result<()> {
    let start = u32::try_from(mesh.positions.len())?;
    ensure!(
        mesh.positions.len() + extra.positions.len() <= super::MAX_CORNERS
            && mesh.indices.len() + extra.indices.len() <= super::MAX_CORNERS / 3,
        "particle mesh limit"
    );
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

fn particle_face(pa: Value<'_>, mesh: &Mesh) -> Option<usize> {
    let face = match pa.int("num_dmcache") {
        -1 | -2 => pa.int("num"),
        i => i,
    };
    usize::try_from(face)
        .ok()
        .filter(|&f| f < mesh.face_count())
}

/// Convert a stored HairKey path from face-local coordinates to a path in
/// the emitter's object space.
fn hair_points(pa: Value<'_>, mesh: &Mesh) -> Option<Vec<[f32; 3]>> {
    let face = particle_face(pa, mesh)?;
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
    if !(2..=4096).contains(&count) {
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
    depth: usize,
) -> Result<()> {
    if depth >= 8 || collection == 0 || !seen.insert(collection) {
        return Ok(());
    }
    let Some(coll) = file
        .get(collection)
        .filter(|v| matches!(v.ty(), "Collection" | "Group"))
    else {
        return Ok(());
    };
    if coll.int("flag") & COLLECTION_HIDE_RENDER != 0 {
        return Ok(());
    }
    for link in coll.list("gobject") {
        ensure!(seen.len() < 16384, "particle collection limit");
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
    for child in children {
        collection_members(file, child, out, seen, depth + 1)?;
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
        if !base.colors.is_empty() {
            return None;
        }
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
fn vec_to_quat(vec: Vec3, track: i16, upflag: i16) -> Quat {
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

fn instance_basis(proto: &Prototype, draw: i64) -> Mat4 {
    let scale = Vec3::new(
        proto.world.x_axis.truncate().length(),
        proto.world.y_axis.truncate().length(),
        proto.world.z_axis.truncate().length(),
    );
    let mut obmat = proto.world;
    obmat.w_axis = Vec4::new(0., 0., 0., 1.);
    if draw & PART_DRAW_ROTATE_OB == 0 {
        let mut basis = Mat4::from_quat(vec_to_quat(Vec3::new(-1., 0., 0.), proto.track, proto.up));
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
    let factor = size * path_scale;
    let mut matrix = if draw & PART_DRAW_WHOLE_GR != 0 && collection_offset.is_some() {
        let offset = collection_offset.unwrap_or([0.; 3]);
        let mut member = proto.world;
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
        let mut tmat = pamat * instance_basis(proto, draw);
        tmat.x_axis *= factor;
        tmat.y_axis *= factor;
        tmat.z_axis *= factor;
        tmat.w_axis.w = 1.;
        if draw & PART_DRAW_GLOBAL_OB != 0 {
            let t = proto.translation;
            tmat.w_axis.x += t.x;
            tmat.w_axis.y += t.y;
            tmat.w_axis.z += t.z;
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

fn hair_particle_world(
    pa: Value<'_>,
    source: &Mesh,
    part: Value<'_>,
    emitter: &Mat4,
) -> Option<(Mat4, f32)> {
    let path = hair_points(pa, source)?;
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
        let face = particle_face(pa, source)?;
        let verts = source.face_verts(face)?;
        let local_normal = polygon_normal(&source.positions, verts)?;
        let normal_matrix = emitter.inverse().transpose();
        let mut nor = (normal_matrix * local_normal.extend(0.)).truncate();
        nor = nor.try_normalize()?;
        if nor.dot(vec).abs() > 0.999_999 {
            nor = if Vec3::X.dot(vec).abs() > 0.999_999 {
                Vec3::new(0., 1., 0.)
            } else {
                Vec3::new(1., 0., 0.)
            };
        }
        let mut side = nor.cross(vec).try_normalize()?;
        if part.float("phasefac") != 0. {
            let phase = part.float("phasefac") * std::f32::consts::PI;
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
        let rot = pa.floats::<4>("state.rot");
        let q = normalize_state_quat(rot)?;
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
    let count = usize::try_from(system.int("totpart"))?;
    ensure!(
        count <= MAX_INSTANCES
            && system.int("flag") & (PSYS_DISABLED | PSYS_HAIR_DYNAMICS) == 0
            && system.int("totchild") == 0
            && part.int("childtype") == 0,
        "unsupported particle system"
    );
    if kind == PART_HAIR {
        ensure!(
            part.int("from") == 1
                && system.int("flag") & PSYS_GLOBAL_HAIR == 0
                && source
                    .face_offsets
                    .windows(2)
                    .all(|w| matches!(w[1] - w[0], 3 | 4)),
            "hair instances require local triangle or quad face emission"
        );
    }
    super::charge(remaining, count)?;
    let emitter = Mat4::from_cols_array_2d(&owner.matrix_world);
    let inverse = emitter.inverse();
    ensure!(
        inverse.is_finite() && file.object_world(owner.old).is_some(),
        "unsupported animated particle emitter"
    );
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
        prototypes.push(
            Prototype::new(file, old, owner, &mesh.slots, remaining)
                .context("unsupported particle prototype")?,
        );
    }
    ensure!(!prototypes.is_empty(), "missing particle prototypes");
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
    let mut records = system.array("particles");
    for particle_index in 0..count {
        let pa = records
            .next()
            .filter(|v| v.ty() == "ParticleData")
            .context("invalid particle records")?;
        // PARS_NO_DISP is a viewport-only thinning mask. Render
        // omission is PARS_UNEXIST plus the saved lifecycle policy.
        if pa.int("flag") & 1 != 0
            || (kind == PART_EMITTER && !visible_state(pa.int("alive"), part.int("flag")))
        {
            continue;
        }
        let size = pa.float("size");
        if !size.is_finite() || size <= 0. {
            continue;
        }
        let (pamat, path_scale) = if kind == PART_HAIR {
            super::charge(remaining, usize::try_from(pa.int("totkey"))?)?;
            hair_particle_world(pa, source, part, &emitter)
                .context("missing particle hair transform")?
        } else {
            let co = pa.floats::<3>("state.co");
            let rot = pa.floats::<4>("state.rot");
            if !co.iter().all(|v| v.is_finite()) {
                continue;
            }
            let Some(q) = normalize_state_quat(rot) else {
                continue;
            };
            let mut m = Mat4::from_quat(q);
            m.w_axis = Vec4::new(co[0], co[1], co[2], 1.);
            (m, 1.0)
        };
        let whole = draw & PART_DRAW_WHOLE_GR != 0;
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
            let count = prototypes.len();
            let pick = if draw & PART_DRAW_RAND_GR != 0 {
                draw_int(&mut random) as usize % count
            } else {
                particle_index % count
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
        let bytes = include_bytes!("../../../ba-blend/tests/surfaces.blend");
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
