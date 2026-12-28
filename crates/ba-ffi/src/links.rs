//! C ABI for `ba-links`: generic implicit rods, chains, attached rigid bodies,
//! joints, and layered animated mesh contact.

use crate::{BaStatus, Result, Table, boundary, insert, invalid, pointer, remove, slice, table, with};
use ba_links::Links;

pub type BaLinks = u64;

pub const BA_LINK_WORLD: u32 = ba_links::LINK_WORLD;
pub const BA_LINK_NODE: u32 = ba_links::LINK_NODE;
pub const BA_LINK_BODY: u32 = ba_links::LINK_BODY;
pub const BA_LINK_SURFACE: u32 = ba_links::LINK_SURFACE;

pub const BA_JOINT_POINT: u32 = ba_links::JOINT_POINT;
pub const BA_JOINT_HINGE: u32 = ba_links::JOINT_HINGE;
pub const BA_JOINT_WELD: u32 = ba_links::JOINT_WELD;
pub const BA_JOINT_CONE: u32 = ba_links::JOINT_CONE;

pub type BaLinksRod = ba_links::LinksRod;
pub type BaLinksBody = ba_links::LinksBody;
pub type BaLinksJoint = ba_links::LinksJoint;
pub type BaLinksPair = ba_links::LinksPair;
pub type BaLinksCollider = ba_links::LinksCollider;
pub type BaLinksStep = ba_links::LinksStep;
pub type BaLinksStats = ba_links::LinksStats;

const _: () = assert!(size_of::<BaLinksRod>() == 64);
const _: () = assert!(size_of::<BaLinksBody>() == 80);
const _: () = assert!(size_of::<BaLinksJoint>() == 84);
const _: () = assert!(size_of::<BaLinksPair>() == 16);
const _: () = assert!(size_of::<BaLinksCollider>() == 40);
const _: () = assert!(size_of::<BaLinksStep>() == 40);
const _: () = assert!(size_of::<BaLinksStats>() == 32);

static LINKS: Table<Links> = table();

unsafe fn slice_mut_opt<'a, T>(p: *mut T, n: usize) -> Result<Option<&'a mut [T]>> {
    if p.is_null() {
        if n != 0 {
            return Err(invalid("null output buffer with non-zero count"));
        }
        return Ok(None);
    }
    if n == 0 {
        return Ok(None);
    }
    if n > isize::MAX as usize / size_of::<T>() {
        return Err(invalid("slice size overflow"));
    }
    let nn = pointer(p)?;
    // SAFETY: caller guarantees a writable, aligned, non-aliasing buffer of `n` elements.
    Ok(Some(unsafe { std::slice::from_raw_parts_mut(nn.as_ptr(), n) }))
}

/// Create a new `BaLinks` solver from rest-pose geometry and collider topology.
///
/// # Safety
/// Every non-empty pointer must be valid and aligned for its element count:
/// `nodes` (`node_count * 3` floats), `rods` (`rod_count`), `bodies` (`body_count`),
/// `body_points` (`body_point_count * 3` floats), `joints` (`joint_count`),
/// `colliders` (`collider_count`), `triangles` (`triangle_count * 3` u32s),
/// `face_groups` (`face_group_count` u32s), and `out` must be writable.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn ba_links_new(
    nodes: *const f32,
    node_count: usize,
    rods: *const BaLinksRod,
    rod_count: usize,
    bodies: *const BaLinksBody,
    body_count: usize,
    body_points: *const f32,
    body_point_count: usize,
    joints: *const BaLinksJoint,
    joint_count: usize,
    colliders: *const BaLinksCollider,
    collider_count: usize,
    triangles: *const u32,
    triangle_count: usize,
    face_groups: *const u32,
    face_group_count: usize,
    out: *mut BaLinks,
) -> BaStatus {
    boundary(|| {
        let out = pointer(out)?;
        let nodes = unsafe { slice(nodes.cast::<[f32; 3]>(), node_count)? };
        let rods = unsafe { slice(rods, rod_count)? };
        let bodies = unsafe { slice(bodies, body_count)? };
        let body_points = unsafe { slice(body_points.cast::<[f32; 3]>(), body_point_count)? };
        let joints = unsafe { slice(joints, joint_count)? };
        let colliders = unsafe { slice(colliders, collider_count)? };
        let triangles = unsafe { slice(triangles.cast::<[u32; 3]>(), triangle_count)? };
        let face_groups = unsafe { slice(face_groups, face_group_count)? };
        let sim = Links::new(
            nodes,
            rods,
            bodies,
            body_points,
            joints,
            colliders,
            triangles,
            face_groups,
        )
        .map_err(|e| invalid(&e.to_string()))?;
        let id = insert(&LINKS, sim)?;
        unsafe { out.write(id) };
        Ok(())
    })
}

/// Set node positions (`node_count * 3` floats) and body origin poses
/// (`pose_count * 7` floats: `xyz + xyzw`) at rest, clearing all prior history.
///
/// # Safety
/// `nodes` and `poses` must be readable and aligned for their declared counts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_links_pose(
    links: BaLinks,
    nodes: *const f32,
    node_count: usize,
    poses: *const f32,
    pose_count: usize,
) -> BaStatus {
    boundary(|| {
        let nodes = unsafe { slice(nodes.cast::<[f32; 3]>(), node_count)? };
        let poses = unsafe { slice(poses.cast::<[f32; 7]>(), pose_count)? };
        with(&LINKS, links, |sim| {
            sim.pose(nodes, poses).map_err(|e| invalid(&e.to_string()))
        })
    })
}

/// Set body linear (COM) and angular speeds in world space: `body_count * 6`
/// floats (`vx,vy,vz, wx,wy,wz`) per body. Kinematic bodies are skipped.
///
/// # Safety
/// `speeds` must be readable and aligned for `body_count * 6` floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_links_speed(
    links: BaLinks,
    speeds: *const f32,
    body_count: usize,
) -> BaStatus {
    boundary(|| {
        let speeds = unsafe { slice(speeds.cast::<[f32; 6]>(), body_count)? };
        with(&LINKS, links, |sim| {
            sim.speed(speeds).map_err(|e| invalid(&e.to_string()))
        })
    })
}

/// Replace the named body-body contact pairs (`pair_count` elements).
///
/// # Safety
/// `pairs` must be readable and aligned for `pair_count` `BaLinksPair` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_links_pairs(
    links: BaLinks,
    pairs: *const BaLinksPair,
    pair_count: usize,
) -> BaStatus {
    boundary(|| {
        let pairs = unsafe { slice(pairs, pair_count)? };
        with(&LINKS, links, |sim| {
            sim.set_pairs(pairs).map_err(|e| invalid(&e.to_string()))
        })
    })
}

/// Advance one frame (or solve to static rest when `step->settle != 0`).
///
/// # Safety
/// `step` must point to a readable `BaLinksStep` with `struct_size >= sizeof(BaLinksStep)`.
/// `vertices` (`vertex_count * 3` floats) and `targets` (`target_count * 12` floats,
/// row-major 3×4) must be readable when non-empty. `stats` is NULL or points to a
/// writable `BaLinksStats` with `struct_size >= sizeof(BaLinksStats)` (or `0` to fill).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_links_step(
    links: BaLinks,
    step: *const BaLinksStep,
    vertices: *const f32,
    vertex_count: usize,
    targets: *const f32,
    target_count: usize,
    stats: *mut BaLinksStats,
) -> BaStatus {
    boundary(|| {
        let step_ptr = pointer(step.cast_mut())?;
        let step_size = unsafe { step_ptr.as_ptr().cast::<u32>().read() } as usize;
        if step_size < size_of::<BaLinksStep>() {
            return Err(invalid("BaLinksStep.struct_size is too small"));
        }
        let step_val = unsafe { step_ptr.read() };
        let stats_ptr = if stats.is_null() {
            None
        } else {
            let p = pointer(stats)?;
            let sz = unsafe { p.as_ptr().cast::<u32>().read() } as usize;
            if sz != 0 && sz < size_of::<BaLinksStats>() {
                return Err(invalid("BaLinksStats.struct_size is too small"));
            }
            Some(p)
        };
        let verts = unsafe { slice(vertices.cast::<[f32; 3]>(), vertex_count)? };
        let tgts = unsafe { slice(targets.cast::<[f32; 12]>(), target_count)? };
        let out = with(&LINKS, links, |sim| {
            sim.step(&step_val, verts, tgts)
                .map_err(|e| invalid(&e.to_string()))
        })?;
        if let Some(p) = stats_ptr {
            unsafe { p.write(out) };
        }
        Ok(())
    })
}

/// Read current node positions (`xyz`), node frame quaternions (`xyzw`: `x` across,
/// `y` outward normal, `z` tangent), and body origin poses (`xyz + xyzw`).
/// Any output pointer may be NULL with count 0 to skip it.
///
/// # Safety
/// Non-NULL output pointers must be writable, aligned, and non-aliasing for their counts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_links_read(
    links: BaLinks,
    nodes: *mut f32,
    node_count: usize,
    node_quats: *mut f32,
    quat_count: usize,
    poses: *mut f32,
    pose_count: usize,
) -> BaStatus {
    boundary(|| {
        let nodes = unsafe { slice_mut_opt(nodes.cast::<[f32; 3]>(), node_count)? };
        let quats = unsafe { slice_mut_opt(node_quats.cast::<[f32; 4]>(), quat_count)? };
        let poses = unsafe { slice_mut_opt(poses.cast::<[f32; 7]>(), pose_count)? };
        with(&LINKS, links, |sim| {
            sim.read(nodes, quats, poses)
                .map_err(|e| invalid(&e.to_string()))
        })
    })
}

/// Free a `BaLinks` solver handle.
#[unsafe(no_mangle)]
pub extern "C" fn ba_links_free(links: BaLinks) -> BaStatus {
    boundary(|| remove(&LINKS, links))
}
