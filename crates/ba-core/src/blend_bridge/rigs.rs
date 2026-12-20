//! Bind each armature once per import, then evaluate its pose and skins at
//! the saved sample. The CPU backend avoids a GPU context and readback for
//! an import whose result must immediately be available to the BSG1 writer.
use ba_anim::rig::Rig;
use ba_blend::{
    Blend,
    library::resolve_file_libraries,
    mesh::Mesh,
    scene::{Object, ObjectType},
};
use ba_geonodes_gpu::{AnimatedRig, Engine};
use glam::Mat4;
use std::{
    collections::{BTreeMap, HashMap},
    path::Path,
};

pub(super) struct Pose {
    pub world: Mat4,
    pub bones: HashMap<String, (Mat4, f32)>,
}

#[derive(Default)]
pub(super) struct Sample {
    pub skins: HashMap<u64, Vec<[f32; 3]>>,
    pub poses: HashMap<u64, Pose>,
    pub linked: BTreeMap<u64, Mesh>,
}

pub(super) fn evaluate(file: &Blend<'_>, dir: &Path, objects: &[Object], frame: f32) -> Sample {
    let mut sample = evaluate_pose(file, dir, objects, frame);
    super::eval::cache_geometry::stage(file, dir, objects, frame, &mut sample.skins);
    sample
}

// Shutter samples only consume armature skins. Keep disk cache I/O in
// the saved-frame evaluation, outside this per-sample hot path.
pub(super) fn evaluate_pose(
    file: &Blend<'_>,
    dir: &Path,
    objects: &[Object],
    frame: f32,
) -> Sample {
    let mut sample = Sample::default();
    super::eval::nonmesh::collect(file, objects, &mut sample.linked);
    for mesh in sample.linked.values_mut() {
        if mesh.sharp_edge.contains(&true)
            && file
                .get(mesh.old)
                .is_some_and(|v| v.ty() == "Object" && v.int("type") == 1)
        {
            super::eval::cap_geometry::split(mesh);
        }
    }
    let mut groups = BTreeMap::<u64, Vec<&Object>>::new();
    for o in objects {
        // A rig can drive an entire hierarchy via a bone target on an
        // object constraint, without having any skin or parent binding.
        if let Some(v) = file.get(o.old)
            && v.ptr("constraints.first") != 0
        {
            for constraint in v.list("constraints") {
                if let Some(data) = constraint.follow("data")
                    && !data.string("subtarget").is_empty()
                    && data.ptr("tar") != 0
                {
                    groups.entry(data.ptr("tar")).or_default();
                }
            }
        }
        if o.ty != ObjectType::Mesh {
            continue;
        }
        if let Some(v) = file.get(o.old)
            && v.int("partype") & 15 == 7
            && !v.string("parsubstr").is_empty()
        {
            groups.entry(o.parent_old).or_default();
        }
        let Some(first) = o.modifiers.iter().find(|m| m.show_render) else {
            continue;
        };
        if first.kind != "ARMATURE"
            || o.modifiers.iter().filter(|m| m.kind == "ARMATURE").count() != 1
        {
            continue;
        }
        if let Some(target) = first.target
            && file
                .get(first.old)
                .is_some_and(|m| m.int("deformflag") & 3 == 1)
        {
            groups.entry(target).or_default().push(o);
        }
    }
    if groups.is_empty() || !frame.is_finite() {
        return sample;
    }
    let by_old: HashMap<_, _> = objects.iter().map(|o| (o.old, o)).collect();
    let mut names = HashMap::new();
    for o in objects {
        *names.entry(&o.name).or_insert(0) += 1;
    }
    let unique = |o: &Object| !o.name.is_empty() && names.get(&o.name) == Some(&1);
    let linked = file
        .libraries()
        .next()
        .and_then(|_| resolve_file_libraries(file, dir));
    let engine = Engine::cpu();
    // Rig::read materializes a separate basis and key deltas per skinned
    // object, even for linked users of one cage. Account before binding.
    let mut remaining = 8_000_000usize;
    for (id, users) in groups {
        let Some(&arm) = by_old.get(&id) else {
            continue;
        };
        if !unique(arm) || arm.ty != ObjectType::Armature {
            continue;
        }
        let cost = users.iter().try_fold(0usize, |sum, o| {
            if !unique(o) {
                return None;
            }
            let mut data = file.get(o.data)?;
            if data.ty() == "ID" {
                let (graph, files) = linked.as_ref()?;
                let loc = graph.id(0, o.data)?.original.as_ref()?;
                data = files.get(loc.file)?.get(loc.old)?;
            }
            let n = usize::try_from(data.int("verts_num").max(data.int("totvert"))).ok()?;
            let corners = usize::try_from(data.int("corners_num").max(data.int("totloop"))).ok()?;
            let keys =
                usize::try_from(data.follow("key").map_or(0, |key| key.int("totkey"))).ok()?;
            sum.checked_add(corners.max(n.checked_mul(keys.checked_add(1)?)?))
        });
        let bind = |meshes: &[&str]| match &linked {
            Some((graph, files)) => Rig::read_linked(graph, files, &arm.name, meshes),
            None => Rig::read(file, &arm.name, meshes),
        };
        // An unsupported skin must not suppress pose evaluation for
        // bone-parented leaf objects.
        let skinned = cost
            .and_then(|n| remaining.checked_sub(n))
            .and_then(|left| {
                if users.is_empty() {
                    return None;
                }
                let names: Vec<_> = users.iter().map(|o| o.name.as_str()).collect();
                let rig = bind(&names).ok()?;
                remaining = left;
                Some(rig)
            });
        let Some(rig) = skinned.or_else(|| bind(&[]).ok()) else {
            continue;
        };
        let Ok(mut player) = AnimatedRig::prepare(&engine, rig) else {
            continue;
        };
        let Ok((pose, meshes)) = player.evaluate(frame) else {
            continue;
        };
        let bones = player
            .rig()
            .pose()
            .armature()
            .bones
            .iter()
            .zip(pose.bones)
            .map(|(b, m)| (b.name.clone(), (m, b.length)))
            .collect();
        sample.poses.insert(
            id,
            Pose {
                world: pose.world,
                bones,
            },
        );
        for (user, mesh) in users.iter().zip(meshes) {
            let Ok(points) = mesh.positions.cpu() else {
                continue;
            };
            if !points.iter().all(|p| p.is_finite()) {
                continue;
            }
            if let Some((graph, files)) = &linked
                && file.get(user.data).is_some_and(|v| v.ty() == "ID")
                && let Some(loc) = graph.id(0, user.data).and_then(|p| p.original.as_ref())
                && let Ok(mut cage) = files[loc.file].mesh(loc.old)
            {
                cage.old = user.data;
                sample.linked.insert(user.data, cage);
            }
            sample.skins.insert(
                user.old,
                points.iter().map(|p| p.truncate().to_array()).collect(),
            );
        }
    }
    sample
}
