//! Bind each armature once per import, then evaluate its pose and skins at
//! the saved sample. The CPU backend avoids a GPU context and readback for
//! an import whose result must immediately be available to the BSG1 writer.
use anyhow::{Context, Result, ensure};
use ba_anim::rig::Rig;
use ba_blend::{
    Blend, Value,
    library::resolve_file_libraries,
    mesh::Mesh,
    scene::{Object, ObjectType},
};
use ba_geonodes_gpu::{AnimatedRig, Armature, Engine, Mesh as Cage, Topology};
use glam::{Mat4, Vec3};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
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
            let mut points: Vec<[f32; 3]> =
                points.iter().map(|p| p.truncate().to_array()).collect();
            // Lattices that follow this rig deform with its evaluated pose.
            // A skin that cannot go through all of them is not published.
            let mut lattices = super::eval::lattice_geometry::following(file, user).peekable();
            if lattices.peek().is_some() {
                let world = |old: u64| {
                    by_old
                        .get(&old)
                        .map(|o| Mat4::from_cols_array_2d(&o.matrix_world))
                };
                let cage = file.mesh(user.data).ok();
                let deformed = cage.is_some_and(|cage| {
                    lattices.all(|m| {
                        super::eval::lattice_geometry::posed(
                            file,
                            user,
                            m.old,
                            &cage,
                            &mut points,
                            (id, &sample.poses[&id]),
                            world,
                        )
                        .is_some()
                    })
                });
                if !deformed {
                    continue;
                }
            }
            if let Some((graph, files)) = &linked
                && file.get(user.data).is_some_and(|v| v.ty() == "ID")
                && let Some(loc) = graph.id(0, user.data).and_then(|p| p.original.as_ref())
                && let Ok(mut cage) = files[loc.file].mesh(loc.old)
            {
                cage.old = user.data;
                sample.linked.insert(user.data, cage);
            }
            sample.skins.insert(user.old, points);
        }
    }
    sample
}

/// Work `skin_generated` spends binding the object: its base mesh and every
/// shape key are read, as for the skins of `evaluate_pose`.
pub(super) fn generated_skin_cost(file: &Blend<'_>, object: &Object) -> Result<usize> {
    let data = file
        .get(object.data)
        .filter(|v| v.ty() == "Mesh")
        .context("unsupported skinned mesh")?;
    let count = |new: &str, old: &str| usize::try_from(data.int(new).max(data.int(old))).ok();
    let verts = count("verts_num", "totvert").context("vertex count")?;
    let corners = count("corners_num", "totloop").context("corner count")?;
    let keys = usize::try_from(data.follow("key").map_or(0, |key| key.int("totkey")))
        .ok()
        .context("shape key count")?;
    Ok(corners.max(verts.saturating_mul(keys.saturating_add(1))))
}

/// Whether an enabled driver of `object` can change where the rig puts it.
/// Only visibility flags and material slots are known not to; the pose
/// drivers of the armature itself (`posed`) are the ones the rig runs.
fn driven(object: Value<'_>, posed: bool) -> bool {
    const FCURVE_MUTED: i64 = 1 << 4;
    const FCURVE_DISABLED: i64 = 1 << 10;
    object.follow("adt").is_some_and(|adt| {
        adt.list("drivers").any(|curve| {
            let path = curve.string("rna_path");
            curve.int("flag") & (FCURVE_MUTED | FCURVE_DISABLED) == 0
                && !["hide_", "material_slots", "active_material"]
                    .iter()
                    .any(|harmless| path.starts_with(harmless))
                && !(posed && path.starts_with("pose.bones["))
        })
    })
}

/// Deform a mesh generated earlier in the object's stack with its armature
/// modifier at the saved frame. The base mesh skin of `evaluate` cannot be
/// reused: the generated vertices carry their own weights.
pub(super) fn skin_generated(
    file: &Blend<'_>,
    object: &Object,
    modifier: &ba_blend::scene::ModifierSummary,
    mesh: &Mesh,
) -> Result<Vec<[f32; 3]>> {
    ensure!(file.libraries().next().is_none(), "linked rig");
    ensure!(
        object
            .modifiers
            .iter()
            .filter(|m| m.kind == "ARMATURE")
            .count()
            == 1,
        "several armature modifiers"
    );
    let raw = file
        .get(modifier.old)
        .context("missing armature modifier")?;
    ensure!(
        raw.int("deformflag") & 3 == 1,
        "unsupported armature binding"
    );
    let target = modifier
        .target
        .context("armature modifier without target")?;
    let objects: Vec<Object> = file.objects().collect();
    let unique = |name: &str| objects.iter().filter(|o| o.name == name).count() == 1;
    let arm = objects
        .iter()
        .find(|o| o.old == target && o.ty == ObjectType::Armature)
        .context("missing armature")?;
    ensure!(
        unique(&arm.name) && unique(&object.name),
        "ambiguous rig names"
    );
    let scene = file
        .ids("GLOB")
        .next()
        .and_then(|v| v.follow("curscene"))
        .filter(|v| v.ty() == "Scene")
        .or_else(|| file.ids("SC").next())
        .context("missing scene")?;
    let frame = scene.int("r.cfra") as i32 as f32 + scene.float("r.subframe");
    // Blender looks the mask group up on the mesh being deformed, which the
    // binding below does not see.
    ensure!(
        raw.string("defgrp_name").is_empty(),
        "unsupported generated skin mask"
    );
    // Everything whose transform or pose reaches the skin: the mesh and the
    // armature, the parent of each object reached, and whatever a bone
    // constraint of a reached armature aims at. The rig places all of them
    // by their own channels and object parents, so constraints, vertex and
    // bone parents and curve paths on any of them are declined (an object
    // constraint's own targets then never matter). So are drivers: the rig
    // runs none but the armature's own pose drivers, a stored channel is
    // the driver's value at the saved frame only, and the frame evaluated
    // can be another. A mesh parented as a skeleton also gets a deform
    // modifier before its own.
    let mut reached = HashSet::new();
    let mut pending = vec![object.old, arm.old];
    while let Some(old) = pending.pop() {
        if old == 0 || !reached.insert(old) {
            continue;
        }
        let value = file
            .get(old)
            .filter(|value| value.ty() == "Object")
            .context("missing object in the skin's dependencies")?;
        let parent = value.follow("parent");
        ensure!(
            (value.ptr("parent") == 0 || parent.is_some_and(|p| p.ty() == "Object"))
                && parent.is_none_or(|p| {
                    let kind = value.int("partype") & 15;
                    (kind == 0 || (kind == 4 && old != object.old)) && p.int("type") != 2
                })
                && !value
                    .list("constraints")
                    .any(super::eval::lattice_geometry::constrains)
                && !driven(value, old == arm.old),
            "unsupported generated skin space"
        );
        pending.push(value.ptr("parent"));
        for data in value
            .follow("pose")
            .into_iter()
            .flat_map(|pose| pose.list("chanbase"))
            .flat_map(|channel| channel.list("constraints"))
            .filter_map(|constraint| constraint.follow("data"))
        {
            pending.extend([data.ptr("tar"), data.ptr("poletar")]);
            pending.extend(data.list("targets").map(|target| target.ptr("tar")));
        }
    }
    let rig = Rig::read(file, &arm.name, &[&object.name])?;
    let skin = rig.skins().first().context("missing skin")?;
    ensure!(skin.mask.is_none(), "unsupported generated skin mask");
    let positions: Vec<Vec3> = mesh.positions.iter().map(|&p| Vec3::from(p)).collect();
    let weights = rig.bind_weights(0, &mesh.vertex_groups, &mesh.weights, &positions)?;
    let pose = rig.evaluate(frame)?;
    let space = pose.skins.first().context("missing skin frame")?;
    let engine = Engine::cpu();
    let topology = Topology {
        indices: mesh.corner_verts.iter().map(|&i| i as u32).collect(),
        face_offsets: if mesh.corner_verts.is_empty() {
            vec![0]
        } else {
            mesh.face_offsets.iter().map(|&i| i as u32).collect()
        },
    };
    let cage = Cage::new(&engine, &positions, topology, &[])?;
    let armature = Armature {
        bones: vec![Mat4::IDENTITY; rig.palette_rest().len()],
        weights,
        dual_quaternion: skin.dual_quaternion,
    };
    let mut program = armature.prepare_deform(&engine, &cage, &[])?;
    program.bind_rest(rig.palette_rest().iter().copied());
    let deformed = program.run_in_space(
        &engine,
        &space.palette,
        &[],
        space.to_armature,
        space.to_mesh,
    )?;
    let points = deformed.positions.cpu()?;
    ensure!(points.iter().all(|p| p.is_finite()), "non-finite skin");
    Ok(points.iter().map(|p| p.truncate().to_array()).collect())
}
