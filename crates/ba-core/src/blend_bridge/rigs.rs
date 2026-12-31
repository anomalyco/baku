//! Bind each armature once per import, then evaluate its pose and skins at
//! the saved sample. The CPU backend avoids a GPU context and readback for
//! an import whose result must immediately be available to the BSG1 writer.
use crate::dom::frame_data::{self, BoneMatrices, BoneSampleMap};
use anyhow::{Context, Result, ensure};
use ba_anim::rig::Rig;
use ba_data_abi::blend::{
    Blend,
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
pub(super) struct ObjectNames {
    local: HashMap<String, usize>,
    linked: HashMap<String, usize>,
}

impl ObjectNames {
    pub(super) fn from_file(file: &Blend<'_>) -> Self {
        let mut names = Self::default();
        for value in file.ids("OB") {
            names.add(value.id_name(), value.ptr("id.lib") == 0);
        }
        names
    }

    fn add(&mut self, name: &str, local: bool) {
        let table = if local {
            &mut self.local
        } else {
            &mut self.linked
        };
        *table.entry(name.to_owned()).or_default() += 1;
    }

    /// A local override (id.lib == 0) shadows its linked reference of the same
    /// name; a linked-only ID is unique only when no local ID shares its name.
    pub(super) fn unique(&self, file: &Blend<'_>, name: &str, old: u64) -> bool {
        if name.is_empty() {
            return false;
        }
        let local = file.get(old).is_some_and(|v| v.ptr("id.lib") == 0);
        if local {
            self.local.get(name) == Some(&1)
        } else {
            !self.local.contains_key(name) && self.linked.get(name) == Some(&1)
        }
    }
}

fn apply_bone_overrides(pose: &mut Pose, overrides: &BoneMatrices) {
    for (name, matrix) in overrides {
        if !matrix.is_finite() {
            continue;
        }
        if let Some(entry) = pose.bones.get_mut(name) {
            entry.0 = *matrix;
        } else {
            pose.bones.insert(name.clone(), (*matrix, 0.0));
        }
    }
}

fn stored_bone_override(file: &Blend<'_>, id: u64) -> Option<BoneMatrices> {
    let bytes = file.get(id).and_then(frame_data::actor_bones)?;
    frame_data::decode_actor_bones(bytes).ok()
}

#[derive(Default)]
pub(super) struct Sample {
    pub skins: HashMap<u64, Vec<[f32; 3]>>,
    pub poses: HashMap<u64, Pose>,
    pub linked: BTreeMap<u64, Mesh>,
    pub cache_meshes: HashMap<u64, super::eval::cache_geometry::StagedCache>,
    pub cache_warnings: Vec<String>,
}

pub(super) fn evaluate(file: &Blend<'_>, dir: &Path, objects: &[Object], frame: f32) -> Sample {
    let mut sample = evaluate_pose(file, dir, objects, frame);
    super::eval::cache_geometry::stage(
        file,
        dir,
        objects,
        frame,
        &mut sample.skins,
        &mut sample.cache_meshes,
        &mut sample.cache_warnings,
    );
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
        if let Some(v) = file.get(o.old)
            && v.int("partype") & 15 == 7
            && !v.string("parsubstr").is_empty()
        {
            groups.entry(o.parent_old).or_default();
        }
        if o.ty != ObjectType::Mesh {
            continue;
        }
        for m in o
            .modifiers
            .iter()
            .filter(|m| m.show_render && m.kind == "ARMATURE")
        {
            if let Some(target) = m.target {
                groups.entry(target).or_default();
            }
        }
        let Some(first) = o.modifiers.iter().find(|m| m.show_render) else {
            continue;
        };
        if first.kind != "ARMATURE"
            || o.modifiers
                .iter()
                .filter(|m| m.show_render && m.kind == "ARMATURE")
                .count()
                != 1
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
    let needed: Vec<u64> = groups.keys().copied().collect();
    let sampled_bones = frame_data::sample_bones_for(file, &needed, frame);
    let by_old: HashMap<_, _> = objects.iter().map(|o| (o.old, o)).collect();
    let names = ObjectNames::from_file(file);
    let unique = |o: &Object| names.unique(file, &o.name, o.old);
    let linked = file
        .libraries()
        .next()
        .and_then(|_| resolve_file_libraries(file, dir));
    let engine = Engine::cpu();
    // Rig::read materializes a separate basis and key deltas per skinned
    // object, even for linked users of one cage. Account before binding.
    let mut remaining = usize::MAX;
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
        let fallback = stored_bone_override(file, id);
        let mut rig_pose = Pose {
            world: pose.world,
            bones,
        };
        if let Some(overrides) = sampled_bones
            .get(&id)
            .map(|bones| bones.as_ref())
            .or(fallback.as_ref())
        {
            apply_bone_overrides(&mut rig_pose, overrides);
        }
        sample.poses.insert(id, rig_pose);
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

/// Pre-bound armature rigs with zero skinned meshes, used to sample bone poses
/// across many frames for bone-parented or bone-constrained objects without
/// skinning geometry or building a BSG1 snapshot.
pub(super) struct BoneRigs {
    players: Vec<(u64, AnimatedRig)>,
    fallbacks: HashMap<u64, BoneMatrices>,
}

impl BoneRigs {
    pub(super) fn prepare(
        file: &Blend<'_>,
        dir: &Path,
        objects: &[Object],
        needed: &std::collections::BTreeSet<u64>,
    ) -> Self {
        if needed.is_empty() {
            return Self {
                players: Vec::new(),
                fallbacks: HashMap::new(),
            };
        }
        let by_old: HashMap<_, _> = objects.iter().map(|o| (o.old, o)).collect();
        let names = ObjectNames::from_file(file);
        let linked = file
            .libraries()
            .next()
            .and_then(|_| resolve_file_libraries(file, dir));
        let engine = Engine::cpu();
        let mut players = Vec::with_capacity(needed.len());
        let mut fallbacks = HashMap::new();
        for &id in needed {
            let Some(&arm) = by_old.get(&id) else {
                continue;
            };
            if arm.ty != ObjectType::Armature
                || arm.name.is_empty()
                || !names.unique(file, &arm.name, arm.old)
            {
                continue;
            }
            let rig = match &linked {
                Some((graph, files)) => Rig::read_linked(graph, files, &arm.name, &[]),
                None => Rig::read(file, &arm.name, &[]),
            };
            let Ok(rig) = rig else {
                continue;
            };
            if let Some(fallback) = stored_bone_override(file, id) {
                fallbacks.insert(id, fallback);
            }
            let Ok(player) = AnimatedRig::prepare(&engine, rig) else {
                continue;
            };
            players.push((id, player));
        }
        Self { players, fallbacks }
    }

    pub(super) fn evaluate(
        &mut self,
        frame: f32,
        sampled_bones: &BoneSampleMap,
    ) -> HashMap<u64, Pose> {
        let mut poses = HashMap::with_capacity(self.players.len());
        if !frame.is_finite() {
            return poses;
        }
        let Self {
            players,
            fallbacks,
        } = self;
        for (id, player) in players {
            let Ok((pose, _)) = player.evaluate(frame) else {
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
            let mut rig_pose = Pose {
                world: pose.world,
                bones,
            };
            if let Some(overrides) = sampled_bones
                .get(id)
                .map(|bones| bones.as_ref())
                .or_else(|| fallbacks.get(id))
            {
                apply_bone_overrides(&mut rig_pose, overrides);
            }
            poses.insert(*id, rig_pose);
        }
        poses
    }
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

/// Deform a mesh generated earlier in the object's stack with its armature
/// modifier at the saved frame. The base mesh skin of `evaluate` cannot be
/// reused: the generated vertices carry their own weights.
pub(super) fn skin_generated(
    file: &Blend<'_>,
    object: &Object,
    modifier: &ba_data_abi::blend::scene::ModifierSummary,
    mesh: &Mesh,
    prev_positions: Option<&[[f32; 3]]>,
    nodes: &super::eval::nodes_mesh::NodesContext,
) -> Result<Vec<[f32; 3]>> {
    ensure!(
        file.get(object.old).is_some_and(|v| v.ptr("id.lib") == 0),
        "linked rig"
    );
    let raw = file
        .get(modifier.old)
        .context("missing armature modifier")?;
    if raw.int("deformflag") & 3 == 0 {
        return Ok(mesh.positions.clone());
    }
    ensure!(
        raw.int("deformflag") & 3 == 1,
        "unsupported armature binding"
    );
    let target = modifier
        .target
        .context("armature modifier without target")?;
    ensure!(
        object
            .modifiers
            .iter()
            .filter(|m| m.show_render && m.kind == "ARMATURE" && m.target == Some(target))
            .count()
            == 1,
        "several armature modifiers for the same rig"
    );
    let objects: Vec<Object> = if nodes.objects.is_empty() {
        file.objects().collect()
    } else {
        nodes.objects.to_vec()
    };
    let arm = objects
        .iter()
        .find(|o| o.old == target && o.ty == ObjectType::Armature)
        .context("missing armature")?;
    ensure!(
        file.get(arm.old).is_some_and(|v| v.ptr("id.lib") == 0),
        "linked rig"
    );
    let names = ObjectNames::from_file(file);
    ensure!(
        names.unique(file, &arm.name, arm.old) && names.unique(file, &object.name, object.old),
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

    if nodes.worlds.is_empty() {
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
                        .any(super::eval::lattice_geometry::constrains),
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
    }

    let rig = Rig::read(file, &arm.name, &[&object.name])?;
    let skin = rig.skins().first().context("missing skin")?;
    let use_multi = raw.int("multi") != 0
        && prev_positions.is_some_and(|prev| prev.len() == mesh.positions.len());
    let input_coords = if use_multi {
        prev_positions.unwrap()
    } else {
        mesh.positions.as_slice()
    };
    let positions: Vec<Vec3> = input_coords.iter().map(|&p| Vec3::from(p)).collect();
    let weights = rig.bind_weights(0, &mesh.vertex_groups, &mesh.weights, &positions)?;
    let pose = rig.evaluate(frame)?;
    let space = pose.skins.first().context("missing skin frame")?;
    let (to_armature, to_mesh) = if let (Some(&obj_w), Some(&arm_w)) =
        (nodes.worlds.get(&object.old), nodes.worlds.get(&arm.old))
        && obj_w.determinant() != 0.0
        && arm_w.determinant() != 0.0
    {
        let arm_to_obj = obj_w.inverse() * arm_w;
        let obj_to_arm = arm_to_obj.inverse();
        if arm_to_obj.is_finite() && obj_to_arm.is_finite() {
            (obj_to_arm, arm_to_obj)
        } else {
            (space.to_armature, space.to_mesh)
        }
    } else {
        (space.to_armature, space.to_mesh)
    };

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
    let deformed = program.run_in_space(&engine, &space.palette, &[], to_armature, to_mesh)?;
    let points = deformed.positions.cpu()?;
    ensure!(points.iter().all(|p| p.is_finite()), "non-finite skin");

    let defgrp_name = raw.string("defgrp_name");
    let invert_vg = raw.int("deformflag") & (1 << 4) != 0;
    let mask_group = if defgrp_name.is_empty() {
        None
    } else {
        mesh.vertex_groups
            .iter()
            .position(|g| g == defgrp_name)
            .and_then(|i| u32::try_from(i).ok())
    };
    let has_dvert = !mesh.weights.is_empty();

    let mut out = Vec::with_capacity(points.len());
    for (i, p) in points.iter().enumerate() {
        let co_arm = p.truncate();
        if let Some(g) = mask_group
            && has_dvert
        {
            let mask_w = mesh
                .weights
                .get(i)
                .and_then(|l| l.iter().find(|&&(idx, _)| idx == g).map(|&(_, w)| w))
                .unwrap_or(0.0);
            if use_multi {
                let prevco_w = if invert_vg { mask_w } else { 1.0 - mask_w };
                let cur = Vec3::from(mesh.positions[i]);
                out.push(co_arm.lerp(cur, prevco_w).to_array());
            } else {
                let arm_w = if invert_vg { 1.0 - mask_w } else { mask_w };
                let cur = Vec3::from(mesh.positions[i]);
                out.push(cur.lerp(co_arm, arm_w).to_array());
            }
        } else {
            out.push(co_arm.to_array());
        }
    }
    Ok(out)
}
