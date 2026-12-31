//! Armature poses as the scene evaluator solves them.

use super::edit::{Edit, Key};
use super::frame_data;
use super::{Handle, NativeEngine, Result, ShimError};
use ba_anim::rig::Rig;
use ba_data_abi::blend::Blend;
use glam::Mat4;

const ARM_RESTPOS: i64 = 1;

/// One bone of an evaluated armature.
#[derive(Clone, Debug)]
pub struct EvaluatedBone {
    pub name: String,
    /// The bone's matrix in armature space.
    pub matrix: Mat4,
}

/// The pose of an armature object at one frame.
#[derive(Clone, Debug)]
pub struct EvaluatedPose {
    /// The armature object's world matrix.
    pub world: Mat4,
    /// In the armature's bone order: parents before children.
    pub bones: Vec<EvaluatedBone>,
}

fn unsolved(name: &str, error: impl std::fmt::Display) -> ShimError {
    ShimError::unsupported(format!("armature '{name}' cannot be posed: {error}"))
}

const IDENTITY4: [f32; 16] = [
    1.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 1.0, 0.0,
    0.0, 0.0, 0.0, 1.0,
];

impl NativeEngine {
    /// Ensure an armature Object owns a `bPose` whose `chanbase` matches its `bArmature`'s
    /// bones in depth-first order. Does not touch the document when the pose already matches.
    pub fn ensure_object_pose(&mut self, object: Handle) -> Result<Option<Handle>> {
        let (armature, up_to_date) = {
            let obj = self.value(object)?;
            if obj.ty() != "Object" {
                return Ok(None);
            }
            let Some(data) = obj.follow("data").filter(|d| d.ty() == "bArmature") else {
                return Ok(None);
            };
            let arm_handle = self.handle(Key::id(data.old()))?;
            let bones = self.bones(arm_handle)?;
            let mut bone_specs = Vec::with_capacity(bones.len());
            for &b in &bones {
                let bv = self.value(b)?;
                let name = bv.string("name").to_owned();
                let parent_name = bv
                    .follow("parent")
                    .filter(|p| p.ty() == "Bone")
                    .map(|p| p.string("name").to_owned());
                bone_specs.push((name, parent_name));
            }
            let matches = if let Some(pose) = obj.follow("pose").filter(|p| p.ty() == "bPose") {
                let channels: Vec<_> = pose.list("chanbase").collect();
                if channels.len() == bone_specs.len() {
                    let mut addr_by_name = std::collections::HashMap::new();
                    let mut ok = true;
                    for (ch, (bname, parent_name)) in channels.iter().zip(&bone_specs) {
                        if ch.ty() != "bPoseChannel" || ch.string("name") != bname {
                            ok = false;
                            break;
                        }
                        let wanted_parent = parent_name
                            .as_ref()
                            .and_then(|pn| addr_by_name.get(pn.as_str()).copied())
                            .unwrap_or(0);
                        if ch.ptr("parent") != wanted_parent {
                            ok = false;
                            break;
                        }
                        addr_by_name.insert(bname.as_str(), ch.old());
                    }
                    ok
                } else {
                    false
                }
            } else {
                false
            };
            (arm_handle, matches)
        };
        if up_to_date {
            return self.ptr(object, "pose");
        }
        self.writable(object)?;
        let bones = self.bones(armature)?;
        let mut bone_specs = Vec::with_capacity(bones.len());
        for b in bones {
            let bv = self.value(b)?;
            let name = bv.string("name").to_owned();
            let parent_name = bv
                .follow("parent")
                .filter(|p| p.ty() == "Bone")
                .map(|p| p.string("name").to_owned());
            bone_specs.push((name, parent_name));
        }
        let owner = object.owner();
        let object_key = object.key;
        self.edit(move |e| {
            let pose_old = e.value(object_key)?.ptr("pose");
            let pose_key = if pose_old == 0 {
                let pose = e.add(owner, "bPose", 1)?;
                e.ptr(object_key, "pose", pose.old)?;
                pose
            } else {
                Key::data(owner, pose_old)
            };
            #[allow(clippy::type_complexity)]
            let existing: Vec<(u64, String, Vec<(u64, u64)>)> = if pose_old == 0 {
                Vec::new()
            } else {
                e.value(pose_key)?
                    .list("chanbase")
                    .map(|ch| {
                        let constraints = ch
                            .list("constraints")
                            .map(|c| (c.old(), c.ptr("data")))
                            .collect();
                        (ch.old(), ch.string("name").to_owned(), constraints)
                    })
                    .collect()
            };
            for &(ch_old, _, _) in &existing {
                e.unlink(pose_key, "chanbase", Key::data(owner, ch_old))?;
            }
            let keep_names: std::collections::HashSet<&str> =
                bone_specs.iter().map(|(n, _)| n.as_str()).collect();
            let mut reusable = std::collections::HashMap::new();
            for (ch_old, name, constraints) in existing {
                if keep_names.contains(name.as_str()) && !reusable.contains_key(&name) {
                    reusable.insert(name, Key::data(owner, ch_old));
                } else {
                    for (c_old, d_old) in constraints {
                        if d_old != 0 {
                            let _ = e.delete(Key::data(owner, d_old));
                        }
                        let _ = e.delete(Key::data(owner, c_old));
                    }
                    let _ = e.delete(Key::data(owner, ch_old));
                }
            }
            let has_custom_scale = e
                .file
                .dna()
                .find("bPoseChannel")
                .and_then(|s| e.file.dna().field(s, "custom_scale"))
                .is_some();
            let has_custom_scale_xyz = e
                .file
                .dna()
                .find("bPoseChannel")
                .and_then(|s| e.file.dna().field(s, "custom_scale_xyz"))
                .is_some();
            let size_field = if e
                .file
                .dna()
                .find("bPoseChannel")
                .and_then(|s| e.file.dna().field(s, "scale"))
                .is_some()
            {
                "scale"
            } else {
                "size"
            };
            let mut channel_addrs = std::collections::HashMap::new();
            for (bname, parent_name) in &bone_specs {
                let ch_key = if let Some(existing_key) = reusable.remove(bname) {
                    existing_key
                } else {
                    let ch = e.add(owner, "bPoseChannel", 1)?;
                    e.string(ch, "name", bname)?;
                    e.floats(ch, "loc", &[0.0, 0.0, 0.0])?;
                    e.floats(ch, size_field, &[1.0, 1.0, 1.0])?;
                    e.floats(ch, "eul", &[0.0, 0.0, 0.0])?;
                    e.floats(ch, "quat", &[1.0, 0.0, 0.0, 0.0])?;
                    e.floats(ch, "rotAxis", &[0.0, 1.0, 0.0])?;
                    e.floats(ch, "rotAngle", &[0.0])?;
                    e.int(ch, "rotmode", 0)?;
                    if has_custom_scale {
                        e.floats(ch, "custom_scale", &[1.0])?;
                    }
                    if has_custom_scale_xyz {
                        e.floats(ch, "custom_scale_xyz", &[1.0, 1.0, 1.0])?;
                    }
                    if let Some(s) = e.file.dna().find("bPoseChannel") {
                        if e.file.dna().field(s, "scale_in").is_some() {
                            e.floats(ch, "scale_in", &[1.0, 1.0, 1.0])?;
                        }
                        if e.file.dna().field(s, "scale_out").is_some() {
                            e.floats(ch, "scale_out", &[1.0, 1.0, 1.0])?;
                        }
                        if e.file.dna().field(s, "limitmin").is_some() {
                            let p = std::f32::consts::PI;
                            e.floats(ch, "limitmin", &[-p, -p, -p])?;
                            e.floats(ch, "limitmax", &[p, p, p])?;
                        }
                    }
                    e.floats(ch, "chan_mat", &IDENTITY4)?;
                    e.floats(ch, "pose_mat", &IDENTITY4)?;
                    e.floats(ch, "constinv", &IDENTITY4)?;
                    ch
                };
                let parent_old = parent_name
                    .as_ref()
                    .and_then(|pn| channel_addrs.get(pn.as_str()).copied())
                    .unwrap_or(0);
                e.ptr(ch_key, "parent", parent_old)?;
                e.push(pose_key, "chanbase", ch_key)?;
                channel_addrs.insert(bname.as_str(), ch_key.old);
            }
            Ok(())
        })?;
        self.ptr(object, "pose")
    }

    /// Mirror armature-space bone matrices onto matching `bPoseChannel.pose_mat`
    /// records so the stored pose and Blender both see the actor's evaluate pose.
    pub fn set_pose_channel_matrices(
        &mut self,
        object: Handle,
        matrices: &frame_data::BoneMatrices,
    ) -> Result<()> {
        if matrices.values().any(|matrix| !matrix.is_finite()) {
            return Err(ShimError::value("non-finite pose channel matrix"));
        }
        let pose = self
            .ensure_object_pose(object)?
            .ok_or_else(|| ShimError::invalid("expected an armature object"))?;
        self.writable(object)?;
        let owner = object.owner();
        let channels: Vec<(Key, String)> = {
            let value = self.value(pose)?;
            value
                .list("chanbase")
                .map(|channel| {
                    (
                        Key::data(owner, channel.old()),
                        channel.string("name").to_owned(),
                    )
                })
                .collect()
        };
        let flat: std::collections::HashMap<String, [f32; 16]> = matrices
            .iter()
            .map(|(name, matrix)| (name.clone(), matrix.to_cols_array()))
            .collect();
        let changes: Vec<(Key, [f32; 16])> = channels
            .into_iter()
            .filter_map(|(key, name)| flat.get(&name).copied().map(|matrix| (key, matrix)))
            .collect();
        if changes.is_empty() {
            return Ok(());
        }
        self.edit(move |e| {
            for (key, matrix) in changes {
                e.floats(key, "pose_mat", &matrix)?;
            }
            Ok(())
        })
    }

    /// Sync `bPose` on every editable Object referencing `armature`.
    pub fn sync_armature_poses(&mut self, armature: Handle) -> Result<()> {
        let arm_old = armature.old();
        let users: Vec<Handle> = self
            .items(super::Kind::Object)
            .into_iter()
            .filter(|&ob| {
                self.value(ob)
                    .is_ok_and(|v| v.ptr("id.lib") == 0 && v.ptr("data") == arm_old)
            })
            .collect();
        for user in users {
            let _ = self.ensure_object_pose(user)?;
        }
        Ok(())
    }

    /// Replace the evaluator-owned bone pose attached to an armature object
    /// with `BAB1` bytes (`ba_actor_bones`). Passing the same bytes is a no-op.
    pub fn set_actor_bones(
        &mut self,
        object: Handle,
        bones: &[(String, [f32; 12])],
    ) -> Result<()> {
        let value = self.value(object)?;
        if value.ty() != "Object" {
            return Err(ShimError::invalid("expected an Object"));
        }
        if bones.iter().any(|(_, rows)| rows.iter().any(|x| !x.is_finite())) {
            return Err(ShimError::value("non-finite actor bone matrix"));
        }
        let bytes = frame_data::encode_actor_bones(bones);
        if frame_data::actor_bones(value) == Some(bytes.as_slice()) {
            return Ok(());
        }
        self.writable(object)?;
        self.idprop_set_bytes(object, frame_data::ACTOR_BONES_KEY, &bytes)
    }

    /// Replace the evaluator-owned bone pose attached to an armature object
    /// with a decoded bone-name map (`ba_actor_bones`).
    pub fn set_actor_bone_matrices(
        &mut self,
        object: Handle,
        bones: &frame_data::BoneMatrices,
    ) -> Result<()> {
        let value = self.value(object)?;
        if value.ty() != "Object" {
            return Err(ShimError::invalid("expected an Object"));
        }
        if bones.values().any(|m| !m.is_finite()) {
            return Err(ShimError::value("non-finite actor bone matrix"));
        }
        let bytes = frame_data::encode_bone_matrices(bones);
        if frame_data::actor_bones(value) == Some(bytes.as_slice()) {
            return Ok(());
        }
        self.writable(object)?;
        self.idprop_set_bytes(object, frame_data::ACTOR_BONES_KEY, &bytes)
    }

    /// Remove a stored `ba_actor_bones` override from an armature object.
    pub fn clear_actor_bones(&mut self, object: Handle) -> Result<()> {
        let value = self.value(object)?;
        if value.ty() != "Object" {
            return Err(ShimError::invalid("expected an Object"));
        }
        if frame_data::actor_bones(value).is_none() {
            return Ok(());
        }
        self.writable(object)?;
        self.idprop_remove(object, frame_data::ACTOR_BONES_KEY)
    }

    /// The bones of armature object `armature` at the scene's frame, subframe included:
    /// its stored channels, then actions, drivers, bone constraints and IK, as the scene
    /// evaluator poses the rig for skinning. An armature in rest position is at rest.
    ///
    /// Fails with the evaluator's reason when it cannot solve the rig: a constraint kind
    /// or space it does not know, a missing target, or a transform that is no number.
    pub fn evaluated_bone_matrices(&self, armature: Handle) -> Result<EvaluatedPose> {
        let frame = self.frame() as f32 + self.subframe();
        self.evaluated_bone_matrices_handle_at(armature, frame)
    }

    /// Evaluate an armature object at `frame` (including fractional subframes)
    /// without changing the scene's current frame. Actor bone-pose overrides
    /// from the installed evaluator or a stored `ba_actor_bones` IDProperty
    /// replace the bare solved rig for the bones they name.
    pub fn evaluated_bone_matrices_at(&self, obj: u64, frame: f32) -> Result<EvaluatedPose> {
        if !frame.is_finite() {
            return Err(ShimError::value("non-finite bone evaluation frame"));
        }
        let armature = self.handle(Key::id(obj))?;
        self.evaluated_bone_matrices_handle_at(armature, frame)
    }

    fn evaluated_bone_matrices_handle_at(
        &self,
        armature: Handle,
        frame: f32,
    ) -> Result<EvaluatedPose> {
        let object = self.value(armature)?;
        let data = object
            .follow("data")
            .filter(|data| object.ty() == "Object" && data.ty() == "bArmature")
            .ok_or_else(|| ShimError::invalid("expected an armature object"))?;
        let name = object.id_name();
        let file = self.document();
        // The evaluator binds the rig by name.
        if file
            .ids("OB")
            .find(|other| other.id_name() == name)
            .is_none_or(|first| first.old() != object.old())
        {
            return Err(unsolved(name, "another object has its name"));
        }
        // An object that was never posed has no pose record yet; the evaluator reads one,
        // so it is given an empty one: every bone on its rest channel.
        let staged;
        let posed;
        let file = if object.ptr("pose") == 0 {
            let mut editor = Edit::new(file);
            let pose = editor.add(object.old(), "bPose", 1)?;
            editor.ptr(Key::id(object.old()), "pose", pose.old)?;
            staged = editor.finish()?;
            posed = Blend::parse(&staged).map_err(|error| unsolved(name, error))?;
            &posed
        } else {
            file
        };
        let rig =
            Rig::read(file, name, &[]).map_err(|error| unsolved(name, format!("{error:#}")))?;
        let evaluated = rig
            .evaluate(frame)
            .map_err(|error| unsolved(name, format!("{error:#}")))?;
        let bones = &rig.pose().armature().bones;
        if bones.len() != evaluated.bones.len() {
            return Err(unsolved(name, "the evaluator returned another bone count"));
        }
        let rest = data.int("flag") & ARM_RESTPOS != 0;
        let mut override_bones = frame_data::sample_bones_for(file, &[object.old()], frame)
            .remove(&object.old())
            .map(|bones| (*bones).clone());
        if override_bones.is_none()
            && let Some(bytes) = frame_data::actor_bones(object)
        {
            override_bones = Some(
                frame_data::decode_actor_bones(bytes)
                    .map_err(|error| unsolved(name, error))?,
            );
        }
        Ok(EvaluatedPose {
            world: evaluated.world,
            bones: bones
                .iter()
                .zip(evaluated.bones)
                .map(|(bone, matrix)| {
                    let matrix = override_bones
                        .as_ref()
                        .and_then(|overrides| overrides.get(&bone.name).copied())
                        .unwrap_or(if rest {
                            Mat4::from_cols_array_2d(&bone.rest)
                        } else {
                            matrix
                        });
                    EvaluatedBone {
                        name: bone.name.clone(),
                        matrix,
                    }
                })
                .collect(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dom::Kind;

    fn rig() -> Result<(NativeEngine, Handle)> {
        let mut engine = NativeEngine::new()?;
        let armature = engine.create(Kind::Armature, "Rig")?;
        let object = engine.create_object("Rig", Some(armature))?;
        let root = engine.create_bone(armature, "Root", [0., 0., 0.], [0., 0., 1.], None)?;
        engine.create_bone(armature, "Tip", [0., 0., 1.], [0., 0., 2.], Some(root))?;
        Ok((engine, object))
    }

    #[test]
    fn an_unposed_rig_is_at_rest() -> Result<()> {
        let (engine, object) = rig()?;
        let before = engine.document().as_bytes().to_vec();
        let pose = engine.evaluated_bone_matrices(object)?;
        assert_eq!(engine.document().as_bytes(), before);
        assert!(pose.world.abs_diff_eq(Mat4::IDENTITY, 1e-6));
        let names: Vec<_> = pose.bones.iter().map(|bone| bone.name.as_str()).collect();
        assert_eq!(names, ["Root", "Tip"]);
        let file = engine.document();
        let armature = file.armatures().next().unwrap();
        for (bone, rest) in pose.bones.iter().zip(&armature.bones) {
            assert!(
                bone.matrix
                    .abs_diff_eq(Mat4::from_cols_array_2d(&rest.rest), 1e-6),
                "{}",
                bone.name
            );
        }
        // The tip stands on the root's tail.
        assert!(
            pose.bones[1]
                .matrix
                .w_axis
                .truncate()
                .abs_diff_eq(glam::Vec3::Z, 1e-6)
        );
        Ok(())
    }

    #[test]
    fn only_an_armature_object_has_a_pose() -> Result<()> {
        let (mut engine, object) = rig()?;
        let armature = engine.find(Kind::Armature, "Rig")?;
        assert!(engine.evaluated_bone_matrices(armature).is_err());
        let mesh = engine.create(Kind::Mesh, "M")?;
        let plain = engine.create_object("Plain", Some(mesh))?;
        assert!(engine.evaluated_bone_matrices(plain).is_err());
        assert!(engine.evaluated_bone_matrices(object).is_ok());
        Ok(())
    }

    #[test]
    fn armature_put_converts_replaces_and_cleans_pose_channels() -> Result<()> {
        let mut engine = NativeEngine::new()?;
        let object = engine.create_object("ActorRig", None)?;
        let specs = [
            frame_data::BoneSpec {
                name: "Root".into(),
                parent: None,
                head: [0., 0., 0.],
                tail: [0., 0., 1.],
                roll: 0.5,
            },
            frame_data::BoneSpec {
                name: "Tip".into(),
                parent: Some(0),
                head: [0., 0., 1.],
                tail: [0., 0., 2.],
                roll: -0.25,
            },
        ];
        engine.armature_put(object.old(), &specs)?;
        let pose = engine.evaluated_bone_matrices_at(object.old(), 12.5)?;
        assert_eq!(
            pose.bones.iter().map(|b| b.name.as_str()).collect::<Vec<_>>(),
            ["Root", "Tip"]
        );
        assert!(pose.bones.iter().all(|b| b.matrix.is_finite()));
        engine.keyframe_insert(object, "pose.bones[\"Root\"].location", -1, Some(5.0))?;
        fn key_count(engine: &NativeEngine) -> usize {
            engine
                .document()
                .actions()
                .map(|a| {
                    a.all_fcurves()
                        .filter(|c| c.rna_path == "pose.bones[\"Root\"].location")
                        .count()
                })
                .sum()
        }
        assert!(key_count(&engine) > 0);
        engine.armature_put(object.old(), &specs)?;
        assert!(key_count(&engine) > 0);
        engine.armature_put(object.old(), &specs[..1])?;
        let file = engine.document();
        let value = file.get(object.old()).unwrap();
        let names: Vec<_> = value
            .follow("pose")
            .unwrap()
            .list("chanbase")
            .map(|channel| channel.string("name").to_owned())
            .collect();
        assert_eq!(names, ["Root"]);
        let armature_old = value.ptr("data");
        let armature = file.armatures().find(|a| a.old == armature_old).unwrap();
        assert_eq!(armature.bones.len(), 1);
        Ok(())
    }

    #[test]
    fn actor_bone_override_replaces_evaluated_matrices() -> Result<()> {
        let (mut engine, object) = rig()?;
        let matrix = Mat4::from_rotation_z(0.4) * Mat4::from_translation(glam::Vec3::new(1., 2., 3.));
        engine.set_actor_bones(
            object,
            &[(
                "Root".into(),
                frame_data::mat4_to_row3x4(matrix),
            )],
        )?;
        let pose = engine.evaluated_bone_matrices_at(object.old(), 3.5)?;
        assert!(pose.bones[0].matrix.abs_diff_eq(matrix, 1e-5));
        let restored = frame_data::mat4_from_row3x4(frame_data::mat4_to_row3x4(matrix));
        assert!(restored.abs_diff_eq(matrix, 1e-5));
        let mut mirrored = frame_data::BoneMatrices::new();
        mirrored.insert("Root".into(), matrix);
        engine.set_pose_channel_matrices(object, &mirrored)?;
        {
            let file = engine.document();
            let channel = file
                .get(object.old())
                .unwrap()
                .follow("pose")
                .unwrap()
                .list("chanbase")
                .next()
                .unwrap();
            assert_eq!(channel.floats::<16>("pose_mat"), matrix.to_cols_array());
        }
        engine.clear_actor_bones(object)?;
        let pose = engine.evaluated_bone_matrices_at(object.old(), 3.5)?;
        assert!(!pose.bones[0].matrix.abs_diff_eq(matrix, 1e-3));
        Ok(())
    }
}
