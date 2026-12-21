//! Armature poses as the scene evaluator solves them.

use super::edit::{Edit, Key};
use super::{Handle, NativeEngine, Result, ShimError};
use ba_anim::rig::Rig;
use ba_blend::Blend;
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

impl NativeEngine {
    /// The bones of armature object `armature` at the scene's frame, subframe included:
    /// its stored channels, then actions, drivers, bone constraints and IK, as the scene
    /// evaluator poses the rig for skinning. An armature in rest position is at rest.
    ///
    /// Fails with the evaluator's reason when it cannot solve the rig: a constraint kind
    /// or space it does not know, a missing target, or a transform that is no number.
    pub fn evaluated_bone_matrices(&self, armature: Handle) -> Result<EvaluatedPose> {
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
        let frame = self.frame() as f32 + super::scene(file).map_or(0., |s| s.float("r.subframe"));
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
        let frame = rig
            .evaluate(frame)
            .map_err(|error| unsolved(name, format!("{error:#}")))?;
        let bones = &rig.pose().armature().bones;
        if bones.len() != frame.bones.len() {
            return Err(unsolved(name, "the evaluator returned another bone count"));
        }
        let rest = data.int("flag") & ARM_RESTPOS != 0;
        Ok(EvaluatedPose {
            world: frame.world,
            bones: bones
                .iter()
                .zip(frame.bones)
                .map(|(bone, matrix)| EvaluatedBone {
                    name: bone.name.clone(),
                    matrix: if rest {
                        Mat4::from_cols_array_2d(&bone.rest)
                    } else {
                        matrix
                    },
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
}
