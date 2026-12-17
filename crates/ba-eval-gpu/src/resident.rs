use crate::{Mesh, Mode, Modifier, Pass, Plan, TargetSpace, armature, gpu, shrink};
use anyhow::{Result, ensure};
use glam::Mat4;

/// One frame of a resident stack, in modifier order within each list.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Pose {
    /// Bone palette and rig-to-mesh transform per Armature. Use identity for
    /// palettes already expressed in mesh space.
    pub armatures: Vec<(Vec<Mat4>, Mat4)>,
    /// Both directions of each Shrinkwrap target's rigid space transform.
    pub targets: Vec<TargetSpace>,
}

#[derive(Default)]
pub(super) struct Streams {
    armatures: Vec<(usize, armature::Palette)>,
    targets: Vec<(usize, u64)>,
}

impl Streams {
    pub fn armature(&mut self, index: usize, pass: &mut Pass, spaces: &[Mat4]) -> Result<()> {
        self.armatures
            .push((index, armature::Palette::new(pass, spaces)?));
        Ok(())
    }

    pub fn target(&mut self, index: usize, pass: &mut Pass) -> Result<()> {
        self.targets.push((index, shrink::add_transform(pass)?));
        Ok(())
    }

    // Validate and pack the whole pose before issuing any queue writes.
    fn pack(&mut self, pose: &Pose) -> Result<()> {
        ensure!(
            pose.armatures.len() == self.armatures.len()
                && pose.targets.len() == self.targets.len(),
            "expected {} armatures and {} shrinkwrap targets",
            self.armatures.len(),
            self.targets.len()
        );
        for ((_, palette), (bones, space)) in self.armatures.iter_mut().zip(&pose.armatures) {
            palette.pack(bones, *space)?;
        }
        for (i, transform) in pose.targets.iter().enumerate() {
            let mut rigid = transform.to_mesh;
            if rigid.determinant() < 0. {
                rigid.x_axis = -rigid.x_axis;
            }
            ensure!(
                transform.to_target.is_finite(),
                "singular shrinkwrap target"
            );
            armature::validate_rigid(&rigid, 0, i)
                .map_err(|_| anyhow::anyhow!("shrinkwrap target {i} requires a rigid transform"))?;
        }
        Ok(())
    }
}

/// A single-frame modifier stack on the caller's device. The final positions
/// stay available for downstream GPU work in the same command encoder.
pub struct Resident {
    batch: gpu::Batch,
    streams: Streams,
    len: usize,
}

impl Resident {
    /// Compile static topology, weights and target BVHs once. Each Armature
    /// requires one initial palette, fixing the number of bones for every pose.
    /// Terminal normals are skipped; the budget covers all requested buffers.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mesh: &Mesh,
        stack: &[Modifier],
        budget: u64,
    ) -> Result<Self> {
        let plan = Plan::compile(mesh, stack, Mode::Resident, budget)?;
        let batch = gpu::Batch::resident(device, queue, &mesh.positions, &plan, budget)?;
        Ok(Self {
            batch,
            len: plan.topology.as_ref().unwrap_or(mesh).positions.len(),
            streams: plan.streams,
        })
    }

    /// Total requested GPU buffer bytes, including uniforms and scratch space.
    pub fn bytes(&self) -> u64 {
        self.batch.total
    }

    /// Vertex count after topology changes.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Stable STORAGE | COPY_SRC buffer of mesh-local vec4f(x, y, z, 1).
    pub fn positions(&self) -> &wgpu::Buffer {
        self.batch.positions()
    }

    /// Optional per-submission flag set by any streamed Shrinkwrap pass
    /// that found distinct projections within its distance tolerance.
    pub fn ambiguity_status(&self) -> Option<&wgpu::Buffer> {
        self.batch.ambiguity.as_ref()
    }

    /// Write only the pose ranges and record the position kernels. Submit on
    /// the supplied queue before encoding another pose for this instance:
    /// queue writes take effect at the start of the next submission.
    pub fn encode(&mut self, encoder: &mut wgpu::CommandEncoder, pose: &Pose) -> Result<()> {
        if let Some(status) = self.ambiguity_status() {
            encoder.clear_buffer(status, 0, None);
        }
        self.encode_accumulating(encoder, pose)
    }

    /// Like encode, but retain any earlier ambiguity in this admission batch.
    /// Start each batch with encode and submit each pose separately.
    pub fn encode_accumulating(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        pose: &Pose,
    ) -> Result<()> {
        self.streams.pack(pose)?;
        for (table, palette) in &self.streams.armatures {
            self.batch
                .write(*table, palette.offset, bytemuck::cast_slice(&palette.words));
        }
        for (&(table, offset), transform) in self.streams.targets.iter().zip(&pose.targets) {
            // The affine WGSL multiply ignores the final row. Carry the
            // pre-cancellation translation scale in its last lane.
            let mut forward = transform.to_target.to_cols_array();
            forward[15] = transform.world_magnitude;
            self.batch.write(
                table,
                offset,
                bytemuck::bytes_of(&[forward, transform.to_mesh.to_cols_array()]),
            );
        }
        self.batch.encode(encoder, true);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DEFAULT_BUDGET;
    use glam::Vec3;

    fn mesh() -> Mesh {
        Mesh {
            positions: vec![[0., 0., 0.]],
            edges: vec![],
            faces: vec![],
        }
    }

    #[test]
    fn validates_stream_layout_and_pose_before_submission() {
        let arm = |preserve_volume| Modifier::Armature {
            weights: vec![vec![(0, 1.)]],
            poses: vec![vec![Mat4::IDENTITY]],
            rig_to_mesh: vec![],
            preserve_volume,
        };
        let stack = [
            arm(false),
            Modifier::Shrinkwrap {
                triangles: vec![[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]],
                offset: 0.1,
            },
            arm(true),
        ];
        let mut plan = Plan::compile(&mesh(), &stack, Mode::Resident, DEFAULT_BUDGET).unwrap();
        assert_eq!(plan.passes.len(), 3);
        let streams = &mut plan.streams;
        assert!(streams.pack(&Pose::default()).is_err());
        let scale = Mat4::from_scale(Vec3::splat(2.));
        let mut pose = Pose {
            armatures: vec![(vec![scale], Mat4::IDENTITY), (vec![Mat4::IDENTITY], scale)],
            targets: vec![Mat4::from_rotation_y(0.2).into()],
        };
        streams.pack(&pose).unwrap();
        for (table, palette) in &streams.armatures {
            let pass = &plan.passes[*table];
            assert_eq!(
                palette.offset + palette.words.len() as u64 * 4,
                pass.data.len() as u64 * 4
            );
        }
        for invalid in [scale, Mat4::NAN, Mat4::ZERO] {
            pose.targets[0] = invalid.into();
            assert!(streams.pack(&pose).is_err());
        }
        pose.targets[0] = Mat4::IDENTITY.into();
        pose.armatures[1].0[0] = scale;
        assert!(streams.pack(&pose).is_err());
        pose.armatures[1].0[0] = Mat4::IDENTITY;
        pose.armatures[0].1 = Mat4::ZERO;
        assert!(streams.pack(&pose).is_err());
        pose.armatures[0].1 = Mat4::IDENTITY;
        pose.armatures[0].0.clear();
        assert!(streams.pack(&pose).is_err());
    }

    #[test]
    fn omits_terminal_normals_but_preserves_stack_limits() {
        let compile =
            |stack: &[Modifier]| Plan::compile(&mesh(), stack, Mode::Resident, DEFAULT_BUDGET);
        let normal = |weight| Modifier::WeightedNormal {
            weight,
            threshold: 0.01,
            mode: 0,
        };
        assert!(compile(&[normal(50)]).unwrap().passes.is_empty());
        assert!(compile(&[normal(0)]).is_err());
        assert!(compile(&[normal(50), normal(50)]).is_err());
        let smooth = Modifier::Smooth {
            factor: 0.5,
            iterations: 1024,
            axes: [true; 3],
            corrective: false,
            only_smooth: false,
        };
        assert!(compile(&vec![smooth; 3]).is_err());
        assert!(Plan::compile(&mesh(), &[], Mode::Resident, 15).is_err());
    }
}
