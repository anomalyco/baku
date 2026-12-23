//! Streaming evaluation of a native rig. Static mesh, shape and skin buffers
//! are uploaded once. Only palettes and shape coefficients change per sample.
use crate::{Armature, DeformProgram, Engine, Mat4, Mesh, Result, Topology};
use ba_anim::rig::{Frame, Rig};

pub struct AnimatedRig {
    rig: Rig,
    programs: Vec<DeformProgram>,
    engine: Engine,
}

impl AnimatedRig {
    pub fn prepare(engine: &Engine, rig: Rig) -> Result<Self> {
        let mut programs = Vec::with_capacity(rig.skins().len());
        for skin in rig.skins() {
            let topology = Topology {
                indices: skin.indices.clone(),
                face_offsets: skin.face_offsets.clone(),
            };
            let mesh = Mesh::new(engine, &skin.basis, topology, &[])?;
            let armature = Armature {
                bones: vec![Mat4::IDENTITY; rig.palette_rest().len()],
                weights: skin.weights.clone(),
                dual_quaternion: skin.dual_quaternion,
            };
            let mut program =
                armature.prepare_deform_masked(engine, &mesh, &skin.deltas, skin.mask.as_ref())?;
            program.bind_rest(rig.palette_rest().iter().copied());
            programs.push(program);
        }
        Ok(Self {
            rig,
            programs,
            engine: engine.clone(),
        })
    }

    pub fn rig(&self) -> &Rig {
        &self.rig
    }

    /// Enqueue evaluation. Output buffers are reused on the next call; consume
    /// them on the same queue before submitting the next sample.
    pub fn evaluate(&mut self, time: f32) -> Result<(Frame, Vec<Mesh>)> {
        self.deform(self.rig.evaluate(time)?)
    }

    /// Evaluate a sampled pose with this player's resident skin streams.
    pub fn deform(&mut self, frame: Frame) -> Result<(Frame, Vec<Mesh>)> {
        let mut meshes = Vec::with_capacity(self.programs.len());
        for (program, skin) in self.programs.iter_mut().zip(&frame.skins) {
            meshes.push(
                program
                    .run_in_space(
                        &self.engine,
                        &skin.palette,
                        &skin.coefficients,
                        skin.to_armature,
                        skin.to_mesh,
                    )?
                    .clone(),
            );
        }
        Ok((frame, meshes))
    }
}
