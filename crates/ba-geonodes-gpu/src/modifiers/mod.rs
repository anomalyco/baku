//! Modifier stack. Coordinate-dependent connectivity is planned before
//! uploading; the remainder executes against resident buffers.
use crate::{Engine, Mesh, Result, ensure};

mod armature;
mod array;
mod bevel;
mod displace;
mod mirror;
mod solidify;
mod subsurf;

pub use armature::*;
pub use array::*;
pub use bevel::*;
pub use displace::*;
pub use mirror::*;
pub use solidify::*;
pub use subsurf::*;

#[derive(Clone, Debug)]
pub enum Modifier {
    Subsurf(Subsurf),
    Mirror(Mirror),
    Array(Array),
    Solidify(Solidify),
    Bevel(Bevel),
    Displace(Displace),
    Armature(Armature),
}

impl Modifier {
    pub(crate) fn needs_host(&self) -> bool {
        match self {
            Self::Mirror(op) => op.requires_coordinates(),
            Self::Array(op) => op.requires_coordinates(),
            _ => false,
        }
    }

    pub fn apply(&self, e: &Engine, mesh: &Mesh) -> Result<Mesh> {
        match self {
            Self::Subsurf(op) => op.apply(e, mesh),
            Self::Mirror(op) => op.apply(e, mesh),
            Self::Array(op) => op.apply(e, mesh),
            Self::Solidify(op) => op.apply(e, mesh),
            Self::Bevel(op) => op.apply(e, mesh),
            Self::Displace(op) => op.apply(e, mesh),
            Self::Armature(op) => op.apply(e, mesh),
        }
    }
}

impl Mesh {
    /// Upload a host mesh once; resident inputs never travel back to the CPU.
    pub fn resident(&self, e: &Engine) -> Result<Self> {
        self.validate()?;
        if self.positions.buffer().is_some() {
            ensure!(e.is_gpu(), "resident mesh cannot be planned on the CPU");
            return Ok(self.clone());
        }
        if !e.is_gpu() {
            return Ok(self.clone());
        }
        Ok(Self {
            positions: e.upload(self.positions.cpu()?)?,
            normals: e.upload(self.normals.cpu()?)?,
            uvs: e.upload(self.uvs.cpu()?)?,
            topology: self.topology.clone(),
            indices: e.upload(&self.topology.indices)?,
            face_offsets: e.upload(&self.topology.face_offsets)?,
            materials: e.upload(self.materials.cpu()?)?,
            smooth: e.upload(self.smooth.cpu()?)?,
        })
    }
}

pub fn evaluate_stack(e: &Engine, input: &Mesh, stack: &[Modifier]) -> Result<Mesh> {
    let cpu = Engine::cpu();
    let split = stack
        .iter()
        .rposition(Modifier::needs_host)
        .map_or(0, |i| i + 1);
    let mut mesh = input.clone();
    if split > 0 {
        mesh = mesh.resident(&cpu)?;
        for op in &stack[..split] {
            mesh = op.apply(&cpu, &mesh)?;
        }
    }
    mesh = mesh.resident(e)?;
    for op in &stack[split..] {
        mesh = op.apply(e, &mesh)?;
    }
    Ok(mesh)
}
