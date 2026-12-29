//! Sparse GPU material-point snow.
//!
//! One particle field carries every state of snow: resting cover of any depth
//! on any mesh, compacted prints and their raised rims, shovelled clumps and
//! shedding slabs. Blocks at rest cost nothing; only moving snow is stepped.
//! Loose grains and falling flakes leave that field and rejoin it on landing,
//! so mass is conserved between the two.

pub mod air;
pub mod bake_maps;
pub mod cache;
pub mod cling;
pub mod config;
pub mod contact_rest;
pub mod coupling;
pub mod cover;
pub mod crystal;
pub mod error;
mod gpu;
mod mesh_refine;
mod mesher;
pub mod sdf;
pub mod session;
pub mod solver;
pub mod types;
mod wind;

pub use air::{PowderConfig, SnowfallConfig, WindConfig};
pub use config::{SnowCollider, SnowConfig, SnowMaterial};
pub use cling::ClingTracker;
pub use contact_rest::contact_rest;
pub use coupling::{
    AUTO_LIQUID_TEMP_C, CoupledStepper, CouplingStats, SnowLiquidCoupling, derive_liquid_temp_c,
    derive_specific_heat, derive_stain_color, overlap_bounds,
};
pub use cover::CoverSkirt;
pub use error::{SnowError, SnowResult};
pub use mesher::apply_boundary_skirt;
pub use session::{Cover, SnowSceneConfig, SnowSession, Surface, Volume, VolumeShape};
pub use solver::{ContactLoad, SnowSolver, SnowStats, SnowVramStats};
pub use types::*;

/// Fingerprint of the solver. Frames cached under another one are stale.
pub fn revision() -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(env!("CARGO_PKG_VERSION").as_bytes());
    for shader in [
        solver::COMMON,
        solver::COLLIDER,
        include_str!("../shaders/snow.wgsl"),
        include_str!("../shaders/step.wgsl"),
        include_str!("../shaders/grid.wgsl"),
        include_str!("../shaders/layout.wgsl"),
        include_str!("../shaders/full.wgsl"),
        include_str!("../shaders/mesh.wgsl"),
        include_str!("../shaders/mesh_refine.wgsl"),
        include_str!("../shaders/air.wgsl"),
        include_str!("../shaders/wind.wgsl"),
        include_str!("../shaders/couple.wgsl"),
        include_str!("../shaders/couple_step.wgsl"),
        include_str!("../shaders/couple_mesh.wgsl"),
        include_str!("../shaders/deform_sdf.wgsl"),
        include_str!("../shaders/contact_feedback.wgsl"),
        include_str!("cover.rs"),
        include_str!("mesh_refine.rs"),
        include_str!("mesher.rs"),
        include_str!("coupling.rs"),
        include_str!("cling.rs"),
        include_str!("sdf.rs"),
        include_str!("session.rs"),
        include_str!("config.rs"),
        include_str!("types.rs"),
        include_str!("solver.rs"),
    ] {
        hash.update(shader.as_bytes());
    }
    *hash.finalize().as_bytes()
}
