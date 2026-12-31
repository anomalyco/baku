//! Pure-Blood ABI client for `blood/ba-blend`: document handles, SDNA,
//! values, buffers, triangulation, noise and the blender data modules.

pub(crate) mod core;
mod geom;

pub use core::{block, buffers, codec, dna, header, noise, triangulate};
pub use core::{
    AddedBlockSpec, Blend, Block, BlockDelta, BlockMeta, Compression, Dna, Error, Result, Value,
};
pub use core::header::{Endian, Header, LEGACY_BLEND_UNSUPPORTED};

pub mod glb;
pub mod grease_pencil;
pub mod library;
pub mod linked;
pub mod linker;
pub mod material;
pub mod mesh;
pub mod pose;
pub mod rig;
pub mod scene;
pub mod writer;

pub use geom::{curves, font, hair, metaballs, multires, shape, strands};
