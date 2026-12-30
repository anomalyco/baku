//! Blender's block container and self-describing SDNA, without a Blender runtime.
//! [`Blend::parse`] borrows raw files (including memory mapped slices); compressed
//! input is inflated once. [`Blend::write`] preserves the exact uncompressed bytes
//! outside edits. [`writer::Scene`] builds new 5.3 files.
#![forbid(unsafe_code)]
pub mod block;
pub mod buffers;
pub mod codec;
mod compression;
pub mod curves;
pub mod dna;
pub mod font;
pub mod glb;
pub mod grease_pencil;
pub mod hair;
pub mod header;
pub mod library;
pub mod linked;
pub mod linker;
pub mod material;
pub mod mesh;
pub mod metaballs;
pub mod multires;
pub mod noise;
pub mod pose;
pub mod rig;
pub mod scene;
pub mod shape;
pub mod strands;
pub mod triangulate;
mod value;
mod write_mesh;
mod write_shader;
pub mod writer;

pub use block::Block;
pub use codec::{AddedBlockSpec, Blend, BlockDelta, BlockMeta};
pub use compression::Compression;
pub use dna::Dna;
pub use header::{Endian, Header};
pub use value::Value;

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("invalid blend: {0}")]
    Invalid(&'static str),
    #[error(transparent)]
    Io(#[from] std::io::Error),
}
