//! Headless Baku Edit. [`Project`] is the single writer for a portable
//! catalog, named timelines, undo/redo, snapshots and verified masters.
//! Keep a resolved [`Timeline`] while scrubbing. Read the next viewport with
//! [`Timeline::window`], follow [`Project::deltas`] and submit one revision-
//! checked [`Project::apply`] when a gesture commits.
//!
//! Codecs load only for native media work. A Rune host can inject its own
//! source renderer via [`Project::build_with`]; no UI, CLI or Blender linkage.
#![deny(unsafe_op_in_unsafe_fn)]

mod asset;
mod blob;
mod build;
mod cache;
mod catalog;
pub mod codec;
pub mod color;
pub mod compositor;
mod conform;
mod diagnostics;
pub mod dsp;
pub mod evidence;
mod export;
mod ingest;
pub mod lineage;
mod master;
pub mod meter;
pub mod mix;
pub mod model;
pub mod mp4;
mod overlay;
pub use overlay::Overlay;
pub mod paint;
mod parallel;
mod picture;
mod plate;
mod project;
mod ranges;
mod raster;
mod reel;
mod request;
mod resample;
mod scoped;
mod sound;
mod takes;
pub use takes::{
    DiskTake, PathOp, discover_takes, frame_lock, mark_delivery, register_render, render_lock,
};
pub mod time;
mod window;

pub use asset::{Asset, AssetIndex, MediaKind};
pub use blob::Blob;
pub use build::{BeatCheck, Build, MediaIndex, Movie, Qa, Sheet};
pub use catalog::{Catalog, Pages, RenderSettings, Scene};
pub use model::*;
pub use picture::{Renderer, Segment};
pub use project::{Delta, Op, PROJECT_SCHEMA, Project, Revision, SnapshotDiff, Summary};
pub use reel::PinnedFrame;
pub use request::{ACTIONS, request, request_with_media_root};
pub const MIX_HELP: &str = include_str!("mix-help.txt");
pub use ingest::decode_audio_48k_stereo;
pub use sound::{AudioSource, SoundProof};
pub use window::{Item, Window};
