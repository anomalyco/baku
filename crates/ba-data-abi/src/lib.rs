//! Thin, zero-parser Rust C-ABI client for the pure-Blood `ba_data` layer
//! (`blood/ba-blend`, `blood/ba-scene-graph`, `blood/ba-frames`, `blood/ba-ext`).
//!
//! No `.blend`, SDNA, zstd/gzip, `BSG1`, frame-store/PNG, `extension.toml`, or
//! `BEV2` parser or business logic lives in this crate: every operation
//! dispatches over packed little-endian binary payloads to pure Blood through
//! [`hook`].

#![deny(unsafe_op_in_unsafe_fn)]

pub mod hook;
pub(crate) mod wire;

pub mod blend;
pub mod ext;
#[cfg(feature = "frames")]
pub mod frames;
pub mod scene_graph;