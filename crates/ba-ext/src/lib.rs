//! `ba-ext`: Baku's generic native extension host (`ba-ext` v2, `abi_version = 2`).
//!
//! Pure Rust, zero JSON, zero Blender dependency:
//! - [`native_v2`]: `extension.toml` discovery, C11/Blood shared-library loading (`ba_ext_v2.h`),
//!   and packed binary codecs for state slots, ops, evaluators, panels, and overlays.
//! - [`eval_v3`]: version 3 evaluator output, actor inputs, and `BLA1` library payloads.

pub mod eval_v3;
pub mod native_v2;
