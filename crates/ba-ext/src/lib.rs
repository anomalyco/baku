//! `ba-ext`: Baku's generic native extension host (pure-Blood `abi_version = 3`).
//!
//! Pure Rust, zero JSON, zero Blender dependency:
//! - [`native_v2`]: `extension.toml` discovery and pure-Blood shared-library loading
//!   (`ba_ext_init_blood`), plus packed binary codecs for state slots, ops, evaluators,
//!   panels, and overlays.
//! - [`eval_v3`]: version 3 evaluator output, actor inputs, and `BLA1` library payloads.

pub mod eval_v3;
pub mod native_v2;
