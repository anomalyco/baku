//! Bake and GPU physics commands over the native scene engine.
//!
//! Every handler here reads and writes one `ba_core::dom::NativeEngine` document and runs its
//! solver in a workspace GPU crate. Nothing in this module loads the Blender library, so the
//! command registry can adopt these handlers without changing a command's contract.
//!
//! A command that fails leaves the document as it found it: `dispatch` runs the handler in a
//! transaction and publishes only a successful result.
#![forbid(unsafe_code)]

include!("host.rs");
