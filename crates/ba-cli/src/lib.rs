//! Library half of the `ba` CLI: argv parsing, typed flag coercion, the CLI error type,
//! and the shared command/host-bridge entry points used by both `src/main.rs` and
//! `crates/ba-host-bridge`.

extern crate self as ba_cli;

pub mod args;
pub mod error;
pub mod host_bridge;
pub mod params;

use args::Globals;
use error::CliError;
#[cfg(feature = "farm")]
use host_bridge::attach_recovery;
use host_bridge::run_session_list;
use output as out;

#[cfg(feature = "test-hooks")]
pub use ba_commands::blood_compile;
#[cfg(not(feature = "test-hooks"))]
use ba_commands::blood_compile;
#[cfg(feature = "test-hooks")]
pub mod changelog;
#[cfg(not(feature = "test-hooks"))]
mod changelog;
#[allow(dead_code)]
mod client;
#[cfg(all(feature = "farm", feature = "test-hooks"))]
pub mod cloud;
#[cfg(all(feature = "farm", not(feature = "test-hooks")))]
mod cloud;
mod diag_cmd;
mod diff_cmd;
#[cfg(feature = "test-hooks")]
#[allow(dead_code)]
pub mod edit;
#[cfg(not(feature = "test-hooks"))]
mod edit;
#[cfg(feature = "test-hooks")]
pub mod extension_cmd;
#[cfg(not(feature = "test-hooks"))]
mod extension_cmd;
mod fluid_cmd;
mod gpu_cmd;
mod image;
mod native;
mod observe;
#[cfg(feature = "test-hooks")]
pub mod output;
#[cfg(not(feature = "test-hooks"))]
mod output;
mod registry_cmds;
mod run_cmd;
#[allow(dead_code)]
mod session;
#[cfg(feature = "test-hooks")]
pub mod shape_guide;
#[cfg(not(feature = "test-hooks"))]
mod shape_guide;
mod tasks_cmd;
mod texture;
#[cfg(feature = "test-hooks")]
pub mod update;
#[cfg(not(feature = "test-hooks"))]
mod update;
#[cfg(feature = "farm")]
mod worker;