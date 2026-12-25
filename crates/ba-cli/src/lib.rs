//! Library half of the `ba` CLI: argv parsing, typed flag coercion and the CLI error type, so
//! tests can drive them in-process. The binary (`src/main.rs`) uses these modules from here.

pub mod args;
pub mod error;
pub mod params;

// Let Tear drive the same offline transport seam as the binary's update tests.
#[cfg(feature = "test-hooks")]
pub mod changelog;
#[cfg(feature = "test-hooks")]
#[allow(dead_code)]
mod client;
#[cfg(feature = "test-hooks")]
pub mod extension_cmd;
#[cfg(feature = "test-hooks")]
#[allow(dead_code)]
mod session;
#[cfg(feature = "test-hooks")]
pub mod output;
#[cfg(feature = "test-hooks")]
pub mod update;
#[cfg(feature = "test-hooks")]
pub use ba_commands::blood_compile;
#[cfg(feature = "test-hooks")]
#[allow(dead_code)]
pub mod edit;
#[cfg(feature = "test-hooks")]
pub mod shape_guide;
