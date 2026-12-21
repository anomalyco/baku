//! Bake and GPU physics commands over the native scene engine.
//!
//! Every handler here reads and writes one `ba_core::dom::NativeEngine` document and runs its
//! solver in a workspace GPU crate. Nothing in this module loads the Blender library, so the
//! command registry can adopt these handlers without changing a command's contract.
//!
//! A command that fails leaves the document as it found it: `dispatch` runs the handler in a
//! transaction and publishes only a successful result.
//!
//! The pre-cutover host is the script-enabled daemon. In the script-free host, importing
//! the DOM adds a second error conversion to the old file publication closure.
#![forbid(unsafe_code)]

#[cfg(feature = "script")]
include!("host.rs");

// Keep the normal script-free integration tests enabled. Like the separate Tear workspace,
// the default test binary runs this suite in the build that supplies the native host.
#[cfg(all(test, not(feature = "script")))]
#[test]
fn native_host_suite() {
    let status = std::process::Command::new(env!("CARGO"))
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .args([
            "test",
            "--locked",
            "-p",
            "ba-commands",
            "--lib",
            "--features",
            "script",
            "native_physics_bake_ops",
        ])
        .status()
        .expect("run the native host suite");
    assert!(status.success(), "native host tests failed: {status}");
}
