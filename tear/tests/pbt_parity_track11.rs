//! Native library tests run inside the cage evaluator. Every case builds
//! its own input and compares the native result with an independent model
//! of the Blender 5.3 rule it implements.
#![allow(unexpected_cfgs)]
#[cfg(not(feature = "standalone-mbt"))]
#[test]
fn parity_track11() {
    assert!(
        std::process::Command::new(env!("CARGO"))
            .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/.."))
            .args([
                "test",
                "--locked",
                "--release",
                "-p",
                "ba-core",
                "--lib",
                "pbt_parity_track11"
            ])
            .status()
            .unwrap()
            .success()
    );
}

#[cfg(feature = "standalone-mbt")]
mod cases {}