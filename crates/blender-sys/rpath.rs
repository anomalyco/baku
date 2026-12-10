// Where libblender_agent is installed, and the runtime search path for it. Shared by the build
// scripts of blender-sys and of every package that links it into an executable (binaries,
// tests, examples): Cargo applies a build script's link arguments only to its own package, so
// blender-sys cannot set the search path for its dependents.

/// The installed library directory: BLENDER_AGENT_LIB_DIR, else ~/opt/blender-agent-lib.
fn blender_agent_lib_dir() -> std::path::PathBuf {
    println!("cargo:rerun-if-env-changed=BLENDER_AGENT_LIB_DIR");
    if let Some(dir) = std::env::var_os("BLENDER_AGENT_LIB_DIR") {
        return dir.into();
    }
    let home = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .expect("set BLENDER_AGENT_LIB_DIR (no HOME/USERPROFILE to derive a default)");
    std::path::PathBuf::from(home)
        .join("opt")
        .join("blender-agent-lib")
}

/// Embeds the library directory and its `lib/` (Blender's bundled libraries) as runtime search
/// paths. Windows has no rpath: the DLL directory must be on PATH or next to the executable.
fn embed_lib_rpath() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        return;
    }
    let lib_dir = blender_agent_lib_dir();
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());
    println!(
        "cargo:rustc-link-arg=-Wl,-rpath,{}",
        lib_dir.join("lib").display()
    );
}
