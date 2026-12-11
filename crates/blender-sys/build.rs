use std::env;

include!("rpath.rs");

fn main() {
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let lib_dir = baku_lib_dir();

    println!(
        "cargo:rerun-if-changed={}",
        lib_dir.join("include/ba_shim.h").display()
    );
    // default_lib_path() falls back to the directory this build linked against.
    println!("cargo:rustc-env=BA_LINKED_LIB_DIR={}", lib_dir.display());

    let lib_file = match target_os.as_str() {
        "windows" => "baku.dll",
        "macos" => "libbaku.dylib",
        _ => "libbaku.so",
    };
    let lib_path = lib_dir.join(lib_file);
    if !lib_path.exists() {
        panic!(
            "{lib_file} not found at {}. Run tools/build-blender.sh or set BAKU_LIB_DIR.",
            lib_path.display()
        );
    }

    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!(
        "cargo:rustc-link-search=native={}",
        lib_dir.join("lib").display()
    );
    println!("cargo:rustc-link-lib=dylib=baku");
    embed_lib_rpath();
}
