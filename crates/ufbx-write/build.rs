fn main() {
    println!("cargo:rerun-if-changed=vendor/ufbx_write.c");
    println!("cargo:rerun-if-changed=vendor/ufbx_write.h");
    println!("cargo:rerun-if-changed=src/shim.c");

    let mut build = cc::Build::new();
    build
        .file("vendor/ufbx_write.c")
        .file("src/shim.c")
        .include("vendor")
        .opt_level(2)
        .warnings(false);

    if !cfg!(target_env = "msvc") {
        build.flag("-std=c99");
    }

    build.compile("ufbx_write");

    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os == "linux" {
        println!("cargo:rustc-link-lib=m");
    }
}
