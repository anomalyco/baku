fn main() {
    println!("cargo:rerun-if-env-changed=BAKU_STATIC_DATA_LIB");
    if std::env::var_os("CARGO_FEATURE_STATIC_DATA").is_some() {
        let lib_path = std::env::var("BAKU_STATIC_DATA_LIB")
            .expect("static-data feature requires BAKU_STATIC_DATA_LIB=/path/to/libba_data.a");
        let path = std::path::Path::new(&lib_path);
        let dir = path
            .parent()
            .expect("BAKU_STATIC_DATA_LIB must have a parent directory");
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .expect("BAKU_STATIC_DATA_LIB must be valid UTF-8");
        let name = stem.strip_prefix("lib").unwrap_or(stem);
        println!("cargo:rerun-if-changed={}", path.display());
        println!("cargo:rustc-link-search=native={}", dir.display());
        println!("cargo:rustc-link-lib=static={name}");
        let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
        if target_os == "linux" {
            println!("cargo:rustc-link-lib=pthread");
            println!("cargo:rustc-link-lib=dl");
            println!("cargo:rustc-link-lib=m");
        } else if target_os == "macos" {
            println!("cargo:rustc-link-lib=pthread");
        }
    }
}