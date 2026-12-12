use std::env;
use std::path::{Path, PathBuf};

include!("rpath.rs");

/// The library directory this build links against: BAKU_LIB_DIR (a lane's build), else
/// the default install's ~/opt/baku/lib. Only for linking and for the target dir's lib
/// links (blender-sys/build.rs); never recorded in a binary.
fn baku_lib_dir() -> std::path::PathBuf {
    println!("cargo:rerun-if-env-changed=BAKU_LIB_DIR");
    if let Some(dir) = std::env::var_os("BAKU_LIB_DIR") {
        return dir.into();
    }
    let home = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .expect("set BAKU_LIB_DIR (no HOME/USERPROFILE to derive a default)");
    std::path::PathBuf::from(home)
        .join("opt")
        .join("baku")
        .join("lib")
}

fn main() {
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let lib_dir = baku_lib_dir();

    println!(
        "cargo:rerun-if-changed={}",
        lib_dir.join("include/ba_shim.h").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        lib_dir.join("include/ba_shim_freestyle.h").display()
    );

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

    // Searched through the target dir's lib link, which also puts the library on the library path
    // of what cargo runs (tests, cargo run): cargo adds a build script's search paths that are
    // inside the target dir. Test executables sit at a depth that varies with the cargo version,
    // so their ../lib cannot be counted on.
    let search = link_target_lib(&lib_dir).unwrap_or_else(|| lib_dir.clone());
    println!("cargo:rustc-link-search=native={}", search.display());
    println!(
        "cargo:rustc-link-search=native={}",
        search.join("lib").display()
    );
    println!("cargo:rustc-link-lib=dylib=baku");
    embed_lib_rpath();
}

/// The target dir laid out as an install: <target>/lib links to the library this build links
/// against, so the executables in <target>/<profile> find it in their ../lib (embed_lib_rpath),
/// and <target>/<profile>/lib is the same link, the search path inside the target dir. Returns it.
fn link_target_lib(lib_dir: &Path) -> Option<PathBuf> {
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        return None;
    }
    // OUT_DIR is under <target>/<profile>/build/ (<target>/<triple>/<profile>/build/ with
    // --target); how deep below it depends on the cargo version.
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
    let profile = out
        .ancestors()
        .find(|dir| dir.file_name().is_some_and(|name| name == "build"))
        .and_then(Path::parent)?;
    let target_dir = lib_dir
        .canonicalize()
        .unwrap_or_else(|_| lib_dir.to_path_buf());
    for dir in [Some(profile), profile.parent()].into_iter().flatten() {
        let link = dir.join("lib");
        let tmp = dir.join(".lib.tmp");
        let _ = std::fs::remove_file(&tmp);
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&target_dir, &tmp)
                .and_then(|()| std::fs::rename(&tmp, &link))
                .unwrap_or_else(|e| {
                    panic!("link {} -> {}: {e}", link.display(), target_dir.display())
                });
        }
    }
    Some(profile.join("lib"))
}
