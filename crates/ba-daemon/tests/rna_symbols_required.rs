//! The RNA binding (ba_rna_*) is linked like every other ba_* function: a library without one of
//! its symbols fails ba-daemon at load, naming the symbol, instead of running scripts without D
//! and C.

#![cfg(target_os = "linux")]

use std::path::{Path, PathBuf};
use std::process::Command;

/// Every function the shim headers in `include/` declare (BA_API ... ba_name(...)): `ba_shim.h`
/// and the per-area headers beside it (`ba_shim_freestyle.h`, ...), which blender-sys links too,
/// so a library missing one of their symbols fails the load as a library missing ba_rna_get does.
fn shim_functions(include: &Path) -> Vec<String> {
    let mut headers: Vec<PathBuf> = std::fs::read_dir(include)
        .expect("read include/")
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with("ba_shim") && name.ends_with(".h"))
        })
        .collect();
    headers.sort();
    assert!(
        !headers.is_empty(),
        "no ba_shim*.h under {}",
        include.display()
    );
    let mut names: Vec<String> = Vec::new();
    for header in headers {
        let text = std::fs::read_to_string(&header).expect("read a shim header");
        for declaration in text.split("BA_API").skip(1) {
            let head = declaration.split('(').next().unwrap_or_default();
            if let Some(name) = head.split_whitespace().last() {
                let name = name.trim_start_matches('*');
                if name.starts_with("ba_") && !names.iter().any(|known| known == name) {
                    names.push(name.to_string());
                }
            }
        }
    }
    names
}

#[test]
fn a_library_without_an_rna_symbol_fails_the_daemon_at_load_naming_it() {
    let lib = blender_sys::loaded_lib_path();
    let include = lib.parent().unwrap().join("include");
    let functions = shim_functions(&include);
    let missing = "ba_rna_get";
    assert!(
        functions.iter().any(|name| name == missing),
        "{functions:?}"
    );

    // A library with every function of the shim but that one.
    let dir = std::env::temp_dir().join(format!("ba-rna-symbols-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let source = dir.join("stub.c");
    let stubs: String = functions
        .iter()
        .filter(|name| *name != missing)
        .map(|name| format!("void {name}(void) {{}}\n"))
        .collect();
    std::fs::write(&source, stubs).unwrap();
    let built = Command::new("cc")
        .args(["-shared", "-fPIC", "-o"])
        .arg(dir.join("libbaku.so"))
        .arg(&source)
        .status()
        .expect("run cc");
    assert!(built.success());

    let out = Command::new(env!("CARGO_BIN_EXE_ba-daemon"))
        .arg("--help")
        .env("LD_LIBRARY_PATH", &dir)
        .output()
        .expect("run ba-daemon");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "the daemon started: {stderr}");
    assert!(
        stderr.contains(missing),
        "the load error does not name {missing}: {stderr}"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}
