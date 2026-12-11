//! The RNA binding (ba_rna_*) is linked like every other ba_* function: a library without one of
//! its symbols fails ba-daemon at load, naming the symbol, instead of running scripts without D
//! and C.

#![cfg(target_os = "linux")]

use std::path::Path;
use std::process::Command;

/// Every function ba_shim.h declares (BA_API ... ba_name(...)).
fn shim_functions(header: &Path) -> Vec<String> {
    let text = std::fs::read_to_string(header).expect("read ba_shim.h");
    let mut names = Vec::new();
    for declaration in text.split("BA_API").skip(1) {
        let head = declaration.split('(').next().unwrap_or_default();
        if let Some(name) = head.split_whitespace().last() {
            let name = name.trim_start_matches('*');
            if name.starts_with("ba_") && !names.iter().any(|known| known == name) {
                names.push(name.to_string());
            }
        }
    }
    names
}

#[test]
fn a_library_without_an_rna_symbol_fails_the_daemon_at_load_naming_it() {
    let lib = blender_sys::loaded_lib_path();
    let header = lib.parent().unwrap().join("include").join("ba_shim.h");
    let functions = shim_functions(&header);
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
        .arg(dir.join("libblender_agent.so"))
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
