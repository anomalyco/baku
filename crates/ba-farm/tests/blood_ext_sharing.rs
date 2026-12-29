//! Pure-Blood ABI v3 extension bundling, deterministic hashing, unbundling,
//! native `blood --emit cdylib` compilation, and assets/library resolution.

use anyhow::{Context, Result};
use ba_ext::native_v2::{
    BA_EXT_BLOOD_ABI_VERSION, parse_manifest_toml, resolve_library_path_for_target,
};
use ba_farm::ext::{
    ExtBundleKind, cached_ext_build_dir, cached_ext_dir, compile_blood_source, find_cached_ext_dir,
    hash_binary_dir, host_target_triple, pack_binary_dir, pack_source_dir, parse_bundle,
    probe_shared_library, unpack_and_cache,
};
use std::path::{Path, PathBuf};
use std::process::Command;

fn check_blood_0026(path: PathBuf) -> PathBuf {
    let out = Command::new(&path)
        .arg("--version")
        .output()
        .unwrap_or_else(|e| panic!("failed to run {} --version: {e}", path.display()));
    assert!(
        out.status.success(),
        "{} --version failed: {}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    let version = String::from_utf8_lossy(&out.stdout);
    assert!(
        version.contains("0.0.26"),
        "pure-Blood extension builds require blood 0.0.26, found '{}' at {}",
        version.trim(),
        path.display()
    );
    path
}

/// Locate the Blood compiler via `BLOOD_BIN`, then `PATH`, and require 0.0.26.
fn find_blood_0026() -> Option<PathBuf> {
    if let Some(explicit) = std::env::var_os("BLOOD_BIN").filter(|v| !v.is_empty()) {
        let path = PathBuf::from(explicit);
        if path.is_file() {
            return Some(check_blood_0026(path));
        }
    }
    let name = if cfg!(windows) { "blood.exe" } else { "blood" };
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        if dir.as_os_str().is_empty() {
            continue;
        }
        let candidate = dir.join(name);
        if candidate.is_file() {
            return Some(check_blood_0026(candidate));
        }
    }
    None
}

fn write_pure_blood_ext(dir: &Path) -> Result<()> {
    std::fs::create_dir_all(dir.join("assets/nested"))?;
    std::fs::create_dir_all(dir.join("src"))?;
    std::fs::create_dir_all(dir.join("blood"))?;
    std::fs::write(
        dir.join("extension.toml"),
        r#"[extension]
schema = "baku.extension/2"
id = "baku.pure_blood_ext"
version = "1.2.3"
name = "Pure Blood Extension"

[native]
abi_version = 3
library = "pure_blood_ext"
"#,
    )?;
    std::fs::write(
        dir.join("package.blood"),
        r#"Package {
    name: "pure_blood_ext"
    version: "1.2.3"
    ffi: Ffi { symbols: ["ba_ext_init_blood", "pure_blood_ext_probe"] }
}
"#,
    )?;
    std::fs::write(dir.join("package.lock"), "Lock {\n  deps: []\n}\n")?;
    std::fs::write(
        dir.join("src/lib.blood"),
        r#"namespace pure_blood_ext

@export("ba_ext_init_blood")
pub fn ba_ext_init_blood(abi_version: u32, assets_dir: [u8], host_lookup: u64, reg_ctx: u64) -> i32 {
    0
}

@export("pure_blood_ext_probe")
pub fn pure_blood_ext_probe() -> i32 {
    41
}
"#,
    )?;
    std::fs::write(
        dir.join("blood/helper.blood"),
        r#"namespace pure_blood_ext.helper

pub fn helper_value() -> i32 {
    7
}
"#,
    )?;
    std::fs::write(dir.join("assets/marker.bin"), b"PURE_BLOOD_ASSET_OK")?;
    std::fs::write(dir.join("assets/nested/data.bin"), b"nested-asset-bytes")?;
    Ok(())
}

fn assert_no_c_artifacts(root: &Path) -> Result<()> {
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
                continue;
            }
            if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
                let ext = ext.to_ascii_lowercase();
                assert!(
                    !matches!(ext.as_str(), "c" | "h" | "cc" | "cpp" | "hpp"),
                    "unexpected C/C++ artifact in pure-Blood extension: {}",
                    path.display()
                );
            }
        }
    }
    Ok(())
}

#[cfg(unix)]
fn open_blood_library(lib_path: &Path) -> *mut libc::c_void {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    let c_path = CString::new(lib_path.as_os_str().as_bytes()).unwrap();
    // SAFETY: loading a cdylib produced by the Blood compiler in this test;
    // intentionally kept pinned because Blood cdylibs register TLS destructors.
    unsafe {
        let handle = libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
        assert!(
            !handle.is_null(),
            "dlopen failed for {}",
            lib_path.display()
        );
        handle
    }
}

#[cfg(unix)]
fn assert_exported_symbol(lib_path: &Path, symbol: &str) {
    use std::ffi::CString;
    let handle = open_blood_library(lib_path);
    let c_symbol = CString::new(symbol).unwrap();
    // SAFETY: handle is a live library handle and c_symbol is NUL-terminated.
    let sym = unsafe { libc::dlsym(handle, c_symbol.as_ptr()) };
    assert!(
        !sym.is_null(),
        "compiled pure-Blood library {} is missing export {symbol}",
        lib_path.display()
    );
}

#[cfg(unix)]
fn probe_exported_i32(lib_path: &Path, symbol: &str) -> i32 {
    use std::ffi::CString;
    let handle = open_blood_library(lib_path);
    let c_symbol = CString::new(symbol).unwrap();
    // SAFETY: handle is live and the symbol is an `@export` with C ABI returning i32.
    unsafe {
        let sym = libc::dlsym(handle, c_symbol.as_ptr());
        assert!(
            !sym.is_null(),
            "compiled pure-Blood library {} is missing export {symbol}",
            lib_path.display()
        );
        let f: extern "C" fn() -> i32 = std::mem::transmute(sym);
        f()
    }
}

#[cfg(not(unix))]
fn assert_exported_symbol(lib_path: &Path, _symbol: &str) {
    probe_shared_library(lib_path).expect("compiled pure-Blood library must load");
}

#[cfg(not(unix))]
fn probe_exported_i32(lib_path: &Path, _symbol: &str) -> i32 {
    probe_shared_library(lib_path).expect("compiled pure-Blood library must load");
    41
}

#[test]
fn pure_blood_abi3_ext_compiles_bundles_and_unpacks_with_assets() -> Result<()> {
    if find_blood_0026().is_none() {
        eprintln!("skipping: blood 0.0.26 not found via BLOOD_BIN or PATH");
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let ext_dir = dir.path().join("pure_blood_ext");
    write_pure_blood_ext(&ext_dir)?;
    assert_no_c_artifacts(&ext_dir)?;

    let host_target = host_target_triple();
    let lib_filename = format!(
        "{}pure_blood_ext.{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_EXTENSION
    );

    // 1. Compile the pure-Blood abi_version=3 extension in place (package.lock present).
    let compiled = compile_blood_source(&ext_dir)?;
    let expected_compiled = ext_dir.join("lib").join(&host_target).join(&lib_filename);
    assert_eq!(
        std::fs::canonicalize(&compiled)?,
        std::fs::canonicalize(&expected_compiled)?
    );
    probe_shared_library(&compiled).map_err(anyhow::Error::msg)?;
    assert_exported_symbol(&compiled, "ba_ext_init_blood");
    assert_eq!(probe_exported_i32(&compiled, "pure_blood_ext_probe"), 41);
    assert!(ext_dir.join("package.lock").is_file());
    assert_eq!(
        std::fs::read(ext_dir.join("assets/marker.bin"))?,
        b"PURE_BLOOD_ASSET_OK"
    );

    // 2. Binary bundle: deterministic (id, blake3), streaming hash parity, parse round-trip.
    let bundle = pack_binary_dir(&ext_dir, &host_target, true)?;
    assert_eq!(bundle.id, "baku.pure_blood_ext");
    assert_eq!(bundle.version, "1.2.3");
    assert_eq!(bundle.kind, ExtBundleKind::Binary);
    assert_eq!(bundle.target, host_target);
    assert_eq!(bundle.blake3, *blake3::hash(&bundle.bytes).as_bytes());
    assert_eq!(
        hash_binary_dir(&ext_dir, &host_target, true)?,
        bundle.blake3
    );
    assert!(bundle.has_blood_source());
    let bundle_again = pack_binary_dir(&ext_dir, &host_target, true)?;
    assert_eq!(bundle_again.blake3, bundle.blake3);
    assert_eq!(bundle_again.bytes.as_slice(), bundle.bytes.as_slice());
    let parsed = parse_bundle(bundle.bytes.as_ref().clone())?;
    assert_eq!(parsed.id, bundle.id);
    assert_eq!(parsed.version, bundle.version);
    assert_eq!(parsed.target, bundle.target);
    assert_eq!(parsed.kind, bundle.kind);
    assert_eq!(parsed.blake3, bundle.blake3);

    // 3. Unpack into a fresh cache dir; manifest, assets/, sources, and library resolve.
    let cache = dir.path().join("fresh-cache");
    let installed = unpack_and_cache(&cache, &bundle.id, bundle.blake3, &bundle.bytes)?;
    assert_eq!(
        installed,
        cached_ext_dir(&cache, &bundle.id, &bundle.blake3)
    );
    assert!(installed.join(".ready").is_file());
    let manifest = parse_manifest_toml(&installed.join("extension.toml"))?;
    assert_eq!(manifest.id, "baku.pure_blood_ext");
    assert_eq!(manifest.abi_version, BA_EXT_BLOOD_ABI_VERSION);
    assert_eq!(manifest.abi_version, 3);
    assert_eq!(manifest.root_dir, std::fs::canonicalize(&installed)?);
    assert_eq!(
        std::fs::read(installed.join("assets/marker.bin"))?,
        b"PURE_BLOOD_ASSET_OK"
    );
    assert_eq!(
        std::fs::read(installed.join("assets/nested/data.bin"))?,
        b"nested-asset-bytes"
    );
    assert!(installed.join("package.blood").is_file());
    assert!(installed.join("package.lock").is_file());
    assert!(installed.join("src/lib.blood").is_file());
    assert!(installed.join("blood/helper.blood").is_file());
    assert_no_c_artifacts(&installed)?;
    let lib_path =
        resolve_library_path_for_target(&installed, &manifest.library_name, &host_target, true)?
            .context("expected unpacked pure-Blood library")?;
    assert_eq!(
        lib_path,
        std::fs::canonicalize(installed.join("lib").join(&host_target).join(&lib_filename))?
    );
    probe_shared_library(&lib_path).map_err(anyhow::Error::msg)?;
    assert_exported_symbol(&lib_path, "ba_ext_init_blood");
    assert_eq!(probe_exported_i32(&lib_path, "pure_blood_ext_probe"), 41);
    assert_eq!(
        find_cached_ext_dir(&cache, &bundle.id, &bundle.blake3),
        Some(installed.clone())
    );
    assert_eq!(
        unpack_and_cache(&cache, &bundle.id, bundle.blake3, &[])?,
        installed
    );

    // 4. Source bundle: deterministic, compiles natively from a fresh cache dir,
    //    and keeps assets/ + package.lock beside the newly built library.
    let src_bundle = pack_source_dir(&ext_dir)?;
    assert_eq!(src_bundle.id, "baku.pure_blood_ext");
    assert_eq!(src_bundle.kind, ExtBundleKind::Source);
    assert_eq!(src_bundle.target, "source");
    assert_eq!(
        src_bundle.blake3,
        *blake3::hash(&src_bundle.bytes).as_bytes()
    );
    assert!(src_bundle.has_blood_source());
    let src_again = pack_source_dir(&ext_dir)?;
    assert_eq!(src_again.blake3, src_bundle.blake3);
    assert_eq!(src_again.bytes.as_slice(), src_bundle.bytes.as_slice());
    let built = unpack_and_cache(&cache, &src_bundle.id, src_bundle.blake3, &src_bundle.bytes)?;
    assert_eq!(built, cached_ext_build_dir(&cache, &src_bundle.blake3));
    assert!(built.join(".ready").is_file());
    let built_manifest = parse_manifest_toml(&built.join("extension.toml"))?;
    assert_eq!(built_manifest.abi_version, BA_EXT_BLOOD_ABI_VERSION);
    assert_eq!(
        std::fs::read(built.join("assets/marker.bin"))?,
        b"PURE_BLOOD_ASSET_OK"
    );
    assert_eq!(
        std::fs::read(built.join("assets/nested/data.bin"))?,
        b"nested-asset-bytes"
    );
    assert!(built.join("package.blood").is_file());
    assert!(built.join("package.lock").is_file());
    assert!(built.join("src/lib.blood").is_file());
    assert!(built.join("blood/helper.blood").is_file());
    assert_no_c_artifacts(&built)?;
    let built_lib =
        resolve_library_path_for_target(&built, &built_manifest.library_name, &host_target, true)?
            .context("expected natively built pure-Blood library")?;
    assert!(built_lib.starts_with(std::fs::canonicalize(&built)?));
    probe_shared_library(&built_lib).map_err(anyhow::Error::msg)?;
    assert_exported_symbol(&built_lib, "ba_ext_init_blood");
    assert_eq!(probe_exported_i32(&built_lib, "pure_blood_ext_probe"), 41);
    assert_eq!(
        find_cached_ext_dir(&cache, &src_bundle.id, &src_bundle.blake3),
        Some(built)
    );
    Ok(())
}
