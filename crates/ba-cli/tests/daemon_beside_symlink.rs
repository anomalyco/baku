//! `ba` started through a symlink in another folder (a `~/.local/bin/ba` link into an install)
//! starts the `ba-daemon` beside the binary itself, not beside the link. On macOS
//! `current_exe()` is the path `ba` was started by; Linux already resolves it.
#![cfg(unix)]

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;

fn ba_bin() -> PathBuf {
    std::env::var_os("BAKU_TEST_BA_BIN")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("BAKU_BIN").filter(|v| !v.is_empty()))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_ba")))
}

fn copy_sibling_blood_runtime(src_bin: &Path, dst_bin: &Path) {
    let Ok(src_real) = std::fs::canonicalize(src_bin) else {
        return;
    };
    let (Some(src_prefix), Some(dst_dir)) =
        (src_real.parent().and_then(Path::parent), dst_bin.parent())
    else {
        return;
    };
    let src_lib_dir = src_prefix.join("lib");
    let mut copied_any = false;
    for name in ["libba_ffi.so", "libba_ffi.dylib"] {
        let src_lib = src_lib_dir.join(name);
        if !src_lib.is_file() {
            continue;
        }
        copied_any = true;
        if let Some(dst_prefix) = dst_dir.parent() {
            let dst_lib_dir = dst_prefix.join("lib");
            std::fs::create_dir_all(&dst_lib_dir).unwrap();
            let dst_lib = dst_lib_dir.join(name);
            if !dst_lib.exists() {
                std::fs::hard_link(&src_lib, &dst_lib)
                    .or_else(|_| std::fs::copy(&src_lib, &dst_lib).map(|_| ()))
                    .unwrap();
            }
        }
        let beside_lib = dst_dir.join("lib");
        if !beside_lib.exists() && beside_lib.symlink_metadata().is_err() {
            let _ = std::os::unix::fs::symlink("../lib", &beside_lib);
        }
    }
    if copied_any {
        let src_bindings = src_prefix.join("bindings/blood");
        if src_bindings.is_dir()
            && let Some(dst_prefix) = dst_dir.parent()
        {
            let dst_bindings = dst_prefix.join("bindings/blood");
            if !dst_bindings.exists() && dst_bindings.symlink_metadata().is_err() {
                std::fs::create_dir_all(dst_prefix.join("bindings")).unwrap();
                let _ = std::os::unix::fs::symlink(&src_bindings, &dst_bindings);
            }
        }
    }
}

#[test]
fn ba_through_a_symlink_starts_the_daemon_beside_the_binary() {
    let root = ba_test_support::test_root().join(format!("ba-symlinked-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let (install, links) = (root.join("install/bin"), root.join("links"));
    std::fs::create_dir_all(&install).unwrap();
    std::fs::create_dir_all(&links).unwrap();
    let src_ba = ba_bin();
    let dst_ba = install.join("ba");
    std::fs::copy(&src_ba, &dst_ba).unwrap();
    copy_sibling_blood_runtime(&src_ba, &dst_ba);
    // A daemon that only says it was started, beside the binary; none beside the link or on PATH.
    let daemon = install.join("ba-daemon");
    std::fs::write(
        &daemon,
        "#!/bin/sh\necho started > \"$(dirname \"$0\")/started\"\nexit 3\n",
    )
    .unwrap();
    std::fs::set_permissions(&daemon, std::fs::Permissions::from_mode(0o755)).unwrap();
    std::os::unix::fs::symlink(install.join("ba"), links.join("ba")).unwrap();

    let output = Command::new(links.join("ba"))
        .args(["--session", "symlinked", "daemon", "start"])
        .env_clear()
        .env("PATH", "/usr/bin:/bin")
        .env("HOME", &root)
        .env("BAKU_RUNTIME_DIR", root.join("runtime"))
        .output()
        .expect("run ba through the symlink");
    let started = install.join("started").exists();
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let _ = std::fs::remove_dir_all(&root);
    assert!(
        started,
        "the daemon beside the binary was not started: {text}"
    );
}
