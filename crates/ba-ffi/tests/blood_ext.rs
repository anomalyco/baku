//! Pure-Blood ABI v3 extension fixture through \`ba-ffi\`: real \`ba_host_lookup\` wiring
//! for GPU/solver hooks, and trap recovery through the C ABI call path.

use ba_ffi::BaStatus;
use std::ffi::{CStr, CString};
use std::path::{Path, PathBuf};
use std::process::Command;

fn blood_version(path: &Path) -> (u32, u32, u32) {
    let out = Command::new(path)
        .arg("--version")
        .output()
        .unwrap_or_else(|e| panic!("failed to run {} --version: {e}", path.display()));
    assert!(
        out.status.success(),
        "{} --version failed: {}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8_lossy(&out.stdout);
    let line = text
        .lines()
        .find(|l| l.trim_start().starts_with("blood "))
        .unwrap_or_else(|| panic!("unexpected blood --version output: {text:?}"));
    let token = line
        .trim_start_matches("blood")
        .split_whitespace()
        .next()
        .expect("missing version token");
    let mut parts = token.split('.');
    let major = parts
        .next()
        .and_then(|s| s.parse::<u32>().ok())
        .expect("major version");
    let minor = parts
        .next()
        .and_then(|s| s.parse::<u32>().ok())
        .expect("minor version");
    let patch = parts
        .next()
        .map(|s| s.split(|c: char| !c.is_ascii_digit()).next().unwrap_or(""))
        .and_then(|s| s.parse::<u32>().ok())
        .expect("patch version");
    (major, minor, patch)
}

fn find_blood() -> Option<PathBuf> {
    if let Some(explicit) = std::env::var_os("BLOOD_BIN").filter(|v| !v.is_empty()) {
        let path = PathBuf::from(explicit);
        assert!(
            path.is_file(),
            "BLOOD_BIN points to a missing file: {}",
            path.display()
        );
        let version = blood_version(&path);
        assert!(
            version >= (0, 0, 26),
            "BLOOD_BIN {} is blood {}.{}.{}, require >= 0.0.26",
            path.display(),
            version.0,
            version.1,
            version.2
        );
        return Some(path);
    }
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        if dir.as_os_str().is_empty() {
            continue;
        }
        let candidate = dir.join(if cfg!(windows) { "blood.exe" } else { "blood" });
        if candidate.is_file() && blood_version(&candidate) >= (0, 0, 26) {
            return Some(candidate);
        }
    }
    eprintln!(
        "skipping pure-Blood ba-ffi test: blood >= 0.0.26 not found via BLOOD_BIN or PATH"
    );
    None
}

fn copy_dir(src: &Path, dst: &Path) {
    std::fs::create_dir_all(dst).unwrap();
    for entry in std::fs::read_dir(src).unwrap() {
        let entry = entry.unwrap();
        let target = dst.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_dir(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), target).unwrap();
        }
    }
}

fn compile_fixture(blood: &Path) -> (tempfile::TempDir, PathBuf) {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("blood_ext");
    copy_dir(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("blood/ba-ext/testdata/blood_ext"),
        &root,
    );
    let target = format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH);
    let filename = match std::env::consts::OS {
        "linux" | "freebsd" | "netbsd" | "openbsd" | "android" => "libblood_ext.so",
        "macos" | "darwin" | "ios" => "libblood_ext.dylib",
        "windows" => "blood_ext.dll",
        _ => panic!("unsupported host OS for cdylib test"),
    };
    let lib_path = root.join("lib").join(&target).join(filename);
    std::fs::create_dir_all(lib_path.parent().unwrap()).unwrap();
    let output = Command::new(blood)
        .args([
            "--no-color",
            "build",
            "blood_ext",
            "--release",
            "--emit",
            "cdylib",
            "-o",
        ])
        .arg(&lib_path)
        .current_dir(&root)
        .env("BLOOD_TOOLCHAIN", "local")
        .output()
        .expect("spawn blood build");
    assert!(
        output.status.success(),
        "blood build failed for fixture:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        lib_path.is_file(),
        "blood build did not produce {}",
        lib_path.display()
    );
    (tmp, root)
}

fn call_op(op: &str, req: &[u8]) -> (BaStatus, Vec<u8>, String) {
    let name = CString::new(op).unwrap();
    let mut out = vec![0u8; 4096];
    let mut out_len = 0usize;
    let st = unsafe {
        ba_ffi::ba_ext_call(
            0,
            name.as_ptr(),
            req.as_ptr(),
            req.len(),
            out.as_mut_ptr(),
            out.len(),
            &mut out_len,
        )
    };
    let message = unsafe { CStr::from_ptr(ba_ffi::ba_last_error()) }
        .to_string_lossy()
        .into_owned();
    if st == BaStatus::Ok {
        out.truncate(out_len);
    } else {
        out.clear();
    }
    (st, out, message)
}

fn call_eval(eval_id: &str, slot: &[u8], frame: f32) -> (BaStatus, Vec<u8>, String) {
    let name = CString::new(eval_id).unwrap();
    let mut out = vec![0u8; 4096];
    let mut out_len = 0usize;
    let st = unsafe {
        ba_ffi::ba_ext_eval(
            name.as_ptr(),
            slot.as_ptr(),
            slot.len(),
            frame,
            std::ptr::null(),
            0,
            out.as_mut_ptr(),
            out.len(),
            &mut out_len,
        )
    };
    let message = unsafe { CStr::from_ptr(ba_ffi::ba_last_error()) }
        .to_string_lossy()
        .into_owned();
    if st == BaStatus::Ok {
        out.truncate(out_len);
    } else {
        out.clear();
    }
    (st, out, message)
}

fn echo_expected(req: &[u8]) -> Vec<u8> {
    let mut out = req.to_vec();
    out.push(req.iter().fold(0u8, |a, b| a ^ b));
    out
}

#[test]
fn blood_ext_gpu_hooks_and_trap_recovery_through_ba_ffi() {
    let Some(blood) = find_blood() else {
        return;
    };
    let (_tmp, root) = compile_fixture(&blood);
    let reg = ba_ffi::native_ext_registry();
    let info = unsafe { reg.load_path(&root) }.unwrap();
    assert_eq!(info.ext_id, "test.blood_ext");

    // gpu_probe through the real C ABI: every GPU/solver hook resolves via ba_host_lookup.
    let (st, probe, message) = call_op("test.blood_ext.gpu_probe", &[]);
    assert_eq!(st, BaStatus::Ok, "gpu_probe failed: {message}");
    assert_eq!(probe.len(), 4 + 18 + 1);
    let nonnull_count = u32::from_le_bytes(probe[0..4].try_into().unwrap());
    assert_eq!(nonnull_count, 18, "all GPU/solver hooks must resolve");
    for (index, flag) in probe[4..22].iter().enumerate() {
        assert_eq!(*flag, 1, "hook #{index} resolved NULL");
    }
    assert_eq!(probe[22], 0, "unknown symbol must resolve NULL");

    // Trap through ba_ext_call, then counter/echo recovery on the same thread and another.
    let (st, _out, message) = call_op("test.blood_ext.trap", &[]);
    assert_eq!(st, BaStatus::Engine);
    assert!(message.contains("trapped"), "unexpected trap message: {message:?}");
    assert!(!message.trim().is_empty());

    let (st, counter, message) = call_op("test.blood_ext.counter", &[]);
    assert_eq!(st, BaStatus::Ok, "counter after trap failed: {message}");
    assert_eq!(u64::from_le_bytes(counter.try_into().unwrap()), 1);

    let (st, echo, message) = call_op("test.blood_ext.echo", b"after trap");
    assert_eq!(st, BaStatus::Ok, "echo after trap failed: {message}");
    assert_eq!(echo, echo_expected(b"after trap"));

    std::thread::spawn(|| {
        let (st, counter, message) = call_op("test.blood_ext.counter", &[]);
        assert_eq!(st, BaStatus::Ok, "thread counter failed: {message}");
        assert_eq!(u64::from_le_bytes(counter.try_into().unwrap()), 2);
        let (st, echo, message) = call_op("test.blood_ext.echo", b"thread");
        assert_eq!(st, BaStatus::Ok, "thread echo failed: {message}");
        assert_eq!(echo, echo_expected(b"thread"));
    })
    .join()
    .unwrap();

    // Evaluator trap through ba_ext_eval, then recovery through ba_ext_call.
    let slot = 0.25f32.to_le_bytes();
    let (st, _out, message) = call_eval("test.blood_ext.eval", &slot, -1000.0);
    assert_eq!(st, BaStatus::Engine);
    assert!(message.contains("trapped"), "unexpected eval trap message: {message:?}");
    let (st, counter, message) = call_op("test.blood_ext.counter", &[]);
    assert_eq!(st, BaStatus::Ok, "counter after eval trap failed: {message}");
    assert_eq!(u64::from_le_bytes(counter.try_into().unwrap()), 3);
    let (st, eval, message) = call_eval("test.blood_ext.eval", &slot, 0.0);
    assert_eq!(st, BaStatus::Ok, "eval after trap failed: {message}");
    assert!(!eval.is_empty());
}
