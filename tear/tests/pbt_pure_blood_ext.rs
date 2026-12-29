//! Pure-Blood ABI v3 extension end-to-end and farm coverage:
//! compiles the zero-C/C++-header fixture `crates/ba-ext/testdata/blood_ext` with
//! Blood >= 0.0.26, loads it through `ba_ffi` with the real `ba_host_lookup`,
//! exercises echo/assets/gpu_probe/counter/trap callbacks, verifies farm
//! `BAEXTB01` source and binary bundling into the content-addressed cache with
//! preserved assets, and checks direct host hook lookup aliases.

use anyhow::{Context, Result, ensure};
use ba_farm::ext::{
    ExtBundleKind, cached_ext_build_dir, cached_ext_dir, find_cached_ext_dir, host_target_triple,
    pack_binary_dir, pack_source_dir, parse_bundle, probe_shared_library, unpack_and_cache,
};
use ba_ffi::{BaStatus, ba_ext_call, ba_ext_load, ba_host_lookup};
use std::ffi::{CStr, CString, c_void};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;
use tear_pbt::prelude::*;

fn fixture_source_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("repository root")
        .join("crates/ba-ext/testdata/blood_ext")
}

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
        .find(|line| line.trim_start().starts_with("blood "))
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

fn find_blood_0026() -> Option<PathBuf> {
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

fn assert_no_c_or_h_files(root: &Path) {
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                stack.push(path);
                continue;
            }
            if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
                let ext = ext.to_ascii_lowercase();
                assert!(
                    !matches!(ext.as_str(), "c" | "h" | "cc" | "cpp" | "hpp" | "m" | "mm"),
                    "unexpected C/C++ source or header in pure-Blood extension: {}",
                    path.display()
                );
            }
        }
    }
}

struct Fixture {
    _tmp: tempfile::TempDir,
    ext_dir: PathBuf,
    lib_path: PathBuf,
}

fn compile_fixture(blood: &Path) -> Fixture {
    let tmp = tempfile::tempdir().unwrap();
    let ext_dir = tmp.path().join("blood_ext");
    copy_dir(&fixture_source_dir(), &ext_dir);
    assert_no_c_or_h_files(&ext_dir);

    let target = host_target_triple();
    let filename = format!(
        "{}blood_ext.{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_EXTENSION
    );
    let lib_path = ext_dir.join("lib").join(&target).join(filename);
    std::fs::create_dir_all(lib_path.parent().unwrap()).unwrap();

    let mut cmd = Command::new(blood);
    cmd.args([
        "--no-color",
        "build",
        "blood_ext",
        "--release",
        "--emit",
        "cdylib",
        "-o",
    ])
    .arg(&lib_path)
    .current_dir(&ext_dir)
    .env("BLOOD_TOOLCHAIN", "local");
    if std::env::var_os("BLOOD_CACHE_DIR").is_none() {
        let cache = tmp.path().join("blood-cache");
        std::fs::create_dir_all(&cache).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&cache, std::fs::Permissions::from_mode(0o700)).unwrap();
        }
        cmd.env("BLOOD_CACHE_DIR", &cache);
    }
    let output = cmd.output().expect("spawn blood build");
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
    Fixture {
        _tmp: tmp,
        ext_dir,
        lib_path,
    }
}

fn blood_ext_fixture() -> Option<&'static Fixture> {
    static FIXTURE: OnceLock<Option<Fixture>> = OnceLock::new();
    FIXTURE
        .get_or_init(|| {
            let blood = find_blood_0026()?;
            Some(compile_fixture(&blood))
        })
        .as_ref()
}

fn last_error() -> String {
    // SAFETY: ba_last_error always returns a valid NUL-terminated thread-local string.
    unsafe { CStr::from_ptr(ba_ffi::ba_last_error()) }
        .to_string_lossy()
        .into_owned()
}

fn load_extension(root: &Path) -> String {
    let path = CString::new(root.to_str().expect("UTF-8 extension path")).unwrap();
    let mut id = [0u8; 128];
    let mut len = 0usize;
    let status = unsafe { ba_ext_load(path.as_ptr(), id.as_mut_ptr(), id.len(), &mut len) };
    assert_eq!(status, BaStatus::Ok, "ba_ext_load failed: {}", last_error());
    assert!(
        len > 0 && len <= id.len(),
        "invalid extension id length {len}"
    );
    String::from_utf8(id[..len].to_vec()).unwrap()
}

struct Loaded {
    #[allow(dead_code)]
    ext_id: String,
}

fn loaded() -> Option<&'static Loaded> {
    static LOADED: OnceLock<Option<Loaded>> = OnceLock::new();
    LOADED
        .get_or_init(|| {
            let fixture = blood_ext_fixture()?;
            let ext_id = load_extension(&fixture.ext_dir);
            assert_eq!(ext_id, "test.blood_ext");
            Some(Loaded { ext_id })
        })
        .as_ref()
}

fn call_op(op: &str, req: &[u8]) -> (BaStatus, Vec<u8>, String) {
    let name = CString::new(op).unwrap();
    let mut out = vec![0u8; 8192];
    let mut out_len = 0usize;
    let status = unsafe {
        ba_ext_call(
            0,
            name.as_ptr(),
            req.as_ptr(),
            req.len(),
            out.as_mut_ptr(),
            out.len(),
            &mut out_len,
        )
    };
    let message = last_error();
    if status == BaStatus::Ok {
        assert!(out_len <= out.len());
        out.truncate(out_len);
    } else {
        out.clear();
    }
    (status, out, message)
}

fn echo_expected(req: &[u8]) -> Vec<u8> {
    let mut out = req.to_vec();
    out.push(req.iter().fold(0u8, |a, b| a ^ b));
    out
}

fn parse_assets_reply(bytes: &[u8]) -> (String, Vec<u8>) {
    assert!(bytes.len() >= 8, "assets reply too short: {}", bytes.len());
    let dir_len = u32::from_le_bytes(bytes[0..4].try_into().unwrap()) as usize;
    let dir_end = 4 + dir_len;
    assert!(dir_end + 4 <= bytes.len(), "truncated assets directory");
    let dir = String::from_utf8(bytes[4..dir_end].to_vec()).unwrap();
    let marker_len = u32::from_le_bytes(bytes[dir_end..dir_end + 4].try_into().unwrap()) as usize;
    let marker_start = dir_end + 4;
    assert_eq!(
        marker_start + marker_len,
        bytes.len(),
        "unexpected trailing bytes in assets reply"
    );
    (dir, bytes[marker_start..].to_vec())
}

fn parse_counter(bytes: &[u8]) -> u64 {
    assert_eq!(bytes.len(), 8, "counter must be little-endian u64");
    u64::from_le_bytes(bytes.try_into().unwrap())
}

#[tear_pbt::test(profile = "pr")]
fn p_pure_blood_ext_ops_trap_and_gpu_probe() {
    let Some(_loaded) = loaded() else {
        eprintln!("skipping pure-Blood extension test: blood >= 0.0.26 not found");
        return;
    };
    let fixture = blood_ext_fixture().unwrap();
    assert_no_c_or_h_files(&fixture_source_dir());

    property(r#gen::vec(r#gen::u8_range(0..=255), 0..=384), |_cx, req| {
        let (st, out, msg) = call_op("test.blood_ext.echo", &req);
        assert_eq!(st, BaStatus::Ok, "echo failed: {msg}");
        assert_eq!(out, echo_expected(&req));

        let (st, before, msg) = call_op("test.blood_ext.counter", &[]);
        assert_eq!(st, BaStatus::Ok, "counter failed: {msg}");
        let before = parse_counter(&before);
        let (st, after, msg) = call_op("test.blood_ext.counter", &[]);
        assert_eq!(st, BaStatus::Ok, "counter failed: {msg}");
        let after = parse_counter(&after);
        assert!(
            after > before,
            "counter must advance: before={before} after={after}"
        );
    })
    .seed(0x424c_4f44_0025)
    .property_id("P-BLOOD-EXT-1")
    .title("pure-Blood ABI v3 extension echoes payloads and advances its mutex counter")
    .check();

    // assets: assets_dir plus marker.bin bytes returned through the extension callbacks.
    let (st, out, msg) = call_op("test.blood_ext.assets", &[]);
    assert_eq!(st, BaStatus::Ok, "assets failed: {msg}");
    let (dir, marker) = parse_assets_reply(&out);
    assert_eq!(
        PathBuf::from(dir),
        std::fs::canonicalize(fixture.ext_dir.join("assets")).unwrap()
    );
    let expected_marker = std::fs::read(fixture.ext_dir.join("assets/marker.bin")).unwrap();
    assert!(!expected_marker.is_empty());
    assert_eq!(marker, expected_marker);

    // lib_path: canonical library path registered through ba_ext_reg_lib_path.
    let (st, out, msg) = call_op("test.blood_ext.lib_path", &[]);
    assert_eq!(st, BaStatus::Ok, "lib_path failed: {msg}");
    assert_eq!(
        PathBuf::from(String::from_utf8(out).unwrap()),
        std::fs::canonicalize(&fixture.lib_path).unwrap()
    );

    // gpu_probe: fixture checks all 18 GPU/solver hooks and one unknown symbol.
    let (st, probe, msg) = call_op("test.blood_ext.gpu_probe", &[]);
    assert_eq!(st, BaStatus::Ok, "gpu_probe failed: {msg}");
    assert_eq!(probe.len(), 4 + 18 + 1);
    assert_eq!(
        u32::from_le_bytes(probe[0..4].try_into().unwrap()),
        18,
        "all 18 GPU/solver hooks must resolve non-null"
    );
    for (index, flag) in probe[4..22].iter().enumerate() {
        assert_eq!(*flag, 1, "GPU/solver hook #{index} resolved null");
    }
    assert_eq!(probe[22], 0, "unknown symbol must resolve null");

    // Trap firewall: trap returns an error without aborting; echo and counter recover.
    let (st, before, msg) = call_op("test.blood_ext.counter", &[]);
    assert_eq!(st, BaStatus::Ok, "counter before trap failed: {msg}");
    let before_trap = parse_counter(&before);
    let (st, _out, msg) = call_op("test.blood_ext.trap", &[]);
    assert_eq!(st, BaStatus::Engine, "trap must return Engine error: {msg}");
    assert!(
        msg.contains("test.blood_ext.trap") && msg.contains("trapped"),
        "unexpected trap diagnostic: {msg:?}"
    );
    let (st, out, msg) = call_op("test.blood_ext.echo", b"after trap");
    assert_eq!(st, BaStatus::Ok, "echo after trap failed: {msg}");
    assert_eq!(out, echo_expected(b"after trap"));
    let (st, after, msg) = call_op("test.blood_ext.counter", &[]);
    assert_eq!(st, BaStatus::Ok, "counter after trap failed: {msg}");
    assert_eq!(
        parse_counter(&after),
        before_trap + 1,
        "counter must increment exactly once after trap recovery"
    );
}

#[test]
fn pure_blood_ext_host_lookup_resolves_required_hooks_and_rejects_unknown() {
    let lookup = |name: &str| -> *const c_void {
        // SAFETY: name is valid UTF-8 bytes for name.len() reads.
        unsafe { ba_host_lookup(name.as_ptr(), name.len()) }
    };
    for name in [
        "ba_links_new",
        "links_new",
        "scene_garments",
        "ba_scene_garments",
        "hair_settle_raw",
        "ba_hair_settle_raw",
        "soft_layer_raw",
        "ba_soft_layer_raw",
    ] {
        assert!(
            !lookup(name).is_null(),
            "ba_host_lookup({name:?}) returned null"
        );
    }
    assert_eq!(lookup("ba_links_new"), lookup("links_new"));
    assert_eq!(lookup("scene_garments"), lookup("ba_scene_garments"));
    assert_eq!(lookup("hair_settle_raw"), lookup("ba_hair_settle_raw"));
    assert_eq!(lookup("soft_layer_raw"), lookup("ba_soft_layer_raw"));

    assert!(lookup("definitely_not_a_baku_symbol").is_null());
    assert!(lookup("ba_unknown_hook").is_null());
    assert!(lookup("").is_null());
    assert_eq!(
        unsafe { ba_host_lookup(std::ptr::null(), 4) },
        std::ptr::null()
    );
    assert_eq!(
        unsafe { ba_host_lookup(b"scene_garments".as_ptr(), 0) },
        std::ptr::null()
    );
    let invalid_utf8 = [0xffu8, 0xfe, 0x80];
    assert_eq!(
        unsafe { ba_host_lookup(invalid_utf8.as_ptr(), invalid_utf8.len()) },
        std::ptr::null()
    );
}

#[test]
fn pure_blood_ext_farm_bundle_unpacks_preserves_assets_and_loads() -> Result<()> {
    let Some(fixture) = blood_ext_fixture() else {
        eprintln!("skipping pure-Blood farm extension test: blood >= 0.0.26 not found");
        return Ok(());
    };
    let source_fixture = fixture_source_dir();
    assert_no_c_or_h_files(&source_fixture);

    let host_target = host_target_triple();
    let marker_on_disk = std::fs::read(source_fixture.join("assets/marker.bin"))?;
    assert!(!marker_on_disk.is_empty());

    // Pack the pristine source fixture (no compiled artifacts) as a deterministic
    // BAEXTB01 source bundle.
    let source_tmp = tempfile::tempdir()?;
    let source_dir = source_tmp.path().join("blood_ext");
    copy_dir(&source_fixture, &source_dir);
    let bundle = pack_source_dir(&source_dir).context("pack source extension")?;
    assert_eq!(bundle.kind, ExtBundleKind::Source);
    assert_eq!(bundle.id, "test.blood_ext");
    assert_eq!(bundle.version, "1.0.0");
    assert!(bundle.has_blood_source());
    assert_eq!(bundle.blake3, *blake3::hash(&bundle.bytes).as_bytes());
    let parsed = parse_bundle(bundle.bytes.as_ref().clone())?;
    assert_eq!(parsed.id, bundle.id);
    assert_eq!(parsed.blake3, bundle.blake3);
    assert_eq!(parsed.kind, ExtBundleKind::Source);
    let repacked = pack_source_dir(&source_dir)?;
    assert_eq!(repacked.blake3, bundle.blake3);
    assert_eq!(repacked.bytes, bundle.bytes);

    let cache = tempfile::tempdir()?;
    let installed = unpack_and_cache(cache.path(), &bundle.id, bundle.blake3, &bundle.bytes)
        .context("unpack source bundle")?;
    let expected_cache = cached_ext_build_dir(cache.path(), &bundle.blake3);
    assert_eq!(installed, expected_cache);
    assert_eq!(
        find_cached_ext_dir(cache.path(), &bundle.id, &bundle.blake3).as_deref(),
        Some(installed.as_path())
    );
    assert!(installed.join(".ready").is_file());
    assert!(installed.join("extension.toml").is_file());
    assert_eq!(
        std::fs::read(installed.join("assets/marker.bin"))?,
        marker_on_disk
    );
    assert_no_c_or_h_files(&installed);
    let cached_hit = unpack_and_cache(cache.path(), &bundle.id, bundle.blake3, &[])?;
    assert_eq!(cached_hit, installed);

    let lib_filename = format!(
        "{}blood_ext.{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_EXTENSION
    );
    let built_lib = installed.join("lib").join(&host_target).join(&lib_filename);
    assert!(
        built_lib.is_file(),
        "source bundle did not compile {}",
        built_lib.display()
    );
    probe_shared_library(&built_lib)
        .map_err(anyhow::Error::msg)
        .context("farm-built source library must load cleanly")?;

    // A prebuilt binary bundle from the manually compiled fixture also round-trips
    // through the fast cache path with assets intact.
    assert_no_c_or_h_files(&fixture.ext_dir);
    let binary_bundle =
        pack_binary_dir(&fixture.ext_dir, &host_target, true).context("pack binary extension")?;
    assert_eq!(binary_bundle.kind, ExtBundleKind::Binary);
    assert_eq!(binary_bundle.id, "test.blood_ext");
    assert_eq!(
        binary_bundle.blake3,
        *blake3::hash(&binary_bundle.bytes).as_bytes()
    );
    let binary_parsed = parse_bundle(binary_bundle.bytes.as_ref().clone())?;
    assert_eq!(binary_parsed.id, binary_bundle.id);
    assert_eq!(binary_parsed.blake3, binary_bundle.blake3);

    let binary_cache = tempfile::tempdir()?;
    let installed_binary = unpack_and_cache(
        binary_cache.path(),
        &binary_bundle.id,
        binary_bundle.blake3,
        &binary_bundle.bytes,
    )
    .context("unpack binary bundle")?;
    assert_eq!(
        installed_binary,
        cached_ext_dir(
            binary_cache.path(),
            &binary_bundle.id,
            &binary_bundle.blake3
        )
    );
    assert_eq!(
        find_cached_ext_dir(
            binary_cache.path(),
            &binary_bundle.id,
            &binary_bundle.blake3
        )
        .as_deref(),
        Some(installed_binary.as_path())
    );
    assert!(installed_binary.join(".ready").is_file());
    assert_eq!(
        std::fs::read(installed_binary.join("assets/marker.bin"))?,
        marker_on_disk
    );
    let binary_lib = installed_binary
        .join("lib")
        .join(&host_target)
        .join(&lib_filename);
    assert!(
        binary_lib.is_file(),
        "binary bundle did not install {}",
        binary_lib.display()
    );
    probe_shared_library(&binary_lib)
        .map_err(anyhow::Error::msg)
        .context("farm-installed binary library must load cleanly")?;

    // Load the farm-built cached extension through ba_ext_load in a clean process
    // so the process-wide registry has no prior extension with this id loaded.
    let exe = std::env::current_exe()?;
    let output = Command::new(&exe)
        .args([
            "--ignored",
            "--exact",
            "pure_blood_ext_farm_cached_load_sentinel",
            "--test-threads=1",
        ])
        .env("BAKU_TEAR_BLOOD_EXT_CACHE_DIR", &installed)
        .output()?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    ensure!(
        output.status.success() && stdout.contains("1 passed"),
        "farm-cached extension load sentinel failed: status={:?}\nstdout:\n{stdout}\nstderr:\n{stderr}",
        output.status
    );
    Ok(())
}

#[test]
#[ignore = "sentinel: only run by pure_blood_ext_farm_bundle_unpacks_preserves_assets_and_loads"]
fn pure_blood_ext_farm_cached_load_sentinel() -> Result<()> {
    let root = PathBuf::from(std::env::var("BAKU_TEAR_BLOOD_EXT_CACHE_DIR")?);
    let ext_id = load_extension(&root);
    assert_eq!(ext_id, "test.blood_ext");

    let (st, out, msg) = call_op("test.blood_ext.echo", b"farm cached");
    assert_eq!(st, BaStatus::Ok, "echo failed: {msg}");
    assert_eq!(out, echo_expected(b"farm cached"));

    let (st, out, msg) = call_op("test.blood_ext.assets", &[]);
    assert_eq!(st, BaStatus::Ok, "assets failed: {msg}");
    let (dir, marker) = parse_assets_reply(&out);
    assert_eq!(
        PathBuf::from(dir),
        std::fs::canonicalize(root.join("assets"))?
    );
    assert_eq!(
        marker,
        std::fs::read(root.join("assets/marker.bin"))?,
        "farm-cached assets/marker.bin must match disk"
    );

    let (st, probe, msg) = call_op("test.blood_ext.gpu_probe", &[]);
    assert_eq!(st, BaStatus::Ok, "gpu_probe failed: {msg}");
    assert_eq!(probe.len(), 4 + 18 + 1);
    assert_eq!(
        u32::from_le_bytes(probe[0..4].try_into().unwrap()),
        18,
        "all 18 GPU/solver hooks must resolve through real ba_host_lookup"
    );
    for (index, flag) in probe[4..22].iter().enumerate() {
        assert_eq!(*flag, 1, "GPU/solver hook #{index} resolved null");
    }
    assert_eq!(probe[22], 0, "unknown symbol must resolve null");
    Ok(())
}
