//! Pure-Blood ABI v3 extension fixture integration tests: every hook, trap firewall,
//! raw shared-library loading without a manifest, and manifest/ABI rejection.

use ba_ext::eval_v3::ChannelKind;
use ba_ext::native_v2::{
    BA_EXT_BLOOD_ABI_VERSION, BA_EXT_ERR_INVALID_ARG, BA_EXT_ERR_NOT_FOUND, BA_EXT_ERR_VALIDATION,
    NativeExtError, NativeExtRegistry,
    OverlayEventV1, PanelControlPayloadV2, decode_eval_v2, decode_overlay_v1, decode_panel_v2,
    encode_overlay_event_v1, host_target_triple, target_lib_filenames,
};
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
        "skipping pure-Blood extension test: blood >= 0.0.26 not found via BLOOD_BIN or PATH"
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

struct CompiledFixture {
    _tmp: tempfile::TempDir,
    root: PathBuf,
    lib_path: PathBuf,
}

fn compile_fixture(blood: &Path) -> CompiledFixture {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("blood_ext");
    copy_dir(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/blood_ext"),
        &root,
    );
    let target = host_target_triple();
    let filename = target_lib_filenames("blood_ext", &target)
        .into_iter()
        .next()
        .expect("host target library filename");
    let lib_path = root.join("lib").join(&target).join(&filename);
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
    CompiledFixture {
        _tmp: tmp,
        root,
        lib_path,
    }
}

fn parse_assets_reply(bytes: &[u8]) -> (String, Vec<u8>) {
    assert!(bytes.len() >= 8, "assets reply too short: {}", bytes.len());
    let dir_len = u32::from_le_bytes(bytes[0..4].try_into().unwrap()) as usize;
    let dir_end = 4 + dir_len;
    assert!(dir_end + 4 <= bytes.len());
    let dir = String::from_utf8(bytes[4..dir_end].to_vec()).unwrap();
    let marker_len =
        u32::from_le_bytes(bytes[dir_end..dir_end + 4].try_into().unwrap()) as usize;
    let marker_start = dir_end + 4;
    assert_eq!(marker_start + marker_len, bytes.len());
    (dir, bytes[marker_start..].to_vec())
}

fn echo_expected(req: &[u8]) -> Vec<u8> {
    let mut out = req.to_vec();
    out.push(req.iter().fold(0u8, |a, b| a ^ b));
    out
}

fn parse_u64_le(bytes: &[u8]) -> u64 {
    assert_eq!(bytes.len(), 8);
    u64::from_le_bytes(bytes.try_into().unwrap())
}

fn parse_f32_le(bytes: &[u8]) -> f32 {
    assert_eq!(bytes.len(), 4);
    f32::from_le_bytes(bytes.try_into().unwrap())
}

fn pin_library(path: &Path) {
    // Blood cdylibs register thread-local destructors; keep a handle mapped so
    // dropping the registry still runs the extension's shutdown callback without
    // unmapping TLS destructors.
    let lib = unsafe { libloading::Library::new(path) }.unwrap();
    std::mem::forget(lib);
}

fn assert_trapped(err: NativeExtError, target: &str) {
    match err {
        NativeExtError::Trapped {
            target: got,
            code,
            detail,
        } => {
            assert_eq!(got, target);
            assert_ne!(code, 0, "trap code must be non-zero");
            assert!(
                !detail.trim().is_empty(),
                "trap diagnostic must be non-empty"
            );
        }
        other => panic!("expected Trapped for {target}, got {other:?}"),
    }
}

#[test]
fn blood_ext_all_hooks_and_trap_recovery() {
    let Some(blood) = find_blood() else {
        return;
    };
    let fixture = compile_fixture(&blood);
    pin_library(&fixture.lib_path);
    let reg = NativeExtRegistry::new();
    let info = unsafe { reg.load_path(&fixture.root) }.unwrap();
    assert_eq!(info.ext_id, "test.blood_ext");
    assert_eq!(info.version, "1.0.0");
    assert_eq!(info.name, "Pure Blood Test Extension");
    assert!(!info.summary.is_empty());
    assert_eq!(
        info.root_dir,
        std::fs::canonicalize(&fixture.root).unwrap()
    );
    assert_eq!(
        info.assets_dir,
        std::fs::canonicalize(fixture.root.join("assets")).unwrap()
    );
    assert_eq!(
        info.library_path,
        std::fs::canonicalize(&fixture.lib_path)
            .unwrap()
            .to_string_lossy()
    );
    assert_eq!(
        reg.manifest_for_extension("test.blood_ext")
            .unwrap()
            .abi_version,
        3
    );
    let op_names: Vec<&str> = info.ops.iter().map(|o| o.name.as_str()).collect();
    for name in [
        "test.blood_ext.echo",
        "test.blood_ext.assets",
        "test.blood_ext.lib_path",
        "test.blood_ext.counter",
        "test.blood_ext.gpu_probe",
        "test.blood_ext.fail",
        "test.blood_ext.trap",
    ] {
        assert!(op_names.contains(&name), "missing op {name}");
    }
    assert_eq!(info.state_slots.len(), 1);
    assert_eq!(info.state_slots[0].slot_id, "test.blood_ext.slot");
    assert_eq!(info.state_slots[0].byte_size, 4);
    assert!(info.state_slots[0].blendable);
    assert_eq!(info.evaluators.len(), 1);
    assert_eq!(info.evaluators[0].eval_id, "test.blood_ext.eval");
    assert_eq!(info.panels.len(), 1);
    assert_eq!(info.panels[0].panel_id, "test.blood_ext.panel");
    assert_eq!(info.overlays.len(), 1);
    assert_eq!(info.overlays[0].overlay_id, "test.blood_ext.overlay");

    // Echo: write + len/cap + patch XOR checksum, including empty request.
    for req in [
        b"".as_slice(),
        b"hello blood".as_slice(),
        b"\x00\x01\xff".as_slice(),
    ] {
        let got = reg.call_op("test.blood_ext.echo", 0, req).unwrap();
        assert_eq!(got, echo_expected(req));
    }

    // Assets dir passed by Baku is real and marker.bin is readable.
    let assets = reg.call_op("test.blood_ext.assets", 0, &[]).unwrap();
    let (dir, marker) = parse_assets_reply(&assets);
    assert_eq!(Path::new(&dir), info.assets_dir.as_path());
    assert_eq!(marker, b"blood-ext-marker-v1\n");
    assert!(Path::new(&dir).join("marker.bin").is_file());

    // Canonical library path from ba_ext_reg_lib_path.
    let lib_path = reg.call_op("test.blood_ext.lib_path", 0, &[]).unwrap();
    assert_eq!(String::from_utf8(lib_path).unwrap(), info.library_path);

    // GPU probe record shape in a registry with no host lookup configured.
    let probe = reg.call_op("test.blood_ext.gpu_probe", 0, &[]).unwrap();
    assert_eq!(probe.len(), 4 + 18 + 1);
    let nonnull_count = u32::from_le_bytes(probe[0..4].try_into().unwrap());
    let flags_sum: u32 = probe[4..22].iter().map(|&b| u32::from(b)).sum();
    assert_eq!(nonnull_count, flags_sum);
    assert_eq!(probe[22], 0, "unknown symbol probe must be NULL");

    // Shared mutex counter across multiple concurrent threads.
    let results = std::sync::Mutex::new(Vec::<u64>::new());
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                for _ in 0..25 {
                    let bytes = reg.call_op("test.blood_ext.counter", 0, &[]).unwrap();
                    let value = parse_u64_le(&bytes);
                    results.lock().unwrap().push(value);
                }
            });
        }
    });
    let mut values = results.into_inner().unwrap();
    values.sort_unstable();
    assert_eq!(values, (1u64..=100).collect::<Vec<_>>());

    // Validation failure carries UTF-8 diagnostic.
    let err = reg.call_op("test.blood_ext.fail", 0, &[]).unwrap_err();
    match err {
        NativeExtError::CallFailed {
            target,
            status,
            detail,
        } => {
            assert_eq!(target, "test.blood_ext.fail");
            assert_eq!(status, BA_EXT_ERR_VALIDATION);
            assert_eq!(detail, "blood_ext deliberate validation failure");
        }
        other => panic!("expected CallFailed, got {other:?}"),
    }

    // State slot default / validate / blend.
    let def = reg.default_state("test.blood_ext.slot").unwrap();
    assert_eq!(def.len(), 4);
    assert!((parse_f32_le(&def) - 0.25).abs() < 1e-6);
    reg.validate_state("test.blood_ext.slot", &def).unwrap();
    assert!(reg.validate_state("test.blood_ext.slot", &[0u8; 3]).is_err());
    assert!(reg.validate_state("test.blood_ext.slot", &[0xff; 4]).is_err());
    let wide = 1.25f32.to_le_bytes().to_vec();
    let mid = reg
        .blend_state("test.blood_ext.slot", &def, &wide, 0.5)
        .unwrap();
    assert!((parse_f32_le(&mid) - 0.75).abs() < 1e-6);

    // Evaluator emits a valid BEV2 mesh.
    let eval_bytes = reg.eval("test.blood_ext.eval", &def, 10.0, &[]).unwrap();
    let eval = decode_eval_v2(&eval_bytes).unwrap();
    assert_eq!(eval.meshes.len(), 1);
    assert_eq!(eval.meshes[0].name, "BloodExt");
    assert_eq!(eval.meshes[0].positions.len(), 3);
    assert_eq!(eval.meshes[0].triangles.len(), 1);
    assert!((eval.meshes[0].positions[1][0] - 0.25).abs() < 1e-6);

    // Actor channels and setup.
    let actor = reg.actor("test.blood_ext.eval").unwrap();
    assert_eq!(actor.eval_id, "test.blood_ext.eval");
    assert_eq!(actor.channels.len(), 2);
    assert_eq!(actor.channels[0].name, "gain");
    assert_eq!(actor.channels[0].kind, ChannelKind::Float);
    assert!((actor.channels[0].value[0] - 0.5).abs() < 1e-6);
    assert_eq!(actor.channels[1].name, "aim");
    assert_eq!(actor.channels[1].kind, ChannelKind::Vec3);
    assert!((actor.channels[1].value[2] - 1.0).abs() < 1e-6);
    assert!(
        reg.actor_setup("test.blood_ext.eval", 0, "BloodActor", &def)
            .unwrap()
    );
    let bad_setup = reg
        .actor_setup("test.blood_ext.eval", 0, "BloodActor", &[0u8; 2])
        .unwrap_err();
    match bad_setup {
        NativeExtError::CallFailed { status, .. } => assert_eq!(status, BA_EXT_ERR_VALIDATION),
        other => panic!("expected CallFailed from setup, got {other:?}"),
    }

    // Panel BPN2 bound to slot offset 0.
    let state_half = 0.5f32.to_le_bytes().to_vec();
    let panel_bytes = reg
        .build_panel("test.blood_ext.panel", &state_half)
        .unwrap();
    let panel = decode_panel_v2(&panel_bytes).unwrap();
    assert_eq!(panel.panel_id, "test.blood_ext.panel");
    assert_eq!(panel.slot_id, "test.blood_ext.slot");
    assert_eq!(panel.sections.len(), 1);
    assert_eq!(panel.sections[0].controls.len(), 1);
    match &panel.sections[0].controls[0].payload {
        PanelControlPayloadV2::SliderF32 { value, .. } => {
            assert!((*value - 0.5).abs() < 1e-6)
        }
        other => panic!("unexpected panel payload: {other:?}"),
    }

    // Overlay BOV1 + drag event BVE1 updates slot state.
    let overlay_bytes = reg
        .build_overlay("test.blood_ext.overlay", &state_half, 0.0)
        .unwrap();
    let overlay = decode_overlay_v1(&overlay_bytes).unwrap();
    assert_eq!(overlay.overlay_id, "test.blood_ext.overlay");
    assert_eq!(overlay.primitives.len(), 1);
    assert!((overlay.primitives[0].points[0][0] - 0.25).abs() < 1e-6);
    let event = encode_overlay_event_v1(&OverlayEventV1 {
        phase: 1,
        flags: 0,
        hit_id: 1,
        pos: [0.5, 0.0, 0.0],
        delta: [0.25, 0.0, 0.0],
        frame: 0.0,
    });
    let next_state = reg
        .overlay_event("test.blood_ext.overlay", &state_half, &event)
        .unwrap();
    assert_eq!(next_state.len(), 4);
    assert!((parse_f32_le(&next_state) - 0.75).abs() < 1e-6);

    // Library BLB1 listing + BLA1 apply.
    let (_raw, items) = reg.library_listing("test.blood_ext.lib").unwrap();
    assert_eq!(items.len(), 2);
    assert_eq!(items[0].id, "half");
    assert_eq!(items[1].id, "full");
    let applied = reg
        .library_apply("test.blood_ext.lib", "half", &def)
        .unwrap();
    assert!(applied.state.is_none());
    assert_eq!(applied.channels.len(), 1);
    assert_eq!(applied.channels[0].name, "gain");
    assert_eq!(applied.channels[0].kind, ChannelKind::Float);
    assert!((applied.channels[0].v[0] - 0.5).abs() < 1e-6);
    let applied_full = reg
        .library_apply("test.blood_ext.lib", "full", &def)
        .unwrap();
    assert!((applied_full.channels[0].v[0] - 1.0).abs() < 1e-6);
    let not_found = reg
        .library_apply("test.blood_ext.lib", "missing", &def)
        .unwrap_err();
    match not_found {
        NativeExtError::CallFailed { status, .. } => assert_eq!(status, BA_EXT_ERR_NOT_FOUND),
        other => panic!("expected CallFailed from library_apply, got {other:?}"),
    }

    // Trap firewall: op trap and eval trap, then same-thread and cross-thread recovery.
    let trap_err = reg.call_op("test.blood_ext.trap", 0, &[]).unwrap_err();
    assert_trapped(trap_err, "test.blood_ext.trap");
    let after = reg.call_op("test.blood_ext.counter", 0, &[]).unwrap();
    assert_eq!(parse_u64_le(&after), 101);
    assert_eq!(
        reg.call_op("test.blood_ext.echo", 0, b"ok").unwrap(),
        echo_expected(b"ok")
    );
    std::thread::scope(|scope| {
        scope.spawn(|| {
            let c = reg.call_op("test.blood_ext.counter", 0, &[]).unwrap();
            assert_eq!(parse_u64_le(&c), 102);
            assert_eq!(
                reg.call_op("test.blood_ext.echo", 0, b"thread").unwrap(),
                echo_expected(b"thread")
            );
        });
    });

    let eval_trap = reg
        .eval("test.blood_ext.eval", &def, -1000.0, &[])
        .unwrap_err();
    assert_trapped(eval_trap, "test.blood_ext.eval");
    let c = reg.call_op("test.blood_ext.counter", 0, &[]).unwrap();
    assert_eq!(parse_u64_le(&c), 103);
    assert_eq!(
        reg.call_op("test.blood_ext.echo", 0, b"recovered").unwrap(),
        echo_expected(b"recovered")
    );
    std::thread::scope(|scope| {
        scope.spawn(|| {
            let c = reg.call_op("test.blood_ext.counter", 0, &[]).unwrap();
            assert_eq!(parse_u64_le(&c), 104);
            assert_eq!(
                reg.call_op("test.blood_ext.echo", 0, b"thread2").unwrap(),
                echo_expected(b"thread2")
            );
        });
    });

    // Shutdown: dropping the registry frees the extension box cleanly; a fresh copy reloads.
    drop(reg);
    let reload_root = fixture._tmp.path().join("reload");
    std::fs::create_dir_all(reload_root.join("assets")).unwrap();
    let target_name = fixture.lib_path.file_name().unwrap().to_owned();
    let reload_lib = reload_root.join(&target_name);
    std::fs::copy(&fixture.lib_path, &reload_lib).unwrap();
    pin_library(&reload_lib);
    std::fs::copy(
        fixture.root.join("assets/marker.bin"),
        reload_root.join("assets/marker.bin"),
    )
    .unwrap();
    let reload_reg = NativeExtRegistry::new();
    unsafe { reload_reg.load_path(&reload_lib) }.unwrap();
    let first = reload_reg.call_op("test.blood_ext.counter", 0, &[]).unwrap();
    assert_eq!(parse_u64_le(&first), 1);
    drop(reload_reg);
}

#[test]
fn blood_ext_raw_library_loading_and_manifest_abi_rules() {
    let Some(blood) = find_blood() else {
        return;
    };
    let fixture = compile_fixture(&blood);
    let tmp = tempfile::tempdir().unwrap();
    let target = host_target_triple();

    // Raw shared-library loading without extension.toml resolves assets/ beside the library.
    let raw_root = tmp.path().join("raw");
    std::fs::create_dir_all(raw_root.join("assets")).unwrap();
    let raw_name = target_lib_filenames("blood_ext", &target)
        .into_iter()
        .next()
        .unwrap();
    let raw_lib = raw_root.join(&raw_name);
    std::fs::copy(&fixture.lib_path, &raw_lib).unwrap();
    pin_library(&raw_lib);

    // The entry point itself rejects ABI versions other than 3.
    {
        let lib = unsafe { libloading::Library::new(&raw_lib) }.unwrap();
        let init: unsafe extern "C" fn(u32, *const u8, usize, usize, usize) -> i32 =
            unsafe { *lib.get(b"ba_ext_init_blood\0").unwrap() };
        let rejected = unsafe { init(2, std::ptr::null(), 0, 0, 0) };
        assert_eq!(rejected, BA_EXT_ERR_INVALID_ARG);
    }
    std::fs::copy(
        fixture.root.join("assets/marker.bin"),
        raw_root.join("assets/marker.bin"),
    )
    .unwrap();
    let reg = NativeExtRegistry::new();
    let info = unsafe { reg.load_path(&raw_lib) }.unwrap();
    assert_eq!(
        info.root_dir,
        std::fs::canonicalize(&raw_root).unwrap()
    );
    assert_eq!(
        info.assets_dir,
        std::fs::canonicalize(raw_root.join("assets")).unwrap()
    );
    assert_eq!(
        info.library_path,
        std::fs::canonicalize(&raw_lib)
            .unwrap()
            .to_string_lossy()
    );
    let assets = reg.call_op("test.blood_ext.assets", 0, &[]).unwrap();
    let (dir, marker) = parse_assets_reply(&assets);
    assert_eq!(Path::new(&dir), info.assets_dir.as_path());
    assert_eq!(marker, b"blood-ext-marker-v1\n");
    drop(reg);

    // abi_version = 2 manifest must be rejected explicitly.
    let compat_root = tmp.path().join("compat");
    std::fs::create_dir_all(&compat_root).unwrap();
    std::fs::write(
        compat_root.join("extension.toml"),
        r#"[extension]
schema = "baku.extension/2"
id = "test.blood_ext.compat"
version = "1.0.0"
name = "Compat Blood Ext"

[native]
abi_version = 2
library = "blood_ext"
"#,
    )
    .unwrap();
    let compat_reg = NativeExtRegistry::new();
    let err = unsafe { compat_reg.load_path(&compat_root) }.unwrap_err();
    match err {
        NativeExtError::AbiMismatch {
            expected, actual, ..
        } => {
            assert_eq!(expected, BA_EXT_BLOOD_ABI_VERSION);
            assert_eq!(actual, 2);
        }
        other => panic!("expected AbiMismatch for abi 2, got {other:?}"),
    }

    // abi_version = 3 manifest pointing at a pure-Blood cdylib without ba_ext_init_blood
    // must fail explicitly with MissingSymbol.
    let legacy_root = tmp.path().join("legacy");
    std::fs::create_dir_all(&legacy_root).unwrap();
    let legacy_src = tmp.path().join("legacy_only");
    std::fs::create_dir_all(legacy_src.join("src")).unwrap();
    std::fs::write(
        legacy_src.join("package.blood"),
        r#"Package {
    name: "legacy_only"
    version: "1.0.0"
    toolchain: "0.0.26"
    ffi: Ffi { symbols: ["@indirect", "legacy_only_ping"] }
}
"#,
    )
    .unwrap();
    std::fs::write(
        legacy_src.join("src/legacy_only.blood"),
        r#"namespace legacy_only

@export("legacy_only_ping")
pub fn legacy_only_ping() -> i32 { 7 }
"#,
    )
    .unwrap();
    let legacy_filename = target_lib_filenames("legacy_only", &target)
        .into_iter()
        .next()
        .unwrap();
    let legacy_lib = legacy_root.join("lib").join(&target).join(&legacy_filename);
    std::fs::create_dir_all(legacy_lib.parent().unwrap()).unwrap();
    let output = Command::new(&blood)
        .args([
            "--no-color",
            "build",
            "legacy_only",
            "--release",
            "--emit",
            "cdylib",
            "-o",
        ])
        .arg(&legacy_lib)
        .current_dir(&legacy_src)
        .env("BLOOD_TOOLCHAIN", "local")
        .output()
        .expect("spawn blood build for legacy_only");
    assert!(
        output.status.success(),
        "blood build failed for legacy_only:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        legacy_lib.is_file(),
        "blood build did not produce {}",
        legacy_lib.display()
    );
    pin_library(&legacy_lib);
    std::fs::write(
        legacy_root.join("extension.toml"),
        r#"[extension]
schema = "baku.extension/2"
id = "test.blood_ext.legacy_only"
version = "1.0.0"
name = "Legacy Only"

[native]
abi_version = 3
library = "legacy_only"
"#,
    )
    .unwrap();
    let legacy_reg = NativeExtRegistry::new();
    let err = unsafe { legacy_reg.load_path(&legacy_root) }.unwrap_err();
    match err {
        NativeExtError::MissingSymbol { symbol, .. } => {
            assert_eq!(symbol, "ba_ext_init_blood");
        }
        other => panic!("expected MissingSymbol ba_ext_init_blood, got {other:?}"),
    }
}
