use ba_ext::native_v2::{
    BA_EXT_BLOOD_ABI_VERSION, NativeExtError, NativeExtRegistry, OverlayEventV1,
    PanelControlPayloadV2, decode_eval_v2, decode_ext_list_v2, decode_overlay_v1, decode_panel_v2,
    discover_manifests, encode_ext_list_v2, encode_overlay_event_v1, host_target_triple,
    target_lib_filenames,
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

fn pin_library(path: &Path) {
    // Blood cdylibs register thread-local destructors; keep a handle mapped so
    // dropping the registry still runs the extension's shutdown callback without
    // unmapping TLS destructors.
    let lib = unsafe { libloading::Library::new(path) }.unwrap();
    std::mem::forget(lib);
}

fn build_blood_cdylib(blood: &Path, src_dir: &Path, root: &Path, package: &str, library: &str) -> PathBuf {
    copy_dir(src_dir, root);
    let target = host_target_triple();
    let filename = target_lib_filenames(library, &target)
        .into_iter()
        .next()
        .expect("host target library filename");
    let lib_path = root.join("lib").join(&target).join(&filename);
    std::fs::create_dir_all(lib_path.parent().unwrap()).unwrap();
    let output = Command::new(blood)
        .args([
            "--no-color",
            "build",
            package,
            "--release",
            "--emit",
            "cdylib",
            "-o",
        ])
        .arg(&lib_path)
        .current_dir(root)
        .env("BLOOD_TOOLCHAIN", "local")
        .output()
        .expect("spawn blood build");
    assert!(
        output.status.success(),
        "blood build failed for {package}:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        lib_path.is_file(),
        "blood build did not produce {}",
        lib_path.display()
    );
    lib_path
}

#[test]
fn generic_native_v2_all_five_hooks_and_manifest_discovery() {
    let Some(blood) = find_blood() else {
        return;
    };
    let tmp = tempfile::tempdir().unwrap();
    let xdg = tmp.path().join("xdg");
    std::fs::create_dir_all(&xdg).unwrap();
    // Isolate discovery from extensions installed on the developer machine.
    unsafe {
        std::env::set_var("XDG_DATA_HOME", &xdg);
        std::env::remove_var("BA_EXTENSIONS_DIR");
        std::env::remove_var("BAKU_EXTENSIONS");
        std::env::remove_var("BAKU_SESSION_EXTENSIONS");
    }
    let src_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/test_ext");
    let ext_dir = tmp.path().join("test_ext");
    let lib_path = build_blood_cdylib(&blood, &src_dir, &ext_dir, "test_ext", "baku_test_ext");
    pin_library(&lib_path);

    let (manifests, errors) = discover_manifests(&[tmp.path().to_path_buf()], None);
    assert!(errors.is_empty(), "unexpected discovery errors: {errors:?}");
    assert_eq!(manifests.len(), 1);
    assert_eq!(manifests[0].id, "baku.test_ext");
    assert_eq!(manifests[0].abi_version, BA_EXT_BLOOD_ABI_VERSION);
    assert!(manifests[0].library_path.as_ref().is_some_and(|p| p.is_file()));

    let reg = NativeExtRegistry::new();
    let (loaded, load_errs) = unsafe { reg.discover_and_load(&[tmp.path().to_path_buf()], None) };
    assert!(load_errs.is_empty(), "load errors: {load_errs:?}");
    assert_eq!(loaded.len(), 1);

    // Binary list roundtrip (BLV2)
    let list_bytes = encode_ext_list_v2(&reg.list());
    let decoded_list = decode_ext_list_v2(&list_bytes).unwrap();
    assert_eq!(decoded_list.len(), 1);
    assert_eq!(decoded_list[0].ext_id, "baku.test_ext");

    // 2. State slot: default, validate, reject corrupt, blend
    let def = reg.default_state("baku.test_ext.box.v1").unwrap();
    assert_eq!(def.len(), 20);
    reg.validate_state("baku.test_ext.box.v1", &def).unwrap();
    assert!(reg.validate_state("baku.test_ext.box.v1", &[0u8; 4]).is_err());

    let mut wide = def.clone();
    wide[4..8].copy_from_slice(&3.0f32.to_le_bytes());
    let mid = reg.blend_state("baku.test_ext.box.v1", &def, &wide, 0.5).unwrap();
    let mid_w = f32::from_le_bytes(mid[4..8].try_into().unwrap());
    assert!((mid_w - 2.0).abs() < 1e-5);

    // 1. Typed op call
    let resp = reg.call_op("baku.test_ext.spawn", 0, &mid).unwrap();
    assert_eq!(resp, mid);

    // 3. Realtime evaluator (BEV2)
    let eval_bytes = reg.eval("baku.test_ext.eval", &mid, 10.0, &[]).unwrap();
    let eval = decode_eval_v2(&eval_bytes).unwrap();
    assert_eq!(eval.meshes.len(), 1);
    assert_eq!(eval.meshes[0].name, "TestBox");
    assert_eq!(eval.meshes[0].positions.len(), 8);
    assert_eq!(eval.meshes[0].triangles.len(), 12);
    assert!((eval.meshes[0].positions[1][0] - 1.0).abs() < 1e-5);

    // 4. Declarative binary UI panel (BPN2)
    let panel_bytes = reg.build_panel("baku.test_ext.panel", &mid).unwrap();
    let panel = decode_panel_v2(&panel_bytes).unwrap();
    assert_eq!(panel.panel_id, "baku.test_ext.panel");
    assert_eq!(panel.sections.len(), 1);
    assert_eq!(panel.sections[0].controls.len(), 2);
    match &panel.sections[0].controls[0].payload {
        PanelControlPayloadV2::SliderF32 { value, .. } => assert!((*value - 2.0).abs() < 1e-5),
        other => panic!("unexpected payload: {other:?}"),
    }

    // 5. Interactive 3D overlay (BOV1) + drag event (BVE1)
    let ov_bytes = reg.build_overlay("baku.test_ext.overlay", &mid, 0.0).unwrap();
    let ov = decode_overlay_v1(&ov_bytes).unwrap();
    assert_eq!(ov.primitives.len(), 1);
    assert!((ov.primitives[0].points[0][0] - 1.0).abs() < 1e-5);

    let evt = encode_overlay_event_v1(&OverlayEventV1 {
        phase: 1,
        flags: 0,
        hit_id: 1,
        pos: [1.5, 0.0, 0.0],
        delta: [0.5, 0.0, 0.0],
        frame: 0.0,
    });
    let next_state = reg
        .overlay_event("baku.test_ext.overlay", &mid, &evt)
        .unwrap();
    let next_w = f32::from_le_bytes(next_state[4..8].try_into().unwrap());
    assert!((next_w - 3.0).abs() < 1e-5);
}

#[test]
fn rejects_wrong_abi_version_manifest_explicitly() {
    let tmp = tempfile::tempdir().unwrap();
    for abi in [2u32, 99u32] {
        let dir = tmp.path().join(format!("bad_abi_{abi}"));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("extension.toml"),
            format!(
                r#"[extension]
schema = "baku.extension/2"
id = "baku.bad_abi_{abi}"
version = "1.0.0"
name = "Bad"

[native]
abi_version = {abi}
library = "bad_abi"
"#
            ),
        )
        .unwrap();

        let reg = NativeExtRegistry::new();
        let err = unsafe { reg.load_path(&dir) }.unwrap_err();
        match err {
            NativeExtError::AbiMismatch {
                expected, actual, ..
            } => {
                assert_eq!(expected, BA_EXT_BLOOD_ABI_VERSION);
                assert_eq!(actual, abi);
            }
            other => panic!("expected AbiMismatch for abi {abi}, got {other:?}"),
        }

        let (manifests, errors) = discover_manifests(std::slice::from_ref(&dir), None);
        assert!(manifests.is_empty());
        assert!(
            errors.iter().any(|e| matches!(
                e,
                NativeExtError::AbiMismatch { actual, .. } if *actual == abi
            )),
            "discovery did not report abi {abi} mismatch: {errors:?}"
        );
    }
}

const ERR_EXT_BLOOD: &str = r#"namespace err_ext

// Pure-Blood ABI v3 test extension exercising non-zero op status diagnostics.

pub const ABI_BLOOD: u32 = 3u32
pub const OK: i32 = 0i32
pub const ERR_INVALID_ARG: i32 = 1i32
pub const ERR_INVALID_HANDLE: i32 = 2i32
pub const ERR_ENGINE: i32 = 5i32
pub const ERR_VALIDATION: i32 = 7i32
pub const ERR_NOT_FOUND: i32 = 8i32

pub extern service HostRaw {
    @indirect fn lookup(fp: u64, name: [u8]) -> u64;
    @indirect fn reg_meta(fp: u64, reg_ctx: u64, ext_id: [u8], version: [u8], name: [u8], summary: [u8], ext_ctx: u64) -> i32;
    @indirect fn reg_shutdown(fp: u64, reg_ctx: u64, shutdown: u64) -> i32;
    @indirect fn reg_op(fp: u64, reg_ctx: u64, name: [u8], doc: [u8], req_schema_tag: u32, resp_schema_tag: u32, flags: u32, call: u64) -> i32;
    @indirect fn buf_clear(fp: u64, buf: u64) -> i32;
    @indirect fn buf_write(fp: u64, buf: u64, data: [u8]) -> i32;
}

pub extern service SelfSyms {
    @c_symbol("errx_shutdown")
    fn shutdown_sym() -> std.ffi.CFn<fn(u64)>;
    @c_symbol("errx_op_fail")
    fn op_fail_sym() -> std.ffi.CFn<fn(u64, u64, [u8], u64) -> i32>;
}

@derive(Copy)
pub struct Addrs {
    pub buf_clear: u64
    pub buf_write: u64
}

pub struct ExtBox {
    pub addrs: Addrs
}

priv fn drop_ext(move b: ExtBox) {
    let _ = b
}

priv fn lookup_addr(host_lookup: u64, name: str) -> u64 needs { HostRaw, std.Unsafe } {
    let nb = std.bytes.of_str(name)
    HostRaw.lookup(host_lookup, nb.view_of())
}

priv fn box_addrs(ctx: u64) -> Option<Addrs> {
    loop (tries: u64 = 0u64) {
        let got = std.hot.try_with_box<ExtBox, Addrs>(ctx, |b| -> Addrs { b.addrs })
        if got is .Some(a) {
            return .Some(a)
        }
        if tries >= 10000000u64 {
            return .None
        }
        continue(tries + 1u64)
    }
}

priv fn out_clear_write(addrs: Addrs, out: u64, data: [u8]) -> i32 needs { HostRaw, std.Unsafe } {
    let st = HostRaw.buf_clear(addrs.buf_clear, out)
    if st != OK {
        return st
    }
    HostRaw.buf_write(addrs.buf_write, out, data)
}

priv fn init_impl(abi_version: u32, assets_dir: [u8], host_lookup: u64, reg_ctx: u64) -> i32 needs { HostRaw, SelfSyms, std.Unsafe } {
    let _ = assets_dir
    if abi_version != ABI_BLOOD {
        return ERR_INVALID_ARG
    }
    let f_meta = lookup_addr(host_lookup, "ba_ext_reg_meta")
    let f_shutdown = lookup_addr(host_lookup, "ba_ext_reg_shutdown")
    let f_op = lookup_addr(host_lookup, "ba_ext_reg_op")
    let a = Addrs {
        buf_clear: lookup_addr(host_lookup, "ba_ext_buf_clear")
        buf_write: lookup_addr(host_lookup, "ba_ext_buf_write")
    }
    if f_meta == 0u64 || f_shutdown == 0u64 || f_op == 0u64 || a.buf_clear == 0u64 || a.buf_write == 0u64 {
        return ERR_INVALID_ARG
    }
    let s = std.hot.try_box_new_shared<ExtBox>(ExtBox { addrs: a })
    let h = 0u64
    match move s {
        .Ok(v) => { h = v },
        .Err(b) => {
            drop_ext(move b)
            return ERR_ENGINE
        }
    }
    if h == 0u64 {
        return ERR_ENGINE
    }
    let st_meta = HostRaw.reg_meta(f_meta, reg_ctx, "baku.err_ext", "1.0.0", "ErrExt", "", h)
    if st_meta != OK {
        if std.hot.try_box_into_inner<ExtBox>(h) is .Some(b) {
            drop_ext(move b)
        }
        return st_meta
    }
    let st_shutdown = HostRaw.reg_shutdown(f_shutdown, reg_ctx, SelfSyms.shutdown_sym().raw())
    if st_shutdown != OK {
        if std.hot.try_box_into_inner<ExtBox>(h) is .Some(b) {
            drop_ext(move b)
        }
        return st_shutdown
    }
    let st = HostRaw.reg_op(f_op, reg_ctx, "baku.err_ext.fail", "Fail with configurable out buffer.", 0u32, 0u32, 0u32, SelfSyms.op_fail_sym().raw())
    if st != OK { return st }
    OK
}

@export("ba_ext_init_blood")
pub fn ba_ext_init_blood(abi_version: u32, assets_dir: [u8], host_lookup: u64, reg_ctx: u64) -> i32 {
    provide { std.Unsafe } {
        provide { HostRaw, SelfSyms } {
            init_impl(abi_version, assets_dir, host_lookup, reg_ctx)
        }
    }
}

@export("errx_shutdown")
pub fn errx_shutdown(ctx: u64) {
    let got = std.hot.try_box_into_inner<ExtBox>(ctx)
    match move got {
        .Some(b) => { drop_ext(move b) },
        .None => ()
    }
}

priv fn op_fail_impl(ctx: u64, scene: u64, req: [u8], out: u64) -> i32 needs { HostRaw, std.Unsafe } {
    let _ = scene
    let a = box_addrs(ctx) ?? return ERR_INVALID_HANDLE
    let mode = if req.len() > 0u64 { req[0] } else { 0u8 }
    if mode == 0u8 {
        let payload = Vec.new<u8>()
        payload.push_str("\"scar\": rotation 200° out of range (±180°)")
        let st = out_clear_write(a, out, payload.view_of())
        if st != OK { return st }
        return ERR_VALIDATION
    } else if mode == 1u8 {
        let payload = Vec.new<u8>()
        payload.push_str("  missing anchor \"cheek_l\"\n")
        payload.push_byte(0u8)
        let st = out_clear_write(a, out, payload.view_of())
        if st != OK { return st }
        return ERR_NOT_FOUND
    } else if mode == 2u8 {
        return ERR_INVALID_ARG
    } else if mode == 3u8 {
        let payload = Vec.new<u8>()
        payload.push_byte(0xFFu8)
        payload.push_byte(0xFEu8)
        payload.push_byte(0x80u8)
        payload.push_byte(0x01u8)
        let st = out_clear_write(a, out, payload.view_of())
        if st != OK { return st }
        return ERR_ENGINE
    } else if mode == 4u8 {
        let payload = Vec.new<u8>()
        payload.push_str("BEV2")
        payload.push_byte(0x03u8)
        payload.push_byte(0x00u8)
        payload.push_byte(0x00u8)
        payload.push_byte(0x00u8)
        let st = out_clear_write(a, out, payload.view_of())
        if st != OK { return st }
        return ERR_ENGINE
    } else if mode == 5u8 {
        let lp = std.ffi.MutPtr.from_raw<u64>(out + 8u64)
        lp.write_at(0u64, 4096u64)
        return ERR_ENGINE
    } else if mode == 6u8 {
        let payload = Vec.new<u8>()
        payload.push_str("   \t\r\n  ")
        let st = out_clear_write(a, out, payload.view_of())
        if st != OK { return st }
        return ERR_INVALID_ARG
    }
    42
}

@export("errx_op_fail")
pub fn errx_op_fail(ctx: u64, scene: u64, req: [u8], out: u64) -> i32 {
    provide { std.Unsafe } {
        provide { HostRaw } {
            op_fail_impl(ctx, scene, req, out)
        }
    }
}
"#;

const ERR_EXT_PACKAGE: &str = r#"Package {
    name: "err_ext"
    version: "1.0.0"
    toolchain: "0.0.26"
    ffi: Ffi { symbols: ["@indirect", "ba_ext_*", "errx_*"] }
}
"#;

#[test]
fn nonzero_op_propagates_utf8_diagnostic_and_falls_back_safely() {
    use ba_ext::native_v2::{
        BA_EXT_ERR_ENGINE, BA_EXT_ERR_INVALID_ARG, BA_EXT_ERR_NOT_FOUND, BA_EXT_ERR_VALIDATION,
    };

    let Some(blood) = find_blood() else {
        return;
    };
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("err_ext");
    std::fs::create_dir_all(root.join("src")).unwrap();
    std::fs::write(root.join("package.blood"), ERR_EXT_PACKAGE).unwrap();
    std::fs::write(root.join("src/err_ext.blood"), ERR_EXT_BLOOD).unwrap();
    let target = host_target_triple();
    let filename = target_lib_filenames("err_ext", &target)
        .into_iter()
        .next()
        .expect("host target library filename");
    let lib = root.join("lib").join(&target).join(&filename);
    std::fs::create_dir_all(lib.parent().unwrap()).unwrap();
    let output = Command::new(&blood)
        .args([
            "--no-color",
            "build",
            "err_ext",
            "--release",
            "--emit",
            "cdylib",
            "-o",
        ])
        .arg(&lib)
        .current_dir(&root)
        .env("BLOOD_TOOLCHAIN", "local")
        .output()
        .expect("spawn blood build");
    assert!(
        output.status.success(),
        "blood build failed for err_ext:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(lib.is_file(), "blood build did not produce {}", lib.display());
    pin_library(&lib);
    let reg = NativeExtRegistry::new();
    unsafe { reg.load_path(&lib) }.unwrap();

    let cases: &[(u8, i32, &str)] = &[
        (
            0,
            BA_EXT_ERR_VALIDATION,
            "\"scar\": rotation 200° out of range (±180°)",
        ),
        (1, BA_EXT_ERR_NOT_FOUND, "missing anchor \"cheek_l\""),
        (
            2,
            BA_EXT_ERR_INVALID_ARG,
            "op returned non-zero status (BA_EXT_ERR_INVALID_ARG)",
        ),
        (
            3,
            BA_EXT_ERR_ENGINE,
            "op returned non-zero status (BA_EXT_ERR_ENGINE)",
        ),
        (
            4,
            BA_EXT_ERR_ENGINE,
            "op returned non-zero status (BA_EXT_ERR_ENGINE)",
        ),
        (
            5,
            BA_EXT_ERR_ENGINE,
            "op returned non-zero status (BA_EXT_ERR_ENGINE)",
        ),
        (
            6,
            BA_EXT_ERR_INVALID_ARG,
            "op returned non-zero status (BA_EXT_ERR_INVALID_ARG)",
        ),
        (7, 42, "op returned non-zero status (42)"),
    ];

    for &(mode, want_status, want_detail) in cases {
        let err = reg.call_op("baku.err_ext.fail", 0, &[mode]).unwrap_err();
        let rendered = err.to_string();
        match err {
            NativeExtError::CallFailed {
                target,
                status,
                detail,
            } => {
                assert_eq!(target, "baku.err_ext.fail", "mode {mode}");
                assert_eq!(status, want_status, "mode {mode}");
                assert_eq!(detail, want_detail, "mode {mode}");
            }
            other => panic!("mode {mode}: expected CallFailed, got {other:?}"),
        }
        assert!(
            rendered.contains(want_detail),
            "mode {mode}: rendered error {rendered:?} missing {want_detail:?}"
        );
    }
}
