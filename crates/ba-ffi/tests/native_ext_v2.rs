use ba_data_abi::ext::native_v2::{
    decode_eval_v2, decode_overlay_v1, decode_panel_v2, host_target_triple, target_lib_filenames,
};
use ba_ffi::{
    BaStatus, LiveScene, ba_anim_solve_fullbody_ik, ba_armature_set_bone_pose, ba_ext_call,
    ba_ext_eval, ba_ext_load, ba_ext_overlay, ba_ext_panel, ba_ext_state_get, ba_ext_state_set,
    ba_scene_free, ba_scene_new, host::ext_state_idprop_key,
};
use std::ffi::CString;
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

fn compile_test_ext(blood: &Path, out_dir: &Path) -> PathBuf {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let ext_pkg = manifest_dir.parent().unwrap().parent().unwrap().join("blood/ba-ext");
    let src_dir = ext_pkg.join("testdata/test_ext");
    let ext_dir = out_dir.join("test_ext");
    copy_dir(&src_dir, &ext_dir);
    let target = host_target_triple();
    let filename = target_lib_filenames("baku_test_ext", &target)
        .into_iter()
        .next()
        .expect("host target library filename");
    let out_lib = ext_dir.join("lib").join(&target).join(&filename);
    std::fs::create_dir_all(out_lib.parent().unwrap()).unwrap();
    let output = Command::new(blood)
        .args([
            "--no-color",
            "build",
            "test_ext",
            "--release",
            "--emit",
            "cdylib",
            "-o",
        ])
        .arg(&out_lib)
        .current_dir(&ext_dir)
        .env("BLOOD_TOOLCHAIN", "local")
        .output()
        .expect("spawn blood build");
    assert!(
        output.status.success(),
        "blood build failed for test_ext:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        out_lib.is_file(),
        "blood build did not produce {}",
        out_lib.display()
    );
    ext_dir
}

#[test]
fn ffi_generic_ext_v2_and_engine_blend_roundtrip() {
    let Some(blood) = find_blood() else {
        return;
    };
    let tmp = tempfile::tempdir().unwrap();
    let ext_dir = compile_test_ext(&blood, tmp.path());
    let c_manifest = CString::new(ext_dir.join("extension.toml").to_str().unwrap()).unwrap();
    let mut id_buf = [0u8; 128];
    let mut id_len = 0usize;
    unsafe {
        assert_eq!(
            ba_ext_load(c_manifest.as_ptr(), id_buf.as_mut_ptr(), id_buf.len(), &mut id_len),
            BaStatus::Ok
        );
    }
    assert_eq!(std::str::from_utf8(&id_buf[..id_len]).unwrap(), "baku.test_ext");

    let mut scene = 0u64;
    unsafe {
        assert_eq!(ba_scene_new(&mut scene), BaStatus::Ok);
        let mut resp = [0u8; 64];
        let mut resp_len = 0usize;
        assert_eq!(
            ba_ext_call(
                scene,
                c"baku.test_ext.spawn".as_ptr(),
                std::ptr::null(),
                0,
                resp.as_mut_ptr(),
                resp.len(),
                &mut resp_len
            ),
            BaStatus::Ok
        );
        assert_eq!(resp_len, 20);
        let state_bytes = &resp[..20];

        assert_eq!(
            ba_ext_state_set(
                scene,
                c"".as_ptr(),
                c"baku.test_ext.box.v1".as_ptr(),
                state_bytes.as_ptr(),
                state_bytes.len()
            ),
            BaStatus::Ok
        );

        let mut got = [0u8; 64];
        let mut got_len = 0usize;
        assert_eq!(
            ba_ext_state_get(
                scene,
                c"".as_ptr(),
                c"baku.test_ext.box.v1".as_ptr(),
                got.as_mut_ptr(),
                got.len(),
                &mut got_len
            ),
            BaStatus::Ok
        );
        assert_eq!(&got[..got_len], state_bytes);

        let mut eval_buf = vec![0u8; 4096];
        let mut eval_len = 0usize;
        assert_eq!(
            ba_ext_eval(
                c"baku.test_ext.eval".as_ptr(),
                state_bytes.as_ptr(),
                state_bytes.len(),
                5.0,
                std::ptr::null(),
                0,
                eval_buf.as_mut_ptr(),
                eval_buf.len(),
                &mut eval_len
            ),
            BaStatus::Ok
        );
        let ev = decode_eval_v2(&eval_buf[..eval_len]).unwrap();
        assert_eq!(ev.meshes.len(), 1);
        assert_eq!(ev.meshes[0].positions.len(), 8);

        let mut panel_buf = vec![0u8; 4096];
        let mut panel_len = 0usize;
        assert_eq!(
            ba_ext_panel(
                c"baku.test_ext.panel".as_ptr(),
                state_bytes.as_ptr(),
                state_bytes.len(),
                panel_buf.as_mut_ptr(),
                panel_buf.len(),
                &mut panel_len
            ),
            BaStatus::Ok
        );
        let panel = decode_panel_v2(&panel_buf[..panel_len]).unwrap();
        assert_eq!(panel.panel_id, "baku.test_ext.panel");

        let mut ov_buf = vec![0u8; 4096];
        let mut ov_len = 0usize;
        assert_eq!(
            ba_ext_overlay(
                c"baku.test_ext.overlay".as_ptr(),
                state_bytes.as_ptr(),
                state_bytes.len(),
                0.0,
                ov_buf.as_mut_ptr(),
                ov_buf.len(),
                &mut ov_len
            ),
            BaStatus::Ok
        );
        let ov = decode_overlay_v1(&ov_buf[..ov_len]).unwrap();
        assert_eq!(ov.primitives.len(), 1);

        // Blind Test #3 gap fixes: direct bone pose + full-body IK
        let q = [0.0f32, 0.0, 0.38268343, 0.9238795];
        let loc = [0.0f32, 0.1, 0.0];
        assert_eq!(
            ba_armature_set_bone_pose(scene, 0, c"spine_01".as_ptr(), 1, q.as_ptr(), loc.as_ptr()),
            BaStatus::Ok
        );
        let tgt = [0.3f32, 0.2, 1.4];
        let pole = [0.0f32, -1.0, 1.0];
        assert_eq!(
            ba_anim_solve_fullbody_ik(scene, 0, 1, c"hand_r".as_ptr(), 3, tgt.as_ptr(), pole.as_ptr(), 12),
            BaStatus::Ok
        );
        assert_eq!(ba_scene_free(scene), BaStatus::Ok);
    }

    // Verify LiveScene -> NativeEngine -> .blend binary IDProperty persistence
    let live = LiveScene::new().unwrap();
    let raw = [0x54u8, 0x42, 0x4f, 0x58, 0, 0, 0x80, 0x3f, 0, 0, 0x80, 0x3f, 0, 0, 0x80, 0x3f, 0, 0, 0, 0];
    unsafe {
        assert_eq!(
            ba_ext_state_set(
                live.handle(),
                c"".as_ptr(),
                c"baku.test_ext.box.v1".as_ptr(),
                raw.as_ptr(),
                raw.len()
            ),
            BaStatus::Ok
        );
    }
    let mut eng = ba_core::dom::NativeEngine::new().unwrap();
    live.sync_to_engine(&mut eng).unwrap();
    let blend_path = tmp.path().join("roundtrip.blend");
    std::fs::write(&blend_path, eng.exact_save()).unwrap();

    let eng2 = ba_core::dom::NativeEngine::open(&blend_path).unwrap();
    let scene_h = eng2.active_scene().unwrap();
    let persisted = eng2
        .idprop_get_bytes(scene_h, &ext_state_idprop_key("baku.test_ext.box.v1"))
        .unwrap();
    assert_eq!(persisted, raw);
}
