use ba_ext::native_v2::{decode_eval_v2, decode_overlay_v1, decode_panel_v2};
use ba_ffi::{
    BaStatus, LiveScene, ba_anim_solve_fullbody_ik, ba_armature_set_bone_pose, ba_ext_call,
    ba_ext_eval, ba_ext_load, ba_ext_overlay, ba_ext_panel, ba_ext_state_get, ba_ext_state_set,
    ba_scene_free, ba_scene_new, host::ext_state_idprop_key,
};
use std::ffi::CString;
use std::path::{Path, PathBuf};
use std::process::Command;

fn compile_test_ext(out_dir: &Path) -> PathBuf {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let ext_crate = manifest_dir.parent().unwrap().join("ba-ext");
    let include_dir = ext_crate.join("include");
    let src_dir = ext_crate.join("testdata/test_ext");
    let ext_dir = out_dir.join("test_ext");
    std::fs::create_dir_all(&ext_dir).unwrap();
    std::fs::copy(src_dir.join("extension.toml"), ext_dir.join("extension.toml")).unwrap();
    let out_lib = ext_dir.join(format!(
        "{}baku_test_ext.{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_EXTENSION
    ));
    let st = Command::new("cc")
        .args(["-shared", "-fPIC", "-O2", "-I"])
        .arg(&include_dir)
        .arg(src_dir.join("test_ext.c"))
        .arg("-o")
        .arg(&out_lib)
        .arg("-lm")
        .status()
        .unwrap();
    assert!(st.success());
    ext_dir
}

#[test]
fn ffi_generic_ext_v2_and_engine_blend_roundtrip() {
    let tmp = tempfile::tempdir().unwrap();
    let ext_dir = compile_test_ext(tmp.path());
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