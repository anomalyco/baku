use ba_ext::native_v2::{
    BA_EXT_ABI_VERSION, NativeExtError, NativeExtRegistry, OverlayEventV1, PanelControlPayloadV2,
    decode_eval_v2, decode_ext_list_v2, decode_overlay_v1, decode_panel_v2, discover_manifests,
    encode_ext_list_v2, encode_overlay_event_v1,
};
use std::path::{Path, PathBuf};
use std::process::Command;

fn compile_test_ext(out_dir: &Path, c_src: &Path, lib_name: &str) -> PathBuf {
    let include_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("include");
    let out_lib = out_dir.join(format!(
        "{}{}.{}",
        std::env::consts::DLL_PREFIX,
        lib_name,
        std::env::consts::DLL_EXTENSION
    ));
    let status = Command::new("cc")
        .arg("-shared")
        .arg("-fPIC")
        .arg("-O2")
        .arg("-Wall")
        .arg("-Wextra")
        .arg("-Werror")
        .arg("-I")
        .arg(&include_dir)
        .arg(c_src)
        .arg("-o")
        .arg(&out_lib)
        .arg("-lm")
        .status()
        .expect("invoke cc to compile test native extension");
    assert!(status.success(), "cc failed for {}", c_src.display());
    out_lib
}

#[test]
fn generic_native_v2_all_five_hooks_and_manifest_discovery() {
    let tmp = tempfile::tempdir().unwrap();
    let ext_dir = tmp.path().join("baku-test-ext");
    std::fs::create_dir_all(&ext_dir).unwrap();

    let src_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/test_ext");
    std::fs::copy(src_dir.join("extension.toml"), ext_dir.join("extension.toml")).unwrap();
    compile_test_ext(&ext_dir, &src_dir.join("test_ext.c"), "baku_test_ext");

    let (manifests, errors) = discover_manifests(&[tmp.path().to_path_buf()], None);
    assert!(errors.is_empty(), "unexpected discovery errors: {errors:?}");
    assert_eq!(manifests.len(), 1);
    assert_eq!(manifests[0].id, "baku.test_ext");
    assert_eq!(manifests[0].abi_version, BA_EXT_ABI_VERSION);
    assert!(manifests[0].library_path.as_ref().is_some_and(|p| p.is_file()));

    let reg = NativeExtRegistry::new();
    let (loaded, load_errs) =
        unsafe { reg.discover_and_load(&[tmp.path().to_path_buf()], None, std::ptr::null()) };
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
fn rejects_wrong_abi_version_explicitly() {
    let tmp = tempfile::tempdir().unwrap();
    let bad_c = tmp.path().join("bad_abi.c");
    std::fs::write(
        &bad_c,
        r#"
#include "ba_ext_v2.h"
static const BaExtDescriptor BAD = {
    .abi_version = 99u, .struct_size = (uint32_t)sizeof(BaExtDescriptor),
    .ext_id = "baku.bad", .version = "1.0.0", .name = "Bad", .summary = ""
};
const BaExtDescriptor *ba_ext_init(const void *h) { (void)h; return &BAD; }
"#,
    )
    .unwrap();
    let lib = compile_test_ext(tmp.path(), &bad_c, "bad_abi");
    let reg = NativeExtRegistry::new();
    let err = unsafe { reg.load_path(&lib, std::ptr::null()) }.unwrap_err();
    match err {
        NativeExtError::AbiMismatch {
            expected: 2,
            actual: 99,
            ..
        } => {}
        other => panic!("expected AbiMismatch, got {other:?}"),
    }
}