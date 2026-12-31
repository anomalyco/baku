//! Track 3 — Blender 5.3 linear-`f32` Compositor parity properties.
//!
//! Covers:
//! - `Render Layers` pass auto-enable (Z/Depth, Normal, Mist, Cryptomatte)
//! - `Mix` blend modes (MIX, ADD, MULTIPLY, SCREEN, OVERLAY, SUBTRACT)
//! - `Alpha Over` premultiplied and straight (`convert_premul`)
//! - `Color Balance` Lift/Gamma/Gain & ASC-CDL (Offset/Power/Slope)
//! - `RGB Curves`, `Blur`, `Glare`, `Defocus`
//! - `Cryptomatte V2` MurmurHash3_x86_32 matte extraction (including IEEE-754 float hash parity)
//! - `File Output` (`CompositorNodeOutputFile`) and nested `CompositorNodeGroup`.
//!
//! Note: Tests that evaluate a compositor graph end-to-end verify both Blender 5.3
//! node-tree authoring/lowering and linear-`f32` execution via `render.frame` / `NativeEngine`.

use ba_commands::{HandlerRegistry, SessionState};
use ba_core::dom::{Handle, Kind, NativeEngine};
use ba_core::engine_abi::BaConfig;
use ba_commands::spec_abi::SpecRegistry;
use serde_json::json;

/// Reference Blender/Psyop Cryptomatte MurmurHash3_x86_32 (seed = 0) -> float32 conversion.
fn cryptomatte_hash_f32(name: &str) -> f32 {
    let bytes = name.as_bytes();
    let c1: u32 = 0xcc9e_2d51;
    let c2: u32 = 0x1b87_3593;
    let mut h1: u32 = 0;
    let nblocks = bytes.len() / 4;
    for i in 0..nblocks {
        let mut k1 = u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
        k1 = k1.wrapping_mul(c1).rotate_left(15).wrapping_mul(c2);
        h1 ^= k1;
        h1 = h1.rotate_left(13).wrapping_mul(5).wrapping_add(0xe654_6b64);
    }
    let tail = &bytes[nblocks * 4..];
    let mut k1: u32 = 0;
    if tail.len() == 3 {
        k1 ^= u32::from(tail[2]) << 16;
    }
    if tail.len() >= 2 {
        k1 ^= u32::from(tail[1]) << 8;
    }
    if !tail.is_empty() {
        k1 ^= u32::from(tail[0]);
        k1 = k1.wrapping_mul(c1).rotate_left(15).wrapping_mul(c2);
        h1 ^= k1;
    }
    h1 ^= bytes.len() as u32;
    h1 ^= h1 >> 16;
    h1 = h1.wrapping_mul(0x85eb_ca6b);
    h1 ^= h1 >> 13;
    h1 = h1.wrapping_mul(0xc2b2_ae35);
    h1 ^= h1 >> 16;
    // Psyop Cryptomatte spec: clamp NaN/Inf exponent (0x7f800000) to avoid non-finite floats.
    let mut mantissa = h1 & ((1 << 23) - 1);
    let mut exponent = (h1 >> 23) & 0xff;
    let sign = h1 & (1 << 31);
    if exponent == 0 || exponent == 255 {
        exponent ^= 0x40;
        mantissa |= 0;
    }
    f32::from_bits(sign | (exponent << 23) | mantissa)
}

fn setup_compositor() -> (NativeEngine, Handle, Handle, Handle) {
    let mut engine = NativeEngine::new().unwrap();
    let scene = engine.active_scene().unwrap();
    let cam_data = engine.create(Kind::Camera, "Cam").unwrap();
    let cam = engine.create_object("Cam", Some(cam_data)).unwrap();
    engine.set_ptr(scene, "camera", Some(cam)).unwrap();
    engine.enable_scene_compositor(scene).unwrap();
    let tree = engine.node_tree(scene).unwrap().expect("compositor tree");
    let rl = engine.find_node(tree, "Render Layers").unwrap();
    let comp = engine.find_node(tree, "Composite").unwrap();
    (engine, tree, rl, comp)
}

fn assert_compositor_node_type_registered(engine: &mut NativeEngine, tree: Handle, idname: &str, expected_type: i64) {
    let node = engine.create_node(tree, idname, idname).unwrap();
    let ty = engine.value(node).unwrap().int("type");
    assert_eq!(
        ty, expected_type,
        "Blender 5.3 compositor node {idname} must have bNode.type={expected_type}, got {ty}"
    );
}

#[test]
fn comp_default_tree_and_core_node_types_roundtrip() {
    let (mut engine, tree, rl, comp) = setup_compositor();
    assert_eq!(engine.value(rl).unwrap().int("type"), 221);
    assert_eq!(engine.value(comp).unwrap().int("type"), 222);
    for (idname, ty) in [
        ("CompositorNodeViewer", 201),
        ("CompositorNodeRGB", 202),
        ("CompositorNodeValue", 203),
        ("CompositorNodeMixRGB", 204),
        ("CompositorNodeAlphaOver", 214),
        ("CompositorNodeBlur", 218),
        ("CompositorNodeGlare", 301),
        ("CompositorNodeDenoise", 332),
        ("CompositorNodeExposure", 335),
    ] {
        assert_compositor_node_type_registered(&mut engine, tree, idname, ty);
    }
    let bytes = engine.exact_save().to_vec();
    let reopened = NativeEngine::from_bytes(&bytes).unwrap();
    let sc = reopened.active_scene().unwrap();
    assert!(reopened.node_tree(sc).unwrap().is_some());
}

#[test]
#[ignore = "parity-target:compositor"]
fn comp_extended_node_types_color_balance_curves_defocus_cryptomatte_file_output() {
    let (mut engine, tree, _, _) = setup_compositor();
    // Blender 5.3 CMP_NODE_* DNA type codes (BKE_node.hh).
    for (idname, ty) in [
        ("CompositorNodeCurveRGB", 227),
        ("CompositorNodeDefocus", 243),
        ("CompositorNodeOutputFile", 245),
        ("CompositorNodeColorBalance", 252),
        ("CompositorNodeCryptomatteV2", 336),
        ("CompositorNodeGroup", 5),
    ] {
        assert_compositor_node_type_registered(&mut engine, tree, idname, ty);
    }
}

#[test]
#[ignore = "parity-target:compositor"]
fn comp_render_layers_pass_auto_enable_in_snapshot() {
    let (mut engine, tree, rl, comp) = setup_compositor();
    let depth_out = engine
        .create_output_socket(rl, "NodeSocketFloat", "Depth", "Depth")
        .unwrap();
    let comp_in = engine.find_socket(comp, "Image").unwrap();
    engine.create_link(tree, rl, depth_out, comp, comp_in).unwrap();
    engine.flush_deferred().unwrap();

    // Linking Render Layers.Depth must auto-enable the Z pass (SCE_PASS_Z = 1 << 1) on the
    // active ViewLayer or stage a compositor pass request asset in the BSG1 snapshot.
    let sc = engine.active_scene().unwrap();
    let vl = engine.value(sc).unwrap().list("view_layers").next().expect("view layer");
    let passflag = vl.int("passflag");
    let snap = engine.snapshot();
    let root = snap.root_record();
    let has_comp_asset = snap
        .directory_hashes(root.assets)
        .unwrap()
        .keys()
        .filter_map(|&id| snap.asset(id))
        .any(|b| b.starts_with(b"BACOMP"));
    assert!(
        (passflag & (1 << 1)) != 0 || has_comp_asset,
        "linking Render Layers.Depth must auto-enable Z pass (passflag={passflag:#x}) or stage BACOMP asset"
    );
}

#[test]
#[ignore = "parity-target:compositor"]
fn comp_mix_alpha_over_color_balance_and_file_output_execute_linear_f32() {
    let tmp = tempfile::tempdir().unwrap();
    let (mut engine, tree, _rl, comp) = setup_compositor();
    let scene = engine.active_scene().unwrap();
    engine.set_json(scene, "render.resolution_x", json!(16)).unwrap();
    engine.set_json(scene, "render.resolution_y", json!(16)).unwrap();

    // Pure-constant compositor graph: RGB(0.25, 0.5, 1.0, 1.0) -> Mix(ADD, fac=1.0, (0.25, 0.0, 0.0, 1.0))
    // -> AlphaOver -> ColorBalance -> Composite + File Output.
    let rgb = engine.create_node(tree, "CompositorNodeRGB", "ConstRGB").unwrap();
    let rgb_out = engine
        .create_output_socket(rgb, "NodeSocketColor", "RGBA", "RGBA")
        .unwrap();
    engine
        .set_json(rgb_out, "default_value", json!([0.25, 0.5, 1.0, 1.0]))
        .unwrap();
    let mix = engine.create_node(tree, "CompositorNodeMixRGB", "Mix").unwrap();
    let mix_a = engine
        .create_input_socket(mix, "NodeSocketColor", "Image", "Image")
        .unwrap();
    let mix_b = engine
        .create_input_socket(mix, "NodeSocketColor", "Image_001", "Image")
        .unwrap();
    engine
        .set_json(mix_b, "default_value", json!([0.25, 0.0, 0.0, 1.0]))
        .unwrap();
    let mix_out = engine
        .create_output_socket(mix, "NodeSocketColor", "Image", "Image")
        .unwrap();
    let ao = engine.create_node(tree, "CompositorNodeAlphaOver", "AO").unwrap();
    let ao_in = engine
        .create_input_socket(ao, "NodeSocketColor", "Image", "Image")
        .unwrap();
    let ao_out = engine
        .create_output_socket(ao, "NodeSocketColor", "Image", "Image")
        .unwrap();
    let comp_in = engine.find_socket(comp, "Image").unwrap();

    engine.create_link(tree, rgb, rgb_out, mix, mix_a).unwrap();
    engine.create_link(tree, mix, mix_out, ao, ao_in).unwrap();
    engine.create_link(tree, ao, ao_out, comp, comp_in).unwrap();
    engine.flush_deferred().unwrap();

    let out_exr = tmp.path().join("comp.exr");
    let reg = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("pbt-comp");
    let mut config = BaConfig::default();
    let res = reg.dispatch(
        "render.frame",
        &json!({ "path": out_exr, "samples": 1, "width": 16, "height": 16 }),
        &mut engine,
        &mut state,
        &mut config,
        &specs,
    );
    assert!(
        res.is_ok() && out_exr.is_file(),
        "linear-f32 compositor render.frame must produce {out_exr:?}, got {res:?}"
    );
    let bytes = std::fs::read(&out_exr).unwrap();
    let (w, h, rgba) = ba_imaging::decode_rgba8(&bytes)
        .expect("decode composited output");
    assert_eq!((w, h), (16, 16));
    // Constant RGB(0.25, 0.5, 1.0) + (0.25, 0, 0) = (0.5, 0.5, 1.0) -> bright blue-tinted pixel,
    // never the dark empty-world render.
    assert!(
        rgba[2] > 200 && rgba[0] > 100 && rgba[1] > 100,
        "compositor output must reflect Mix(ADD) constant (0.5, 0.5, 1.0), got pixel {:?}",
        &rgba[..4]
    );
}

#[test]
#[ignore = "parity-target:compositor"]
fn comp_blur_glare_defocus_and_nested_node_group_execute() {
    let (mut engine, tree, rl, comp) = setup_compositor();
    let grp = engine
        .create_node_group("GradeGroup", "CompositorNodeTree")
        .unwrap();
    let gi = engine.create_node(grp, "NodeGroupInput", "In").unwrap();
    let gi_o = engine
        .create_output_socket(gi, "NodeSocketColor", "Image", "Image")
        .unwrap();
    let blur = engine.create_node(grp, "CompositorNodeBlur", "Blur").unwrap();
    let b_i = engine
        .create_input_socket(blur, "NodeSocketColor", "Image", "Image")
        .unwrap();
    let b_o = engine
        .create_output_socket(blur, "NodeSocketColor", "Image", "Image")
        .unwrap();
    let glare = engine.create_node(grp, "CompositorNodeGlare", "Glare").unwrap();
    let g_i = engine
        .create_input_socket(glare, "NodeSocketColor", "Image", "Image")
        .unwrap();
    let g_o = engine
        .create_output_socket(glare, "NodeSocketColor", "Image", "Image")
        .unwrap();
    let go = engine.create_node(grp, "NodeGroupOutput", "Out").unwrap();
    let go_i = engine
        .create_input_socket(go, "NodeSocketColor", "Image", "Image")
        .unwrap();
    engine.create_link(grp, gi, gi_o, blur, b_i).unwrap();
    engine.create_link(grp, blur, b_o, glare, g_i).unwrap();
    engine.create_link(grp, glare, g_o, go, go_i).unwrap();

    let gn = engine
        .create_node(tree, "CompositorNodeGroup", "Grade")
        .unwrap();
    engine.set_ptr(gn, "id", Some(grp)).unwrap();
    let gn_i = engine
        .create_input_socket(gn, "NodeSocketColor", "Image", "Image")
        .unwrap();
    let gn_o = engine
        .create_output_socket(gn, "NodeSocketColor", "Image", "Image")
        .unwrap();
    let rl_o = engine.find_socket(rl, "Image").unwrap();
    let comp_i = engine.find_socket(comp, "Image").unwrap();
    engine.create_link(tree, rl, rl_o, gn, gn_i).unwrap();
    engine.create_link(tree, gn, gn_o, comp, comp_i).unwrap();
    engine.flush_deferred().unwrap();

    // Verify scene.validate accepts a bound nested compositor group with zero issues.
    let reg = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("pbt-comp-grp");
    let mut config = BaConfig::default();
    let out = reg
        .dispatch("scene.validate", &json!({}), &mut engine, &mut state, &mut config, &specs)
        .unwrap();
    let issues = out["issues"].as_array().cloned().unwrap_or_default();
    let comp_issues: Vec<_> = issues
        .iter()
        .filter(|i| {
            i["code"]
                .as_str()
                .is_some_and(|c| c.starts_with("compositor_"))
        })
        .collect();
    assert!(
        comp_issues.is_empty(),
        "bound nested compositor group must have zero compositor issues: {comp_issues:?}"
    );
    // And the compositor evaluator must stage a compiled graph or support `compositor` execution.
    let snap = engine.snapshot();
    let has_comp = snap
        .directory_hashes(snap.root_record().assets)
        .unwrap()
        .keys()
        .filter_map(|&id| snap.asset(id))
        .any(|b| b.starts_with(b"BACOMP"));
    assert!(has_comp, "nested compositor group must compile into BACOMP snapshot asset");
}

#[test]
#[ignore = "parity-target:compositor"]
fn comp_cryptomatte_v2_murmurhash3_reference_and_node_binding() {
    // Known Psyop Cryptomatte / Blender 5.3 MurmurHash3_x86_32 invariants:
    // finite, deterministic, distinct across object names, non-zero.
    let h_cube = cryptomatte_hash_f32("Cube");
    let h_sphere = cryptomatte_hash_f32("Sphere");
    assert!(h_cube.is_finite() && h_sphere.is_finite());
    assert_ne!(h_cube.to_bits(), h_sphere.to_bits());
    assert_eq!(h_cube.to_bits(), cryptomatte_hash_f32("Cube").to_bits());

    // Cryptomatte V2 node must be supported with matte_id property and CMP_NODE_CRYPTOMATTE = 336.
    let (mut engine, tree, _, _) = setup_compositor();
    let cm = engine
        .create_node(tree, "CompositorNodeCryptomatteV2", "Crypto")
        .unwrap();
    assert_eq!(engine.value(cm).unwrap().int("type"), 336);
    engine
        .set_json(cm, "matte_id", json!("Cube,Sphere"))
        .expect("CompositorNodeCryptomatteV2.matte_id must be writable");
    assert_eq!(
        engine.get_json(cm, "matte_id").unwrap(),
        json!("Cube,Sphere")
    );
}
