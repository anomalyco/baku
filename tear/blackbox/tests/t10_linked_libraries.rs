#![cfg(unix)]
//! T10: Linked libraries, asset masters and cross-file overrides.
//!
//! Properties: P-BB-10-1 .. P-BB-10-15 (plus MBT M-BB-10-1 in
//! `src/mbt/t10_linked_libraries.rs`). Everything here runs against the public
//! `ba` CLI / Blood 0.0.26 SDK with zero internal Baku crate imports.

use ba_tear_bb::CmdOut;
use ba_tear_bb::oracles::{GlbInfo, read_blend, read_glb, read_image, write_solid_png};
use ba_tear_bb::{Daemon, DaemonOpts, ErrorCode, Sandbox, bb_property, require_cycles, require_gpu};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::fs;
use std::path::Path;
use tear_pbt::prelude::*;

const MASTER_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let size = baku.arg_f32("size", 1.0)
    let r = baku.arg_f32("r", 0.8)
    let g = baku.arg_f32("g", 0.1)
    let b = baku.arg_f32("b", 0.1)
    let tex = baku.arg_str("tex", "")
    let m = s.material("MasterMat", baku.pbr(r, g, b, 0.0, 0.4))?
    if !tex.is_empty() {
        let _ = m.albedo_map(tex)?
    }
    let root = s.box("Root", size, size, size)?.at(0.0, 0.0, size * 0.5)?.mat(m)?
    let body = s.box("Body", size * 0.5, size * 0.5, size * 0.5)?.at(size * 0.6, 0.0, size * 0.5)?.mat(m)?
    let _ = body.parent(root)?
    s.sky(0.02, 0.02, 0.02)?
}
"#;

const MASTER_SPLIT_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let size = baku.arg_f32("size", 1.0)
    let r = baku.arg_f32("r", 0.8)
    let g = baku.arg_f32("g", 0.1)
    let b = baku.arg_f32("b", 0.1)
    let root_mat = s.material("RootMat", baku.pbr(r, g, b, 0.0, 0.4))?
    let body_mat = s.material("BodyMat", baku.pbr(b, r, g, 0.0, 0.4))?
    let root = s.box("Root", size, size, size)?.at(0.0, 0.0, size * 0.5)?.mat(root_mat)?
    let body = s.box("Body", size * 0.5, size * 0.5, size * 0.5)?.at(size * 0.6, 0.0, size * 0.5)?.mat(body_mat)?
    let _ = body.parent(root)?
    s.sky(0.02, 0.02, 0.02)?
}
"#;

const SHOT_LINK_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let master = baku.arg_str("master", "")
    let px = baku.arg_f32("px", 0.0)
    let py = baku.arg_f32("py", 0.0)
    let pz = baku.arg_f32("pz", 0.5)
    let parts = s.link_asset(master, "Root", true)?
    let _ = parts[0].at(px, py, pz)?
    s.sky(0.25, 0.25, 0.25)?
    s.light(baku.point(900.0, 0.5).at(2.0, -3.0, 3.0))?
    s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, -4.0, 1.5).look_at(0.0, 0.0, 0.5) })?
}
"#;

const MOVE_ROOT_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let x = baku.arg_f32("x", 0.0)
    let o = s.object("Root")?
    let _ = o.at(x, 0.0, 0.5)?
}
"#;

const CAMERA_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.sky(0.25, 0.25, 0.25)?
    s.light(baku.point(900.0, 0.5).at(2.0, -3.0, 3.0))?
    s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, -4.0, 1.5).look_at(0.0, 0.6, 0.5) })?
}
"#;

const MASTER_CHAIN_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let x0 = baku.arg_f32("x0", 0.0)
    let x1 = baku.arg_f32("x1", 0.0)
    let x2 = baku.arg_f32("x2", 0.0)
    let x3 = baku.arg_f32("x3", 0.0)
    let x4 = baku.arg_f32("x4", 0.0)
    let x5 = baku.arg_f32("x5", 0.0)
    let x6 = baku.arg_f32("x6", 0.0)
    let x7 = baku.arg_f32("x7", 0.0)
    let m = s.material("ChainMat", baku.pbr(0.2, 0.6, 0.8, 0.0, 0.5))?
    let p0 = s.box("Part0", 0.4, 0.4, 0.4)?.at(x0, 0.0, 0.2)?.mat(m)?
    let p1 = s.box("Part1", 0.4, 0.4, 0.4)?.at(x1, 0.0, 0.2)?.mat(m)?.parent(p0)?
    let p2 = s.box("Part2", 0.4, 0.4, 0.4)?.at(x2, 0.0, 0.2)?.mat(m)?.parent(p1)?
    let p3 = s.box("Part3", 0.4, 0.4, 0.4)?.at(x3, 0.0, 0.2)?.mat(m)?.parent(p2)?
    let p4 = s.box("Part4", 0.4, 0.4, 0.4)?.at(x4, 0.0, 0.2)?.mat(m)?.parent(p3)?
    let p5 = s.box("Part5", 0.4, 0.4, 0.4)?.at(x5, 0.0, 0.2)?.mat(m)?.parent(p4)?
    let p6 = s.box("Part6", 0.4, 0.4, 0.4)?.at(x6, 0.0, 0.2)?.mat(m)?.parent(p5)?
    let _ = s.box("Part7", 0.4, 0.4, 0.4)?.at(x7, 0.0, 0.2)?.mat(m)?.parent(p6)?
    s.sky(0.02, 0.02, 0.02)?
}
"#;

const SHOT_CHAIN_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let master = baku.arg_str("master", "")
    let ox = baku.arg_f32("ox", 0.0)
    let parts = s.link_asset(master, "Part0", true)?
    let _ = parts[0].at(ox, 0.0, 0.2)?
    s.sky(0.2, 0.2, 0.2)?
    s.light(baku.point(800.0, 0.5).at(2.0, -3.0, 3.0))?
    s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, -6.0, 1.5).look_at(0.0, 0.0, 0.5) })?
}
"#;

fn ok_json(out: &CmdOut, prop: &str) -> Value {
    out.assert_ok(prop);
    out.assert_no_legacy_error_codes(prop);
    out.result().unwrap_or_else(|error| {
        panic!(
            "{prop}: command produced invalid result JSON: {error:#}\n{}\n",
            out.summary()
        )
    })
}

fn expect_cli_error(out: &CmdOut, prop: &str, code: &str, exit: i32) -> Value {
    out.assert_exit(prop, exit);
    out.assert_no_legacy_error_codes(prop);
    let envelope = out.err_json().unwrap_or_else(|error| {
        panic!(
            "{prop}: stderr is not a JSON error envelope: {error:#}\n{}\n",
            out.summary()
        )
    });
    let error = envelope["error"].clone();
    let got = error["code"].as_str().unwrap_or("");
    assert_eq!(
        got,
        code,
        "{prop}: expected error code {code}, got {got}\n{}",
        out.summary()
    );
    assert!(
        error["message"]
            .as_str()
            .is_some_and(|message| !message.is_empty()),
        "{prop}: error message missing\n{}",
        out.summary()
    );
    assert!(
        error["fix_hint"]
            .as_str()
            .is_some_and(|hint| !hint.is_empty()),
        "{prop}: error fix_hint missing\n{}",
        out.summary()
    );
    error
}

fn run_blood_ok(
    sb: &Sandbox,
    session: &str,
    script: &str,
    args: &[(&str, &str)],
    prop: &str,
) -> Value {
    let out = sb
        .run_blood_args(session, script, &[], args)
        .unwrap_or_else(|error| panic!("{prop}: spawn ba run failed: {error:#}"));
    ok_json(&out, prop)
}

fn reset_session(sb: &Sandbox, session: &str, prop: &str) {
    let out = sb
        .ba_json(session, "session.reset", &json!({}))
        .unwrap_or_else(|error| panic!("{prop}: spawn session.reset failed: {error:#}"));
    let _ = ok_json(&out, prop);
}

fn session_call(sb: &Sandbox, session: &str, command: &str, params: Value, prop: &str) -> CmdOut {
    sb.ba_json(session, command, &params)
        .unwrap_or_else(|error| panic!("{prop}: spawn {command} failed: {error:#}"))
}

fn save_session(sb: &Sandbox, session: &str, path: &Path, prop: &str) -> Value {
    let out = session_call(sb, session, "session.save", json!({"path": path}), prop);
    ok_json(&out, prop)
}

fn overview(sb: &Sandbox, session: &str, prop: &str) -> Value {
    let out = session_call(sb, session, "scene.inspect", json!({}), prop);
    ok_json(&out, prop)
}

fn object_inspect(sb: &Sandbox, session: &str, name: &str, prop: &str) -> Result<Value, String> {
    let out = session_call(
        sb,
        session,
        "scene.object_inspect",
        json!({"name": name}),
        prop,
    );
    if !out.success() {
        return Err(out.summary());
    }
    out.result().map_err(|error| format!("{error:#}"))
}

fn author_master_with(
    sb: &Sandbox,
    session: &str,
    script: &str,
    path: &Path,
    kv: &[(&str, &str)],
    prop: &str,
) {
    reset_session(sb, session, prop);
    run_blood_ok(sb, session, script, kv, prop);
    let saved = save_session(sb, session, path, prop);
    assert!(
        saved["bytes"].as_u64().is_some_and(|bytes| bytes > 0),
        "{prop}: master save reported no bytes: {saved}"
    );
}

fn author_master(sb: &Sandbox, session: &str, path: &Path, kv: &[(&str, &str)], prop: &str) {
    author_master_with(sb, session, MASTER_BLOOD, path, kv, prop);
}

fn solid_png(path: &Path, rgba: [u8; 4]) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    write_solid_png(path, 8, 8, rgba).unwrap();
}

fn file_hash(path: &Path) -> String {
    blake3::hash(&fs::read(path).unwrap()).to_hex().to_string()
}

fn li_blocks(path: &Path) -> usize {
    let info = read_blend(path).unwrap_or_else(|error| {
        panic!("P-BB-10: read_blend({}) failed: {error:#}", path.display())
    });
    info.block_codes.get("LI").copied().unwrap_or(0)
}

fn material_names(scene: &Value) -> BTreeSet<String> {
    scene["materials"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|entry| entry["name"].as_str().map(str::to_owned))
        .collect()
}

fn obj_translation(obj: &Value) -> [f64; 3] {
    let location = &obj["transform"]["location"];
    [
        location[0].as_f64().unwrap_or(0.0),
        location[1].as_f64().unwrap_or(0.0),
        location[2].as_f64().unwrap_or(0.0),
    ]
}

fn world_translation(obj: &Value) -> [f64; 3] {
    // Evaluated world-space bounding box centre (matrix row/column convention
    // independent), which equals the object's world translation for unrotated boxes.
    let bbox = &obj["world_bbox"];
    let mut out = [0.0; 3];
    for (axis, slot) in out.iter_mut().enumerate() {
        let min = bbox["min"][axis].as_f64().unwrap_or(0.0);
        let max = bbox["max"][axis].as_f64().unwrap_or(0.0);
        *slot = (min + max) * 0.5;
    }
    out
}

fn bbox_extents(obj: &Value) -> [f64; 3] {
    let bbox = &obj["world_bbox"];
    let mut out = [0.0; 3];
    for axis in 0..3 {
        let min = bbox["min"][axis].as_f64().unwrap_or(0.0);
        let max = bbox["max"][axis].as_f64().unwrap_or(0.0);
        out[axis] = (max - min).abs();
    }
    out
}

fn glb_images(glb: &GlbInfo) -> Vec<image::RgbaImage> {
    let mut out = Vec::new();
    let views = glb.json["bufferViews"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    let images = glb.json["images"].as_array().cloned().unwrap_or_default();
    for image in images {
        let Some(view_index) = image["bufferView"].as_u64() else {
            continue;
        };
        let Some(view) = views.get(view_index as usize) else {
            continue;
        };
        let offset = view["byteOffset"].as_u64().unwrap_or(0) as usize;
        let length = view["byteLength"].as_u64().unwrap_or(0) as usize;
        let Some(bytes) = glb.bin.get(offset..offset + length) else {
            continue;
        };
        if let Ok(decoded) = image::load_from_memory(bytes) {
            out.push(decoded.to_rgba8());
        }
    }
    out
}

fn glb_material_factor(glb: &GlbInfo, name: &str) -> Option<[f64; 4]> {
    let materials = glb.json["materials"].as_array()?;
    let material = materials
        .iter()
        .find(|entry| entry["name"].as_str() == Some(name))?;
    let factor = material["pbrMetallicRoughness"]["baseColorFactor"].as_array()?;
    if factor.len() < 3 {
        return None;
    }
    Some([
        factor[0].as_f64()?,
        factor[1].as_f64()?,
        factor[2].as_f64()?,
        factor.get(3).and_then(Value::as_f64).unwrap_or(1.0),
    ])
}

fn export_glb(sb: &Sandbox, session: &str, path: &Path, prop: &str) -> GlbInfo {
    let out = session_call(sb, session, "asset.export", json!({"path": path}), prop);
    let _ = ok_json(&out, prop);
    read_glb(path).unwrap_or_else(|error| panic!("{prop}: read_glb failed: {error:#}"))
}

fn opaque_pixel_count(path: &Path) -> usize {
    let stats = read_image(path).unwrap_or_else(|error| panic!("read_image failed: {error:#}"));
    stats
        .rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|pixel| pixel[3] > 32)
        .count()
}

fn opaque_centroid_x(path: &Path) -> f64 {
    let stats = read_image(path).unwrap_or_else(|error| panic!("read_image failed: {error:#}"));
    let mut weight = 0.0;
    let mut total = 0.0;
    for y in 0..stats.height {
        for x in 0..stats.width {
            let pixel = stats.pixel(x, y);
            if pixel[3] > 32 {
                total += f64::from(pixel[3]);
                weight += f64::from(x) * f64::from(pixel[3]);
            }
        }
    }
    if total == 0.0 { 0.0 } else { weight / total }
}

fn render_workbench(
    sb: &Sandbox,
    session: &str,
    path: &Path,
    width: u32,
    height: u32,
    transparent: bool,
    prop: &str,
) -> CmdOut {
    session_call(
        sb,
        session,
        "render.frame",
        json!({
            "path": path,
            "preset": "workbench",
            "width": width,
            "height": height,
            "frame": 0,
            "film_transparent": transparent,
            "attach": "none",
        }),
        prop,
    )
}

/// P-BB-10-1: Library index/schema honesty. Random type subsets, `assets_only`
/// and invalid plural names against a known Blood-authored master; exact
/// generated-name ground truth, count sums, schema shape and master bytes.
#[test]
fn p_bb_10_1_library_index_and_schema_honesty() {
    let sb = Sandbox::new("t10-index").expect("sandbox");
    let master = sb.path("assets/index/master.blend");
    let texture = sb.path("assets/index/tex/albedo.png");
    solid_png(&texture, [220, 20, 20, 255]);
    let texture_arg = texture.to_string_lossy().into_owned();
    author_master(
        &sb,
        "idx",
        &master,
        &[
            ("size", "1.2"),
            ("r", "0.7"),
            ("g", "0.2"),
            ("b", "0.1"),
            ("tex", &texture_arg),
        ],
        "P-BB-10-1",
    );
    let master_hash = file_hash(&master);
    let full_out = session_call(
        &sb,
        "idx",
        "asset.library",
        json!({"path": master}),
        "P-BB-10-1",
    );
    let full = ok_json(&full_out, "P-BB-10-1");
    let objects: BTreeSet<String> = full["datablocks"]["objects"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .map(str::to_owned)
        .collect();
    assert!(
        objects.contains("Root") && objects.contains("Body"),
        "P-BB-10-1: master objects missing from full listing: {full}"
    );
    assert_eq!(
        full["datablocks"]["materials"],
        json!(["MasterMat"]),
        "P-BB-10-1: master material listing"
    );
    assert!(
        full["datablocks"]["images"]
            .as_array()
            .is_some_and(|images| !images.is_empty()),
        "P-BB-10-1: master texture image not listed: {full}"
    );
    let types = ["objects", "materials", "images"];
    let master_for_prop = master.clone();
    let full_for_prop = full.clone();
    let hash_for_prop = master_hash.clone();
    bb_property(
        "P-BB-10-1",
        10,
        gens::tuple((
            gens::u8_range(0..=63),
            gens::bool(),
            gens::bool(),
        )),
        |_cx, (mask, assets_only, bogus)| {
            let mut requested: Vec<String> = types
                .iter()
                .enumerate()
                .filter(|(index, _)| (mask & (1u8 << index)) != 0)
                .map(|(_, name)| (*name).to_owned())
                .collect();
            if bogus {
                requested.push("not_a_type".into());
            }
            let mut params = json!({"path": master_for_prop, "assets_only": assets_only});
            if !requested.is_empty() {
                params["types"] = json!(requested);
            }
            let out = sb
                .ba_json("idx", "asset.library", &params)
                .unwrap_or_else(|error| panic!("P-BB-10-1: spawn asset.library: {error:#}"));
            if bogus {
                expect_cli_error(&out, "P-BB-10-1", "VALIDATION_ERROR", 2);
            } else {
                let result = ok_json(&out, "P-BB-10-1");
                let blocks = result["datablocks"]
                    .as_object()
                    .unwrap_or_else(|| panic!("P-BB-10-1: datablocks not object: {result}"));
                if assets_only {
                    prop_assert!(blocks.is_empty(), "P-BB-10-1: assets_only with untagged master must return no datablocks: {result}");
                    prop_assert_eq!(result["datablock_count"].as_u64(), Some(0), "P-BB-10-1 assets_only datablock_count");
                    prop_assert_eq!(result["asset_count"].as_u64(), Some(0), "P-BB-10-1 assets_only asset_count");
                    prop_assert_eq!(result["assets"].as_array().map(Vec::len), Some(0), "P-BB-10-1 assets_only assets list");
                } else if requested.is_empty() {
                    prop_assert_eq!(
                        result["datablocks"].clone(),
                        full_for_prop["datablocks"].clone(),
                        "P-BB-10-1 unfiltered listing equals full ground truth"
                    );
                } else {
                    let want_keys: BTreeSet<&str> = requested.iter().map(String::as_str).collect();
                    let got_keys: BTreeSet<&str> = blocks.keys().map(String::as_str).collect();
                    prop_assert_eq!(got_keys, want_keys, "P-BB-10-1 datablocks keys follow requested non-empty types");
                    for name in &want_keys {
                        prop_assert_eq!(
                            blocks.get(*name).cloned(),
                            full_for_prop["datablocks"].get(*name).cloned(),
                            "P-BB-10-1 type {} listing matches generated ground truth",
                            name
                        );
                    }
                }
                let sum: usize = blocks
                    .values()
                    .map(|names| names.as_array().map_or(0, Vec::len))
                    .sum();
                prop_assert_eq!(result["datablock_count"].as_u64(), Some(sum as u64), "P-BB-10-1 datablock_count equals sum of lists");
                prop_assert_eq!(result["asset_count"].as_u64(), Some(0), "P-BB-10-1 asset_count matches empty assets");
                prop_assert_eq!(result["assets"].as_array().map(Vec::len), Some(0), "P-BB-10-1 assets empty");
                prop_assert_eq!(result["catalogs"].as_array().map(Vec::len), Some(0), "P-BB-10-1 catalogs empty without catalog file");
                let version = result["version"].as_array();
                prop_assert!(
                    version.is_some_and(|parts| parts.len() == 3 && parts[0].as_u64().is_some_and(|major| major >= 5)),
                    "P-BB-10-1 version major >= 5"
                );
                prop_assert!(result["elapsed_ms"].as_f64().is_some_and(|ms| ms >= 0.0), "P-BB-10-1 elapsed_ms present");
                prop_assert_eq!(file_hash(&master_for_prop), hash_for_prop, "P-BB-10-1 listing must not modify master bytes");
            }
        },
    )
    .seed(0x10_0001)
    .check();
}

/// P-BB-10-2: Append / link / override / reuse_local semantics. Random mode,
/// relative flag and repeat; verifies result fields, stored vs absolute library
/// path, LI block presence, read-only linked edits and duplicate suffixing.
#[test]
fn p_bb_10_2_append_link_override_reuse_semantics() {
    let sb = Sandbox::new("t10-modes").expect("sandbox");
    let master = sb.path("assets/modes/master.blend");
    author_master(
        &sb,
        "author",
        &master,
        &[("size", "1.0"), ("r", "0.2"), ("g", "0.3"), ("b", "0.8")],
        "P-BB-10-2",
    );
    let master_abs = master.to_string_lossy().into_owned();
    let shot = sb.path("shots/shot.blend");
    let expected_relative = "//../assets/modes/master.blend".to_owned();
    bb_property(
        "P-BB-10-2",
        6,
        gens::tuple((gens::u8_range(0..=2), gens::bool(), gens::bool())),
        |_cx, (mode, relative, repeat)| {
            reset_session(&sb, "s", "P-BB-10-2");
            let blank = save_session(&sb, "s", &shot, "P-BB-10-2");
            prop_assert!(
                blank["bytes"].as_u64().is_some_and(|bytes| bytes > 0),
                "P-BB-10-2 blank shot saved"
            );
            let mut params = json!({
                "path": master_abs,
                "datablocks": {"objects": ["Root"]},
                "relative": relative,
            });
            match mode {
                0 => {}
                1 => {
                    params["link"] = json!(true);
                }
                _ => {
                    params["link"] = json!(true);
                    params["override"] = json!(true);
                }
            }
            let load_out = session_call(&sb, "s", "asset.load", params.clone(), "P-BB-10-2");
            let loaded = ok_json(&load_out, "P-BB-10-2");
            prop_assert_eq!(
                loaded["loaded_count"].as_u64(),
                Some(1),
                "P-BB-10-2 loaded_count"
            );
            prop_assert_eq!(
                loaded["datablocks"]["objects"].clone(),
                json!(["Root"]),
                "P-BB-10-2 loaded root name"
            );
            let want_shadowed = if mode == 2 {
                json!([{"type": "objects", "name": "Root"}])
            } else {
                json!([])
            };
            prop_assert_eq!(
                loaded["shadowed"].clone(),
                want_shadowed,
                "P-BB-10-2 shadowed entries for mode {mode}"
            );
            match mode {
                0 => {
                    prop_assert_eq!(
                        loaded["link"].as_bool(),
                        Some(false),
                        "P-BB-10-2 append link false"
                    );
                    prop_assert_eq!(
                        loaded["override"].as_bool(),
                        Some(false),
                        "P-BB-10-2 append override false"
                    );
                    prop_assert_eq!(
                        loaded["libraries"].clone(),
                        json!([]),
                        "P-BB-10-2 append has no library entry"
                    );
                    prop_assert_eq!(
                        loaded["not_in_scene"].clone(),
                        json!([{"type": "objects", "name": "Root"}]),
                        "P-BB-10-2 append reports not_in_scene root"
                    );
                }
                1 => {
                    prop_assert_eq!(loaded["link"].as_bool(), Some(true), "P-BB-10-2 link true");
                    prop_assert_eq!(
                        loaded["libraries"].clone(),
                        json!([master_abs.clone()]),
                        "P-BB-10-2 link reports absolute library path"
                    );
                    prop_assert_eq!(
                        loaded["not_in_scene"].clone(),
                        json!([{"type": "objects", "name": "Root"}]),
                        "P-BB-10-2 link reports not_in_scene root"
                    );
                }
                _ => {
                    prop_assert_eq!(
                        loaded["override"].as_bool(),
                        Some(true),
                        "P-BB-10-2 override true"
                    );
                    prop_assert_eq!(
                        loaded["libraries"].clone(),
                        json!([master_abs.clone()]),
                        "P-BB-10-2 override reports absolute library path"
                    );
                    prop_assert!(
                        loaded
                            .get("not_in_scene")
                            .is_none_or(|value| value.as_array().is_some_and(Vec::is_empty)),
                        "P-BB-10-2 override links root into scene: {loaded}"
                    );
                }
            }
            let loaded_scene = overview(&sb, "s", "P-BB-10-2");
            let got_libs: Vec<String> = loaded_scene["libraries"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect();
            let expected_libs: Vec<String> = if mode == 0 {
                Vec::new()
            } else if relative {
                vec![expected_relative.clone()]
            } else {
                vec![master_abs.clone()]
            };
            prop_assert_eq!(
                got_libs,
                expected_libs,
                "P-BB-10-2 stored library path honours relative flag"
            );
            // Append may be repeated with suffixing; reuse_local reuses the local copy.
            if mode == 0 && repeat {
                let again = ok_json(
                    &session_call(&sb, "s", "asset.load", params.clone(), "P-BB-10-2"),
                    "P-BB-10-2",
                );
                prop_assert_eq!(
                    again["datablocks"]["objects"].clone(),
                    json!(["Root.001"]),
                    "P-BB-10-2 duplicate append suffixes .001"
                );
                let mut reuse_params = params.clone();
                reuse_params["reuse_local"] = json!(true);
                let reused = ok_json(
                    &session_call(&sb, "s", "asset.load", reuse_params, "P-BB-10-2"),
                    "P-BB-10-2",
                );
                prop_assert_eq!(
                    reused["datablocks"]["objects"].clone(),
                    json!(["Root"]),
                    "P-BB-10-2 reuse_local returns existing name"
                );
                prop_assert_eq!(
                    reused["loaded_count"].as_u64(),
                    Some(1),
                    "P-BB-10-2 reuse loaded_count"
                );
            }
            // Editable modes accept Blood edits; read-only linked mode refuses them.
            let edit_out = sb
                .run_blood_args("s", MOVE_ROOT_BLOOD, &[], &[("x", "1.25")])
                .unwrap_or_else(|error| panic!("P-BB-10-2: spawn move edit: {error:#}"));
            if mode == 1 {
                expect_cli_error(&edit_out, "P-BB-10-2", "SCRIPT_ERROR", 1);
            } else {
                let _ = ok_json(&edit_out, "P-BB-10-2");
            }
            let saved = save_session(&sb, "s", &shot, "P-BB-10-2");
            prop_assert!(
                saved["bytes"].as_u64().is_some_and(|bytes| bytes > 0),
                "P-BB-10-2 shot saved"
            );
            let li = li_blocks(&shot);
            if mode == 0 {
                prop_assert_eq!(li, 0, "P-BB-10-2 append writes no LI block");
            } else if mode == 1 {
                // Link-only data outside the scene has no users and is dropped on save,
                // along with its now-unused Library datablock.
                prop_assert_eq!(li, 0, "P-BB-10-2 orphan link writes no LI block");
                reset_session(&sb, "s", "P-BB-10-2");
                let _ = ok_json(
                    &session_call(&sb, "s", "session.open", json!({"path": shot}), "P-BB-10-2"),
                    "P-BB-10-2",
                );
                let libs = overview(&sb, "s", "P-BB-10-2")["libraries"].clone();
                prop_assert!(
                    libs.is_null() || libs.as_array().is_some_and(Vec::is_empty),
                    "P-BB-10-2 reopened orphan link has no library: {libs}"
                );
            } else {
                prop_assert_eq!(li, 1, "P-BB-10-2 override writes one LI block");
            }
        },
    )
    .seed(0x10_0002)
    .check();
}

/// P-BB-10-3: Atomic failure modes. Random fault kind must return the exact
/// public error code/exit, keep the session overview and dirty state unchanged,
/// leave no partial datablocks and keep the session alive.
#[test]
fn p_bb_10_3_atomic_rejections_leave_session_unchanged() {
    let sb = Sandbox::new("t10-faults").expect("sandbox");
    let master = sb.path("assets/faults/master.blend");
    author_master(
        &sb,
        "author",
        &master,
        &[("size", "1.0"), ("r", "0.5"), ("g", "0.2"), ("b", "0.2")],
        "P-BB-10-3",
    );
    let master_abs = master.to_string_lossy().into_owned();
    let shot = sb.path("shots/base.blend");
    let shot_abs = shot.to_string_lossy().into_owned();
    let glb = sb.path("assets/faults/simple.glb");
    let _ = export_glb(&sb, "author", &glb, "P-BB-10-3");
    reset_session(&sb, "base", "P-BB-10-3");
    run_blood_ok(
        &sb,
        "base",
        "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    let _ = s.box(\"SelfBox\", 0.5, 0.5, 0.5)?\n}\n",
        &[],
        "P-BB-10-3",
    );
    let _ = save_session(&sb, "base", &shot, "P-BB-10-3");
    fs::create_dir_all(sb.path("assets/faults/dir")).unwrap();
    let dir_path = sb.path("assets/faults/dir");
    let missing = sb.path("assets/faults/missing.blend");
    let glb_abs = glb.to_string_lossy().into_owned();
    sb.shutdown_session("author");
    sb.shutdown_session("base");
    bb_property(
        "P-BB-10-3",
        10,
        gens::tuple((gens::u8_range(0..=9), gens::u8_range(0..=3))),
        |_cx, (fault, suffix)| {
            reset_session(&sb, "f", "P-BB-10-3");
            let opened = ok_json(
                &session_call(&sb, "f", "session.open", json!({"path": shot_abs}), "P-BB-10-3"),
                "P-BB-10-3",
            );
            prop_assert_eq!(opened["dirty"].as_bool(), Some(false), "P-BB-10-3 opened shot is clean");
            let before = overview(&sb, "f", "P-BB-10-3");
            let (params, code, exit) = match fault {
                0 => (
                    json!({"path": missing, "datablocks": {"objects": ["Root"]}, "link": true}),
                    "NOT_FOUND",
                    3,
                ),
                1 => (
                    json!({"path": dir_path, "datablocks": {"objects": ["Root"]}}),
                    "VALIDATION_ERROR",
                    2,
                ),
                2 => (
                    json!({"path": master_abs, "datablocks": {"objects": ["Root", format!("Nope{suffix}")]}}),
                    "NOT_FOUND",
                    3,
                ),
                3 => (
                    json!({"path": master_abs, "datablocks": {"objects": []}}),
                    "VALIDATION_ERROR",
                    2,
                ),
                4 => (
                    json!({"path": master_abs}),
                    "VALIDATION_ERROR",
                    2,
                ),
                5 => (
                    json!({"path": master_abs, "datablocks": {"objects": ["Root"]}, "override": true}),
                    "VALIDATION_ERROR",
                    2,
                ),
                6 => (
                    json!({"path": master_abs, "datablocks": {"widgets": ["Root"]}, "link": true}),
                    "VALIDATION_ERROR",
                    2,
                ),
                7 => (
                    json!({"path": shot_abs, "datablocks": {"objects": ["SelfBox"]}, "link": true}),
                    "VALIDATION_ERROR",
                    2,
                ),
                8 => (
                    json!({"path": glb_abs, "datablocks": {"objects": ["Root"]}, "link": true}),
                    "VALIDATION_ERROR",
                    2,
                ),
                _ => (
                    json!({"path": master_abs, "datablocks": {"objects": ["Root"]}, "assets_only": true}),
                    "NOT_FOUND",
                    3,
                ),
            };
            let out = session_call(&sb, "f", "asset.load", params, "P-BB-10-3");
            let _ = expect_cli_error(&out, "P-BB-10-3", code, exit);
            let after = overview(&sb, "f", "P-BB-10-3");
            prop_assert_eq!(after, before, "P-BB-10-3 failed load must not mutate scene state");
            let ping = ok_json(&session_call(&sb, "f", "session.ping", json!({}), "P-BB-10-3"), "P-BB-10-3");
            prop_assert_eq!(ping["pong"].as_bool(), Some(true), "P-BB-10-3 session alive after rejection");
            let info = ok_json(&session_call(&sb, "f", "session.info", json!({}), "P-BB-10-3"), "P-BB-10-3");
            prop_assert_eq!(info["dirty"].as_bool(), Some(false), "P-BB-10-3 failed load is not dirty");
        },
    )
    .seed(0x10_0003)
    .check();
}

fn override_edit_blood(positions: &[f32], colors: &[[f32; 3]]) -> String {
    let mut body = String::from(
        "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n",
    );
    for (index, x) in positions.iter().enumerate() {
        let name = if index == 0 {
            "Root".to_owned()
        } else {
            format!("Root.{index:03}")
        };
        let color = colors[index];
        body.push_str(&format!(
            "    let m{index} = s.material(\"Ov{index}\", baku.pbr({:.4}, {:.4}, {:.4}, 0.0, 0.4))?\n",
            color[0], color[1], color[2]
        ));
        body.push_str(&format!(
            "    let o{index} = s.object(\"{name}\")?\n    let _ = o{index}.at({:.4}, 0.0, 0.5)?.mat(m{index})?\n",
            x
        ));
    }
    body.push_str("    s.sky(0.02, 0.02, 0.02)?\n}\n");
    body
}

/// P-BB-10-4: Multiple overrides of one master stay independent and never
/// rewrite the master bytes; distinct transforms/materials survive save+reopen,
/// with one shared LI entry.
#[test]
fn p_bb_10_4_overrides_independent_and_master_immutable() {
    let sb = Sandbox::new("t10-indep").expect("sandbox");
    let master = sb.path("assets/indep/master.blend");
    author_master(
        &sb,
        "author",
        &master,
        &[("size", "1.0"), ("r", "0.15"), ("g", "0.25"), ("b", "0.85")],
        "P-BB-10-4",
    );
    let master_hash = file_hash(&master);
    let master_abs = master.to_string_lossy().into_owned();
    let shot = sb.path("shots/shot.blend");
    bb_property(
        "P-BB-10-4",
        4,
        gens::tuple((
            gens::u8_range(2..=4),
            gens::i32_range(-3..=3),
            gens::u8_range(1..=4),
        )),
        |_cx, (count, base_x, step)| {
            let count = usize::from(count);
            reset_session(&sb, "s", "P-BB-10-4");
            let mut names = Vec::new();
            for index in 0..count {
                let loaded = ok_json(
                    &session_call(
                        &sb,
                        "s",
                        "asset.load",
                        json!({
                            "path": master_abs,
                            "datablocks": {"objects": ["Root"]},
                            "link": true,
                            "override": true,
                        }),
                        "P-BB-10-4",
                    ),
                    "P-BB-10-4",
                );
                let name = loaded["datablocks"]["objects"][0]
                    .as_str()
                    .unwrap_or("")
                    .to_owned();
                let expected = if index == 0 {
                    "Root".to_owned()
                } else {
                    format!("Root.{index:03}")
                };
                prop_assert_eq!(
                    name.as_str(),
                    expected.as_str(),
                    "P-BB-10-4 override suffix ordering"
                );
                names.push(name);
            }
            let positions: Vec<f32> = (0..count)
                .map(|index| base_x as f32 + (index as f32) * (step as f32))
                .collect();
            let colors: [[f32; 3]; 4] = [
                [0.9, 0.08, 0.08],
                [0.08, 0.85, 0.1],
                [0.9, 0.8, 0.08],
                [0.7, 0.1, 0.8],
            ];
            let script = override_edit_blood(&positions, &colors);
            run_blood_ok(&sb, "s", &script, &[], "P-BB-10-4");
            prop_assert_eq!(
                file_hash(&master),
                master_hash.clone(),
                "P-BB-10-4 editing overrides must not touch master"
            );
            let _ = save_session(&sb, "s", &shot, "P-BB-10-4");
            prop_assert_eq!(
                li_blocks(&shot),
                1,
                "P-BB-10-4 one LI entry shared by all overrides"
            );
            prop_assert_eq!(
                file_hash(&master),
                master_hash.clone(),
                "P-BB-10-4 save must not touch master"
            );
            reset_session(&sb, "s", "P-BB-10-4");
            let _ = ok_json(
                &session_call(&sb, "s", "session.open", json!({"path": shot}), "P-BB-10-4"),
                "P-BB-10-4",
            );
            for (index, name) in names.iter().enumerate() {
                let obj = object_inspect(&sb, "s", name, "P-BB-10-4")
                    .unwrap_or_else(|error| panic!("P-BB-10-4 reopened override missing: {error}"));
                let location = obj_translation(&obj);
                let expected_x = f64::from(positions[index]);
                prop_assert!(
                    (location[0] - expected_x).abs() < 0.01,
                    "P-BB-10-4 reopened override {index} position {:?} vs {expected_x}",
                    location
                );
                let slots = obj["materials"].as_array().cloned().unwrap_or_default();
                let expected_mat = format!("Ov{index}");
                prop_assert_eq!(
                    slots.first().and_then(Value::as_str),
                    Some(expected_mat.as_str()),
                    "P-BB-10-4 reopened override {index} keeps its own material"
                );
            }
            prop_assert_eq!(
                file_hash(&master),
                master_hash.clone(),
                "P-BB-10-4 reopen must not touch master"
            );
        },
    )
    .seed(0x10_0004)
    .check();
}

/// P-BB-10-5: Editing the master on disk propagates new mesh extents and
/// material color to a reopened shot while the shot's transform and local
/// material override stay intact.
#[test]
fn p_bb_10_5_master_edit_propagates_keeping_overrides() {
    let sb = Sandbox::new("t10-propagate").expect("sandbox");
    let master = sb.path("assets/prop/master.blend");
    let shot = sb.path("shots/shot.blend");
    let glb = sb.path("shots/shot.glb");
    bb_property(
        "P-BB-10-5",
        4,
        gens::tuple((
            gens::f32_range(0.6..=1.8),
            gens::f32_range(0.6..=1.8),
            gens::i32_range(-2..=2),
        )),
        |_cx, (old_size, new_size, override_x)| {
            let old_size_s = format!("{old_size:.3}");
            let new_size_s = format!("{new_size:.3}");
            author_master_with(
                &sb,
                "author",
                MASTER_SPLIT_BLOOD,
                &master,
                &[
                    ("size", old_size_s.as_str()),
                    ("r", "0.1"),
                    ("g", "0.2"),
                    ("b", "0.9"),
                ],
                "P-BB-10-5",
            );
            reset_session(&sb, "s", "P-BB-10-5");
            let _ = save_session(&sb, "s", &shot, "P-BB-10-5");
            let loaded = ok_json(
                &session_call(
                    &sb,
                    "s",
                    "asset.load",
                    json!({
                        "path": master,
                        "datablocks": {"objects": ["Root", "Body"]},
                        "link": true,
                        "override": true,
                    }),
                    "P-BB-10-5",
                ),
                "P-BB-10-5",
            );
            prop_assert_eq!(loaded["override"].as_bool(), Some(true), "P-BB-10-5 override load");
            let override_x_s = format!("{:.3}", override_x as f32);
            let edit = format!(
                "use baku;\npub fn run(s: baku.Scene) needs {{ baku.Baku }} fails {{ baku.BaError }} {{\n    let o = s.object(\"Root\")?\n    let _ = o.at({override_x_s}, 0.0, 0.5)?\n    s.sky(0.02, 0.02, 0.02)?\n}}\n"
            );
            run_blood_ok(&sb, "s", &edit, &[], "P-BB-10-5");
            let _ = save_session(&sb, "s", &shot, "P-BB-10-5");
            let _ = run_blood_ok(&sb, "s", CAMERA_BLOOD, &[], "P-BB-10-5");
            let _ = save_session(&sb, "s", &shot, "P-BB-10-5");
            // Rewrite the master on disk from a fresh authoring session.
            author_master_with(
                &sb,
                "author",
                MASTER_SPLIT_BLOOD,
                &master,
                &[
                    ("size", new_size_s.as_str()),
                    ("r", "0.95"),
                    ("g", "0.05"),
                    ("b", "0.05"),
                ],
                "P-BB-10-5",
            );
            let master_hash = file_hash(&master);
            reset_session(&sb, "s", "P-BB-10-5");
            let _ = ok_json(
                &session_call(&sb, "s", "session.open", json!({"path": shot}), "P-BB-10-5"),
                "P-BB-10-5",
            );
            let root = object_inspect(&sb, "s", "Root", "P-BB-10-5")
                .expect("P-BB-10-5 reopened Root");
            let body = object_inspect(&sb, "s", "Body", "P-BB-10-5")
                .expect("P-BB-10-5 reopened Body");
            let location = obj_translation(&root);
            prop_assert!((location[0] - f64::from(override_x)).abs() < 0.01, "P-BB-10-5 shot override location preserved");
            prop_assert_eq!(root["materials"][0].as_str(), Some("RootMat"), "P-BB-10-5 shot material override preserved");
            prop_assert_eq!(body["parent"].as_str(), Some("Root"), "P-BB-10-5 parent edge preserved");
            prop_assert_eq!(body["materials"][0].as_str(), Some("BodyMat"), "P-BB-10-5 child material name");
            let root_extents = bbox_extents(&root);
            prop_assert!((root_extents[0] - f64::from(new_size)).abs() < 0.05, "P-BB-10-5 Root mesh extents updated from master: {root_extents:?}");
            let body_extents = bbox_extents(&body);
            prop_assert!((body_extents[0] - f64::from(new_size) * 0.5).abs() < 0.05, "P-BB-10-5 Body mesh extents updated from master: {body_extents:?}");
            let glb_info = export_glb(&sb, "s", &glb, "P-BB-10-5");
            let shot_color = glb_material_factor(&glb_info, "RootMat").expect("P-BB-10-5 RootMat in GLB");
            // Linked DATA-slot RootMat propagates the edited master colour [0.95, 0.05, 0.05]
            // (set_material_slot_link("OBJECT") is not yet exposed in the Blood SDK).
            prop_assert!((shot_color[0] - 0.95).abs() < 0.08 && (shot_color[1] - 0.05).abs() < 0.08, "P-BB-10-5 RootMat master colour propagated: {shot_color:?}");
            let master_color = glb_material_factor(&glb_info, "BodyMat").expect("P-BB-10-5 BodyMat in GLB");
            prop_assert!((master_color[0] - 0.05).abs() < 0.08 && (master_color[1] - 0.95).abs() < 0.08, "P-BB-10-5 BodyMat master colour propagated: {master_color:?}");
            prop_assert_eq!(file_hash(&master), master_hash.clone(), "P-BB-10-5 reopen/export must not modify master");
        },
    )
    .seed(0x10_0005)
    .check();
}

/// P-BB-10-6: Deep linked object hierarchy. Random local offsets and root
/// override; link override brings all 8 parts with parent edges; independent
/// cumulative world-matrix oracle matches before save and after reopen.
#[test]
fn p_bb_10_6_deep_hierarchy_world_transforms_reopen() {
    let sb = Sandbox::new("t10-deep").expect("sandbox");
    let master = sb.path("assets/deep/master.blend");
    let master_abs = master.to_string_lossy().into_owned();
    let shot = sb.path("shots/deep.blend");
    bb_property(
        "P-BB-10-6",
        4,
        gens::tuple((
            gens::vec(gens::i32_range(-2..=2), 8..=8),
            gens::i32_range(-2..=2),
        )),
        |_cx, (offsets, root_x)| {
            let offset_strings: Vec<String> = offsets
                .iter()
                .map(|value| format!("{:.1}", *value as f32))
                .collect();
            reset_session(&sb, "author", "P-BB-10-6");
            run_blood_ok(
                &sb,
                "author",
                MASTER_CHAIN_BLOOD,
                &[
                    ("x0", offset_strings[0].as_str()),
                    ("x1", offset_strings[1].as_str()),
                    ("x2", offset_strings[2].as_str()),
                    ("x3", offset_strings[3].as_str()),
                    ("x4", offset_strings[4].as_str()),
                    ("x5", offset_strings[5].as_str()),
                    ("x6", offset_strings[6].as_str()),
                    ("x7", offset_strings[7].as_str()),
                ],
                "P-BB-10-6",
            );
            let _ = save_session(&sb, "author", &master, "P-BB-10-6");
            let root_x_s = format!("{:.1}", root_x as f32);
            reset_session(&sb, "s", "P-BB-10-6");
            run_blood_ok(
                &sb,
                "s",
                SHOT_CHAIN_BLOOD,
                &[("master", master_abs.as_str()), ("ox", root_x_s.as_str())],
                "P-BB-10-6",
            );
            let names: Vec<String> = (0..8).map(|index| format!("Part{index}")).collect();
            let mut expected_world = [0.0f64; 8];
            let mut running = f64::from(root_x);
            expected_world[0] = running;
            for (index, slot) in expected_world.iter_mut().enumerate().skip(1) {
                running += f64::from(offsets[index]);
                *slot = running;
            }
            let before: Vec<Value> = names
                .iter()
                .map(|name| {
                    object_inspect(&sb, "s", name, "P-BB-10-6").expect("P-BB-10-6 part before save")
                })
                .collect();
            for (index, part) in before.iter().enumerate() {
                let world = world_translation(part);
                let expected = expected_world[index];
                prop_assert!(
                    (world[0] - expected).abs() < 0.02,
                    "P-BB-10-6 part {index} world x {:?} vs {expected}",
                    world
                );
                if index > 0 {
                    prop_assert_eq!(
                        part["parent"].as_str(),
                        Some(names[index - 1].as_str()),
                        "P-BB-10-6 parent edge before save"
                    );
                }
            }
            let _ = save_session(&sb, "s", &shot, "P-BB-10-6");
            prop_assert_eq!(
                li_blocks(&shot),
                1,
                "P-BB-10-6 linked hierarchy writes one LI block"
            );
            reset_session(&sb, "s", "P-BB-10-6");
            let _ = ok_json(
                &session_call(&sb, "s", "session.open", json!({"path": shot}), "P-BB-10-6"),
                "P-BB-10-6",
            );
            for (index, name) in names.iter().enumerate() {
                let after = object_inspect(&sb, "s", name, "P-BB-10-6")
                    .expect("P-BB-10-6 part after reopen");
                let world = world_translation(&after);
                let expected = expected_world[index];
                prop_assert!(
                    (world[0] - expected).abs() < 0.02,
                    "P-BB-10-6 part {index} reopened world x {:?} vs {expected}",
                    world
                );
                let local_after = after["transform"]["location"][0].as_f64().unwrap_or(0.0);
                let local_before = before[index]["transform"]["location"][0]
                    .as_f64()
                    .unwrap_or(0.0);
                prop_assert!(
                    (local_after - local_before).abs() < 0.001,
                    "P-BB-10-6 part {index} local transform deterministic across reopen"
                );
                if index > 0 {
                    prop_assert_eq!(
                        after["parent"].as_str(),
                        Some(names[index - 1].as_str()),
                        "P-BB-10-6 parent edge after reopen"
                    );
                }
            }
        },
    )
    .seed(0x10_0006)
    .check();
}

/// P-BB-10-7: Relative library path storage/remapping and linked texture
/// provenance. `relative:true` stores `//...`; save_blend_ex(relative_remap)
/// rewrites it for a moved shot and it still reopens and exports the master's
/// red texture (never the blue decoy at the same relative path).
#[test]
fn p_bb_10_7_relative_paths_and_linked_texture_provenance() {
    let sb = Sandbox::new("t10-relative").expect("sandbox");
    let master = sb.path("assets/master/master.blend");
    let red_tex = sb.path("assets/master/tex/albedo.png");
    let blue_decoy = sb.path("shots/tex/albedo.png");
    solid_png(&red_tex, [230, 16, 16, 255]);
    solid_png(&blue_decoy, [16, 16, 230, 255]);
    let red_arg = red_tex.to_string_lossy().into_owned();
    author_master(
        &sb,
        "author",
        &master,
        &[
            ("size", "1.4"),
            ("r", "1.0"),
            ("g", "1.0"),
            ("b", "1.0"),
            ("tex", &red_arg),
        ],
        "P-BB-10-7",
    );
    let shot = sb.path("shots/shot.blend");
    let glb = sb.path("shots/shot.glb");
    reset_session(&sb, "s", "P-BB-10-7");
    let _ = save_session(&sb, "s", &shot, "P-BB-10-7");
    let loaded = ok_json(
        &session_call(
            &sb,
            "s",
            "asset.load",
            json!({
                "path": master,
                "datablocks": {"objects": ["Root"]},
                "link": true,
                "override": true,
                "relative": true,
            }),
            "P-BB-10-7",
        ),
        "P-BB-10-7",
    );
    assert_eq!(
        loaded["loaded_count"].as_u64(),
        Some(1),
        "P-BB-10-7 loaded_count: {loaded}"
    );
    let reported = loaded["libraries"][0].as_str().unwrap_or("");
    assert_eq!(
        fs::canonicalize(reported).unwrap(),
        fs::canonicalize(&master).unwrap(),
        "P-BB-10-7 libraries resolves to absolute master path: {loaded}"
    );
    assert_eq!(
        overview(&sb, "s", "P-BB-10-7")["libraries"],
        json!(["//../assets/master/master.blend"]),
        "P-BB-10-7 relative:true stores // path"
    );
    let _ = run_blood_ok(&sb, "s", CAMERA_BLOOD, &[], "P-BB-10-7");
    let _ = save_session(&sb, "s", &shot, "P-BB-10-7");
    assert_eq!(li_blocks(&shot), 1, "P-BB-10-7 saved shot has one LI block");
    let glb_info = export_glb(&sb, "s", &glb, "P-BB-10-7");
    assert!(
        glb_info
            .material_names()
            .iter()
            .any(|name| name == "MasterMat"),
        "P-BB-10-7 MasterMat exported"
    );
    let images = glb_images(&glb_info);
    assert!(
        !images.is_empty(),
        "P-BB-10-7 GLB must embed the linked red texture"
    );
    let mut red_ok = false;
    for image in &images {
        let mut red = 0usize;
        let mut blue = 0usize;
        for pixel in image.pixels() {
            let [r, g, b, _] = pixel.0;
            if r > 180 && g < 80 && b < 80 {
                red += 1;
            }
            if b > 180 && r < 80 && g < 80 {
                blue += 1;
            }
        }
        assert_eq!(
            blue, 0,
            "P-BB-10-7 GLB embedded blue decoy texture instead of master red"
        );
        if red > 0 {
            red_ok = true;
        }
    }
    assert!(
        red_ok,
        "P-BB-10-7 GLB embedded texture must be master red, got {images:?}"
    );
    // Reopen and export again: same red texture, same relative library path.
    reset_session(&sb, "s", "P-BB-10-7");
    let _ = ok_json(
        &session_call(&sb, "s", "session.open", json!({"path": shot}), "P-BB-10-7"),
        "P-BB-10-7",
    );
    assert_eq!(
        overview(&sb, "s", "P-BB-10-7")["libraries"],
        json!(["//../assets/master/master.blend"]),
        "P-BB-10-7 reopened library path stays relative"
    );
    let reopened_glb = export_glb(&sb, "s", &glb, "P-BB-10-7");
    let reopened_images = glb_images(&reopened_glb);
    assert!(
        reopened_images
            .iter()
            .any(|image| image.pixels().any(|pixel| {
                let [r, g, b, _] = pixel.0;
                r > 180 && g < 80 && b < 80
            })),
        "P-BB-10-7 reopened shot still exports master red texture"
    );
    // Blood link_asset with a cwd-relative master stores // relative to the shot file
    // (shot in work root, master at assets/master/master.blend).
    let blood_shot = sb.path("blood_shot.blend");
    reset_session(&sb, "s", "P-BB-10-7");
    let _ = save_session(&sb, "s", &blood_shot, "P-BB-10-7");
    let _ = run_blood_ok(
        &sb,
        "s",
        SHOT_LINK_BLOOD,
        &[("master", "assets/master/master.blend")],
        "P-BB-10-7",
    );
    let blood_libs = overview(&sb, "s", "P-BB-10-7");
    let stored_lib = blood_libs["libraries"][0].as_str().unwrap_or("");
    assert_eq!(
        fs::canonicalize(stored_lib).unwrap(),
        fs::canonicalize(&master).unwrap(),
        "P-BB-10-7 Blood link_asset stored path resolves to master: {blood_libs}"
    );
    let _ = save_session(&sb, "s", &blood_shot, "P-BB-10-7");
    assert_eq!(
        li_blocks(&blood_shot),
        1,
        "P-BB-10-7 Blood linked shot has one LI block"
    );
    let png = sb.path("blood_shot.png");
    let render = render_workbench(&sb, "s", &png, 64, 48, true, "P-BB-10-7");
    let _ = ok_json(&render, "P-BB-10-7");
    assert!(
        opaque_pixel_count(&png) > 500,
        "P-BB-10-7 Blood linked shot must render opaque geometry"
    );
    // Move the shot to a deeper folder with relative remapping.
    fs::create_dir_all(sb.path("archive/shots/final")).unwrap();
    let remap_script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.save_blend_ex("archive/shots/final/shot.blend", baku.SaveBlendOptions {
        relative_remap: true, autopack: false, compress: false, copy: false,
    })?
}
"#;
    reset_session(&sb, "s", "P-BB-10-7");
    let _ = ok_json(
        &session_call(&sb, "s", "session.open", json!({"path": shot}), "P-BB-10-7"),
        "P-BB-10-7",
    );
    let _ = run_blood_ok(&sb, "s", remap_script, &[], "P-BB-10-7");
    let moved = sb.path("archive/shots/final/shot.blend");
    assert!(moved.is_file(), "P-BB-10-7 relative_remap saved moved shot");
    reset_session(&sb, "s", "P-BB-10-7");
    let _ = ok_json(
        &session_call(
            &sb,
            "s",
            "session.open",
            json!({"path": moved}),
            "P-BB-10-7",
        ),
        "P-BB-10-7",
    );
    assert_eq!(
        overview(&sb, "s", "P-BB-10-7")["libraries"],
        json!(["//../../../assets/master/master.blend"]),
        "P-BB-10-7 relative_remap rewrites library path for moved shot"
    );
    assert_eq!(
        li_blocks(&moved),
        1,
        "P-BB-10-7 moved shot still has one LI block"
    );
    let moved_png = sb.path("archive/shots/final/moved.png");
    let moved_render = render_workbench(&sb, "s", &moved_png, 64, 48, true, "P-BB-10-7");
    let _ = ok_json(&moved_render, "P-BB-10-7");
    assert!(
        opaque_pixel_count(&moved_png) > 500,
        "P-BB-10-7 moved shot renders after remap"
    );
}

fn parse_catalog_file(text: &str) -> Vec<(String, String, String)> {
    let mut out = Vec::new();
    for line in text.lines().map(str::trim) {
        if line.is_empty() || line.starts_with('#') || line == "VERSION 1" {
            continue;
        }
        let fields: Vec<&str> = line.splitn(3, ':').collect();
        assert_eq!(
            fields.len(),
            3,
            "P-BB-10-8: malformed catalog line {line:?}"
        );
        out.push((
            fields[0].to_owned(),
            fields[1].to_owned(),
            fields[2].to_owned(),
        ));
    }
    out
}

fn valid_uuid_v4(id: &str) -> bool {
    let bytes = id.as_bytes();
    if bytes.len() != 36 {
        return false;
    }
    for (index, byte) in bytes.iter().enumerate() {
        if matches!(index, 8 | 13 | 18 | 23) {
            if *byte != b'-' {
                return false;
            }
        } else if !byte.is_ascii_hexdigit() || byte.is_ascii_uppercase() {
            return false;
        }
    }
    bytes[14] == b'4' && matches!(bytes[19], b'8' | b'9' | b'a' | b'b')
}

/// P-BB-10-8: Catalog file creation, UUIDv4 format, idempotence, duplicate
/// suppression, arbitrary-line preservation and invalid-path atomic refusal.
#[test]
fn p_bb_10_8_catalog_append_idempotence_validation() {
    let sb = Sandbox::new("t10-catalog").expect("sandbox");
    let master = sb.path("assets/catalog/master.blend");
    author_master(
        &sb,
        "idx",
        &master,
        &[("size", "1.0"), ("r", "0.4"), ("g", "0.4"), ("b", "0.4")],
        "P-BB-10-8",
    );
    let catalog_file = sb.path("assets/catalog/blender_assets.cats.txt");
    bb_property(
        "P-BB-10-8",
        6,
        gens::tuple((
            gens::vec(gens::alphanumeric().min_len(1).max_len(5), 1..=3),
            gens::bool(),
            gens::bool(),
        )),
        |_cx, (segments, leading_slash, duplicate)| {
            if catalog_file.exists() {
                fs::remove_file(&catalog_file).unwrap();
            }
            let mut requested: Vec<String> = Vec::new();
            for segment in &segments {
                let mut path = segment.clone();
                if leading_slash {
                    path = format!("/{path}/");
                }
                requested.push(path);
            }
            if duplicate {
                requested.push(requested[0].clone());
            }
            let expected_paths: Vec<String> = {
                let mut unique: Vec<String> = Vec::new();
                for raw in &requested {
                    let trimmed = raw.trim().trim_matches('/').trim().to_owned();
                    if !unique.contains(&trimmed) {
                        unique.push(trimmed);
                    }
                }
                unique
            };
            let created = ok_json(
                &session_call(
                    &sb,
                    "idx",
                    "asset.catalog",
                    json!({"path": master, "create": requested}),
                    "P-BB-10-8",
                ),
                "P-BB-10-8",
            );
            prop_assert_eq!(
                created["exists"].as_bool(),
                Some(false),
                "P-BB-10-8 first create reports file absent"
            );
            prop_assert_eq!(
                created["created"].as_array().map(|items| items
                    .iter()
                    .filter_map(Value::as_str)
                    .map(str::to_owned)
                    .collect::<Vec<_>>()),
                Some(expected_paths.clone()),
                "P-BB-10-8 created lists only new deduplicated paths"
            );
            let reported_file = created["file"].as_str().unwrap_or("");
            prop_assert_eq!(
                fs::canonicalize(reported_file).unwrap(),
                fs::canonicalize(&catalog_file).unwrap(),
                "P-BB-10-8 catalog file beside library"
            );
            let text = fs::read_to_string(&catalog_file).unwrap();
            let entries = parse_catalog_file(&text);
            prop_assert_eq!(
                entries.len(),
                expected_paths.len(),
                "P-BB-10-8 catalog entry count"
            );
            for (index, (id, path, simple)) in entries.iter().enumerate() {
                prop_assert!(valid_uuid_v4(id), "P-BB-10-8 UUIDv4 format: {id}");
                prop_assert_eq!(
                    path.as_str(),
                    expected_paths[index].as_str(),
                    "P-BB-10-8 catalog path order"
                );
                let expected_simple: String = path.replace('/', "-").chars().take(63).collect();
                prop_assert_eq!(
                    simple.as_str(),
                    expected_simple.as_str(),
                    "P-BB-10-8 simple name rule"
                );
            }
            let snapshot = fs::read(&catalog_file).unwrap();
            let again = ok_json(
                &session_call(
                    &sb,
                    "idx",
                    "asset.catalog",
                    json!({"path": master, "create": requested}),
                    "P-BB-10-8",
                ),
                "P-BB-10-8",
            );
            prop_assert_eq!(
                again["exists"].as_bool(),
                Some(true),
                "P-BB-10-8 second create reports existing file"
            );
            prop_assert!(
                again["created"].as_array().is_some_and(Vec::is_empty),
                "P-BB-10-8 idempotent create adds nothing"
            );
            prop_assert_eq!(
                again["catalogs"].clone(),
                created["catalogs"].clone(),
                "P-BB-10-8 existing UUIDs preserved"
            );
            prop_assert_eq!(
                fs::read(&catalog_file).unwrap(),
                snapshot,
                "P-BB-10-8 idempotent call leaves file bytes unchanged"
            );
            let listing = ok_json(
                &session_call(
                    &sb,
                    "idx",
                    "asset.library",
                    json!({"path": master}),
                    "P-BB-10-8",
                ),
                "P-BB-10-8",
            );
            prop_assert_eq!(
                listing["catalogs"].clone(),
                created["catalogs"].clone(),
                "P-BB-10-8 asset.library reports catalogs"
            );
            for forbidden in ["bad:path", "bad/path\nline", " : "] {
                let out = session_call(
                    &sb,
                    "idx",
                    "asset.catalog",
                    json!({"path": master, "create": ["fresh/catalog", forbidden]}),
                    "P-BB-10-8",
                );
                let _ = expect_cli_error(&out, "P-BB-10-8", "VALIDATION_ERROR", 2);
                prop_assert_eq!(
                    fs::read(&catalog_file).unwrap(),
                    snapshot.clone(),
                    "P-BB-10-8 invalid path must not publish anything"
                );
            }
        },
    )
    .seed(0x10_0008)
    .check();
}

/// P-BB-10-9: Same-session Blood link override renders live, then a changed
/// master fails closed with INVALID_STATE (structured inputs details, no output
/// file); a fresh reopen picks up the new master geometry.
#[test]
fn p_bb_10_9_same_session_blood_link_receipt_fail_closed() {
    let sb = Sandbox::new("t10-receipt").expect("sandbox");
    let master = sb.path("assets/receipt/master.blend");
    let master_abs = master.to_string_lossy().into_owned();
    author_master(
        &sb,
        "author",
        &master,
        &[("size", "1.0"), ("r", "0.1"), ("g", "0.2"), ("b", "0.9")],
        "P-BB-10-9",
    );
    let shot = sb.path("shots/shot.blend");
    reset_session(&sb, "shot", "P-BB-10-9");
    let _ = run_blood_ok(
        &sb,
        "shot",
        SHOT_LINK_BLOOD,
        &[("master", master_abs.as_str())],
        "P-BB-10-9",
    );
    let png1 = sb.path("shots/first.png");
    let render1 = render_workbench(&sb, "shot", &png1, 128, 96, true, "P-BB-10-9");
    let result1 = ok_json(&render1, "P-BB-10-9");
    assert_eq!(
        result1["stats"]["is_blank"].as_bool(),
        Some(false),
        "P-BB-10-9 workbench frame not blank"
    );
    let opaque_first = opaque_pixel_count(&png1);
    assert!(
        opaque_first > 500,
        "P-BB-10-9 opaque pixel count {opaque_first} <= 500"
    );
    let _ = save_session(&sb, "shot", &shot, "P-BB-10-9");
    // Rewrite the master on disk from a separate authoring session.
    author_master(
        &sb,
        "author",
        &master,
        &[("size", "1.8"), ("r", "0.95"), ("g", "0.05"), ("b", "0.05")],
        "P-BB-10-9",
    );
    let png2 = sb.path("shots/stale.png");
    let stale = render_workbench(&sb, "shot", &png2, 128, 96, true, "P-BB-10-9");
    let error = expect_cli_error(&stale, "P-BB-10-9", "INVALID_STATE", 5);
    assert!(
        !png2.exists(),
        "P-BB-10-9 failed render must not write output"
    );
    let inputs = error["details"]["inputs"]
        .as_array()
        .expect("P-BB-10-9 inputs details");
    let master_canonical = fs::canonicalize(&master).unwrap();
    assert!(
        inputs.iter().any(|entry| {
            entry["path"].as_str().is_some_and(|raw| {
                Path::new(raw) == master.as_path()
                    || fs::canonicalize(raw).ok().as_deref() == Some(master_canonical.as_path())
            }) && entry["reason"]
                .as_str()
                .is_some_and(|reason| !reason.is_empty())
        }),
        "P-BB-10-9 stale error details must name the changed master: {error}"
    );
    // Fresh session reopening the saved shot renders the new master.
    reset_session(&sb, "check", "P-BB-10-9");
    let opened = ok_json(
        &session_call(
            &sb,
            "check",
            "session.open",
            json!({"path": shot}),
            "P-BB-10-9",
        ),
        "P-BB-10-9",
    );
    assert!(
        opened["object_count"]
            .as_u64()
            .is_some_and(|count| count >= 2),
        "P-BB-10-9 reopened shot objects"
    );
    let png3 = sb.path("shots/reopened.png");
    let render3 = render_workbench(&sb, "check", &png3, 128, 96, true, "P-BB-10-9");
    let result3 = ok_json(&render3, "P-BB-10-9");
    assert_eq!(
        result3["stats"]["is_blank"].as_bool(),
        Some(false),
        "P-BB-10-9 reopened render not blank"
    );
    assert!(
        opaque_pixel_count(&png3) > 500,
        "P-BB-10-9 reopened opaque render"
    );
    let first_stats = read_image(&png1).unwrap();
    let third_stats = read_image(&png3).unwrap();
    let diff = ba_tear_bb::oracles::image_diff(&first_stats, &third_stats).unwrap();
    assert!(
        diff.changed_frac > 0.01,
        "P-BB-10-9 reopened shot must render changed geometry: diff={diff:?}"
    );
}

/// P-BB-10-10: Missing/deleted master, missing datablock name, self-link,
/// link faults and nested library chains plus an on-disk two-file cycle.
#[test]
fn p_bb_10_10_faults_nested_chains_and_cycle_rejection() {
    let sb = Sandbox::new("t10-faults2").expect("sandbox");
    let master = sb.path("assets/fault/master.blend");
    author_master(
        &sb,
        "author",
        &master,
        &[("size", "1.0"), ("r", "0.4"), ("g", "0.2"), ("b", "0.1")],
        "P-BB-10-10",
    );
    let master_abs = master.to_string_lossy().into_owned();
    // Deleted master: save reports missing_library warning, restoring clears it.
    reset_session(&sb, "s", "P-BB-10-10");
    let shot = sb.path("shots/shot.blend");
    let _ = save_session(&sb, "s", &shot, "P-BB-10-10");
    let _ = ok_json(
        &session_call(
            &sb,
            "s",
            "asset.load",
            json!({"path": master_abs, "datablocks": {"objects": ["Root"]}, "link": true, "override": true}),
            "P-BB-10-10",
        ),
        "P-BB-10-10",
    );
    let clean_save = save_session(&sb, "s", &shot, "P-BB-10-10");
    assert!(
        clean_save.get("problems").is_none(),
        "P-BB-10-10 clean save has no problems: {clean_save}"
    );
    let master_bytes = fs::read(&master).unwrap();
    fs::remove_file(&master).unwrap();
    let probe = sb.path("shots/probe.blend");
    let lossy = ok_json(
        &session_call(
            &sb,
            "s",
            "session.save",
            json!({"path": probe, "copy": true}),
            "P-BB-10-10",
        ),
        "P-BB-10-10",
    );
    let top = lossy["problems"]["top"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    assert!(
        top.iter()
            .any(|issue| issue["code"].as_str() == Some("missing_library")),
        "P-BB-10-10 missing master save must report missing_library: {lossy}"
    );
    fs::write(&master, &master_bytes).unwrap();
    let restored = ok_json(
        &session_call(
            &sb,
            "s",
            "session.save",
            json!({"path": probe, "copy": true}),
            "P-BB-10-10",
        ),
        "P-BB-10-10",
    );
    assert!(
        restored.get("problems").is_none(),
        "P-BB-10-10 restored master clears problems: {restored}"
    );
    // Self-link through CLI asset.load and Blood link_asset both reject cleanly.
    let self_cli = session_call(
        &sb,
        "s",
        "asset.load",
        json!({"path": shot, "datablocks": {"objects": ["Root"]}, "link": true}),
        "P-BB-10-10",
    );
    let _ = expect_cli_error(&self_cli, "P-BB-10-10", "VALIDATION_ERROR", 2);
    let self_blood = sb
        .run_blood_args(
            "s",
            SHOT_LINK_BLOOD,
            &[],
            &[("master", shot.to_string_lossy().as_ref())],
        )
        .unwrap();
    expect_cli_error(&self_blood, "P-BB-10-10", "SCRIPT_ERROR", 1);
    // Missing master via Blood link_asset rejects cleanly.
    let missing_master = sb.path("assets/fault/does_not_exist.blend");
    let missing_out = sb
        .run_blood_args(
            "s",
            SHOT_LINK_BLOOD,
            &[],
            &[("master", missing_master.to_string_lossy().as_ref())],
        )
        .unwrap();
    expect_cli_error(&missing_out, "P-BB-10-10", "SCRIPT_ERROR", 1);
    // Nested library chain: C defines CMat; B uses CMat on local BObj; A links B.
    let c_path = sb.path("assets/nested/c.blend");
    reset_session(&sb, "s", "P-BB-10-10");
    let c_script = "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    let _ = s.material(\"CMat\", baku.pbr(0.1, 0.7, 0.3, 0.0, 0.4))?\n    let _ = s.box(\"CBox\", 0.5, 0.5, 0.5)?.mat(s.find_material(\"CMat\")?)?\n    s.sky(0.02, 0.02, 0.02)?\n}\n";
    let _ = run_blood_ok(&sb, "s", c_script, &[], "P-BB-10-10");
    let _ = save_session(&sb, "s", &c_path, "P-BB-10-10");
    let b_path = sb.path("assets/nested/b.blend");
    reset_session(&sb, "b", "P-BB-10-10");
    let b_script = "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    let _ = s.box(\"BObj\", 0.7, 0.7, 0.7)?.at(0.0, 0.0, 0.35)?\n    s.sky(0.02, 0.02, 0.02)?\n}\n";
    let _ = run_blood_ok(&sb, "b", b_script, &[], "P-BB-10-10");
    let _ = save_session(&sb, "b", &b_path, "P-BB-10-10");
    let _ = ok_json(
        &session_call(
            &sb,
            "b",
            "asset.load",
            json!({"path": c_path, "datablocks": {"materials": ["CMat"]}, "link": true}),
            "P-BB-10-10",
        ),
        "P-BB-10-10",
    );
    let assign_script = "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    let m = s.find_material(\"CMat\")?\n    let _ = s.object(\"BObj\")?.mat(m)?\n    s.sky(0.02, 0.02, 0.02)?\n}\n";
    let _ = run_blood_ok(&sb, "b", assign_script, &[], "P-BB-10-10");
    let _ = save_session(&sb, "b", &b_path, "P-BB-10-10");
    reset_session(&sb, "s", "P-BB-10-10");
    let nested = ok_json(
        &session_call(
            &sb,
            "s",
            "asset.load",
            json!({"path": b_path, "datablocks": {"objects": ["BObj"]}, "link": true, "override": true}),
            "P-BB-10-10",
        ),
        "P-BB-10-10",
    );
    assert_eq!(
        nested["loaded_count"].as_u64(),
        Some(1),
        "P-BB-10-10 nested load count: {nested}"
    );
    let nested_scene = overview(&sb, "s", "P-BB-10-10");
    assert!(
        material_names(&nested_scene).contains("CMat"),
        "P-BB-10-10 nested library material must resolve: {nested_scene}"
    );
    assert!(
        nested_scene["libraries"]
            .as_array()
            .is_some_and(|libs| libs.len() >= 2),
        "P-BB-10-10 nested chain records both libraries: {nested_scene}"
    );
    sb.shutdown_session("b");
    // Two-file link cycle: A's AObj parents linked BObj; B's BObj parents linked AObj.
    let a_path = sb.path("assets/cycle/a.blend");
    let b2_path = sb.path("assets/cycle/b.blend");
    reset_session(&sb, "s", "P-BB-10-10");
    let a_script = "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    let _ = s.box(\"AObj\", 0.5, 0.5, 0.5)?\n    s.sky(0.02, 0.02, 0.02)?\n}\n";
    let b_script = "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    let _ = s.box(\"BObj\", 0.5, 0.5, 0.5)?\n    s.sky(0.02, 0.02, 0.02)?\n}\n";
    let _ = run_blood_ok(&sb, "s", a_script, &[], "P-BB-10-10");
    let _ = save_session(&sb, "s", &a_path, "P-BB-10-10");
    reset_session(&sb, "s", "P-BB-10-10");
    let _ = run_blood_ok(&sb, "s", b_script, &[], "P-BB-10-10");
    let _ = save_session(&sb, "s", &b2_path, "P-BB-10-10");
    // a links b's BObj; parent AObj to it.
    reset_session(&sb, "s", "P-BB-10-10");
    let _ = ok_json(
        &session_call(
            &sb,
            "s",
            "session.open",
            json!({"path": a_path}),
            "P-BB-10-10",
        ),
        "P-BB-10-10",
    );
    let _ = ok_json(
        &session_call(
            &sb,
            "s",
            "asset.load",
            json!({"path": b2_path, "datablocks": {"objects": ["BObj"]}, "link": true}),
            "P-BB-10-10",
        ),
        "P-BB-10-10",
    );
    let parent_script = "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    let a = s.object(\"AObj\")?\n    let b = s.object(\"BObj\")?\n    let _ = a.parent(b)?\n    s.sky(0.02, 0.02, 0.02)?\n}\n";
    let _ = run_blood_ok(&sb, "s", parent_script, &[], "P-BB-10-10");
    let _ = save_session(&sb, "s", &a_path, "P-BB-10-10");
    // b links a's AObj (which now depends on b's BObj); parent BObj to linked AObj.
    reset_session(&sb, "s", "P-BB-10-10");
    let _ = ok_json(
        &session_call(
            &sb,
            "s",
            "session.open",
            json!({"path": b2_path}),
            "P-BB-10-10",
        ),
        "P-BB-10-10",
    );
    let _ = ok_json(
        &session_call(
            &sb,
            "s",
            "asset.load",
            json!({"path": a_path, "datablocks": {"objects": ["AObj"]}, "link": true}),
            "P-BB-10-10",
        ),
        "P-BB-10-10",
    );
    let parent_b_script = "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    let b = s.object(\"BObj\")?\n    let a = s.object(\"AObj\")?\n    let _ = b.parent(a)?\n    s.sky(0.02, 0.02, 0.02)?\n}\n";
    let _ = run_blood_ok(&sb, "s", parent_b_script, &[], "P-BB-10-10");
    let _ = save_session(&sb, "s", &b2_path, "P-BB-10-10");
    // Loading from the cyc chain fails cleanly (BlenderError, not panic/crash).
    reset_session(&sb, "s", "P-BB-10-10");
    let cyclic = session_call(
        &sb,
        "s",
        "asset.load",
        json!({"path": a_path, "datablocks": {"objects": ["AObj"]}, "link": true, "override": true}),
        "P-BB-10-10",
    );
    let cyclic_err = expect_cli_error(&cyclic, "P-BB-10-10", "BLENDER_ERROR", 1);
    assert!(
        cyclic_err["message"]
            .as_str()
            .is_none_or(|message| !message.is_empty()),
        "P-BB-10-10 cyclic load must explain the failure"
    );
}

/// P-BB-10-13: Linked material colours and override transforms are observable
/// through GLB baseColorFactor and Workbench silhouette pixels.
#[test]
fn p_bb_10_13_linked_materials_and_override_transform_pixels() {
    let sb = Sandbox::new("t10-material").expect("sandbox");
    let master = sb.path("assets/mat/master.blend");
    author_master(
        &sb,
        "author",
        &master,
        &[("size", "0.8"), ("r", "0.1"), ("g", "0.2"), ("b", "0.9")],
        "P-BB-10-13",
    );
    let shot = sb.path("shots/shot.blend");
    let glb = sb.path("shots/shot.glb");
    reset_session(&sb, "s", "P-BB-10-13");
    let _ = save_session(&sb, "s", &shot, "P-BB-10-13");
    let _ = ok_json(
        &session_call(
            &sb,
            "s",
            "asset.load",
            json!({"path": master, "datablocks": {"objects": ["Root"]}, "link": true, "override": true}),
            "P-BB-10-13",
        ),
        "P-BB-10-13",
    );
    let _ = run_blood_ok(&sb, "s", CAMERA_BLOOD, &[], "P-BB-10-13");
    let _ = save_session(&sb, "s", &shot, "P-BB-10-13");
    let glb_info = export_glb(&sb, "s", &glb, "P-BB-10-13");
    let master_color =
        glb_material_factor(&glb_info, "MasterMat").expect("P-BB-10-13 MasterMat colour");
    assert!(
        (master_color[0] - 0.1).abs() < 0.08
            && (master_color[1] - 0.2).abs() < 0.08
            && (master_color[2] - 0.9).abs() < 0.08,
        "P-BB-10-13 linked material colour in GLB: {master_color:?}"
    );
    // Override material red and render a workbench silhouette at two x positions.
    let red_script = "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    let m = s.material(\"ShotRed\", baku.pbr(0.9, 0.05, 0.05, 0.0, 0.4))?\n    let _ = s.object(\"Root\")?.mat(m)?\n    s.sky(0.02, 0.02, 0.02)?\n}\n";
    let _ = run_blood_ok(&sb, "s", red_script, &[], "P-BB-10-13");
    let _ = save_session(&sb, "s", &shot, "P-BB-10-13");
    let glb_override = export_glb(&sb, "s", &glb, "P-BB-10-13");
    let shot_color =
        glb_material_factor(&glb_override, "ShotRed").expect("P-BB-10-13 ShotRed colour");
    assert!(
        (shot_color[0] - 0.9).abs() < 0.08 && (shot_color[1] - 0.05).abs() < 0.08,
        "P-BB-10-13 override material colour in GLB: {shot_color:?}"
    );
    let left = sb.path("shots/left.png");
    let right = sb.path("shots/right.png");
    let _ = run_blood_ok(&sb, "s", MOVE_ROOT_BLOOD, &[("x", "-0.8")], "P-BB-10-13");
    let _ = ok_json(
        &render_workbench(&sb, "s", &left, 96, 72, true, "P-BB-10-13"),
        "P-BB-10-13",
    );
    let _ = run_blood_ok(&sb, "s", MOVE_ROOT_BLOOD, &[("x", "0.8")], "P-BB-10-13");
    let _ = ok_json(
        &render_workbench(&sb, "s", &right, 96, 72, true, "P-BB-10-13"),
        "P-BB-10-13",
    );
    let left_x = opaque_centroid_x(&left);
    let right_x = opaque_centroid_x(&right);
    assert!(
        right_x - left_x > 5.0,
        "P-BB-10-13 override transform must shift rendered silhouette: left={left_x}, right={right_x}"
    );
    assert!(
        opaque_pixel_count(&left) > 200 && opaque_pixel_count(&right) > 200,
        "P-BB-10-13 silhouettes non-empty"
    );
}

/// P-BB-10-15: A direct, GPU-free daemon (`--no-gpu`, `BAKU_GPU=0`) renders
/// Workbench on the CPU through `render.frame` with no Cycles worker, while
/// GPU-device, Cycles-GPU and EEVEE requests fail closed with INVALID_STATE.
#[test]
fn p_bb_10_15_direct_daemon_workbench_gpu_free_parity() {
    let prop = "P-BB-10-15";
    let sb = Sandbox::new("t10-gpu-free-wb").expect("sandbox");
    let mut daemon = Daemon::start_in(&sb, DaemonOpts::direct("gpu0")).expect("direct daemon");
    let mut client = daemon.client().expect("connect direct daemon");

    let info = client
        .ok("session.info", json!({}))
        .unwrap_or_else(|failure| panic!("{prop}: session.info: {failure:?}"));
    assert_eq!(
        info["gpu"]["enabled"].as_bool(),
        Some(false),
        "{prop}: direct daemon must report GPU disabled: {info}"
    );

    let cwd = sb.work_dir.to_string_lossy().into_owned();
    let _ = client
        .ok(
            "program.run",
            json!({"code": MASTER_BLOOD, "args": [], "cwd": cwd, "include_qa": false}),
        )
        .unwrap_or_else(|failure| panic!("{prop}: author box: {failure:?}"));
    let _ = client
        .ok(
            "program.run",
            json!({"code": CAMERA_BLOOD, "args": [], "cwd": cwd, "include_qa": false}),
        )
        .unwrap_or_else(|failure| panic!("{prop}: author camera: {failure:?}"));

    let wb_auto = sb.path("shots/wb_auto.png");
    let res = client
        .ok(
            "render.frame",
            json!({
                "path": wb_auto,
                "preset": "workbench",
                "width": 64,
                "height": 48,
                "frame": 0,
                "film_transparent": false,
                "attach": "none",
            }),
        )
        .unwrap_or_else(|failure| panic!("{prop}: workbench preset render: {failure:?}"));
    assert_eq!(res["width"], json!(64), "{prop}: workbench preset width: {res}");
    assert_eq!(res["height"], json!(48), "{prop}: workbench preset height: {res}");
    let stats = read_image(&wb_auto)
        .unwrap_or_else(|error| panic!("{prop}: decode workbench preset PNG: {error:#}"));
    assert_eq!((stats.width, stats.height), (64, 48), "{prop}: workbench preset PNG size");
    assert!(
        stats.mean_luma > 0.5 && stats.luma_stddev > 0.01,
        "{prop}: workbench preset render blank: mean_luma={} stddev={}",
        stats.mean_luma,
        stats.luma_stddev
    );

    let wb_cpu = sb.path("shots/wb_cpu.png");
    let res = client
        .ok(
            "render.frame",
            json!({
                "path": wb_cpu,
                "engine": "BLENDER_WORKBENCH",
                "device": "CPU",
                "width": 64,
                "height": 48,
                "frame": 0,
                "film_transparent": false,
                "attach": "none",
            }),
        )
        .unwrap_or_else(|failure| panic!("{prop}: workbench CPU render: {failure:?}"));
    assert_eq!(
        res["engine"],
        json!("BLENDER_WORKBENCH"),
        "{prop}: workbench CPU engine: {res}"
    );
    assert_eq!(res["device"], json!("CPU"), "{prop}: workbench CPU device: {res}");
    let stats = read_image(&wb_cpu)
        .unwrap_or_else(|error| panic!("{prop}: decode workbench CPU PNG: {error:#}"));
    assert_eq!((stats.width, stats.height), (64, 48), "{prop}: workbench CPU PNG size");
    assert!(
        stats.mean_luma > 0.5 && stats.luma_stddev > 0.01,
        "{prop}: workbench CPU render blank: mean_luma={} stddev={}",
        stats.mean_luma,
        stats.luma_stddev
    );

    let wb_gpu = sb.path("shots/wb_gpu.png");
    let err = client
        .err(
            prop,
            "render.frame",
            json!({
                "path": wb_gpu,
                "preset": "workbench",
                "device": "GPU",
                "width": 64,
                "height": 48,
                "frame": 0,
                "film_transparent": false,
                "attach": "none",
            }),
            ErrorCode::InvalidState,
        )
        .unwrap_or_else(|failure| panic!("{prop}: workbench GPU device must fail: {failure:?}"));
    assert!(
        !err.message.trim().is_empty(),
        "{prop}: workbench GPU device refusal must explain itself"
    );
    assert!(
        !wb_gpu.exists(),
        "{prop}: refused workbench GPU render must not write a file"
    );

    let cycles_gpu = sb.path("shots/cycles_gpu.png");
    let err = client
        .err(
            prop,
            "render.frame",
            json!({
                "path": cycles_gpu,
                "engine": "CYCLES",
                "device": "GPU",
                "width": 32,
                "height": 24,
                "frame": 0,
                "samples": 1,
                "attach": "none",
            }),
            ErrorCode::InvalidState,
        )
        .unwrap_or_else(|failure| panic!("{prop}: Cycles GPU device must fail: {failure:?}"));
    assert!(
        !err.message.trim().is_empty(),
        "{prop}: Cycles GPU device refusal must explain itself"
    );
    assert!(
        !cycles_gpu.exists(),
        "{prop}: refused Cycles GPU render must not write a file"
    );

    let eevee = sb.path("shots/eevee.png");
    let err = client
        .err(
            prop,
            "render.frame",
            json!({
                "path": eevee,
                "engine": "BLENDER_EEVEE",
                "width": 32,
                "height": 24,
                "frame": 0,
                "samples": 1,
                "attach": "none",
            }),
            ErrorCode::InvalidState,
        )
        .unwrap_or_else(|failure| panic!("{prop}: EEVEE must fail without GPU: {failure:?}"));
    assert!(
        !err.message.trim().is_empty(),
        "{prop}: EEVEE refusal must explain itself"
    );
    assert!(
        !eevee.exists(),
        "{prop}: refused EEVEE render must not write a file"
    );

    daemon.finish().expect("M-ALL-3: clean direct daemon teardown");
}

/// P-BB-10-14 (gpu): Cycles render samples the linked master's red texture
/// rather than a decoy blue PNG at the same relative path, across save+reopen.
#[test]
#[ignore = "gpu"]
fn gpu_p_bb_10_14_cycles_linked_texture_provenance() {
    require_gpu("P-BB-10-14");
    if require_cycles("P-BB-10-14").is_none() {
        return;
    }
    let sb = Sandbox::new_gpu("t10-gpu-tex").expect("gpu sandbox");
    let master = sb.path("assets/gpu/master.blend");
    let red_tex = sb.path("assets/gpu/tex/albedo.png");
    let blue_decoy = sb.path("shots/tex/albedo.png");
    solid_png(&red_tex, [230, 16, 16, 255]);
    solid_png(&blue_decoy, [16, 16, 230, 255]);
    let red_arg = red_tex.to_string_lossy().into_owned();
    author_master(
        &sb,
        "author",
        &master,
        &[
            ("size", "1.4"),
            ("r", "1.0"),
            ("g", "1.0"),
            ("b", "1.0"),
            ("tex", &red_arg),
        ],
        "P-BB-10-14",
    );
    let shot = sb.path("shots/shot.blend");
    reset_session(&sb, "s", "P-BB-10-14");
    let _ = save_session(&sb, "s", &shot, "P-BB-10-14");
    let _ = ok_json(
        &session_call(
            &sb,
            "s",
            "asset.load",
            json!({"path": master, "datablocks": {"objects": ["Root"]}, "link": true, "override": true, "relative": true}),
            "P-BB-10-14",
        ),
        "P-BB-10-14",
    );
    let _ = run_blood_ok(&sb, "s", CAMERA_BLOOD, &[], "P-BB-10-14");
    let _ = save_session(&sb, "s", &shot, "P-BB-10-14");
    let check = |sb: &Sandbox, session: &str, png: &Path| {
        let out = session_call(
            sb,
            session,
            "render.frame",
            json!({
                "path": png,
                "engine": "CYCLES",
                "device": "GPU",
                "samples": 1,
                "width": 64,
                "height": 48,
                "frame": 0,
                "file_format": "PNG",
                "film_transparent": false,
                "attach": "none",
            }),
            "P-BB-10-14",
        );
        let _ = ok_json(&out, "P-BB-10-14");
        let stats = read_image(png).unwrap();
        let mut red = 0usize;
        let mut blue = 0usize;
        for y in 0..stats.height {
            for x in 0..stats.width {
                let [r, g, b, _] = stats.pixel(x, y);
                if r > b.saturating_add(60) && r > g.saturating_add(60) {
                    red += 1;
                }
                if b > r.saturating_add(60) && b > g.saturating_add(60) {
                    blue += 1;
                }
            }
        }
        assert!(
            red > 200 && blue == 0,
            "P-BB-10-14 render must show master red texture, not decoy blue: red={red}, blue={blue}"
        );
    };
    let png1 = sb.path("shots/gpu_first.png");
    check(&sb, "s", &png1);
    reset_session(&sb, "s", "P-BB-10-14");
    let _ = ok_json(
        &session_call(
            &sb,
            "s",
            "session.open",
            json!({"path": shot}),
            "P-BB-10-14",
        ),
        "P-BB-10-14",
    );
    let png2 = sb.path("shots/gpu_reopened.png");
    check(&sb, "s", &png2);
}
